"""
Intelligent Query Router + Python/Pandas Calculation Engine + Response Cache.
Routes deterministic financial queries (totals, balances, monthly/category spend,
top transactions, account info) to pure Python (<5ms, 0 LLM tokens, 100% exact),
and reserves RAG + LLM strictly for open-ended reasoning and advice.
"""
import re
from typing import Optional
import pandas as pd

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

# In-memory response cache keyed by (file_key, normalized_query)
_RESPONSE_CACHE: dict[tuple[str, str], str] = {}


def _norm_query(q: str) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def get_cached_response(file_key: str, query: str) -> Optional[str]:
    return _RESPONSE_CACHE.get((file_key, _norm_query(query)))


def set_cached_response(file_key: str, query: str, answer: str) -> None:
    if answer and not answer.startswith("⚠️"):
        _RESPONSE_CACHE[(file_key, _norm_query(query))] = answer


def _detect_month(q_lower: str) -> Optional[int]:
    for name, num in _MONTH_MAP.items():
        if re.search(rf"\b{name}\b", q_lower):
            return num
    return None


def _ensure_transactions_and_header(session_state):
    """Return (txns, opening, closing, account_info) using cached report or 0-token deterministic parse."""
    report = session_state.get("report") if hasattr(session_state, "get") else getattr(session_state, "report", None)
    if report is not None:
        return (
            report.transactions,
            report.opening_balance,
            report.closing_balance,
            report.account_info,
        )

    raw_docs = session_state.get("raw_docs") if hasattr(session_state, "get") else getattr(session_state, "raw_docs", None)
    opening = (session_state.get("opening_balance", 0.0) if hasattr(session_state, "get") else getattr(session_state, "opening_balance", 0.0)) or 0.0
    closing = (session_state.get("closing_balance", 0.0) if hasattr(session_state, "get") else getattr(session_state, "closing_balance", 0.0)) or 0.0
    if not raw_docs:
        return None, opening, closing, None

    from modules.advicor import _try_parse_statement_deterministic
    from modules.category_classifier import classify_transaction

    full_text = "\n".join(d.page_content for d in raw_docs)
    txns = _try_parse_statement_deterministic(full_text, opening, closing)
    if txns:
        for t in txns:
            if not t.category or t.category == "Other":
                c = classify_transaction(t.description)
                if c:
                    t.category = c.get("category", t.category)
    return txns, opening, closing, None


def _extract_header_regex(first_page_text: str) -> dict:
    """Zero-token regex extraction for common account header fields."""
    info = {}
    if not first_page_text:
        return info
    patterns = {
        "holder": r"(?:MR|MRS|MS|SHRI|SMT)\.?\s+[A-Z][A-Z \t]{2,40}",
        "account_no": r"ACCOUNT\s*NO\.?\s*[:\-]?\s*([A-Z0-9]{6,20})",
        "ifsc": r"IFSC\s*[:\-]?\s*([A-Z]{4}0[A-Z0-9]{6})",
        "micr": r"MICR\s*[:\-]?\s*(\d{9})",
        "branch": r"BRANCH\s*[:\-]?\s*([^\n]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, first_page_text, re.IGNORECASE if key != "holder" else 0)
        if m:
            info[key] = (m.group(1) if m.lastindex else m.group(0)).strip()
    return info


def try_python_engine(query: str, session_state) -> Optional[str]:
    """
    Attempt to answer deterministic financial queries using Python/Pandas (0 LLM tokens).
    Returns grounded answer string, or None to fall through to RAG + LLM.
    """
    q = _norm_query(query)
    if not q:
        return None

    # Skip Python engine for open-ended reasoning/advice/explanation queries
    reasoning_kws = ("why", "advice", "suggest", "recommend", "explain", "suspicious", "anomaly", "anomalies", "alert", "pattern", "insight", "tip", "list all", "first 10", "show all")
    if any(k in q for k in reasoning_kws):
        return None

    txns, opening, closing, account_info = _ensure_transactions_and_header(session_state)
    first_page = (session_state.get("first_page_text", "") if hasattr(session_state, "get") else getattr(session_state, "first_page_text", "")) or ""

    # 1. Account identity queries (0 tokens)
    if any(k in q for k in ("holder", "account name", "my name", "customer name", "ifsc", "account number", "account no", "micr", "branch")):
        if account_info is not None:
            parts = []
            if "name" in q or "holder" in q:
                parts.append(f"**Account Holder:** {account_info.customer_name}")
            if "account" in q and ("no" in q or "number" in q):
                parts.append(f"**Account Number:** {account_info.account_number}")
            if "ifsc" in q:
                parts.append(f"**IFSC Code:** {account_info.ifsc_code}")
            if "micr" in q:
                parts.append(f"**MICR Code:** {account_info.micr_code}")
            if "branch" in q:
                parts.append(f"**Branch:** {account_info.branch_name}")
            if parts:
                return "\n\n".join(parts)
        hdr = _extract_header_regex(first_page)
        if ("name" in q or "holder" in q) and "holder" in hdr:
            return f"**Account Holder:** {hdr['holder']}"
        if "ifsc" in q and "ifsc" in hdr:
            return f"**IFSC Code:** {hdr['ifsc']}"
        if ("account no" in q or "account number" in q) and "account_no" in hdr:
            return f"**Account Number:** {hdr['account_no']}"

    if not txns:
        return None

    df = pd.DataFrame([t.model_dump() for t in txns])
    df["dt"] = pd.to_datetime(df["txn_date"], errors="coerce")

    # 2. Month-specific summary (e.g. "June credits/debits", "June 2019", "opening + june credit/debit")
    month_num = _detect_month(q)
    wants_credit = any(k in q for k in ("credit", "creadit", "deposit", "received", "income"))
    wants_debit = any(k in q for k in ("debit", "spent", "spend", "expense", "withdrawal", "withdraw"))
    wants_opening = "opening" in q
    wants_closing = "closing" in q

    if month_num is not None and (wants_credit or wants_debit or "total" in q or "summary" in q):
        mdf = df[df["dt"].dt.month == month_num]
        if mdf.empty:
            return None
        m_name = mdf["dt"].dt.strftime("%B %Y").iloc[0]
        m_cr = float(mdf["credit"].sum())
        m_dr = float(mdf["debit"].sum())
        lines = []
        if wants_opening and opening > 0:
            lines.append(f"- **Opening Balance:** ₹{opening:,.2f}")
        lines.append(f"- **Total Credits ({m_name}):** ₹{m_cr:,.2f} ({int((mdf['credit'] > 0).sum())} transactions)")
        lines.append(f"- **Total Debits ({m_name}):** ₹{m_dr:,.2f} ({int((mdf['debit'] > 0).sum())} transactions)")
        lines.append(f"- **Net Flow ({m_name}):** {'+' if m_cr - m_dr >= 0 else '-'}₹{abs(m_cr - m_dr):,.2f}")
        if wants_closing and closing > 0:
            lines.append(f"- **Statement Closing Balance:** ₹{closing:,.2f}")
        return "\n".join(lines)

    # 3. Overall statement totals / opening / closing balance
    if (wants_opening or wants_closing or "total debit" in q or "total credit" in q or "total spend" in q or "summary" in q) and month_num is None:
        tot_cr = float(df["credit"].sum())
        tot_dr = float(df["debit"].sum())
        lines = []
        if wants_opening or "summary" in q:
            lines.append(f"- **Opening Balance:** ₹{opening:,.2f}")
        if wants_credit or "summary" in q or "total" in q:
            lines.append(f"- **Total Credits:** ₹{tot_cr:,.2f} ({int((df['credit'] > 0).sum())} transactions)")
        if wants_debit or "summary" in q or "total" in q:
            lines.append(f"- **Total Debits:** ₹{tot_dr:,.2f} ({int((df['debit'] > 0).sum())} transactions)")
        if wants_closing or "summary" in q:
            lines.append(f"- **Closing Balance:** ₹{closing:,.2f}")
        if lines:
            return "\n".join(lines)

    # 4. Top N expenses / debits / credits
    if any(k in q for k in ("top ", "highest", "largest", "biggest")):
        m_top = re.search(r"\btop\s+(\d+)\b", q)
        k_n = min(int(m_top.group(1)), 15) if m_top else 5
        if wants_credit and not wants_debit:
            sub = df[df["credit"] > 0].nlargest(k_n, "credit")
            rows = [f"| {r['txn_date']} | {r['description'][:45]} | +₹{r['credit']:,.2f} |" for _, r in sub.iterrows()]
            header = "| Date | Description | Credit |\n|---|---|---|\n"
        else:
            sub = df[df["debit"] > 0].nlargest(k_n, "debit")
            rows = [f"| {r['txn_date']} | {r['description'][:45]} | -₹{r['debit']:,.2f} |" for _, r in sub.iterrows()]
            header = "| Date | Description | Debit |\n|---|---|---|\n"
        return f"**Top {len(sub)} Transactions (Exact Calculation):**\n\n" + header + "\n".join(rows)

    # 5. Category breakdown / specific category spend
    if "category" in q or "categories" in q or "breakdown" in q:
        cat_sum = df[df["debit"] > 0].groupby("category")["debit"].agg(["sum", "count"]).sort_values("sum", ascending=False)
        rows = [f"| {cat} | {int(r['count'])} | ₹{r['sum']:,.2f} |" for cat, r in cat_sum.iterrows()]
        return "**Category-wise Spending (Exact Calculation):**\n\n| Category | Txns | Total Debit |\n|---|---|---|\n" + "\n".join(rows)

    for cat in df["category"].dropna().unique():
        cat_words = [w for w in re.findall(r"[a-z]+", cat.lower()) if len(w) > 2]
        if any(w in q for w in cat_words):
            cdf = df[(df["category"] == cat) & (df["debit"] > 0)]
            return f"**{cat}:** ₹{float(cdf['debit'].sum()):,.2f} across {len(cdf)} debit transactions."

    return None
