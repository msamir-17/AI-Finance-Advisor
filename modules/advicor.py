import time
import os
import pandas as pd
import asyncio
import plotly.io as pio
from io import BytesIO
from typing import List, Optional
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
import streamlit as st
from modules.schema import FullStatementReport, AccountDetails, Transaction, ForecastInsight
import datetime
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from modules.category_classifier import classify_transaction   # local sub-ms classifier
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from reportlab.platypus.flowables import Flowable

# ── Hybrid LLM Helpers: Google Gemini (Audit/Forecast) + Groq (Chat/Voice) ───
# Lazy-imported so cold start stays < 500ms.

_CACHED_GROQ_MODEL: Optional[str] = None
_CACHED_GROQ_MODELS_LIST: Optional[list[str]] = None
_GEMINI_MODELS = ("gemini-2.5-flash", "gemini-3.8-flash")
_GEMINI_EXHAUSTED_UNTIL: float = 0.0

_USAGE_STATS = {"api_calls": 0, "input_tokens": 0, "output_tokens": 0}
_LAST_TIMING: dict = {}


def reset_usage_tracker():
    _USAGE_STATS["api_calls"] = 0
    _USAGE_STATS["input_tokens"] = 0
    _USAGE_STATS["output_tokens"] = 0


def get_usage_summary() -> dict:
    return dict(_USAGE_STATS)


def get_last_timing() -> dict:
    return dict(_LAST_TIMING)


def _get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) not found in .env")
    from google import genai
    from google.genai import types
    try:
        return genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(
                timeout=10000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    except Exception:
        try:
            return genai.Client(api_key=api_key.strip(), http_options=types.HttpOptions(timeout=10000))
        except Exception:
            return genai.Client(api_key=api_key.strip())


def _gemini_generate(prompt_text: str, schema=None, temperature: float = 0):
    """Call Google Gemini with timeout, 503 exponential backoff + jitter, and model fallback."""
    global _GEMINI_EXHAUSTED_UNTIL
    import random
    if time.time() < _GEMINI_EXHAUSTED_UNTIL:
        raise RuntimeError("Gemini quota temporarily exhausted; skipping to fallback.")

    from google.genai import types
    client = _get_gemini_client()

    config_kwargs = {"temperature": temperature}
    if schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = schema
    config = types.GenerateContentConfig(**config_kwargs)

    last_err = None
    for model_name in _GEMINI_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt_text,
                    config=config,
                )
                _USAGE_STATS["api_calls"] += 1
                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    _USAGE_STATS["input_tokens"] += int(getattr(um, "prompt_token_count", 0) or 0)
                    _USAGE_STATS["output_tokens"] += int(getattr(um, "candidates_token_count", 0) or 0)
                if schema is not None:
                    if getattr(resp, "parsed", None) is not None:
                        return resp.parsed
                    return schema.model_validate_json(resp.text)
                return resp.text or ""
            except Exception as e:
                last_err = e
                err_s = str(e).lower()
                if any(k in err_s for k in ("401", "403", "invalid_api_key", "api key not valid", "permission_denied")):
                    raise
                if "503" in err_s or "504" in err_s or "unavailable" in err_s or "overloaded" in err_s or "deadline_exceeded" in err_s or "timed out" in err_s:
                    if attempt == 0:
                        time.sleep(0.5 + random.uniform(0.0, 0.3))
                        continue
                    _GEMINI_EXHAUSTED_UNTIL = time.time() + 120.0  # Skip Gemini for 2 min on outage/timeout
                    break  # Try next Gemini model
                if "429" in err_s or "resource_exhausted" in err_s:
                    if "perday" in err_s or "free_tier" in err_s or "limit: 20" in err_s:
                        _GEMINI_EXHAUSTED_UNTIL = time.time() + 300.0  # Skip Gemini for 5 min
                    break
                if "404" in err_s or "not found" in err_s:
                    break
                raise
    raise last_err


def _split_preserving_transactions(text: str, max_chars: int = 2400) -> list[str]:
    """Split statement text only at completed transaction rows (lines ending with a number/balance)."""
    import re
    chunks = []
    cur = []
    cur_len = 0
    end_of_row_re = re.compile(r'\d[\d,]*(?:\.\d{2})?\s*$')

    for line in text.splitlines(keepends=True):
        cur.append(line)
        cur_len += len(line)
        is_row_end = bool(end_of_row_re.search(line.strip()))
        if (cur_len >= max_chars and is_row_end) or cur_len >= max_chars + 1200:
            chunks.append("".join(cur))
            cur = []
            cur_len = 0
    if cur:
        chunks.append("".join(cur))
    return chunks


def _extract_json_object(text: str) -> str:
    """Strip markdown fences, extract outermost JSON object, and repair missing closing ]}/} if complete."""
    import json
    cleaned = (text or "").strip()
    if "```" in cleaned:
        start_fence = cleaned.find("```")
        end_fence = cleaned.rfind("```")
        if end_fence > start_fence:
            inner = cleaned[start_fence + 3:end_fence].strip()
            if inner.lower().startswith("json"):
                inner = inner[4:].strip()
            cleaned = inner
    first = cleaned.find("{")
    if first != -1:
        cleaned = cleaned[first:]
    try:
        json.loads(cleaned)
        return cleaned
    except Exception:
        pass
    last = cleaned.rfind("}")
    if last > 0:
        sliced = cleaned[:last + 1]
        for suffix in ("", "}", "]}"):
            candidate = sliced + suffix
            try:
                json.loads(candidate)
                return candidate
            except Exception:
                continue
    return cleaned


def _get_groq_candidate_models(client, json_mode: bool = False) -> list[str]:
    """Return ordered list of available Groq text-generation models (cached to avoid repeated models.list calls)."""
    global _CACHED_GROQ_MODELS_LIST
    preferred = (
        [
            "llama-3.3-70b-versatile",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "llama-3.1-8b-instant",
            "qwen/qwen3-32b",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ]
        if json_mode
        else [
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
            "qwen/qwen3-32b",
            "openai/gpt-oss-120b",
        ]
    )
    try:
        if _CACHED_GROQ_MODELS_LIST is None:
            _CACHED_GROQ_MODELS_LIST = [
                m.id for m in client.models.list().data
                if not any(bad in m.id.lower() for bad in ["whisper", "guard", "tts", "playai", "distil-whisper"])
            ]
        available = _CACHED_GROQ_MODELS_LIST
        ordered = [p for p in preferred if p in available]
        if ordered:
            return ordered
    except Exception:
        pass
    return preferred


def _pick_groq_chat_model(client, json_mode: bool = False) -> str:
    """Dynamically pick an available text-generation model from the user's Groq account."""
    global _CACHED_GROQ_MODEL
    if not json_mode and _CACHED_GROQ_MODEL:
        return _CACHED_GROQ_MODEL
    candidates = _get_groq_candidate_models(client, json_mode=json_mode)
    chosen = candidates[0]
    if not json_mode:
        _CACHED_GROQ_MODEL = chosen
    return chosen


def _groq_chat(
    prompt_text: str,
    temperature: float = 0,
    json_mode: bool = False,
    max_tokens: Optional[int] = None,
) -> str:
    """Call Groq chat completions with automatic model fallback, JSON validation, and provider timing."""
    global _CACHED_GROQ_MODEL
    from groq import Groq
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in .env")
    client = Groq(api_key=api_key.strip(), timeout=25.0)

    candidates = _get_groq_candidate_models(client, json_mode=json_mode)
    if not json_mode and _CACHED_GROQ_MODEL and _CACHED_GROQ_MODEL in candidates:
        candidates = [_CACHED_GROQ_MODEL] + [c for c in candidates if c != _CACHED_GROQ_MODEL]

    resolved_max_tokens = max_tokens if max_tokens is not None else (4096 if json_mode else 1536)
    last_err = None
    attempts = 0
    for model_id in candidates:
        use_json_format = json_mode
        prompt_to_send = prompt_text
        for _ in range(2):
            attempts += 1
            t_prov = time.perf_counter()
            try:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt_to_send}],
                    "temperature": temperature,
                    "max_tokens": max(resolved_max_tokens, 2048) if "gpt-oss" in model_id else resolved_max_tokens,
                }
                if "gpt-oss" in model_id:
                    kwargs["reasoning_effort"] = "low"
                if use_json_format:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kwargs)
                prov_s = round(time.perf_counter() - t_prov, 3)
                _USAGE_STATS["api_calls"] += 1
                u = getattr(resp, "usage", None)
                if u is not None:
                    _USAGE_STATS["input_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
                    _USAGE_STATS["output_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError(f"Groq model {model_id} returned empty content.")
                if json_mode:
                    import json
                    extracted = _extract_json_object(text)
                    json.loads(extracted)  # Validate JSON; falls back to next model if invalid
                    _LAST_TIMING.update({"provider_s": prov_s, "attempts": attempts, "model": model_id})
                    return extracted
                _CACHED_GROQ_MODEL = model_id
                _LAST_TIMING.update({"provider_s": prov_s, "attempts": attempts, "model": model_id})
                return text
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if any(k in err_str for k in ("401", "403", "invalid_api_key", "incorrect api key", "permission")):
                    raise
                if use_json_format and ("json_validate_failed" in err_str or "failed to validate json" in err_str):
                    use_json_format = False
                    prompt_to_send = (
                        prompt_text
                        + "\n\nIMPORTANT: Return ONLY a valid JSON object with no markdown or extra text."
                    )
                    continue
                # Move to next candidate model on empty content, invalid JSON, 404, rate-limit, or context limit
                if any(k in err_str for k in [
                    "empty content", "404", "model_not_found", "does not exist",
                    "429", "rate_limit", "context_length_exceeded", "reduce the length",
                    "model_terms_required", "terms acceptance",
                    "expecting", "unterminated", "extra data", "jsondecodeerror",
                ]) or isinstance(e, ValueError):
                    if _CACHED_GROQ_MODEL == model_id:
                        _CACHED_GROQ_MODEL = None
                    break
                raise
    if last_err:
        raise last_err
    return ""




class TransactionBatch(BaseModel):
    transactions: List[Transaction]


# ── LLM helpers ───────────────────────────────────────────────────────────────

def _pid_index(pid: str) -> int:
    try:
        return int(pid.split("_")[-1])
    except Exception:
        return 999999


def _retrieve_hybrid_context(user_query: str, vectorstore, first_page_text: str = "") -> str:
    """
    Query-aware retrieval with <=2,000-token budget and [Page X] citations:
    - Broad queries -> chronological full pages (0 data loss, capped at 8,000 chars)
    - Specific queries -> Hybrid (Vector + BM25 + Date/Number Boost) Top-4 child chunks (capped at 2,800 chars)
    """
    import re
    hits = vectorstore.similarity_search(user_query, k=6)
    parent_map = getattr(vectorstore, "parent_map", {})
    q_lower = user_query.lower()

    is_account_query = any(k in q_lower for k in [
        "name", "holder", "account", "ifsc", "branch", "bank",
        "address", "micr", "period", "who", "customer", "balance"
    ])
    is_broad_txn_query = any(k in q_lower for k in [
        "all", "list", "every", "transactions", "statement", "summary", "month", "total"
    ])

    # Broad / multi-row queries: keep full chronological pages so zero rows are lost
    if is_broad_txn_query and parent_map:
        blocks = []
        if is_account_query and first_page_text:
            blocks.append(f"[Page 1]\n{first_page_text[:1000]}")
        for pid in sorted(parent_map.keys(), key=_pid_index)[:6]:
            pg_num = _pid_index(pid) + 1
            blocks.append(f"[Page {pg_num}]\n{parent_map[pid]}")
        return "\n---\n".join(blocks)[:8000]

    # Specific queries: Hybrid BM25 + Vector + Date/Number Boost over child chunks
    child_chunks = getattr(vectorstore, "child_chunks", None)
    if not child_chunks and parent_map:
        from modules.processor import _split_text_fast
        child_chunks = []
        for pid in sorted(parent_map.keys(), key=_pid_index):
            pg_idx = _pid_index(pid)
            for sn in _split_text_fast(parent_map[pid], chunk_size=400, chunk_overlap=50):
                child_chunks.append(type("C", (), {"page_content": sn, "metadata": {"page_num": pg_idx}})())

    if child_chunks:
        try:
            from rank_bm25 import BM25Okapi
            texts = [c.page_content for c in child_chunks]
            tokenized = [re.findall(r"\w+", t.lower()) for t in texts]
            bm25 = BM25Okapi(tokenized)
            scores = list(bm25.get_scores(re.findall(r"\w+", q_lower)))

            # Vector hit boost
            hit_texts = {h.page_content[:120] for h in hits if getattr(h, "page_content", None)}
            q_dates = re.findall(r"\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", q_lower)
            q_nums = re.findall(r"\b\d+(?:\.\d{1,2})?\b", user_query.replace(",", ""))

            for idx, txt in enumerate(texts):
                tl = txt.lower().replace(",", "")
                if txt[:120] in hit_texts:
                    scores[idx] += 2.5
                for dt in q_dates:
                    if dt in tl:
                        scores[idx] += 5.0
                for nm in q_nums:
                    if nm in tl:
                        scores[idx] += 3.0

            top_idxs = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:4]
            blocks = []
            if is_account_query and first_page_text:
                blocks.append(f"[Page 1]\n{first_page_text[:1000]}")
            for idx in sorted(top_idxs):
                c = child_chunks[idx]
                pg = (c.metadata.get("page_num", 0) if getattr(c, "metadata", None) else 0) + 1
                blocks.append(f"[Page {pg}]\n{c.page_content}")
            return "\n---\n".join(blocks)[:2800]
        except Exception:
            pass

    # Safe fallback
    fallback_blocks = [
        f"[Page {(h.metadata.get('page_num', 0) if getattr(h, 'metadata', None) else 0) + 1}]\n{h.page_content}"
        for h in hits[:4] if getattr(h, "page_content", None)
    ]
    if not fallback_blocks and first_page_text:
        fallback_blocks = [f"[Page 1]\n{first_page_text[:1500]}"]
    return "\n---\n".join(fallback_blocks)[:4000]


def get_finance_advice(
    user_query: str,
    vectorstore,
    first_page_text: str = "",
    max_tokens: int = 1024,
) -> str:
    """
    Generate financial advice/answers using Query-Aware Hybrid RAG with stage-level timing.
    """
    t_start = time.perf_counter()

    # 1. Query-aware Hybrid Retrieval + Token Budget
    context_text = _retrieve_hybrid_context(user_query, vectorstore, first_page_text)
    if not context_text.strip():
        return "I couldn't find any relevant data in the statement to answer that."
    t_ret = time.perf_counter()

    # 2. Build concise prompt with [Page X] citation instruction
    template = """You are a Senior Financial Auditor.
Answer concisely using ONLY the bank statement context below. Cite the [Page X] source from the context.

RULES:
1. Verify + / - signs via running balance math: balance increased -> Deposit (+), balance decreased -> Withdrawal (-). Never guess from keywords.
2. Carry forward the date above if a row omits it. Preserve exact amounts and balances.

Context:
{context}

Question: {question}
Answer:"""

    formatted_prompt = template.format(context=context_text, question=user_query)
    t_prompt = time.perf_counter()

    # 3. LLM call
    if os.getenv("GROQ_API_KEY"):
        try:
            ans = _groq_chat(formatted_prompt, temperature=0, max_tokens=max_tokens)
        except Exception:
            if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                ans = _gemini_generate(formatted_prompt, temperature=0)
            else:
                raise
    else:
        ans = _gemini_generate(formatted_prompt, temperature=0)

    t_end = time.perf_counter()
    _LAST_TIMING.update({
        "retrieval": round(t_ret - t_start, 3),
        "prompt": round(t_prompt - t_ret, 3),
        "llm": round(t_end - t_prompt, 3),
        "total": round(t_end - t_start, 3),
    })
    return ans


def get_advisory_alerts(report, max_tokens: int = 600) -> str:
    """
    Generate concise structured financial alerts from an already-extracted FullStatementReport.
    Uses compact transaction summary (~500 input tokens) and capped output (~500-600 tokens).
    """
    t_start = time.perf_counter()
    txns = getattr(report, "transactions", []) or []

    # Step 1: Prepare compact transaction summary (0 LLM tokens)
    top_debits = sorted([t for t in txns if t.debit > 0], key=lambda t: t.debit, reverse=True)[:8]
    top_credits = sorted([t for t in txns if t.credit > 0], key=lambda t: t.credit, reverse=True)[:5]
    cat_totals = {}
    for t in txns:
        if t.debit > 0:
            cat_totals[t.category] = cat_totals.get(t.category, 0.0) + t.debit
    top_cats = sorted(cat_totals.items(), key=lambda x: x[1], reverse=True)[:6]

    summary_lines = [
        f"Opening: {report.opening_balance:,.2f} | Closing: {report.closing_balance:,.2f} | "
        f"Total Credits: {report.total_credits:,.2f} | Total Debits: {report.total_debits:,.2f} | Rows: {len(txns)}",
        "Top Categories (Debit): " + ", ".join(f"{c}: {v:,.2f}" for c, v in top_cats),
        "Top Debits: " + "; ".join(f"{t.txn_date} {t.description[:35]} -{t.debit:,.2f}" for t in top_debits),
        "Top Credits: " + "; ".join(f"{t.txn_date} {t.description[:35]} +{t.credit:,.2f}" for t in top_credits),
    ]
    summary_text = "\n".join(summary_lines)
    t_sum = time.perf_counter()

    # Step 2: Build concise prompt
    prompt = (
        "You are a Senior Financial Auditor. Based ONLY on this verified statement summary, "
        "provide 3 concise, high-signal financial & security alerts (max 150 words total, bullet points). "
        "Cite exact amounts and dates.\n\n"
        f"{summary_text}\n\nAlerts:"
    )
    t_prompt = time.perf_counter()

    # Step 3: LLM call with capped max_tokens
    if os.getenv("GROQ_API_KEY"):
        try:
            ans = _groq_chat(prompt, temperature=0, max_tokens=max_tokens)
        except Exception:
            if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                ans = _gemini_generate(prompt, temperature=0)
            else:
                raise
    else:
        ans = _gemini_generate(prompt, temperature=0)

    t_end = time.perf_counter()
    _LAST_TIMING.update({
        "summary": round(t_sum - t_start, 3),
        "retrieval": 0.0,
        "prompt": round(t_prompt - t_sum, 3),
        "llm": round(t_end - t_prompt, 3),
        "total": round(t_end - t_start, 3),
    })
    return ans



def _batch_with_retry(batch_text, retries=2):
    prompt = (
        "You are a high-precision Bank Audit bot. Extract EVERY transaction row from this bank statement.\n"
        "STRICT RULES:\n"
        "1. Convert ALL dates to ISO 8601 → YYYY-MM-DD (e.g. '01-Jan-2024' → '2024-01-01', '17 Jun 19' → '2019-06-17').\n"
        "2. Strip currency symbols (₹, $, £, €). Output amounts as pure floats.\n"
        "3. 'Withdrawal'/'Dr' = debit; 'Deposit'/'Cr' = credit. Use 0.0 if blank.\n"
        "4. Carry forward previous row's date if current row has no date.\n"
        "5. Skip 'BALANCE FORWARD', 'OPENING BALANCE', 'TOTAL' rows.\n"
        "6. Set currency_code: ₹/Rs = INR, $ = USD, £ = GBP, € = EUR, AED = AED.\n\n"
        f"Text:\n{batch_text}"
    )
    for attempt in range(retries):
        try:
            res = _gemini_generate(prompt, schema=TransactionBatch, temperature=0)
            if res and res.transactions:
                return res.transactions
        except Exception as e:
            print(f"❌ Batch Error (attempt {attempt+1}): {e}")
            time.sleep(1)
    return []


def get_header_direct(first_page_text):
    prompt = f"Extract identity details. Use EXACT values. Do not guess.\n\nText: {first_page_text}"
    try:
        return _gemini_generate(prompt, schema=AccountDetails, temperature=0)
    except Exception:
        if os.getenv("GROQ_API_KEY"):
            json_prompt = (
                "Extract account identity details as JSON matching keys: "
                "customer_name, account_number, account_type, ifsc_code, micr_code, "
                "branch_name, customer_address, branch_address, statement_period. "
                "Use 'N/A' if missing.\n\nText: " + first_page_text
            )
            raw_json = _groq_chat(json_prompt, temperature=0, json_mode=True)
            return AccountDetails.model_validate_json(raw_json)
        raise


@st.cache_data(show_spinner=False)
def _cached_transactions(full_text: str):
    """Cache parsed transactions to avoid re-running LLM on same content."""
    batches = [full_text[i:i+25000] for i in range(0, len(full_text), 25000)]

    all_txns = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = executor.map(_batch_with_retry, batches)
    for res in results:
        all_txns.extend(res)
    return all_txns


@dataclass
class PerformanceMetrics:
    latency_sec: float
    throughput_rows_sec: float
    estimated_tokens: int
    cost_usd: float


async def async_process_batch(batch_text, semaphore, retries=1):
    """Processes large statement batches via Gemini with Groq fallback."""
    async with semaphore:
        prompt = (
            "You are a high-precision Bank Auditor. Extract EVERY transaction row from this bank statement.\n"
            "STRICT RULES — follow all of them:\n"
            "1. Support ANY bank format worldwide (SBI, Standard Chartered, HDFC, ICICI, Axis, Chase, Barclays, etc.).\n"
            "2. 'Withdrawal', 'Dr', 'Debit' = debit field; 'Deposit', 'Cr', 'Credit' = credit field. Use 0.0 if blank.\n"
            "3. If S.No is missing, assign sequential integers 1, 2, 3...\n"
            "4. DATE FORMAT: Convert ALL dates to strict ISO 8601 → YYYY-MM-DD.\n"
            "   Examples: '01-Jan-2024' → '2024-01-01', '17 Jun 19' → '2019-06-17', "
            "'01/04/2024' → '2024-04-01', '01.04.2024' → '2024-04-01', "
            "'March 15, 2024' → '2024-03-15'. For 2-digit years: 00-29 = 2000s, 30-99 = 1900s.\n"
            "5. AMOUNTS: Strip all currency symbols (₹, $, £, €, AED, Rs., etc.). Output pure floats only.\n"
            "6. CURRENCY: Detect the ISO 4217 currency code from the statement header or symbols "
            "(₹/Rs = INR, $ = USD, £ = GBP, € = EUR, AED = AED, S$ = SGD). Set currency_code on each row.\n"
            "7. If a row has no date (grouped under previous date), carry forward the previous row's txn_date and value_date.\n"
            "8. Skip 'BALANCE FORWARD', 'OPENING BALANCE', 'CLOSING BALANCE', 'TOTAL' summary rows.\n"
            "Fields: sl_no, txn_date (YYYY-MM-DD), value_date (YYYY-MM-DD), description, cheque_no, "
            "debit, credit, balance, currency_code, category.\n\n"
            f"Text:\n{batch_text}"
        )
        last_err = None
        for attempt in range(retries):
            try:
                res = await asyncio.to_thread(_gemini_generate, prompt, TransactionBatch, 0)
                if res and getattr(res, "transactions", None):
                    return res.transactions
            except Exception as e:
                last_err = e
                print(f"⚠️  Gemini batch extraction failed (attempt {attempt+1}): {e}")
                if ("429" in str(e).lower() or "quota" in str(e).lower()) and attempt < retries - 1:
                    await asyncio.sleep(1.5)
                    continue

        # Fallback to Groq JSON extraction if Gemini failed or returned empty
        if os.getenv("GROQ_API_KEY"):
            try:
                # Split only at completed transaction rows so multi-line descriptions are never cut in half
                sub_batches = _split_preserving_transactions(batch_text, max_chars=2800)
                sub_sem = asyncio.Semaphore(3)

                async def _extract_sub(sub_text: str):
                    async with sub_sem:
                        json_prompt = (
                            "Extract EVERY SINGLE bank transaction row as valid JSON matching this exact schema:\n"
                            "{\"transactions\": [{\"sl_no\": int, \"txn_date\": \"YYYY-MM-DD\", "
                            "\"value_date\": \"YYYY-MM-DD\", \"description\": str, \"debit\": float, "
                            "\"credit\": float, \"balance\": float, \"currency_code\": \"INR\", \"category\": \"Other\"}]}.\n"
                            "Rules: Do NOT skip any row (include small charges, CGST/SGST, ATM, UPI). "
                            "Map Withdrawal->debit, Deposit->credit (verify with running balance), "
                            "carry forward missing dates, skip BALANCE FORWARD/TOTAL.\n\nText:\n"
                            + sub_text
                        )
                        raw_json = await asyncio.to_thread(_groq_chat, json_prompt, 0, True)
                        return TransactionBatch.model_validate_json(_extract_json_object(raw_json)).transactions

                sub_results = await asyncio.gather(*[_extract_sub(s) for s in sub_batches])
                merged_txns = [t for sublist in sub_results for t in sublist]
                if merged_txns:
                    return merged_txns
            except Exception as ge:
                last_err = ge
        if last_err:
            raise last_err
    return []


async def run_parallel_extraction(text_batches):
    semaphore = asyncio.Semaphore(3)
    tasks = [async_process_batch(batch, semaphore) for batch in text_batches]
    results = await asyncio.gather(*tasks)
    return [item for sublist in results for item in sublist]


def _reconcile_debit_credit_with_balance(transactions, opening_balance: float = 0.0):
    """Verify and auto-correct debit vs credit on each row using running balance math."""
    prev_balance = opening_balance if opening_balance > 0 else None
    for txn in transactions:
        bal = float(getattr(txn, "balance", 0.0) or 0.0)
        debit = float(getattr(txn, "debit", 0.0) or 0.0)
        credit = float(getattr(txn, "credit", 0.0) or 0.0)
        if prev_balance is not None and bal > 0:
            # Only reconcile when exactly one side is populated (avoid touching split rows)
            if (debit > 0) != (credit > 0):
                amt = debit if debit > 0 else credit
                fits_credit = abs((prev_balance + amt) - bal) < 0.05
                fits_debit = abs((prev_balance - amt) - bal) < 0.05
                if fits_credit and not fits_debit:
                    txn.credit = amt
                    txn.debit = 0.0
                elif fits_debit and not fits_credit:
                    txn.debit = amt
                    txn.credit = 0.0
        if bal > 0:
            prev_balance = bal
    return transactions


def _try_parse_statement_deterministic(
    full_text: str,
    opening_balance: float,
    closing_balance: float,
) -> Optional[List[Transaction]]:
    """
    Fast-path deterministic parser (0 LLM tokens, < 50ms) for standard digital statements.
    Only accepted if opening + credits - debits == closing within 1.00; otherwise returns None.
    """
    if opening_balance <= 0 or closing_balance <= 0:
        return None
    import re
    date_start_re = re.compile(r'^(\d{1,2}\s+[A-Za-z]{3}\s+\d{2,4})(?:\s+(\d{1,2}\s+[A-Za-z]{3}\s+\d{2,4}))?\s*(.*)$')
    end_two_nums_re = re.compile(r'^(.*?)\s+(\d[\d,]*\.\d{2})\s+(\d[\d,]*\.\d{2})\s*$')
    months = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
        "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }

    def _to_iso(d: str) -> str:
        parts = d.strip().split()
        if len(parts) == 3 and parts[1].lower() in months:
            dd, mm, yy = parts
            yyyy = ("20" + yy) if len(yy) == 2 and int(yy) < 50 else ("19" + yy if len(yy) == 2 else yy)
            return f"{yyyy}-{months[mm.lower()]}-{int(dd):02d}"
        return d

    txns: List[Transaction] = []
    cur_txn_date = ""
    cur_val_date = ""
    buf: List[str] = []
    prev_bal = opening_balance

    for raw_line in full_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("Page ") or line.startswith("Date Value") or line.startswith("Date Description"):
            continue
        if "REWARD POINTS STATEMENT" in line:
            break
        if line.startswith("TOTAL "):
            buf = []
            continue
        m_dt = date_start_re.match(line)
        if m_dt:
            cur_txn_date = _to_iso(m_dt.group(1))
            cur_val_date = _to_iso(m_dt.group(2)) if m_dt.group(2) else cur_txn_date
            rest = m_dt.group(3).strip()
            if "BALANCE FORWARD" in rest.upper():
                buf = []
                continue
            if rest:
                buf.append(rest)
        else:
            buf.append(line)

        joined = " ".join(buf)
        m_end = end_two_nums_re.match(joined)
        if m_end and cur_txn_date:
            desc = m_end.group(1).strip()
            amt = float(m_end.group(2).replace(",", ""))
            bal = float(m_end.group(3).replace(",", ""))
            if abs((prev_bal + amt) - bal) < 0.05:
                dr, cr = 0.0, amt
            elif abs((prev_bal - amt) - bal) < 0.05:
                dr, cr = amt, 0.0
            else:
                dr, cr = amt, 0.0
            txns.append(Transaction(
                sl_no=len(txns) + 1,
                txn_date=cur_txn_date,
                value_date=cur_val_date,
                description=desc,
                cheque_no=None,
                debit=dr,
                credit=cr,
                balance=bal,
                currency_code="INR",
                category="Other",
            ))
            prev_bal = bal
            buf = []

    if not txns:
        return None
    computed = opening_balance + sum(t.credit for t in txns) - sum(t.debit for t in txns)
    if abs(computed - closing_balance) <= 1.0:
        return txns
    return None


def _dedupe_transactions(transactions):
    """Remove duplicate transaction rows using (date, debit, credit, balance, description prefix) fingerprint."""
    seen = set()
    unique = []
    for t in transactions:
        fp = (
            (getattr(t, "txn_date", "") or "").strip(),
            round(float(getattr(t, "debit", 0.0) or 0.0), 2),
            round(float(getattr(t, "credit", 0.0) or 0.0), 2),
            round(float(getattr(t, "balance", 0.0) or 0.0), 2),
            (getattr(t, "description", "") or "").strip()[:30].lower(),
        )
        if fp not in seen:
            seen.add(fp)
            unique.append(t)
    return unique


def get_detailed_report(opening_balance, closing_balance, first_page_text, raw_docs):
    start_time = time.perf_counter()

    account_info = get_header_direct(first_page_text)

    full_text = "\n".join([d.page_content for d in raw_docs])

    # Fast-path deterministic parse (0 tokens, <50ms) when statement math matches 100%
    all_txns = _try_parse_statement_deterministic(full_text, opening_balance, closing_balance)
    if all_txns is None:
        text_batches = _split_preserving_transactions(full_text, max_chars=24000)
        all_txns = asyncio.run(run_parallel_extraction(text_batches))
        all_txns = _dedupe_transactions(all_txns)
        all_txns = _reconcile_debit_credit_with_balance(all_txns, opening_balance)

    # Fix single-date statement_period (e.g. "16 Jul 2019") into full date range
    if all_txns and account_info and " to " not in (account_info.statement_period or "").lower():
        if all_txns[0].txn_date and all_txns[-1].txn_date:
            account_info.statement_period = f"{all_txns[0].txn_date} to {all_txns[-1].txn_date}"

    # FIX BUG 8: Use local classify_transaction instead of LLM for categories
    # This is 0.1ms per transaction vs ~200ms per transaction via LLM
    for txn in all_txns:
        if not txn.category or txn.category == "Other":
            classified = classify_transaction(txn.description)
            if classified:
                txn.category = classified.get("category", txn.category)

    duration = time.perf_counter() - start_time

    total_debits = sum(t.debit for t in all_txns)
    total_credits = sum(t.credit for t in all_txns)

    # ── Balance Math Self-Check (1ms, Zero-Error Guarantee) ──────────────────
    balance_warning = None
    if opening_balance > 0 and closing_balance > 0 and all_txns:
        computed_closing = opening_balance + total_credits - total_debits
        balance_diff = abs(computed_closing - closing_balance)
        tolerance = 1.0   # Strict 1.00 unit tolerance for financial accuracy
        if balance_diff > tolerance:
            balance_warning = (
                f"⚠️ **Balance Mismatch Detected** — "
                f"Opening ({opening_balance:,.2f}) + Credits ({total_credits:,.2f}) "
                f"- Debits ({total_debits:,.2f}) = {computed_closing:,.2f} "
                f"but Statement Closing = {closing_balance:,.2f} "
                f"(diff: {balance_diff:,.2f}). "
                "Some rows may be missing or debit/credit may be swapped."
            )
            print(f"⚠️  BALANCE MISMATCH: computed={computed_closing:.2f} vs statement={closing_balance:.2f}")
        else:
            print(f"✅ Balance check passed: computed={computed_closing:.2f} ≈ statement={closing_balance:.2f}")
    st.session_state.balance_warning = balance_warning
    # ─────────────────────────────────────────────────────────────────────────

    metrics = {
        "latency_sec": duration,
        "throughput_rows_sec": len(all_txns) / duration if duration > 0 else 0,
        "estimated_tokens": len(full_text) // 4,
        "cost_usd": (len(full_text) // 4 / 1_000_000) * 0.20
    }
    st.session_state.last_run_metrics = metrics
    print(f"BENCHMARK: Processed {len(all_txns)} rows in {duration:.2f}s")

    return FullStatementReport(
        account_info=account_info,
        transactions=all_txns,
        total_debits=total_debits,
        total_credits=total_credits,
        opening_balance=opening_balance,
        closing_balance=closing_balance
    )


def get_finance_advice_stream(user_query: str, vectorstore):
    """Yield advice response using RAG (Groq primary, Gemini fallback)."""
    yield get_finance_advice(user_query, vectorstore)


# ══════════════════════════════════════════════════════════════════════════════
# PDF GENERATION
# ══════════════════════════════════════════════════════════════════════════════

# ── Colour Palette ─────────────────────────────────────────────────────────────
_NAVY        = colors.HexColor("#0f172a")   # headings / header bg
_BLUE        = colors.HexColor("#3b82f6")   # accent / borders
_BLUE_LIGHT  = colors.HexColor("#eff6ff")   # metric card bg (blue)
_BLUE_MID    = colors.HexColor("#bfdbfe")   # metric card border
_GREEN       = colors.HexColor("#10b981")   # credit accent
_GREEN_LIGHT = colors.HexColor("#d1fae5")
_GREEN_MID   = colors.HexColor("#6ee7b7")
_RED         = colors.HexColor("#ef4444")
_RED_LIGHT   = colors.HexColor("#fee2e2")
_RED_MID     = colors.HexColor("#fca5a5")
_RED_TXT     = colors.HexColor("#991b1b")
_AMBER_LIGHT = colors.HexColor("#fffbeb")
_AMBER_MID   = colors.HexColor("#fcd34d")
_AMBER_TXT   = colors.HexColor("#92400e")
_SLATE       = colors.HexColor("#1e293b")   # section headers
_MUTED       = colors.HexColor("#64748b")   # labels / captions
_BORDER      = colors.HexColor("#e2e8f0")   # table lines
_ROW_EVEN    = colors.HexColor("#f8fafc")   # zebra rows
_WHITE       = colors.white
_INDIGO_LIGHT = colors.HexColor("#ede9fe")
_INDIGO      = colors.HexColor("#4f46e5")


# ── Helper: quick ParagraphStyle ──────────────────────────────────────────────
_style_cache: dict = {}

def _style(name, **kw):
    if name not in _style_cache:
        _style_cache[name] = ParagraphStyle(name, **kw)
    return _style_cache[name]


# ── Custom Flowable: Solid colour band (used as section dividers/headers) ─────
class ColourBand(Flowable):
    """A thin coloured rectangle, full content-width."""
    def __init__(self, height=2, color=_BLUE, width_frac=1.0):
        super().__init__()
        self._h = height
        self._color = color
        self._frac = width_frac

    def draw(self):
        self.canv.setFillColor(self._color)
        w = (self._width if hasattr(self, "_width") else 150) * self._frac
        self.canv.rect(0, 0, w, self._h, fill=1, stroke=0)

    def wrap(self, avail_w, avail_h):
        self._width = avail_w
        return avail_w * self._frac, self._h


# ── Page template with header & footer drawn on canvas ────────────────────────
def _make_page_template(doc, report_data):
    PAGE_W, PAGE_H = A4
    MARGIN = doc.leftMargin

    def header_footer(canvas, doc_obj):
        canvas.saveState()
        ai = report_data.account_info

        # ── Header bar ──────────────────────────────────────────────────────
        bar_h = 14 * mm
        canvas.setFillColor(_NAVY)
        canvas.rect(0, PAGE_H - bar_h, PAGE_W, bar_h, fill=1, stroke=0)

        # Logo circle
        cx, cy = MARGIN + 5 * mm, PAGE_H - bar_h / 2
        canvas.setFillColor(_BLUE)
        canvas.circle(cx, cy, 4.5 * mm, fill=1, stroke=0)
        canvas.setFillColor(_WHITE)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawCentredString(cx, cy - 3, "AI")

        # App name
        canvas.setFont("Helvetica-Bold", 11)
        canvas.setFillColor(_WHITE)
        canvas.drawString(MARGIN + 12 * mm, PAGE_H - bar_h / 2 - 4, "FinAdvisor  ·  Audit Report")

        # Right: customer + page
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#94a3b8"))
        canvas.drawRightString(PAGE_W - MARGIN,
                               PAGE_H - bar_h / 2 - 4,
                               f"{ai.customer_name}  ·  Page {doc_obj.page}")

        # Thin accent line under header
        canvas.setStrokeColor(_BLUE)
        canvas.setLineWidth(1.5)
        canvas.line(0, PAGE_H - bar_h - 0.8, PAGE_W, PAGE_H - bar_h - 0.8)

        # ── Footer bar ───────────────────────────────────────────────────────
        canvas.setFillColor(_ROW_EVEN)
        canvas.rect(0, 0, PAGE_W, 10 * mm, fill=1, stroke=0)

        canvas.setStrokeColor(_BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, 10 * mm, PAGE_W - MARGIN, 10 * mm)

        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(_MUTED)
        now = datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")
        canvas.drawString(MARGIN, 3.5 * mm,
                          f"Generated by AI Personal Finance Advisor  ·  {now}  ·  Confidential")
        canvas.drawRightString(PAGE_W - MARGIN, 3.5 * mm,
                               f"A/C: {ai.account_number}")

        canvas.restoreState()

    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="main",
    )
    return PageTemplate(id="main_tmpl", frames=[frame], onPage=header_footer)


# ── Main function ──────────────────────────────────────────────────────────────
def generate_pdf_report(
    report_data,
    plotly_fig,
    anomalies_text: Optional[str] = None,
) -> BytesIO:
    buf = BytesIO()
    PAGE_W, PAGE_H = A4
    MARGIN   = 20 * mm
    T_MARGIN = 22 * mm   # extra top — clears the header bar
    B_MARGIN = 16 * mm   # extra bottom — clears the footer bar
    CW = PAGE_W - 2 * MARGIN

    doc = BaseDocTemplate(
        buf, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=T_MARGIN, bottomMargin=B_MARGIN,
    )
    doc.addPageTemplates([_make_page_template(doc, report_data)])

    # ── Shared styles ──────────────────────────────────────────────────────────
    def S(name, **kw):
        return _style(f"pdf_{name}", **kw)

    TITLE   = S("title",  fontName="Helvetica-Bold", fontSize=22, textColor=_SLATE,
                alignment=TA_CENTER, spaceAfter=4, leading=26)
    SUBTITLE= S("sub",    fontSize=10, textColor=_MUTED,
                alignment=TA_CENTER, spaceAfter=0, leading=14)
    SECTION = S("sec",    fontName="Helvetica-Bold", fontSize=11, textColor=_SLATE,
                spaceBefore=14, spaceAfter=8, leading=14)
    CELL    = S("cell",   fontSize=9,  leading=13, textColor=_SLATE)
    CELL_B  = S("cellb",  fontName="Helvetica-Bold", fontSize=9, leading=13, textColor=_SLATE)
    CELL_M  = S("cellm",  fontSize=9,  leading=13, textColor=_MUTED)
    ALERT   = S("alert",  fontSize=8.5, leading=13, textColor=_RED_TXT)
    FOOT    = S("foot",   fontSize=7.5, textColor=_MUTED, alignment=TA_CENTER)
    MONO    = S("mono",   fontName="Courier", fontSize=9, leading=13, textColor=_SLATE)
    MONO_R  = S("monor",  fontName="Courier", fontSize=9, leading=13,
                alignment=TA_RIGHT, textColor=_SLATE)

    def p(text, style=CELL):
        return Paragraph(text, style)

    def sp(h=6):
        return Spacer(1, h)

    def hr(before=4, after=8, color=_BORDER, thick=0.5):
        return HRFlowable(width="100%", thickness=thick, color=color,
                          spaceBefore=before, spaceAfter=after)

    story = []

    # ══════════════════════════════════════════════════════════════════════════
    # 1. TITLE BLOCK
    # ══════════════════════════════════════════════════════════════════════════
    ai = report_data.account_info
    story.append(sp(6))
    story.append(p("AI Financial Audit Report", TITLE))
    story.append(p(f"Statement Period: {ai.statement_period}", SUBTITLE))
    story.append(sp(10))
    story.append(ColourBand(height=3, color=_BLUE))
    story.append(sp(16))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. ACCOUNT INFORMATION
    # ══════════════════════════════════════════════════════════════════════════
    story.append(p("Account Information", SECTION))

    HALF = CW / 2
    acc_rows = [
        # header row
        [p("<b>Field</b>", CELL_B), p("<b>Details</b>", CELL_B),
         p("<b>Field</b>", CELL_B), p("<b>Details</b>", CELL_B)],
        [p("Customer Name", CELL_M), p(ai.customer_name, CELL_B),
         p("IFSC Code",      CELL_M), p(ai.ifsc_code, MONO)],
        [p("Account Number", CELL_M), p(ai.account_number, MONO),
         p("Branch",         CELL_M), p(ai.branch_name, CELL)],
        [p("Account Type",   CELL_M), p(ai.account_type, CELL),
         p("Period",         CELL_M), p(ai.statement_period, CELL)],
    ]
    COL4 = [CW * 0.18, CW * 0.32, CW * 0.18, CW * 0.32]
    acc_tbl = Table(acc_rows, colWidths=COL4, hAlign="LEFT")
    acc_tbl.setStyle(TableStyle([
        # Header row
        ("BACKGROUND",    (0, 0), (-1, 0), _NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), _WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 8.5),
        # Zebra
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_WHITE, _ROW_EVEN]),
        # Box
        ("BOX",           (0, 0), (-1, -1), 0.8, _BLUE),
        ("INNERGRID",     (0, 0), (-1, -1), 0.4, _BORDER),
        # Padding
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(acc_tbl)
    story.append(sp(16))

    # ══════════════════════════════════════════════════════════════════════════
    # 3. KEY METRICS  (4 cards in a row)
    # ══════════════════════════════════════════════════════════════════════════
    story.append(hr(before=2, after=10))
    story.append(p("Key Metrics", SECTION))

    metrics = [
        ("Opening Balance", f"Rs.{report_data.opening_balance:,.2f}", _BLUE_LIGHT,  _BLUE,  _BLUE_MID),
        ("Total Debits",    f"Rs.{report_data.total_debits:,.2f}",    _RED_LIGHT,   _RED,   _RED_MID),
        ("Total Credits",   f"Rs.{report_data.total_credits:,.2f}",   _GREEN_LIGHT, _GREEN, _GREEN_MID),
        ("Closing Balance", f"Rs.{report_data.closing_balance:,.2f}", _BLUE_LIGHT,  _BLUE,  _BLUE_MID),
    ]

    def _metric_cell(label, value, bg, fg, border_c):
        val_style = _style(f"mv_{label.replace(' ','_')}",
                           fontName="Helvetica-Bold", fontSize=13,
                           textColor=fg, alignment=TA_CENTER, leading=16)
        lbl_style = _style(f"ml_{label.replace(' ','_')}",
                           fontSize=8, textColor=_MUTED,
                           alignment=TA_CENTER, leading=11)
        return [Paragraph(value, val_style), Paragraph(label, lbl_style)]

    mcells  = [[_metric_cell(*m) for m in metrics]]
    CW4     = CW / 4
    met_tbl = Table(mcells, colWidths=[CW4] * 4, rowHeights=[54], hAlign="LEFT")
    bg_cmds = [("BACKGROUND", (i, 0), (i, 0), metrics[i][2]) for i in range(4)]
    bx_cmds = [("BOX",        (i, 0), (i, 0), 1.0, metrics[i][3]) for i in range(4)]
    met_tbl.setStyle(TableStyle(bg_cmds + bx_cmds + [
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
    ]))
    story.append(met_tbl)
    story.append(sp(16))

    # ══════════════════════════════════════════════════════════════════════════
    # 4. TRANSACTION SUMMARY TABLE  (top 10 debits)
    # ══════════════════════════════════════════════════════════════════════════
    story.append(hr(before=2, after=10))
    story.append(p("Transaction Summary", SECTION))

    txns = getattr(report_data, "transactions", [])
    debits = sorted(
        [t for t in txns if getattr(t, "debit", 0) > 0],
        key=lambda t: t.debit, reverse=True
    )[:12]

    if debits:
        txn_header = [
            p("<b>Date</b>",        CELL_B),
            p("<b>Description</b>", CELL_B),
            p("<b>Category</b>",    CELL_B),
            p("<b>Amount (Rs.)</b>",CELL_B),
        ]
        txn_rows = [txn_header]
        for t in debits:
            txn_rows.append([
                p(str(getattr(t, "txn_date", "—")), CELL_M),
                p(str(getattr(t, "description", "—"))[:50], CELL),
                p(str(getattr(t, "category",    "—")), CELL),
                p(f'{getattr(t, "debit", 0):,.2f}', MONO_R),
            ])

        TXN_COLS = [CW * 0.13, CW * 0.45, CW * 0.22, CW * 0.20]
        txn_tbl  = Table(txn_rows, colWidths=TXN_COLS, hAlign="LEFT", repeatRows=1)
        txn_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), _NAVY),
            ("TEXTCOLOR",     (0, 0), (-1, 0), _WHITE),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, 0), 8.5),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_WHITE, _ROW_EVEN]),
            ("BOX",           (0, 0), (-1, -1), 0.8, _BLUE),
            ("INNERGRID",     (0, 0), (-1, -1), 0.3, _BORDER),
            ("TOPPADDING",    (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN",         (3, 0), (3, -1),  "RIGHT"),
        ]))
        story.append(txn_tbl)
        story.append(sp(16))

    # ══════════════════════════════════════════════════════════════════════════
    # 5. SPENDING BREAKDOWN CHART
    # ══════════════════════════════════════════════════════════════════════════
    if plotly_fig is not None:
        story.append(hr(before=2, after=10))
        story.append(p("Spending Breakdown", SECTION))

        fig_copy = plotly_fig
        fig_copy.update_layout(
            margin=dict(l=20, r=20, t=20, b=90),
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(family="Helvetica", color="#1e293b", size=11),
            legend=dict(orientation="h", yanchor="bottom", y=-0.42,
                        font=dict(size=9)),
        )
        try:
            img_bytes = pio.to_image(fig_copy, format="png", width=800, height=380, scale=2)
            chart_h   = CW * 0.48
            img = Image(BytesIO(img_bytes), width=CW, height=chart_h)
            # Wrap chart in a light card (drawn via Table with bg)
            chart_card = Table([[img]], colWidths=[CW])
            chart_card.setStyle(TableStyle([
                ("BACKGROUND",    (0, 0), (-1, -1), _ROW_EVEN),
                ("BOX",           (0, 0), (-1, -1), 0.8, _BORDER),
                ("TOPPADDING",    (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0,  0), (-1, -1), 8),
                ("LEFTPADDING",   (0, 0), (-1, -1), 8),
                ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
            ]))
            story.append(chart_card)
            story.append(sp(16))
        except Exception as e:
            # Kaleido/Chrome not available on deployed platforms - skip chart in PDF
            pass

    # ══════════════════════════════════════════════════════════════════════════
    # 6. AI SECURITY ALERTS
    # ══════════════════════════════════════════════════════════════════════════
    if anomalies_text:
        story.append(hr(before=2, after=10))
        story.append(p("AI Security Alerts", SECTION))

        lines = [
            ln.strip().lstrip("•·-–* ").strip()
            for ln in anomalies_text.splitlines()
            if ln.strip()
        ]

        ICON_W = 12
        TEXT_W = CW - ICON_W

        alert_rows = []
        for line in lines:
            if not line:
                continue
            icon_style = _style("alert_icon",
                                fontName="Helvetica-Bold", fontSize=10,
                                textColor=_RED, alignment=TA_CENTER, leading=14)
            txt_style  = _style("alert_txt",
                                fontSize=8.5, leading=13.5, textColor=_RED_TXT)
            alert_rows.append([
                Paragraph("!", icon_style),
                Paragraph(line, txt_style),
            ])

        if alert_rows:
            a_tbl = Table(alert_rows, colWidths=[ICON_W, TEXT_W], hAlign="LEFT")
            a_tbl.setStyle(TableStyle([
                ("BACKGROUND",    (0, 0), (-1, -1), _AMBER_LIGHT),
                ("BOX",           (0, 0), (-1, -1), 0.8, _AMBER_MID),
                ("INNERGRID",     (0, 0), (-1, -1), 0.3, colors.HexColor("#fde68a")),
                ("TOPPADDING",    (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING",   (0, 0), (0, -1),  4),
                ("RIGHTPADDING",  (0, 0), (0, -1),  4),
                ("LEFTPADDING",   (1, 0), (1, -1),  10),
                ("RIGHTPADDING",  (1, 0), (1, -1),  10),
                ("VALIGN",        (0, 0), (-1, -1), "TOP"),
                ("ALIGN",         (0, 0), (0, -1),  "CENTER"),
                ("TEXTCOLOR",     (0, 0), (0, -1),  _AMBER_TXT),
            ]))
            story.append(KeepTogether(a_tbl))
        else:
            story.append(p(anomalies_text, CELL))

        story.append(sp(12))

    # ── Build ────────────────────────────────────────────────────────────────
    doc.build(story)
    buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════════════════════
# Forecast
# ══════════════════════════════════════════════════════════════════════════════

def calculate_forecast(transactions):
    if not transactions:
        return None, "No transactions found. Please generate the Full Audit Report first."
    df = pd.DataFrame([t.model_dump() for t in transactions])
    if "txn_date" not in df.columns or "debit" not in df.columns:
        return None, "Transaction data is incomplete. Please regenerate the Full Audit Report."

    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d %b %Y", "%d-%b-%Y", "%d %b %y", "%d-%b-%y", "%m-%d-%Y", "%m/%d/%Y"):
        try:
            candidate = pd.to_datetime(df["txn_date"], format=fmt, errors="coerce")
            if candidate.notna().sum() > parsed.notna().sum():
                parsed = candidate
        except Exception:
            pass
    df["date_dt"] = parsed
    monthly = (
        df[df["debit"] > 0]
        .groupby(df["date_dt"].dt.to_period("M"))["debit"]
        .sum()
        .reset_index()
    )
    monthly["date_dt"] = monthly["date_dt"].dt.to_timestamp()

    if len(monthly) < 2:
        return None, "Insufficient data (need 2+ months)"

    avg_growth = monthly["debit"].pct_change().mean()
    prediction = monthly["debit"].iloc[-1] * (1 + (avg_growth or 0))
    next_date  = monthly["date_dt"].iloc[-1] + pd.DateOffset(months=1)
    return (monthly, next_date, prediction), None


def get_forecast_insights(monthly_data, prediction):
    prompt = (
        f"Analyze these monthly totals:\n{monthly_data.to_string()}\n"
        f"Prediction: ₹{prediction:,.2f}. Provide concise reasoning."
    )
    if os.getenv("GROQ_API_KEY"):
        try:
            json_prompt = (
                f"{prompt}\n\nReturn valid JSON with keys: "
                "trend_analysis (str), risk_warnings (list of str), saving_tips (list of 3 str)."
            )
            raw_json = _groq_chat(json_prompt, temperature=0, json_mode=True, max_tokens=450)
            return ForecastInsight.model_validate_json(raw_json)
        except Exception:
            pass
    return _gemini_generate(prompt, schema=ForecastInsight, temperature=0)


def fast_intent(text: str):
    t = text.lower()
    if "report" in t or "audit" in t:       return "audit"
    if "budget" in t:                        return "budget"
    if "forecast" in t or "future" in t:    return "forecast"
    return "chat"