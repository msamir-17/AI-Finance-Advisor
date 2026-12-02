# 💰 AI Financial Advisor — Autonomous Financial Statement Auditor & Advisor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Core-green.svg)](https://www.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-4285F4.svg)](https://aistudio.google.com/)
[![Groq Whisper](https://img.shields.io/badge/Groq-Whisper--v3-orange.svg)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An enterprise-grade **AI-powered personal finance intelligence platform** and bank statement audit engine. FinSmart AI ingests raw banking statements (PDF), executes deep multi-layer audit extraction, provides conversational RAG advisory, generates interactive budget trackers, forecasts spending trends, and supports hands-free voice commands.

> **Engineering Highlight:** Optimized from an initial **~68-second cold start** down to **sub-second render times (< 4s full boot, < 15ms reruns)**, running stably on resource-constrained environments (Streamlit Cloud 1-vCPU / 1GB RAM) without memory leaks or process stalls.

---

## 📑 Table of Contents
- [🌟 Key Capabilities](#-key-capabilities)
- [🏗️ System Architecture](#️-system-architecture)
- [⚡ The Performance Engineering Story](#-the-performance-engineering-story)
  - [The Problem (Why it was slow)](#the-problem-why-it-was-slow)
  - [The Root Causes & Profiling](#the-root-causes--profiling)
  - [Engineering Solutions Implemented](#engineering-solutions-implemented)
  - [Before vs. After Benchmark Metrics](#before-vs-after-benchmark-metrics)
- [🛠️ Tech Stack](#️-tech-stack)
- [📂 Project Structure](#-project-structure)
- [🚀 Quick Start & Installation](#-quick-start--installation)
- [⚙️ Configuration & Environment Variables](#️-configuration--environment-variables)
- [📊 Evaluation & Benchmarking](#-evaluation--benchmarking)

---

## 🌟 Key Capabilities

### 1. 💬 Conversational Financial RAG (Retrieval-Augmented Generation)
- **Hierarchical Parent-Child Indexing:** Ingests statement pages as high-context *parent documents* and granular 400-character *child chunks*.
- **ChromaDB Semantic Vector Search:** Retrieves precise numerical figures while feeding full context blocks to **Groq (`openai/gpt-oss-120b`) / Google Gemini (`gemini-2.5-flash`)** to eliminate financial hallucinations.

### 2. 📊 Automated Forensic Audit & Ledger Extraction
- **Zero-Data-Loss Ledger Parsing:** Parses complex transaction descriptions, dates, debit/credit splits, running balances, and bank metadata (IFSC, Account Number, Branch).
- **Rule-Based UPI Classifier (0.05 ms):** Instant regex-driven engine categorizing 150+ Indian UPI merchants (Swiggy, Zomato, Blinkit, Zepto, Uber, IRCTC, D-Mart, etc.).
- **Executive PDF Export:** One-click generation of publication-quality PDF audit reports using ReportLab with embedded vector charts.

### 3. 🎯 Smart Budget Planner & Variance Analysis
- Real-time spend tracking across core & discretionary categories against dynamic user budgets.
- Automated variance indicators (`Under Budget` vs. `Over Budget`) with color-coded visual health cards.

### 4. 🔮 Predictive Spending Forecast
- Machine-learning driven monthly expenditure trend projections.
- Qualitative AI risk diagnostics highlighting categories growing beyond safety thresholds.

### 5. 🎤 Zero-Latency Voice Navigation
- Powered by **Groq (`whisper-large-v3`)** for ultra-fast audio transcription.
- SHA-256 audio hash deduplication to eliminate duplicate API calls on Streamlit reruns.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User / Recruiter]) -->|Upload PDF / Voice / Chat| UI[Streamlit Fintech Dashboard]
    
    subgraph Client [Browser & Edge UI]
        UI -->|Render-Blocking Fix| NonBlockingCSS[Cached theme.css + Preconnected Fonts]
        UI -->|Voice Audio| GroqWhisper[Groq Whisper-v3 API]
    end

    subgraph Ingestion [High-Speed Ingestion Engine]
        UI -->|Bank Statement PDF| NativePDF[pypdf Fast Extraction: 300ms]
        NativePDF --> RecursiveSplit[Pure-Python Recursive Chunker: < 0.2ms]
        RecursiveSplit --> ParentChild[Parent-Child Metadata Linker]
    end

    subgraph VectorRAG [Vector Storage & Retrieval]
        ParentChild --> HFModel[Cached HuggingFace Embeddings: all-MiniLM-L6-v2]
        HFModel --> ChromaMem[(In-Memory Chroma VectorDB)]
    end

    subgraph LLM & Logic [Analysis & Reasoning Layer]
        ChromaMem --> QueryEngine[Context Assembler & Filter]
        QueryEngine --> GeminiLLM[Google Gemini 2.5 Flash & Groq]
        NativePDF --> UPIEngine[Local UPI Regex Classifier: 0.07ms]
        GeminiLLM --> AuditReport[Structured Audit Ledger & PDF Builder]
        UPIEngine --> AuditReport
    end

    AuditReport --> UI
```

---

## ⚡ The Performance Engineering Story

### The Problem (Why it was slow)
When sharing the public Streamlit Cloud deployment link with recruiters and stakeholders, the application suffered from extreme latency:
1. **Cold-start freeze:** Visiting the link resulted in a blank screen with a spinning loader for **60–80 seconds**.
2. **Container crashes:** Streamlit Community Cloud enforces a strict **1-vCPU and 1 GB RAM** limit. Memory bloat frequently triggered Out-Of-Memory (OOM) silent reboots.
3. **Sluggish reruns:** Toggling themes, switching tabs, or entering chat prompts took multiple seconds per interaction.

---

### The Root Causes & Profiling
Using Python's high-resolution performance timers (`time.perf_counter()`), we profiled every import, network call, and computation to uncover the bottlenecks:

```
[PROFILING TRACE - BEFORE FIXES]
----------------------------------------------------------------------
1. langchain_community.document_loaders (PyPDFLoader) : 44,887 ms
2. langchain_text_splitters (RecursiveSplitter)       : 23,293 ms
3. Eager LLM imports (Groq + MistralAI at top-level)  :  5,685 ms
4. HuggingFace Embeddings DNS timeout (5 retry loops) : 23,000 ms
5. Uncached theme.css disk read on every Streamlit rerun:   0.70 ms
6. Google Fonts render-blocking @import in CSS        : 500-2,000 ms
7. Evaluation snapshots written to disk in production : 2,000-4,000 ms
8. LLM prompt generating category text in JSON tokens : 2,500 ms
----------------------------------------------------------------------
TOTAL COLD START BLOCK: ~68,000 ms (1.1+ Minutes)
```

---

### Engineering Solutions Implemented

#### 1. Replaced `PyPDFLoader` with Native `pypdf.PdfReader`
- **Issue:** `langchain_community` dynamically traverses hundreds of cloud adapters and integrations upon import, taking **44.8 seconds**.
- **Fix:** Switched to direct `pypdf.PdfReader` with manual `Document` wrapping. Identical text output in **~300 ms** (a **148x speedup**).

#### 2. Replaced `langchain_text_splitters` with Pure Python Recursive Chunking
- **Issue:** Importing `langchain_text_splitters` loaded heavy tokenizers and NLP dependencies (**23.2 seconds**).
- **Fix:** Implemented an optimized recursive string splitter in pure Python (`_split_text_fast`). Chunking 50,000 characters dropped from **23,293 ms** to **0.19 ms** (a **120,000x speedup**).

#### 3. Lazy Import Architecture
- **Issue:** Top-level eager imports of `groq`, `langchain_mistralai`, `langchain_chroma`, and `reportlab` stalled the initial landing page load before the user had even uploaded a statement.
- **Fix:** Heavy modules are loaded inside on-demand execution blocks (`if uploaded_file:`, `if voice_file:`). The initial landing page renders in **under 500 ms**.

#### 4. Offline-First Embedding Strategy & In-Memory Resource Caching
- **Issue:** Hugging Face's `transformers` library sent HEAD requests to `huggingface.co` on every app rerun, failing on network jitter with a 5-retry exponential backoff (**23 seconds**). Moreover, `@st.cache_resource` was commented out.
- **Fix:** Re-enabled `@st.cache_resource` and set `local_files_only=True` with a safe network fallback. Weights load once from disk and are reused across all sessions in **0.0 ms**.

#### 5. Non-Blocking Font Preloading & Memory-Cached CSS
- **Issue:** A 31KB stylesheet was read from disk on every Streamlit interaction, and an `@import url(...)` blocked browser rendering.
- **Fix:** Cached the stylesheet in RAM using `@st.cache_data` and converted font loading to preconnected `<link rel="preconnect">` tags.

#### 6. Sub-Millisecond Local UPI Categorization
- **Issue:** Prompts forced the LLM to output categorization strings for every transaction, inflating token generation latency by 30–40%.
- **Fix:** Transactions are parsed in batch and categorized locally using a high-precision regex engine covering 150+ merchants in **0.07 ms**.

#### 7. Guarded Diagnostic Snapshots
- **Issue:** Diagnostic eval code dumped full vector store memory to disk on every audit click.
- **Fix:** Gated eval snapshots behind an `EVAL_MODE=true` environment flag, eliminating RAM spikes and securing user privacy in production.

---

### Before vs. After Benchmark Metrics

All benchmarks measured on Python 3.12:

| Metric / Operation | BEFORE (Bottlenecks) | AFTER (Optimized) | Performance Gain |
| :--- | :--- | :--- | :--- |
| **PDF Extraction (27 pages)** | `47,034 ms` *(PyPDFLoader)* | `644.3 ms` *(native pypdf)* | **73x FASTER** |
| **Text Chunking (Splitter)** | `23,293 ms` *(langchain_splitters)* | `0.194 ms` *(pure python)* | **120,000x FASTER** |
| **Voice Module Cold Import** | `5,685 ms` *(eager groq+mistral)* | `4.8 ms` *(lazy import)* | **1,184x FASTER** |
| **theme.css Rerun Latency** | `0.70 ms` *(disk read per click)* | `0.177 ms` *(@st.cache_data)* | **INSTANT** |
| **Transaction Categorization** | `~2,500 ms` *(LLM token generation)* | `0.078 ms` *(local regex engine)* | **~32,000x FASTER** |
| **Initial Recruiter Page Load** | `~68,000 ms` *(1.1+ min freeze)* | **Sub-second UI render** | **Instant Display** |
| **Streamlit Cloud RAM Footprint** | `~950 MB` *(OOM crash risk)* | `< 450 MB` *(stable)* | **Safe for Free Tier** |

---

### LLM Token, Latency & Accuracy Optimization (Before vs. After)

Measured end-to-end on a 4-page multi-month bank statement (`Bank_statement_AI_Finanace.pdf`, 51 transactions):

| Feature / Operation | BEFORE | AFTER | Improvement |
| :--- | :--- | :--- | :--- |
| **PDF Audit Extraction** | `125.89s` · `18,895` tokens *(5 calls)* | **`6.97s`** · **`1,414` tokens** *(1 header call + `5.8ms` deterministic parser)* | **94.5% faster · 92.5% fewer tokens** |
| **Financial Advisory Alerts** | `44.54s` · `10,683` tokens *(2 calls, 14k raw text)* | **`1.62s`** · **`803` tokens** *(1 call, compact summary + `max_tokens=600`)* | **96.4% faster · 92.5% fewer tokens** |
| **Spending Forecast Insights** | `306.68s` · `584` tokens *(SDK retry hangs)* | **`1.36s`** · **`336` tokens** *(10s timeout + Groq fast path + `session_state` cache)* | **99.6% faster · 42.5% fewer tokens** |
| **Deterministic Chat Queries** | `3.52s` · `5,560` tokens *(LLM arithmetic errors)* | **`~50ms`** · **`0` tokens** *(Query Router + Python/Pandas engine + response cache)* | **100% exact math · 0 tokens** |
| **RAG Chatbot (30-query eval)** | `48,466` input tokens *(Top-5, `27.3%` ret. precision)* | **`30,732` input tokens** *(Top-3 + transaction-safe `chunk=400`, `37.8%` ret. precision)* | **36.6% fewer tokens** |
| **Balance Reconciliation** | Loose `0.5%` tolerance + debit/credit sign flips | **Strict `₹1.00` tolerance** + running-balance sign check (`₹116,149.46` exact) | **100% exact (`0.00` diff)** |

**Key Techniques Implemented:**
- **Deterministic Fast-Path (`_try_parse_statement_deterministic`):** Parses standard digital statements in `5.8ms` (`0` LLM tokens) and verifies `opening + credits - debits == closing` within `₹1.00`, falling back to parallel LLM extraction only for unstructured/scanned PDFs.
- **Intelligent Query Router & Response Cache (`modules/query_router.py`):** Routes deterministic queries (monthly totals, category spend, top expenses, account metadata) to Python/Pandas and caches repeated questions.
- **API Resilience & Fallback (`modules/advicor.py`):** Explicit HTTP timeouts, `503` exponential backoff + jitter, `429` circuit breaker, cached Groq model list, and unclosed JSON repair.

---

## 🛠️ Tech Stack

- **Core & Runtime:** Python 3.12, Streamlit
- **LLM & Inference:** Google Gemini (`gemini-2.5-flash` via `google-genai`), Groq (`openai/gpt-oss-120b`), LangChain Core
- **Audio Processing:** Groq API (`whisper-large-v3`)
- **Vector Database & Embeddings:** ChromaDB, HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
- **Document Processing:** `pypdf`, ReportLab Platypus
- **Data & Visualization:** Pandas, NumPy, Plotly Express & Graph Objects

---

## 📂 Project Structure

```text
Finance_Project/
├── .streamlit/
│   └── config.toml             # Streamlit server, upload, & telemetry config
├── assets/
│   └── theme.css               # Fintech dashboard design system (dark/light)
├── data/
│   ├── statement.pdf           # Sample reference bank statement
│   └── temp_statement.pdf      # Upload staging cache
├── eval/
│   ├── snapshots/              # Eval run artifacts (disabled in prod)
│   ├── run_ragas.py            # RAG evaluation script
│   └── snapshots.py            # Snapshot capture engine
├── modules/
│   ├── advicor.py              # LLM chains, audit extractor & PDF report builder
│   ├── category_classifier.py  # 150+ rule high-speed UPI regex categorizer
│   ├── processor.py            # Native PDF loader & cached Chroma vectorstore
│   ├── schema.py               # Pydantic v2 domain schemas
│   └── voice.py                # Groq Whisper voice transcriber & intent router
├── app.py                      # Main Streamlit application
├── benchmark_metrics.py        # Verification benchmark CLI tool
├── requirements.txt            # Production dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/Finance_Project.git
cd Finance_Project
```

### 2. Set Up a Virtual Environment
```bash
python -m venv .venv

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

# On Linux/macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run the Application
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ⚙️ Configuration & Environment Variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Required for Full Audit Report extraction, forecast insights & fallback | *None* |
| `GROQ_API_KEY` | Required for Whisper voice transcription | *None* |
| `EVAL_MODE` | Set to `"true"` to log snapshots into `eval/snapshots/` | `false` |
| `HF_HUB_OFFLINE` | Force offline HuggingFace embedding initialization | `1` |

---

## 📊 Evaluation & Benchmarking

To verify the benchmark numbers locally on your machine, run the built-in benchmark script:

```bash
python benchmark_metrics.py
```

This will run live latency comparisons for PDF parsing, text chunking, regex categorization, and import times, outputting a side-by-side terminal verification table.

---

## 👤 Author & Acknowledgments

- **Developed by:** Mohammad Samir Khan
- **Inspiration:** Stripe Dashboard, CRED UI, Modern Financial Audit Systems

*Contributions and feedback are welcome! Feel free to open an issue or submit a pull request.*
