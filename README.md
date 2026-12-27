<div align="center">
    <img src="https://github.com/hetbhalani/PRikshak/blob/main/app/img/PRikshak_Cat.jpg" alt="PRikshak Banner" width="100%" />
    
# PRikshak 

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-1C3C3C)
![MCP](https://img.shields.io/badge/MCP-1.2%2B-6E56CF)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791)
![Redis](https://img.shields.io/badge/Redis-arq-DC382D)
![Tree-sitter](https://img.shields.io/badge/Tree--sitter-AST-4EAA25)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![AWS EC2](https://img.shields.io/badge/AWS%20EC2-Deployed-FF9900)

Autonomous Issue Triage • 2-Pass PR Review + Critique • Sandboxed Fixer Agent (Draft PRs) • Public Repo Q&A (`/chat`) • Read-Only MCP Servers • Gemini → Groq Fallback Router

[Try It / Install](#try-it--install-on-your-repo) • [Architecture](#architecture) • [Overview](#overview) • [Project Structure](#project-structure) • [Quickstart](#quickstart-local-development) • [Evaluation & CI Gate](#evaluation--ci-gate)

</div>

## Overview

PRikshak (*Parikshak* = Examiner) is an autonomous GitHub App and **Codebase Intelligence** platform deployed on AWS EC2. It indexes Python repositories at the AST level, answers questions about any public GitHub repo via **`/chat`**, triages issues and runs **2-pass PR reviews** through **read-only MCP servers**, and fixes bugs in a **locked-down Docker sandbox** (`--network none`) with **in-chat diff previews & Draft PRs** — powered by a **Gemini `flash-lite` → Groq `qwen/qwen3.8-27b`** fallback router with defense-in-depth guardrails.

Live app: **`https://prikshak.duckdns.org/chat`**

---

## Try It / Install on Your Repo

PRikshak works in two modes depending on what you want to do:

| Mode | Install Needed? | What You Can Do |
| --- | --- | --- |
| **Public Repo Q&A (`/chat`)** | **No** | Open [`https://prikshak.duckdns.org/chat`](https://prikshak.duckdns.org/chat), paste any public GitHub repo URL, and ask questions with cited files, lines, and issue counts. |
| **Full Automation & Draft PRs** | **Yes** | Required for **issue triage**, **2-pass PR reviews**, **`@prikshak fix`** comments, **and** typing **`fix issue #N`** inside `/chat` to preview diffs and click **Open Draft PR**. |

> **Why is installing required for fixes & Draft PRs?**  
> Read-only Q&A uses the public GitHub API, but creating branches, committing verified patches, and opening Draft PRs requires GitHub App installation permissions (`Contents: R/W`, `Issues: R/W`, `Pull requests: R/W`).

### How to install PRikshak on your repo
1. Open the **PRikshak GitHub App public install link** → *(replace with your app slug from GitHub App Settings → General → Public link)*.
2. Click **Install** (or **Configure** if already installed on your account).
3. Choose **Only select repositories** → pick your repo → click **Install**.
4. *(Good to know)* Even if you pasted your repo into `/chat` **before** installing the app, installing it afterward automatically upgrades that repo so **Open Draft PR** turns on.

> **Heads-up:** The hosted instance runs on an AWS EC2 free-tier server with free Gemini/Groq quotas, so small-to-medium Python repos work best. For heavy usage or private repos, self-host using the [Quickstart](#quickstart-local-development) below.


## Architecture

```mermaid
flowchart LR
    GH["GitHub App Webhooks"] -->|"HTTPS / prikshak.duckdns.org"| API["FastAPI /webhook & /chat<br/>(HMAC + 24h Redis Dedup)"]
    UI["/chat Web UI<br/>(Public Repo Q&A)"] -->|"POST /api/repos/index & /api/chat"| API
    API -->|"Enqueue Job"| Q["Local Redis + arq Worker<br/>(prikshak-net on EC2)"]

    Q -->|"push / install / public index"| IDX["AST Indexer<br/>(Tree-sitter + Token-Batched Embeddings)"]
    IDX -->|"768-dim vectors"| DB[("Neon Postgres + pgvector")]

    Q -->|"issues.*"| TRI["LangGraph Triage Agent"]
    Q -->|"pull_request.*"| REV["LangGraph 2-Pass Review Agent<br/>(Review -> Critique Filter)"]
    Q -->|"@prikshak fix / /api/fix"| FIX["LangGraph Fixer Agent<br/>(2-Attempt Self-Correcting Loop)"]
    API -->|"/api/chat"| CHAT["LangGraph Repo Q&A Agent<br/>(Plan -> Fetch -> Answer)"]

    TRI & CHAT <-->|"Read-Only Tools"| IMCP["issues-mcp<br/>(search_similar, get_thread, get_labels,<br/>get_repo_stats, list_recent_issues)"]
    REV & CHAT & FIX <-->|"Read-Only Tools"| RMCP["repo-mcp<br/>(search_code, get_file, get_diff,<br/>get_style_rules, get_symbol_refs)"]
    RMCP <-->|"BM25 + Vector RRF"| DB

    FIX -->|"pytest (--network none, ro)"| SBX["Docker Sandbox<br/>(prikshak-sandbox)"]
    TRI & REV & CHAT & FIX -.->|"Primary -> Fallback + Cooldown"| LLM["Gemini flash-lite → Groq Qwen 3.8 27B"]
    TRI & REV & FIX --> GRD["Guardrails & Worker Writes<br/>(sanitize_untrusted, Draft PRs Only)"]
    GRD -->|"Labels, Comments & Draft PRs"| GH
    LLM -.->|"Traces & Usage"| LF["Langfuse Observability"]
```



## What it does?

| Engineering Choice | Problem It Solves |
| --- | --- |
| **Async Queue (`arq` + Local Redis)** | GitHub webhooks time out after 10s. Running `redis:7-alpine` on EC2 (`prikshak-net`) keeps webhook replies fast (`202 Accepted`) with `$0` cost and zero request-limit exhaustion. |
| **Tree-sitter AST Chunking & Dedup** | Extracts complete functions and classes with exact line numbers, skips generated/migration files (`*_pb2.py`, `*.min.py`), deduplicates chunks via SHA-256, and batches embeddings under Gemini's 30k TPM cap. |
| **Hybrid Search (BM25 + pgvector RRF)** | Vector search understands intent (`"how does auth work?"`), while BM25 matches exact symbols (`verify_github_signature`). Reciprocal Rank Fusion (`k=60`) merges both. |
| **Read-Only MCP Servers** | `repo-mcp` (incl. `get_symbol_refs` + path blocking for `../`, `.env`, `.pem`) and `issues-mcp` (incl. exact Search API issue/PR counts) expose **only read tools**. All GitHub writes happen in `app/worker.py` after guardrails. |
| **Chat with Any Public Repo (`/chat`)** | Minimal dark UI with a 4-step indexing stepper, left-to-right shimmer indicator, full Markdown rendering, clickable file/issue citations, and cached re-index skipping (`force: true` to refresh). |
| **Sandboxed Fixer Agent (`@prikshak fix` & `/chat`)** | Triggered by commenting `@prikshak fix` on an issue or typing `fix issue #N` right in `/chat` (installed repos only). Fetches the real GitHub issue thread, runs `pytest` inside a `--network none`, `--cap-drop ALL`, `--read-only` Docker container (`prikshak-sandbox`), shows a colored unified diff preview in chat, and opens a **Draft PR only** (`draft=True`, max 2 self-correcting attempts). |
| **Gemini → Groq Fallback Router** | Routes primary calls to `gemini-3.5-flash-lite` and automatically falls back to Groq `qwen/qwen3.8-27b` on `503`/`429` or malformed/looping JSON — with a 5-minute cooldown circuit breaker and `max_output_tokens=4096`. |
| **Defense-in-Depth Guardrails** | `sanitize_untrusted()` redacts secrets on **input & output** and escapes closing XML breakout tags (`</untrusted_*_data>`). Also enforces label allowlists, diff-line verification, bot-loop ignoring, and a `0.6` confidence gate. |

---

## Project Structure

```text
PRikshak/
├── app/
│   ├── main.py                # FastAPI server (/webhook, /chat, /api/repos/*, /api/chat, /api/fix)
│   ├── worker.py              # arq async worker (indexing, triage, review, sandboxed Draft PRs)
│   ├── db.py                  # Neon Postgres + pgvector schema, index status & run tracking
│   ├── github.py              # GitHub App JWT auth, public repo helpers & Draft PR write API
│   ├── security.py            # Constant-time X-Hub-Signature-256 verification
│   ├── indexing/
│   │   ├── chunker.py         # Tree-sitter Python AST parser
│   │   ├── embeddings.py      # Gemini embeddings (768-dim, token-aware batching + 429 retry)
│   │   ├── indexer.py         # Repo fetch -> skip generated -> chunk -> dedupe -> embed -> store
│   │   └── search.py          # Hybrid BM25 + pgvector cosine search with RRF
│   ├── mcp/
│   │   ├── repo_server.py     # Read-only repo-mcp (incl. get_symbol_refs & path blocking)
│   │   └── issues_server.py   # Read-only issues-mcp (incl. exact stats & recent issues)
│   ├── sandbox/
│   │   └── runner.py          # Hardened Docker pytest runner (--network none, ro, caps dropped)
│   ├── agents/
│   │   ├── llm.py             # Gemini flash-lite -> Groq qwen3.8-27b router + cooldown + Langfuse
│   │   ├── guardrails.py      # Pydantic schemas, sanitize_untrusted, secret redaction, gates
│   │   ├── triage_agent.py    # LangGraph issue-triage workflow
│   │   ├── review_agent.py    # LangGraph 2-pass PR review + diff-line validator
│   │   ├── chat_agent.py      # LangGraph read-only public repo Q&A workflow
│   │   └── fixer_agent.py     # LangGraph 2-attempt sandboxed bug-fix workflow
│   ├── prompts/v1/            # Versioned prompts (triage, review, critique, chat, fixer)
│   └── static/index.html      # Minimal dark /chat UI (4-step stepper, shimmer, markdown)
├── evals/
│   ├── dataset.json           # 40-case benchmark (20 issues incl. injections + 20 PR diffs)
│   ├── run_eval.py            # Config A (Baseline) vs Config B (PRikshak) evaluator
│   ├── retrieval_dataset.json # 12 code questions with the function that answers each
│   └── run_retrieval_eval.py  # BM25 hit rate & MRR, scored with OpenAgent Eval
├── tests/
│   └── test_ci_gate.py        # 30 deterministic Tier 1 CI tests ($0, zero LLM calls)
└── .github/workflows/
    └── eval-smoke.yml         # Automated Ruff + 30-test CI gate + EC2 auto-deploy (docker.sock)
```

---

## Quickstart (Local Development)

### 1. Prerequisites
- Python 3.11+
- [Neon Postgres](https://neon.tech) database (with `pgvector`)
- Local Redis (`redis:7-alpine` container) — recommended over serverless free-tier Redis for 24/7 `arq` polling
- A GitHub App with **Issues (R/W)**, **Pull requests (R/W)**, **Contents (R/W)** permissions, and webhook events subscribed for **Issues**, **Issue comment**, **Pull request**, and **Push**
- A [Google Gemini API key](https://aistudio.google.com/apikey), optional [Groq API key](https://console.groq.com) (fallback to `qwen/qwen3.8-27b`), and optional [Langfuse](https://cloud.langfuse.com) keys for tracing

### 2. Install & Configure
```bash
git clone https://github.com/hetbhalani/PRikshak.git
cd PRikshak

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
```
Fill in `.env` with your `DATABASE_URL`, `REDIS_URL`, `GITHUB_APP_ID`, `GITHUB_WEBHOOK_SECRET`, `GEMINI_API_KEY`, optional `GROQ_API_KEY` / `GITHUB_TOKEN` / `FIX_API_PASSCODE` / Langfuse keys, and place your GitHub App `.pem` file at `prikshak-app.pem`.

*(Optional for the Fixer Agent)* Build the hardened sandbox image with `pytest` pre-installed:
```bash
printf 'FROM python:3.11-slim\nRUN pip install --no-cache-dir pytest\n' | docker build -t prikshak-sandbox:latest -
```
Set `SANDBOX_IMAGE=prikshak-sandbox:latest` in `.env` (requires Docker available on the host).

### 3. Run Locally & Live Webhook
Live webhooks are served over HTTPS via Caddy + DuckDNS at `https://prikshak.duckdns.org/webhook`. To run locally (2 terminals):
1. **FastAPI webhook receiver:**
   ```bash
   uvicorn app.main:app --port 8000
   ```
2. **arq background worker:**
   ```bash
   arq app.worker.WorkerSettings
   ```
Point your DuckDNS domain / reverse proxy to `http://localhost:8000/webhook` (or deploy via Docker), install your GitHub App on a test repository, open an issue or pull request, and watch PRikshak triage and review it automatically.

---

## Evaluation & CI Gate

PRikshak separates testing into two tiers:

1. **Tier 1 — Deterministic CI Eval Gate** ([tests/test_ci_gate.py](tests/test_ci_gate.py)):
   **30 fast tests** run on every push via GitHub Actions with **zero LLM cost** — verifying HMAC signature validation, `@prikshak fix` trigger & bot-loop guards, `draft=True` enforcement, XML breakout escaping, secret redaction, `repo-mcp` path blocking & `get_symbol_refs`, sandbox Docker safety flags, Gemini → Groq router + cooldown, token-aware embedding batching, chunk deduplication, AST chunking, RRF math, BM25 retrieval quality, diff-line mapping, `/` redirect + 404 handling, and eval dataset integrity.
   ```bash
   pytest -v tests/test_ci_gate.py
   ruff check --ignore BLE001,S110,S112 app/ evals/ tests/
   ```

   The gate also checks code search: 12 questions about PRikshak's own functions, scored with [OpenAgent Eval](https://github.com/OpenAgentHQ/openagent-eval). It fails if BM25 finds the right chunk in the top 5 for fewer than 90% of them. It covers BM25 only, not pgvector. To see the scores:
   ```bash
   python -m evals.run_retrieval_eval
   ```

2. **Tier 2 — 40-Case Benchmark Eval** ([evals/run_eval.py](evals/run_eval.py)):
   Compares **Config A (Baseline single prompt)** vs. **Config B (PRikshak engineered pipeline)** across 20 issues (including duplicate checks & prompt-injection traps) and 20 PR diffs (10 buggy, 10 clean).
   ```bash
   # Run full 40-case eval (writes comparison table to evals/results.md)
   python -m evals.run_eval

   # Or run a quick subset
   python -m evals.run_eval --limit 4
   ```

---

## License

Released under the [MIT License](LICENSE).

---

<div align="center">

Built by [**Het Bhalani**](https://github.com/hetbhalani)

If PRikshak helped you or gave you ideas for your own AI engineering project, consider giving it a ⭐ and feel free to open an issue or PR!

</div>
