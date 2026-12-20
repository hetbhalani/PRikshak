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

Autonomous Issue Triage • 2-Pass PR Review + Critique • Hybrid BM25 + pgvector RAG • Read-Only MCP Servers • Prompt-Injection Guardrails

[Architecture](#architecture) • [Overview](#overview) • [Project Structure](#project-structure) • [Quickstart](#quickstart-local-development) • [Evaluation & CI Gate](#evaluation--ci-gate)

</div>

## Overview

PRikshak (*Parikshak* = Examiner) listens to GitHub App webhooks, indexes Python repositories at the AST level, retrieves codebase & issue context through **read-only MCP servers**, runs **LangGraph** agents with a **2-pass Critique filter** and **safety guardrails**, and posts structured triage labels and inline PR reviews back to GitHub.


## Architecture

```mermaid
flowchart LR
    GH["GitHub App Webhooks"] -->|"HTTPS / prikshak.duckdns.org"| API["FastAPI /webhook<br/>(HMAC + 24h Redis Dedup)"]
    API -->|"Enqueue Job"| Q["Upstash Redis + arq Worker"]

    Q -->|"push / install"| IDX["AST Indexer<br/>(Tree-sitter + Gemini Embeddings)"]
    IDX -->|"768-dim vectors"| DB[("Neon Postgres + pgvector")]

    Q -->|"issues.*"| TRI["LangGraph Triage Agent"]
    Q -->|"pull_request.*"| REV["LangGraph 2-Pass Review Agent<br/>(Review -> Critique Filter)"]

    TRI <-->|"Read-Only Tools"| IMCP["issues-mcp<br/>(search_similar, get_thread, get_labels)"]
    REV <-->|"Read-Only Tools"| RMCP["repo-mcp<br/>(search_code, get_file, get_diff, get_style_rules)"]
    RMCP <-->|"BM25 + Vector RRF"| DB

    TRI --> GRD["Guardrails<br/>(Pydantic, Secret Redaction, Confidence Gate)"]
    REV --> GRD
    GRD -->|"Labels & Comments"| GH
    TRI -.->|"Traces"| LF["Langfuse Observability"]
    REV -.->|"Traces"| LF
```



## What it does?

| Engineering Choice | Problem It Solves |
| --- | --- |
| **Async Queue (`arq` + Redis)** | GitHub webhooks time out after 10s. FastAPI verifies HMAC, deduplicates by `X-GitHub-Delivery`, enqueues, and responds `202 Accepted` in milliseconds. |
| **Tree-sitter AST Chunking** | Instead of arbitrary line splits that slice functions in half, [chunker.py](app/indexing/chunker.py) extracts complete functions, classes, and decorated definitions with exact line numbers. |
| **Hybrid Search (BM25 + pgvector RRF)** | Vector search understands intent (`"how does auth work?"`), while BM25 matches exact symbols (`verify_github_signature`). Reciprocal Rank Fusion (`k=60`) merges both. |
| **Read-Only MCP Servers** | `repo-mcp` and `issues-mcp` expose **only read tools** to the agents. All GitHub writes happen in the worker *after* guardrail checks. |
| **2-Pass Review + Critique Filter** | Pass 1 finds potential bugs; Pass 2 ([critique.txt](app/prompts/v1/critique.txt)) strips subjective nitpicks and guessed line numbers before posting. |
| **Defense-in-Depth Guardrails** | XML `<untrusted_*_data>` delimiter isolation, label allowlist validation, regex secret redaction, diff-line verification, and a `0.6` confidence gate. |

---

## Project Structure

```text
PRikshak/
├── app/
│   ├── main.py                # FastAPI server, HMAC check, event classifier, Redis dedup
│   ├── worker.py              # arq async worker (indexing, triage, PR review, GitHub writes)
│   ├── db.py                  # Neon Postgres + pgvector schema & run tracking
│   ├── github.py              # GitHub App RS256 JWT auth & REST API client
│   ├── security.py            # Constant-time X-Hub-Signature-256 verification
│   ├── indexing/
│   │   ├── chunker.py         # Tree-sitter Python AST parser
│   │   ├── embeddings.py      # Gemini embedding client (768-dim, batched)
│   │   ├── indexer.py         # Repo tree fetch -> chunk -> embed -> store in pgvector
│   │   └── search.py          # Hybrid BM25 + pgvector cosine search with RRF
│   ├── mcp/
│   │   ├── repo_server.py     # Read-only repo-mcp (MCPServer)
│   │   └── issues_server.py   # Read-only issues-mcp (MCPServer)
│   ├── agents/
│   │   ├── llm.py             # Gemini structured-output wrapper + Langfuse v5 tracing
│   │   ├── guardrails.py      # Pydantic schemas, secret redaction, confidence & label gates
│   │   ├── triage_agent.py    # LangGraph issue-triage workflow
│   │   └── review_agent.py    # LangGraph 2-pass PR review + diff-line validator
│   └── prompts/v1/            # Versioned system prompts (triage, review, critique)
├── evals/
│   ├── dataset.json           # 40-case benchmark (20 issues incl. injections + 20 PR diffs)
│   └── run_eval.py            # Config A (Baseline) vs Config B (PRikshak) evaluator
├── tests/
│   └── test_ci_gate.py        # Tier 1 deterministic CI tests ($0, zero LLM calls)
└── .github/workflows/
    └── eval-smoke.yml         # Automated Ruff + Tier 1 CI Eval Gate on push/PR
```

---

## Quickstart (Local Development)

### 1. Prerequisites
- Python 3.11+
- [Neon Postgres](https://neon.tech) database (with `pgvector`)
- [Upstash Redis](https://upstash.com) instance (`rediss://` TLS URL)
- A GitHub App with **Issues (R/W)**, **Pull requests (R/W)**, **Contents (R)** permissions, and webhook events subscribed for **Issues**, **Pull request**, and **Push**
- A [Google Gemini API key](https://aistudio.google.com/apikey) (plus optional [Langfuse](https://cloud.langfuse.com) keys for tracing)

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
Fill in `.env` with your `DATABASE_URL`, `REDIS_URL`, `GITHUB_APP_ID`, `GITHUB_WEBHOOK_SECRET`, `GEMINI_API_KEY`, and place your GitHub App `.pem` file at `prikshak-app.pem`.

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
   Runs on every push via GitHub Actions with **zero LLM cost** — verifying HMAC signature validation, secret redaction, label allowlists, confidence gating, Tree-sitter AST chunking, RRF math, diff-line mapping, and eval dataset integrity.
   ```bash
   pytest -v tests/test_ci_gate.py
   ruff check --ignore BLE001,S110,S112 app/ evals/ tests/
   ```

2. **Tier 2 — 40-Case Benchmark Eval** ([evals/run_eval.py](evals/run_eval.py)):
   Compares **Config A (Baseline single prompt)** vs. **Config B (PRikshak engineered pipeline)** across 20 issues (including duplicate checks & prompt-injection traps) and 20 PR diffs (10 buggy, 10 clean).
   ```bash
   # Run full 40-case eval (writes comparison table to evals/results.md)
   python -m evals.run_eval

   # Or run a quick subset
   python -m evals.run_eval --limit 4
   ```
