# NeuroRoute — Self-Optimizing AI Inference Architecture

NeuroRoute is a local-first AI inference demo. It estimates query complexity, chooses an execution strategy, optionally runs retrieval or tools, scores confidence, and returns a response with an execution trace.

**Docker is not required.** The recommended Windows setup runs FastAPI/Uvicorn, SQLite, and Next.js directly on the PC. Gemini and Ollama are optional inference providers; document embeddings run locally.

## Architecture

```text
Browser (Next.js :3000)
    -> FastAPI (:8000)
       -> SQLite (created automatically on startup)
       -> complexity classifier -> route selection
       -> optional FAISS retrieval / tools
       -> Ollama and/or Gemini
       -> confidence, optional verification/escalation, trace
```

## Requirements

- Windows 10/11, PowerShell
- Python 3.12
- Node.js 20+
- Optional: Gemini API key, or Ollama installed locally with a model pulled

PostgreSQL remains an optional database backend. It is not needed for local development. No container, Docker service, or Docker-specific environment variable is required.

## Windows setup

### 1. Backend

Open a PowerShell window:

```powershell
cd e:\SPECTRO\neuro-route\backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The sample `.env` uses:

```text
DATABASE_URL=sqlite+aiosqlite:///./neuroroute.db
```

SQLite requires no separate service. On backend startup, FastAPI's lifespan handler creates all ORM tables automatically. The local database file is `backend\neuroroute.db`.

Train the local synthetic complexity classifier once (the model artifacts are ignored by Git):

```powershell
.\.venv\Scripts\python.exe ml\scripts\generate_dataset.py
.\.venv\Scripts\python.exe ml\scripts\train_classifier.py
```

Confirm the selected environment before starting the API:

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.prefix)"
```

Start the backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `http://localhost:8000/api/health` and open interactive API docs at `http://localhost:8000/docs`.

### 2. Frontend

Open a second PowerShell window:

```powershell
cd e:\SPECTRO\neuro-route\frontend
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm ci
npm run dev
```

Open `http://localhost:3000`. The frontend sample config points to `http://localhost:8000`; Next.js also has an `/api` rewrite to the same local backend. The browser API client defaults to this local URL if the environment value is absent.

### 3. Optional Gemini cloud inference

Edit `backend\.env` and set:

```dotenv
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-1.5-flash
```

Restart Uvicorn after changing the environment file. Do not commit `.env`. If a request is routed to Gemini without a configured key or other usable provider, the API reports that `GEMINI_API_KEY` is required.

### 4. Optional Ollama local inference

Install Ollama separately if you want local LLM inference, then in a PowerShell window:

```powershell
ollama pull llama3.2:3b
```

The default endpoint is `http://localhost:11434`. NeuroRoute does not require Ollama to start; without a usable Gemini key or a running Ollama model, inference returns a provider configuration error. SQLite, frontend pages, classifier, RAG indexing, and deterministic tools do not require Ollama.

## Run and demonstrate

1. Start the backend and frontend using the commands above.
2. Visit `/playground`; submit a simple definition and a multi-step explanation. Review selected complexity, strategy, provider, and execution events.
3. If Gemini is configured, try a complex comparison to exercise cloud routing and verification. Without Gemini, the local provider is used when available; a provider error is expected if neither provider is usable.
4. Ask an arithmetic question such as `What is 4587 multiplied by 923?` to exercise the calculator.
5. Upload a small `.txt`, `.md`, `.pdf`, or `.docx` document in the knowledge-base page, wait for processing, and ask a question referencing the uploaded document. First ingestion downloads the configured embedding model if it is not cached.
6. To exercise CSV analysis, upload a `.csv` then ask a question about its highest, lowest, average, or total values.
7. Review execution history and trace, analytics, model health, and settings pages. Metrics are from stored requests; an empty database will show empty states.

PowerShell API smoke request:

```powershell
$body = @{ input_text = "What is machine learning?" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/api/inference `
  -Method Post -ContentType "application/json" -Body $body
```

In development, the API permits requests without a real account. This is for local use only.

## API endpoints

Interactive, current schemas are available at `/docs`. Main endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Backend health |
| GET | `/api/health/providers` | Provider health checks |
| POST | `/api/inference` | Run inference |
| POST | `/api/inference/stream` | SSE inference |
| GET | `/api/inference/history` | Stored request history |
| GET | `/api/inference/{id}` | Stored inference result |
| GET | `/api/inference/{id}/trace` | Persisted execution events |
| POST | `/api/inference/routing/estimate` | Estimate complexity and route |
| POST | `/api/documents/upload` | Upload and index a document |
| GET | `/api/documents` | List documents |
| POST | `/api/documents/search` | Semantic document search |
| DELETE | `/api/documents/{id}` | Delete document and index entries |
| GET | `/api/analytics/overview` | Stored usage metrics |
| GET | `/api/analytics/benchmarks` | Benchmark runs |
| GET | `/api/analytics/benchmarks/compare` | Most recent fixed/adaptive comparison |
| POST | `/api/analytics/benchmarks/run` | Run fixed or adaptive benchmark |
| GET | `/api/models/health` | Provider health |
| GET/PATCH | `/api/settings` | Read/update supported settings |

## Features verified for the current Windows demo

These are observed results from live requests, not claims based only on unit tests:

- LOW definition request: `DIRECT_LOCAL` with Ollama; completed successfully.
- MEDIUM binary-search comparison: `MEDIUM_LOCAL_FALLBACK` with Ollama while Gemini is unavailable; completed successfully.
- HIGH distributed-recommendation request: classified HIGH and routed to `ADVANCED_LOCAL_FALLBACK`; the latest live run succeeded with Ollama `llama3.2:3b` in 20,718 ms, 950 tokens, 0.8549 confidence, and $0.00 estimated cost. An earlier identical request timed out after about 30 seconds, so completion latency is variable.
- Calculator: the real pipeline tool executed `4587 * 923` and returned `4233801`.
- Confidence/escalation/fallback: an inference at 68.25% confidence crossed the unchanged 70% threshold. With no Gemini key, the escalation provider trace recorded an error and the usable local response was retained as `uncertain` and marked unverified.
- Dashboard: request counts and strategy distributions reflected the live requests; zero-cost local inference is reported as $0.00.
- Frontend `/api/health` proxy and backend health both returned HTTP 200.

Gemini success is not verified because `GEMINI_API_KEY` is unset. Document ingestion/RAG, CSV analysis, and Python execution were not exercised in this runtime pass. A green Ollama health check confirms the service/model is present; it does not guarantee every long generation finishes within the provider's 30-second timeout.

## Routing and execution behavior

The classifier returns LOW/MEDIUM/HIGH probabilities and a heuristic token estimate. The router considers the class, available providers, retrieval/tool flags, and a cost setting. LOW generally prefers Ollama; MEDIUM and HIGH prefer Gemini when available and otherwise can fall back to Ollama. The graph conditionally executes retrieval and tools, inference, verification/confidence evaluation, escalation (limited attempts), final response, and metrics trace.

Routing thresholds are heuristics, not a learned cost optimizer. `max_cost` is used to choose a budget-constrained route below the router's tight-budget threshold; it is not a hard guarantee against exceeding every possible provider bill. Token limits are passed to providers, but actual token reporting depends on provider usage metadata. Do not treat the confidence score as statistically calibrated. Verification depends on a provider and may be skipped or fail when none is available.

## ML classifier methodology and results

- Dataset: 90 hand-authored synthetic examples, 30 per class. These are not real user queries.
- Features: TF-IDF word/unigram-bigram features plus 11 engineered query features.
- Candidates: Logistic Regression and Random Forest; selected by validation macro-F1.
- Split: stratified 60/20/20 with fixed random seed: 54 train, 18 validation, 18 test.
- Held-out synthetic test: 18 examples; accuracy 88.89%, macro-F1 88.89%.
- Per-class held-out precision/recall/F1: HIGH 1.00/1.00/1.00; LOW 0.83/0.83/0.83; MEDIUM 0.83/0.83/0.83.
- 5-fold CV macro-F1: 97.17% mean, 3.47% standard deviation.

The small synthetic held-out set does not establish real-world generalization. No production accuracy or improvement claim is made. If model artifacts are missing or corrupt, the estimator falls back to documented rules.

Retrain:

```powershell
cd e:\SPECTRO\neuro-route\backend
.\.venv\Scripts\Activate.ps1
python ml\scripts\generate_dataset.py
python ml\scripts\train_classifier.py
```

## RAG and tools

RAG extracts `.txt`, `.md`, `.pdf`, and `.docx` text, cleans it, creates overlapping character chunks, embeds locally with Sentence Transformers, and stores vectors in a persistent FAISS index under `backend\storage\vector_store`. Uploaded documents are stored under `backend\storage\uploads`.

Available tools include an AST-based arithmetic calculator, an in-process restricted Python executor, a CSV analyzer, and a JSON validator. Python code execution is **not** isolated in an OS process, virtual machine, or container; AST and builtin restrictions are not a security sandbox. Do not use the Python tool for untrusted code or sensitive environments.

## Benchmark methodology and limitations

The benchmark runner uses a built-in set of 15 fixed queries and compares a forced fixed strategy with normal adaptive routing. It records per-request latency, reported tokens, estimated cost, confidence, keyword-based response-quality score, success, and escalation. The keyword score is a lightweight proxy, not human or model-graded quality. A full fixed-versus-adaptive comparison must run both modes against the same query set with the same provider/model availability.

The default 15-query benchmark was run in both modes on this machine with Ollama available and Gemini unavailable:

| Mode | Successful | Average latency | P95 latency | Tokens | Average cost | Average confidence | Keyword quality | Escalation rate | Failure rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed (`MEDIUM_DIRECT`/Gemini) | 0/15 | 22.9 ms | 16 ms | 0 | $0.00 | 0.5000* | 0.0000 | 0.0000 | 1.0000 |
| Adaptive (Ollama fallback) | 11/15 | 7,946.9 ms | 12,328 ms | 6,968 | $0.00 | 0.7241 | 0.9113 | 0.2667 | 0.2667 |

*The benchmark substitutes 0.5 when a failed inference has no confidence score. Fixed mode failed all requests because Gemini credentials were unavailable; its very low failure latency must not be interpreted as faster inference. The runs are not a valid performance comparison and no improvement is claimed. Configure both providers and rerun both modes against the same dataset and environment before making comparative claims. The expected calculator result in the benchmark data is `4233801`.

## Tests and production build

```powershell
cd e:\SPECTRO\neuro-route\backend
.\.venv\Scripts\python.exe -m pytest -q
```

Frontend production build:

```powershell
cd e:\SPECTRO\neuro-route\frontend
npm run build
```

Latest backend verification: **59 passed** with the existing `.venv`. Frontend development server and its API proxy returned HTTP 200. No frontend files were changed in this pass; the production build was not rerun.

## Optional PostgreSQL

SQLite is the default. PostgreSQL support remains available by installing/running PostgreSQL yourself and setting `DATABASE_URL` in `backend\.env` to a valid SQLAlchemy async PostgreSQL URL, for example:

```dotenv
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/neuroroute
```

No PostgreSQL service or container is required for the recommended SQLite setup.

## Known limitations

- Gemini inference requires an API key; Ollama inference requires a running Ollama service and installed model.
- Ollama latency is variable for HIGH requests: an identical recommendation-design prompt timed out after about 30 seconds once and completed in 20.7 seconds on a later live run.
- Embedding model download requires network access on first use; subsequent local runs use the cached model.
- Synthetic classifier results are limited and not representative of real users.
- Benchmark quality is keyword-based; complete external-provider comparisons have not been verified.
- Confidence uses manually weighted heuristic signals, not calibration.
- Cost and execution-time limits should not be interpreted as strict guarantees.
- Development authentication is permissive and must not be used for production.
- Python tool execution is in-process and not securely isolated.
- PostgreSQL remains supported but SQLite is the local default.

## No Docker requirement

Docker and Docker Compose are not part of the local setup or demonstration path. Run Uvicorn, SQLite, and Next.js directly on Windows using the commands in this README.
