# EcoRAG

EcoRAG is a retrieval-augmented question-answering application for environmental documents. It searches a user-provided corpus, returns relevant passages with document and page references, and can optionally ask Gemini to form a cited answer from those passages.

The source documents and generated search index are local data. They are excluded from Git, so each user supplies documents and builds an index before querying.

## Demo

[Watch the EcoRAG demo](https://youtu.be/Rdb68QKzaGo)

## What it does

- Ingests PDF, Markdown, and HTML files.
- Extracts and normalizes text while preserving document name, page, section, and stable paragraph IDs.
- Combines dense vector retrieval from Sentence Transformers and ChromaDB with BM25 keyword retrieval using reciprocal rank fusion.
- Filters evidence that does not match the question’s specific subject.
- Returns extractive evidence by default, or optionally generates an answer with Google Gemini and attaches source references.
- Provides a command-line interface, a FastAPI endpoint, and a React web interface.
- Includes a small deterministic retrieval evaluation set and automated tests.

## Answer workflow

1. **Ingest documents.** EcoRAG extracts text from supported files, cleans common PDF extraction artifacts, splits text into paragraph and sentence units, and stores provenance in SQLite.
2. **Build the search index.** Each text chunk is embedded with `sentence-transformers/all-MiniLM-L6-v2`. ChromaDB stores dense vectors; BM25 data is written to a JSON file. Both are versioned against the ingested corpus.
3. **Retrieve evidence.** For a question, EcoRAG runs dense and BM25 searches, combines their rankings with reciprocal rank fusion, and scores the associated paragraphs.
4. **Select relevant passages.** Subject-term matching removes retrieved paragraphs that do not mention the question’s specific topic. The default answer uses the remaining source passages directly.
5. **Optionally generate with Gemini.** When generation is enabled, the selected passages and question are sent to the configured Gemini model. EcoRAG checks that returned paragraph references resolve to retrieved evidence and falls back to an extractive answer if the response fails its citation checks.
6. **Show the result.** The API returns the answer, cited document/page information, refusal state, and a retrieval relevance score. The web page displays these and can copy the answer text.

## Technology stack

| Area | Technologies |
| --- | --- |
| Language and packaging | Python 3.10+, setuptools, `pyproject.toml` |
| Document processing | PyMuPDF, Beautiful Soup |
| Canonical text and provenance | SQLite |
| Dense retrieval | Sentence Transformers, `all-MiniLM-L6-v2`, ChromaDB |
| Sparse retrieval | BM25 via `rank-bm25` |
| Optional answer generation | Google Gemini Developer API; default model `gemini-3.5-flash-lite` |
| API | FastAPI and Uvicorn |
| Web interface | React, Vite, JavaScript, CSS |
| Tests and CI | pytest, GitHub Actions |
| Optional container | Docker and Docker Compose |

The relevance score is a retrieval score, not a probability that an answer is factually correct. Check the cited source passages before relying on a claim.

## Repository layout

```text
src/ecorag/                Ingestion, indexing, retrieval, generation, API, evaluation
frontend/                  React/Vite web interface
tests/                     Automated Python tests
data/evaluation/           Small golden question set and evaluation policy
.github/workflows/ci.yml   Python checks and frontend production build
Dockerfile                 Multi-stage image build for frontend and API
docker-compose.yml         Local container configuration
.env.example               Gemini configuration template without credentials
```

## Requirements

- Python 3.10 or newer.
- Node.js 22 and npm for the web interface.
- Internet access the first time the embedding model is needed, unless that model is already cached locally.
- A Google AI Studio API key only if Gemini answer generation is used.
- Docker Desktop only if using the optional container workflow.

## Local setup

Run these commands from the repository root in PowerShell.

### 1. Install Python dependencies

```powershell
python -m pip install -e ".[embeddings,test]"
$env:PYTHONPATH = "src"
```

The `embeddings` extra installs Sentence Transformers, ChromaDB, and BM25. The `test` extra installs pytest. FastAPI, Uvicorn, document parsing, and dotenv dependencies are installed with the base package.

### 2. Add source documents

Put the environmental source files into `data/documents`. EcoRAG supports PDF, Markdown (`.md`/`.markdown`), and HTML (`.html`/`.htm`). The directory is intentionally ignored by Git; add only documents you have permission to process.

### 3. Ingest the corpus and build indexes

```powershell
python -m ecorag.cli data/documents --output data/index
python -m ecorag.cli --build-index --output data/index
```

The first command creates or updates `data/index/paragraphs.sqlite3` and an ingestion manifest. The second creates a versioned ChromaDB collection, BM25 data, and `data/index/index-manifest.json`. The index directory is local and ignored by Git. Rebuild the index after changing the corpus.

## Use from the command line

Run hybrid retrieval and print ranked results:

```powershell
python -m ecorag.cli --query "What environmental impacts are caused by plastic pollution?" --output data/index --top-k 5
```

Return a conservative extractive answer with source references and no Gemini call:

```powershell
python -m ecorag.cli --query "What environmental impacts are caused by plastic pollution?" --output data/index --answer --top-k 5
```

Use the optional local cross-encoder reranker (the model must be available locally):

```powershell
python -m ecorag.cli --query "What environmental impacts are caused by plastic pollution?" --output data/index --answer --rerank --top-k 5
```

## Run the web application

### Development mode

Start the API in one PowerShell window from the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m uvicorn ecorag.api:app --host 127.0.0.1 --port 8000
```

Start the React development server in a second window:

```powershell
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite, usually `http://localhost:5173`. Vite forwards `/api` requests to the API on port 8000. Keep both processes running while using the page.

### Production frontend served by the API

Build the frontend, then run the API from the repository root:

```powershell
cd frontend
npm ci
npm run build
cd ..
$env:PYTHONPATH = "src"
python -m uvicorn ecorag.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The API serves the built frontend from `frontend/dist` when that directory exists.

### API routes

- `GET /health` reports whether the API is running and whether an index manifest exists.
- `POST /api/query` (also available at `POST /query`) accepts JSON such as:

```json
{
  "question": "What environmental impacts are caused by plastic pollution?",
  "top_k": 5,
  "generate": false
}
```

`question` must contain 3–2000 characters, `top_k` must be 1–20, and `generate` defaults to `false`. The API returns an answer, refusal state, relevance score, citations, and verification issues.

## Optional Gemini generation

Without Gemini, EcoRAG returns source passages selected from the index. To enable generated answers, provide a Google AI Studio API key through an environment variable or a local `.env` file. `.env` is ignored by Git.

To use a local `.env` file, copy the template and add the key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `GEMINI_API_KEY` in `.env`; optionally set `GEMINI_MODEL` to a model available to your Google AI Studio project. Never commit the populated `.env` file or put an API key in source code.

To request generation from the CLI:

```powershell
python -m ecorag.cli --query "What environmental impacts are caused by plastic pollution?" --output data/index --generate --top-k 5
```

In the web interface, enable **Generate with Gemini free tier** before submitting. Gemini generation sends the question and selected passages to Google’s API. The model’s availability and quotas are controlled by Google and may change. If the Gemini response fails citation checks, EcoRAG returns its extractive evidence answer instead.

## Tests and retrieval evaluation

Run the automated Python tests:

```powershell
python -m pytest -q
```

Run the deterministic retrieval evaluation and apply the configured release thresholds:

```powershell
python -m ecorag.cli --evaluate data/evaluation/golden.json --evaluation-policy data/evaluation/policy.json --output data/index --top-k 5
```

The current golden set contains five environmental questions with expected document IDs. The evaluation reports document recall@5 and mean reciprocal rank, and writes its report under `data/index`. This checks retrieval ranking; it does not independently fact-check generated answers. The GitHub Actions workflow runs Python compilation, pytest, and a frontend production build on pushes and pull requests to `main`.

## Optional Docker workflow

Docker is not required for local development or GitHub use. The Compose service builds the React frontend and Python API into one image, publishes port 8000, and mounts the local index directory. Build the local index first, then, with Docker Desktop running:

```powershell
docker compose up --build
```

Open `http://127.0.0.1:8000`. Compose reads `GEMINI_API_KEY` from the local `.env` file if Gemini generation is needed. Stop the service with `Ctrl+C`; remove the stopped container with `docker compose down`.

## Configuration and generated data

| Setting | Default | Purpose |
| --- | --- | --- |
| `ECORAG_INDEX_DIR` | `data/index` | Path to the built index used by the API |
| `GEMINI_API_KEY` | unset | Enables Gemini generation |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name for generation |

The source corpus (`data/documents`), ingested database and retrieval indexes (`data/index`), Python environments, frontend dependencies/build output, and `.env` credentials are excluded from Git. A fresh checkout must therefore add documents and run ingestion/indexing before queries can succeed.
