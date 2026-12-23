# EcoRAG

EcoRAG is an evidence-grounded environmental document search project. It ingests PDF, Markdown, and HTML files, stores canonical paragraphs in SQLite, and combines ChromaDB dense search with BM25 sparse search using reciprocal rank fusion.

## Setup

```powershell
python -m pip install -e ".[embeddings,test]"
$env:PYTHONPATH = "src"
```

Place source files under `data/documents`. They are intentionally excluded from Git. Ingest and build indexes:

```powershell
python -m ecorag.cli data/documents --output data/index
python -m ecorag.cli --build-index --output data/index
```

## Search and answers

Search without an LLM:

```powershell
python -m ecorag.cli --query "What are the environmental impacts of plastic pollution?" --output data/index
```

Use extractive evidence sentences without an API call:

```powershell
python -m ecorag.cli --query "What are the environmental impacts of plastic pollution?" --output data/index --answer
```

Use Gemini API generation with the Gemini free-tier model:

```powershell
$env:GEMINI_API_KEY = "your-key"
python -m ecorag.cli --query "What are the environmental impacts of plastic pollution?" --output data/index --generate
```

Create a key through [Google AI Studio](https://aistudio.google.com/). Keep it in the environment; do not put it in source files. Free-tier model availability and request quotas depend on the Google AI Studio project and may change. Retrieved passages are sent to Google when `--generate` is used.

## Tests

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
```

Current tests cover normalization, paragraph ID stability, page-bounded chunking, and RRF fusion. See `src/ecorag` for implementation modules.
