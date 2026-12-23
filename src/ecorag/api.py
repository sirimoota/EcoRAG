"""FastAPI gateway for EcoRAG retrieval and cited answering."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .indexing import answer_from_evidence, retrieve
from .generation import generate_gemini_answer

app = FastAPI(title="EcoRAG", version="0.1.0", description="Evidence-grounded environmental document retrieval")
INDEX_DIR = Path(os.environ.get("ECORAG_INDEX_DIR", "data/index"))


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    generate: bool = False


@app.get("/health")
def health() -> dict:
    return {"status":"ok","index_exists":(INDEX_DIR / "index-manifest.json").is_file()}


@app.post("/api/query")
@app.post("/query")
def query(request: QueryRequest) -> dict:
    if not (INDEX_DIR / "index-manifest.json").is_file():
        raise HTTPException(status_code=503, detail="Index is not built. Ingest documents and build indexes first.")
    try:
        results = retrieve(request.question, INDEX_DIR, limit=request.top_k)
        return generate_gemini_answer(request.question, results) if request.generate else answer_from_evidence(request.question, results)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    @app.get("/{path:path}", include_in_schema=False)
    def frontend_fallback(path: str):
        """Serve built assets and fall back to the SPA entry for browser paths."""
        root = FRONTEND_DIST.resolve()
        try:
            candidate = (root / path).resolve()
            candidate.relative_to(root)
            if candidate.is_file():
                return FileResponse(candidate)
        except (OSError, ValueError):
            pass
        return FileResponse(root / "index.html")
