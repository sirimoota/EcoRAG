"""Command line entry points for EcoRAG ingestion."""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path

from .ingestion import ParagraphStore, build_units, chunk_units, extract

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOGGER = logging.getLogger("ecorag")


def ingest_directory(source: Path, output: Path) -> dict:
    """Ingest supported files and persist paragraphs, sentence units, chunks, and manifest."""
    output.mkdir(parents=True, exist_ok=True)
    store = ParagraphStore(output / "paragraphs.sqlite3")
    report = {"documents": [], "errors": []}
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".markdown", ".html", ".htm"})
    for path in files:
        try:
            blocks = extract(path)
            paragraph_count = store.replace_document(blocks)
            units = build_units(blocks)
            chunks = chunk_units(units)
            with sqlite3.connect(output / "paragraphs.sqlite3") as db:
                db.executescript("CREATE TABLE IF NOT EXISTS chunks(chunk_id TEXT PRIMARY KEY,doc_id TEXT,text TEXT,paragraph_ids TEXT,pages TEXT,sections TEXT,token_count INTEGER); CREATE TABLE IF NOT EXISTS sentence_units(sentence_id TEXT PRIMARY KEY,paragraph_id TEXT,doc_id TEXT,text TEXT,page INTEGER,section TEXT,token_count INTEGER);")
                db.execute("DELETE FROM chunks WHERE doc_id=?", (blocks[0].doc_id,))
                db.execute("DELETE FROM sentence_units WHERE doc_id=?", (blocks[0].doc_id,))
                db.executemany("INSERT INTO sentence_units VALUES(?,?,?,?,?,?,?)", [(x.sentence_id,x.paragraph_id,x.doc_id,x.text,x.page,x.section,x.token_count) for x in units])
                db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?,?,?)", [(x.chunk_id,x.doc_id,x.text,json.dumps(x.paragraph_ids),json.dumps(x.pages),json.dumps(x.sections),x.token_count) for x in chunks])
            report["documents"].append({"filename": path.name, "doc_id": blocks[0].doc_id if blocks else path.stem, "blocks": len(blocks), "paragraphs": paragraph_count, "sentence_units": len(units), "chunks": len(chunks)})
        except Exception as exc:
            LOGGER.exception("Failed to ingest %s", path)
            report["errors"].append({"filename": path.name, "error": str(exc)})
    report["total_documents"] = len(report["documents"])
    report["total_paragraphs"] = sum(d["paragraphs"] for d in report["documents"])
    (output / "ingestion-manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest environmental documents for EcoRAG")
    parser.add_argument("source", nargs="?", type=Path, help="Directory containing source documents")
    parser.add_argument("--output", type=Path, default=Path("data/index"))
    parser.add_argument("--build-index", action="store_true", help="Build persistent ChromaDB and BM25 indexes")
    parser.add_argument("--query", help="Run hybrid retrieval for a question")
    parser.add_argument("--answer", action="store_true", help="Return a conservative extractive answer with paragraph citations")
    parser.add_argument("--generate", action="store_true", help="Generate a grounded answer with Gemini API")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rerank", action="store_true", help="Rerank hybrid candidates using a local Cross-Encoder")
    parser.add_argument("--evaluate", type=Path, help="Run deterministic retrieval evaluation from a golden JSON dataset")
    parser.add_argument("--evaluation-policy", type=Path, help="Policy JSON for hard evaluation release gates")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    if args.build_index:
        from .indexing import build_indexes
        print(json.dumps(build_indexes(args.output / "paragraphs.sqlite3", args.output, args.model), indent=2))
        return
    if args.evaluate:
        from .evaluation import evaluate_dataset
        report=evaluate_dataset(args.evaluate,args.output,k=args.top_k,policy_path=args.evaluation_policy)
        print(json.dumps(report,indent=2))
        if report.get("gate",{}).get("passed") is False:
            raise SystemExit(1)
        return
    if args.query:
        from .indexing import answer_from_evidence, retrieve
        reranker = "cross-encoder/ms-marco-MiniLM-L-6-v2" if args.rerank else None
        results = retrieve(args.query, args.output, limit=args.top_k, reranker_model=reranker)
        if args.generate:
            from .generation import generate_gemini_answer
            output = generate_gemini_answer(args.query, results)
        else:
            output = answer_from_evidence(args.query, results) if args.answer else results
        print(json.dumps(output, indent=2))
        return
    if args.source is None:
        parser.error("source is required unless --build-index is specified")
    report = ingest_directory(args.source, args.output)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
