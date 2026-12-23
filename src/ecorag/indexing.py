"""Versioned persistent dense and sparse index construction."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import math
from pathlib import Path

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOKENIZER_REVISION = "default"


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


STOPWORDS = {"what", "are", "the", "of", "and", "or", "in", "to", "a", "an", "is", "for", "on", "with", "by", "from", "how", "does", "do", "this", "that"}
GENERIC_QUERY_TERMS = {"environment", "environmental", "impact", "impacts", "effect", "effects", "cause", "causes", "caused", "consequence", "consequences", "result", "results", "issue", "issues", "problem", "problems", "affect", "affects", "affecting", "happen", "happens", "pollution", "pollutant", "pollutants"}


def content_terms(text: str) -> set[str]:
    return {token for token in terms(text) if token not in STOPWORDS}


def filter_relevant_results(query: str, results: list[dict]) -> list[dict]:
    """Drop evidence that has no lexical match for the query's specific subject."""
    focus = content_terms(query) - GENERIC_QUERY_TERMS
    if not focus:
        return results
    filtered = []
    for result in results:
        evidence = [p for p in result.get("evidence", []) if focus & content_terms(p.get("text", ""))]
        if evidence:
            filtered.append({**result, "evidence": evidence})
    return filtered


def build_indexes(database: Path, output: Path, model_name: str = MODEL, batch_size: int = 64) -> dict:
    """Build Chroma dense collection and persisted BM25 index from canonical chunks."""
    try:
        import chromadb
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install optional indexing dependencies: pip install -e .[embeddings]") from exc
    output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT chunk_id,doc_id,text,paragraph_ids,pages,sections FROM chunks ORDER BY chunk_id").fetchall()
    if not rows:
        raise ValueError("No chunks found; run ingestion first")
    texts = [r[2] for r in rows]
    corpus_hash = hashlib.sha256("\n".join(r[0] + hashlib.sha256(r[2].encode()).hexdigest() for r in rows).encode()).hexdigest()
    model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).tolist()
    client = chromadb.PersistentClient(path=str(output / "chroma"))
    version = corpus_hash[:16]
    collection = client.get_or_create_collection(name=f"ecorag_{version}", metadata={"corpus_hash": corpus_hash, "model": model_name})
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        collection.upsert(ids=[r[0] for r in batch], embeddings=vectors[start:start + len(batch)], documents=[r[2] for r in batch], metadatas=[{"doc_id":r[1],"paragraph_ids":r[3],"pages":r[4],"sections":r[5]} for r in batch])
    tokenized = [terms(text) for text in texts]
    bm25 = BM25Okapi(tokenized)
    sparse_path = output / f"bm25-{version}.json"
    sparse_path.write_text(json.dumps({"version":version,"corpus_hash":corpus_hash,"ids":[r[0] for r in rows],"documents":texts,"tokenized":tokenized,"idf":dict(bm25.idf),"avgdl":bm25.avgdl,"doc_len":bm25.doc_len,"k1":bm25.k1,"b":bm25.b}, ensure_ascii=False), encoding="utf-8")
    manifest = {"index_version":version,"corpus_hash":corpus_hash,"chunk_count":len(rows),"embedding_model":model_name,"device":"cpu","chroma_collection":f"ecorag_{version}","bm25_file":sparse_path.name}
    (output / "index-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


class BM25Index:
    """Persistent Okapi BM25 reader with corpus-version validation."""
    def __init__(self, path: Path, expected_version: str | None = None):
        self.data = json.loads(path.read_text(encoding="utf-8"))
        if expected_version and self.data["version"] != expected_version:
            raise ValueError(f"BM25 version mismatch: expected {expected_version}, found {self.data['version']}")

    def search(self, query: str, limit: int = 10) -> list[tuple[str, float, str]]:
        tokens = terms(query)
        average = self.data["avgdl"] or 1
        scores = []
        for doc_id, text, words, length in zip(self.data["ids"], self.data["documents"], self.data["tokenized"], self.data["doc_len"]):
            score = 0.0
            for term in tokens:
                frequency = words.count(term)
                if not frequency: continue
                idf = self.data["idf"].get(term, 0.0)
                k1, b = self.data["k1"], self.data["b"]
                score += idf * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length / average))
            scores.append((doc_id, score, text))
        return sorted(scores, key=lambda item: item[1], reverse=True)[:limit]


def dense_search(query: str, output: Path, model_name: str = MODEL, limit: int = 10, encoder=None) -> list[dict]:
    """Query latest versioned Chroma collection with the configured bi-encoder."""
    import chromadb
    from sentence_transformers import SentenceTransformer
    manifest = json.loads((output / "index-manifest.json").read_text(encoding="utf-8"))
    model = encoder or SentenceTransformer(model_name, device="cpu", local_files_only=True)
    vector = model.encode([query], normalize_embeddings=True).tolist()
    client = chromadb.PersistentClient(path=str(output / "chroma"))
    collection = client.get_collection(manifest["chroma_collection"])
    result = collection.query(query_embeddings=vector, n_results=limit, include=["documents", "metadatas", "distances"])
    return [{"id": i, "text": t, "metadata": m, "distance": d} for i,t,m,d in zip(result["ids"][0],result["documents"][0],result["metadatas"][0],result["distances"][0])]


def reciprocal_rank_fusion(rankings: list[list[tuple[str, float, str]]], k: int = 60) -> list[dict]:
    """Fuse ranked ID/score/text lists using RRF; scores are independent of raw ranker scale."""
    fused: dict[str, dict] = {}
    for ranking in rankings:
        for rank, (item_id, _score, text) in enumerate(ranking, 1):
            item = fused.setdefault(item_id, {"id": item_id, "text": text, "rrf_score": 0.0, "ranks": []})
            item["rrf_score"] += 1.0 / (k + rank)
            item["ranks"].append(rank)
    return sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)


def hybrid_search(query: str, output: Path, limit: int = 10, candidate_count: int = 50, model_name: str = MODEL) -> list[dict]:
    """Retrieve sparse and dense candidates, fuse rankings, and return top results."""
    manifest = json.loads((output / "index-manifest.json").read_text(encoding="utf-8"))
    sparse_path = output / manifest["bm25_file"]
    sparse = BM25Index(sparse_path, expected_version=manifest["index_version"]).search(query, candidate_count)
    from sentence_transformers import SentenceTransformer
    similarity_model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    dense = dense_search(query, output, model_name, candidate_count, encoder=similarity_model)
    dense_rank = [(x["id"], -x["distance"], x["text"]) for x in dense]
    fused = reciprocal_rank_fusion([dense_rank, sparse])[:limit]
    query_vector = similarity_model.encode([query], normalize_embeddings=True)[0]
    query_keywords = content_terms(query)
    pending = []
    with sqlite3.connect(output / "paragraphs.sqlite3") as db:
        for item in fused:
            row = db.execute("SELECT doc_id,paragraph_ids,pages,sections FROM chunks WHERE chunk_id=?", (item["id"],)).fetchone()
            if row:
                item.update({"doc_id": row[0], "paragraph_ids": json.loads(row[1]), "pages": json.loads(row[2]), "sections": json.loads(row[3])})
                ids = item["paragraph_ids"]
                if ids:
                    marks = ",".join("?" for _ in ids)
                    paragraphs = db.execute(f"SELECT paragraph_id,text,page,section FROM paragraphs WHERE paragraph_id IN ({marks})", ids).fetchall()
                    candidates = []
                    for pid, text, page, section in paragraphs:
                        # Discard obvious mid-sentence PDF fragments from evidence display.
                        cleaned = text.strip()
                        if not cleaned or "\ufffd" in cleaned or cleaned[0].islower() or not re.search(r"[.!?)]$", cleaned):
                            continue
                        candidates.append((pid,cleaned,page,section))
                    filenames = {row[0]: row[1] for row in db.execute(f"SELECT paragraph_id,filename FROM paragraphs WHERE paragraph_id IN ({marks})", ids)}
                    pending.append((item, candidates, filenames))
        flat = [p for _, candidates, _ in pending for p in candidates]
        vectors = similarity_model.encode([x[1] for x in flat], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        cursor = 0
        for item, candidates, filenames in pending:
            scored = []
            for n, (pid, text, page, section) in enumerate(candidates):
                semantic = float(vectors[cursor+n] @ query_vector)
                paragraph_keywords = content_terms(text)
                coverage = len(query_keywords & paragraph_keywords) / max(1, len(query_keywords))
                # Semantic similarity finds related concepts; keyword coverage keeps domain-specific terms.
                scored.append((semantic + 0.20 * coverage, pid, text, page, section))
            cursor += len(candidates)
            scored.sort(key=lambda value: value[0], reverse=True)
            selected = scored[:3]
            item["text"] = "\n\n".join(text for _, _, text, _, _ in selected)
            item["semantic_score"] = selected[0][0] if selected else 0.0
            item["paragraph_ids"] = [pid for _, pid, _, _, _ in selected]
            item["evidence"] = [{"paragraph_id":pid,"text":text,"page":page,"section":section,"filename":filenames[pid]} for _,pid,text,page,section in selected]
            item["pages"] = sorted({page for _, _, _, page, _ in selected if page is not None})
            item["sections"] = list(dict.fromkeys(section for _, _, _, section, _ in selected if section))
    return fused


def rerank(query: str, candidates: list[dict], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", limit: int = 10) -> list[dict]:
    """Rerank hybrid candidates with a Cross-Encoder relevance model."""
    from sentence_transformers import CrossEncoder
    if not candidates:
        return []
    model = CrossEncoder(model_name, device="cpu", local_files_only=True)
    scores = model.predict([(query, item["text"]) for item in candidates], show_progress_bar=False)
    ranked = [{**item, "rerank_score": float(score)} for item, score in zip(candidates, scores)]
    return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)[:limit]


def retrieve(query: str, output: Path, limit: int = 10, candidate_count: int = 50, model_name: str = MODEL, reranker_model: str | None = None) -> list[dict]:
    """Complete retrieval stage: hybrid candidate fusion and optional Cross-Encoder reranking."""
    candidates = hybrid_search(query, output, limit=candidate_count, candidate_count=candidate_count, model_name=model_name)
    return rerank(query, candidates, reranker_model, limit) if reranker_model else candidates[:limit]


def confidence_gate(results: list[dict], minimum_score: float = 0.10) -> tuple[bool, float]:
    """Return allow/score using normalized semantic relevance of the best evidence."""
    if not results:
        return False, 0.0
    scores = [float(x.get("semantic_score", 0.0)) for x in results]
    best = max(scores, default=0.0)
    return best >= minimum_score, best


def answer_from_evidence(query: str, results: list[dict], minimum_score: float = 0.10) -> dict:
    """Produce a conservative extractive response with paragraph citations."""
    results = filter_relevant_results(query, results)
    allowed, score = confidence_gate(results, minimum_score)
    if not allowed:
        return {"answer":"I don’t have enough evidence in the indexed documents to answer that question.","refused":True,"confidence":score,"citations":[]}
    cited, seen = [], set()
    for result in results:
        paragraphs = result.get("evidence", [])
        for p in paragraphs:
            if p["paragraph_id"] in seen: continue
            seen.add(p["paragraph_id"])
            cited.append(p)
    if not cited:
        return {"answer":"I don’t have enough evidence in the indexed documents to answer that question.","refused":True,"confidence":score,"citations":[]}
    query_terms = content_terms(query)
    def evidence_score(p):
        p_terms = content_terms(p["text"])
        overlap = len(query_terms & p_terms) / max(1, len(query_terms))
        quality_penalty = 0.35 if "\ufffd" in p["text"] else 0.0
        return overlap - quality_penalty
    cited = sorted(cited, key=evidence_score, reverse=True)[:3]
    answer = "\n\n".join(f"{p['text']} [{p['paragraph_id']}]" for p in cited)
    citations = [{"paragraph_id":p["paragraph_id"],"document":p["filename"],"page":p["page"],"section":p["section"]} for p in cited]
    # Extractive sentences originate in canonical paragraph records; generated
    # paraphrases are also allowed when their paragraph IDs resolve correctly.
    return {"answer":answer,"refused":False,"confidence":score,"citations":citations,"verification_issues":[]}


def validate_citations(answer: str, citations: list[dict], evidence: list[dict]) -> tuple[bool, list[str]]:
    """Require every answer sentence citation to resolve to supplied evidence text."""
    known = {item["paragraph_id"]: item for item in evidence}
    issues = []
    for sentence in re.split(r"(?<=[.!?])\s+(?!\[)", answer.strip()):
        if not sentence:
            continue
        match = re.search(r"\[([^\]]+)\]\s*$", sentence)
        if not match:
            issues.append("Answer sentence has no paragraph citation")
            continue
        pid = match.group(1)
        if pid not in known or not any(c.get("paragraph_id") == pid for c in citations):
            issues.append(f"Citation does not resolve to supplied evidence: {pid}")
            continue
    return not issues, issues
