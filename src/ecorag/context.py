"""Build citation-ready evidence contexts from retrieved paragraph identifiers."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def build_context(database: Path, results: list[dict], max_paragraphs: int = 12) -> list[dict]:
    """Resolve retrieved paragraph IDs against SQLite, preserving exact canonical text."""
    paragraph_ids = []
    for result in results:
        paragraph_ids.extend(result.get("paragraph_ids", []))
    paragraph_ids = list(dict.fromkeys(paragraph_ids))[:max_paragraphs]
    if not paragraph_ids:
        return []
    marks = ",".join("?" for _ in paragraph_ids)
    with sqlite3.connect(database) as db:
        rows = db.execute(f"SELECT paragraph_id,doc_id,filename,page,section,ancestry,text,content_hash FROM paragraphs WHERE paragraph_id IN ({marks})", paragraph_ids).fetchall()
    by_id = {row[0]: row for row in rows}
    evidence = []
    for pid in paragraph_ids:
        row = by_id.get(pid)
        if not row:
            continue
        evidence.append({"paragraph_id":row[0],"document_id":row[1],"filename":row[2],"page":row[3],"section":row[4],"heading_ancestry":row[5],"text":row[6],"content_hash":row[7],"citation":f"{row[2]}, p. {row[3] if row[3] is not None else 'n/a'}, paragraph {row[0]}"})
    return evidence


def format_context(evidence: list[dict]) -> str:
    """Format evidence with explicit source markers for a downstream LLM prompt."""
    return "\n\n".join(f"[{item['paragraph_id']}] {item['text']}\nSource: {item['citation']}" for item in evidence)
