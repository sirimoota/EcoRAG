"""Phase 1 document extraction, normalization, chunking, and provenance storage."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Block:
    doc_id: str
    filename: str
    file_hash: str
    page: int | None
    section: str | None
    ancestry: tuple[str, ...]
    block_type: str
    order: int
    text: str


@dataclass(frozen=True)
class SentenceUnit:
    sentence_id: str
    paragraph_id: str
    doc_id: str
    text: str
    page: int | None
    section: str | None
    token_count: int


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    paragraph_ids: tuple[str, ...]
    pages: tuple[int, ...]
    sections: tuple[str, ...]
    token_count: int


def normalize(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    # Repair common PDF glyph substitutions observed in the corpus.
    text = text.replace("\u00ea\u00ea", "•").replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = re.sub(r"[\uFFFD\u0000-\u0008\u000b\u000c\u000e-\u001f]", " ", text)
    text = re.sub(r"(?<=[.!?])(?=[A-Za-z])", " ", text)
    text = re.sub(r"(?<=\w)(?:-\s*|\s*)\n\s*(?=\w)", "", text)
    text = re.sub(r"[\t\r ]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _is_figure_noise(text: str) -> bool:
    """Flag likely diagram/table fragments while keeping ordinary prose and captions."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if len(words) < 8:
        return False
    prose = len(re.findall(r"[.!?](?:\s|$)", text))
    uppercase = sum(w.isupper() and len(w) > 1 for w in words)
    numeric = sum(bool(re.search(r"\d", w)) for w in text.split())
    return (uppercase / len(words) > 0.38 and prose == 0) or (numeric / max(1, len(text.split())) > 0.30 and prose == 0)


def _identity(path: Path) -> tuple[str, str, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    slug = re.sub(r"[^A-Z0-9]+", "-", path.stem.upper()).strip("-")[:48]
    return slug, digest, raw.decode("utf-8", errors="replace") if path.suffix.lower() in {".md", ".markdown"} else ""


def extract(path: str | Path) -> list[Block]:
    """Extract ordered structural blocks from PDF, Markdown, or HTML."""
    path = Path(path)
    doc_id, digest, raw = _identity(path)
    blocks: list[Block] = []
    ancestry: list[str] = []
    def add(page, section, kind, text):
        value = normalize(text)
        if value:
            blocks.append(Block(doc_id, path.name, digest, page, section, tuple(ancestry), kind, len(blocks), value))
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pymupdf
        with pymupdf.open(path) as pdf:
            pages = []
            for page_no, page in enumerate(pdf, 1):
                page_blocks = page.get_text("blocks", sort=True)
                height = page.rect.height
                # Exclude recurring page furniture zones using PDF coordinates.
                page_blocks = [b for b in page_blocks if b[1] >= height * 0.055 and b[3] <= height * 0.95]
                pages.append((page_no, page_blocks))
            # Drop exact lines recurring on at least 35% of pages (common headers/footers).
            frequencies = {}
            for _, page_blocks in pages:
                seen = set()
                for block in page_blocks:
                    for line in block[4].splitlines():
                        key = normalize(line).casefold()
                        if key and len(key) < 160: seen.add(key)
                for key in seen: frequencies[key] = frequencies.get(key, 0) + 1
            repeated = {key for key, count in frequencies.items() if count >= max(3, int(len(pages) * 0.35))}
            for page_no, page_blocks in pages:
                for block in page_blocks:
                    text = block[4]
                    lines = [normalize(line) for line in text.splitlines() if normalize(line)]
                    # PDF line wrapping is joined; blank lines retain paragraph separation.
                    paragraphs = re.split(r"\n\s*\n", text.strip())
                    for paragraph in paragraphs:
                        clean_lines = [normalize(line) for line in paragraph.splitlines() if normalize(line) and normalize(line).casefold() not in repeated]
                        clean_lines = [line for line in clean_lines if not re.fullmatch(r"(?:\d{1,4}|[ivxlcdm]{1,8})", line, re.I)]
                        joined = " ".join(clean_lines)
                        if _is_figure_noise(joined):
                            continue
                        if joined:
                            add(page_no, ancestry[-1] if ancestry else None, "paragraph", joined)
    elif suffix in {".md", ".markdown"}:
        for line in raw.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if match:
                level, title = len(match.group(1)), normalize(match.group(2))
                ancestry[:] = ancestry[:level - 1] + [title]
                add(None, title, "heading", title)
            elif line.strip():
                add(None, ancestry[-1] if ancestry else None, "list_item" if re.match(r"^\s*[-*+]\s", line) else "paragraph", re.sub(r"^\s*[-*+]\s+", "", line))
    elif suffix in {".html", ".htm"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
            if el.name.startswith("h"):
                ancestry[:] = ancestry[:int(el.name[1]) - 1] + [el.get_text(" ", strip=True)]
                add(None, ancestry[-1], "heading", ancestry[-1])
            else:
                add(None, ancestry[-1] if ancestry else None, "list_item" if el.name == "li" else "paragraph", el.get_text(" ", strip=True))
    else:
        raise ValueError(f"Unsupported document type: {suffix}")
    return blocks


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if s.strip()]


def build_units(blocks: Iterable[Block], tokenizer=None) -> list[SentenceUnit]:
    """Assign deterministic paragraph IDs and count model tokens (fallback is regex tokens)."""
    units, ordinals = [], {}
    count = tokenizer or (lambda s: len(re.findall(r"\w+|[^\w\s]", s)))
    for block in blocks:
        if block.block_type == "heading":
            continue
        content_key = hashlib.sha256(block.text.casefold().encode("utf-8")).hexdigest()[:12]
        occurrence_key = (block.doc_id, content_key)
        ordinal = ordinals.get(occurrence_key, 0) + 1
        ordinals[occurrence_key] = ordinal
        pid = f"{block.doc_id}:P{content_key}-{ordinal:03d}"
        for n, sentence in enumerate(_sentences(block.text), 1):
            units.append(SentenceUnit(f"{pid}:S{n:03d}", pid, block.doc_id, sentence, block.page, block.section, count(sentence)))
    return units


def chunk_units(units: list[SentenceUnit], target=500, maximum=800, overlap=100) -> list[Chunk]:
    """Pack sentences up to target; overlap whole trailing sentences within overlap budget."""
    result, current = [], []
    def emit(items):
        if not items: return
        result.append(Chunk(f"{items[0].doc_id}:C{len(result)+1:05d}", items[0].doc_id, " ".join(x.text for x in items), tuple(dict.fromkeys(x.paragraph_id for x in items)), tuple(sorted({x.page for x in items if x.page is not None})), tuple(dict.fromkeys(x.section for x in items if x.section)), sum(x.token_count for x in items)))
    for unit in units:
        # Keep citation scope tight: never blend adjacent PDF pages in one chunk.
        if current and (unit.doc_id != current[-1].doc_id or (unit.page is not None and current[-1].page is not None and unit.page != current[-1].page)):
            emit(current)
            current = []
        if current and sum(x.token_count for x in current) + unit.token_count > min(target, maximum):
            emit(current)
            tail, total = [], 0
            for x in reversed(current):
                if total + x.token_count > overlap: break
                tail.insert(0, x); total += x.token_count
            current = tail
        current.append(unit)
    emit(current)
    return result


class ParagraphStore:
    """SQLite authoritative store for canonical paragraphs and provenance."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""CREATE TABLE IF NOT EXISTS paragraphs(paragraph_id TEXT PRIMARY KEY,doc_id TEXT,filename TEXT,file_hash TEXT,page INTEGER,section TEXT,ancestry TEXT,block_order INTEGER,text TEXT,content_hash TEXT); CREATE INDEX IF NOT EXISTS idx_paragraph_doc ON paragraphs(doc_id);""")

    def _connect(self):
        return sqlite3.connect(self.path)

    def replace_document(self, blocks: list[Block]) -> int:
        """Replace one document atomically; return canonical paragraph count."""
        if not blocks: return 0
        doc_id = blocks[0].doc_id
        with self._connect() as db:
            db.execute("DELETE FROM paragraphs WHERE doc_id=?", (doc_id,))
            occurrences = {}
            for b in blocks:
                if b.block_type == "heading": continue
                content_key = hashlib.sha256(b.text.casefold().encode("utf-8")).hexdigest()[:12]
                occurrences[content_key] = occurrences.get(content_key, 0) + 1
                pid = f"{doc_id}:P{content_key}-{occurrences[content_key]:03d}"
                db.execute("INSERT INTO paragraphs VALUES(?,?,?,?,?,?,?,?,?,?)", (pid,b.doc_id,b.filename,b.file_hash,b.page,b.section," / ".join(b.ancestry),b.order,b.text,hashlib.sha256(b.text.encode()).hexdigest()))
        return sum(1 for b in blocks if b.block_type != "heading")

    def get(self, paragraph_id: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM paragraphs WHERE paragraph_id=?", (paragraph_id,)).fetchone()
        return row

    def delete_document(self, doc_id: str) -> None:
        with self._connect() as db: db.execute("DELETE FROM paragraphs WHERE doc_id=?", (doc_id,))
