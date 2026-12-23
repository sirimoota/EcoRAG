import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecorag.indexing import reciprocal_rank_fusion
from ecorag.indexing import answer_from_evidence, validate_citations
from ecorag.ingestion import Block, build_units, chunk_units, normalize


def test_normalize_removes_soft_hyphen_and_joins_line_break():
    assert normalize("micro\u00ad\nplastic") == "microplastic"
    assert normalize("pollution.a treatment") == "pollution. a treatment"


def test_paragraph_ids_stable_when_unrelated_document_added():
    block = Block("DOC", "x.pdf", "hash", 1, None, (), "paragraph", 0, "Stable text.")
    units = build_units([block])
    extra = Block("OTHER", "y.pdf", "hash2", 1, None, (), "paragraph", 0, "Other text.")
    assert next(x for x in build_units([extra, block]) if x.doc_id == "DOC").paragraph_id == units[0].paragraph_id


def test_chunk_does_not_cross_page_boundary():
    blocks = [Block("DOC", "x.pdf", "h", page, None, (), "paragraph", page, f"Text on page {page}.") for page in (1, 2)]
    chunks = chunk_units(build_units(blocks), target=500, maximum=800)
    assert len(chunks) == 2
    assert [chunk.pages for chunk in chunks] == [(1,), (2,)]


def test_rrf_returns_items_from_both_rankings():
    ranked = reciprocal_rank_fusion([[('a', 1.0, 'A'), ('b', .5, 'B')], [('a', .5, 'A'), ('b', 1., 'B')]])
    assert {item["id"] for item in ranked} == {"a", "b"}
    assert ranked[0]["rrf_score"] > 0


def test_extract_answer_cites_exact_source_sentence():
    text = "Plastic pollution threatens marine ecosystems worldwide. This is harmful."
    result = answer_from_evidence("plastic pollution marine ecosystems", [{"semantic_score":0.8,"evidence":[{"paragraph_id":"D:P1","text":text,"filename":"x.pdf","page":3,"section":None}]}])
    assert result["refused"] is False
    assert "[D:P1]" in result["answer"]
    assert result["citations"][0]["page"] == 3


def test_paraphrase_with_valid_paragraph_citation_passes():
    evidence = [{"paragraph_id":"D:P1","text":"Plastic pollution threatens marine ecosystems.","filename":"x.pdf","page":3,"section":None}]
    citation = [{"paragraph_id":"D:P1"}]
    assert validate_citations("Plastic waste harms ocean habitats. [D:P1]", citation, evidence) == (True, [])


def test_unknown_paragraph_citation_fails():
    evidence = [{"paragraph_id":"D:P1","text":"Plastic pollution threatens marine ecosystems.","filename":"x.pdf","page":3,"section":None}]
    assert validate_citations("Plastic waste harms ocean habitats. [D:P9]", [{"paragraph_id":"D:P9"}], evidence)[0] is False


def test_extractive_fallback_keeps_real_evidence_even_when_terms_are_weak():
    evidence = {"paragraph_id":"D:P1","text":"Pollution harms ecosystems.","filename":"x.pdf","page":1,"section":None}
    result = answer_from_evidence("What happens to the environment?", [{"semantic_score":0.8,"evidence":[evidence]}])
    assert result["refused"] is False
    assert result["citations"][0]["paragraph_id"] == "D:P1"


def test_confidence_gate_accepts_relevant_paragraph_score():
    from ecorag.indexing import confidence_gate
    assert confidence_gate([{"semantic_score":0.116}])[0] is True
