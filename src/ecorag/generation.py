"""Grounded answer generation through Google's Gemini Developer API."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from dotenv import load_dotenv
from .indexing import answer_from_evidence, confidence_gate, filter_relevant_results, validate_citations


DEFAULT_MODEL = "gemini-3.5-flash-lite"


def generate_gemini_answer(query: str, results: list[dict], minimum_score: float = 0.10) -> dict:
    """Generate a grounded answer with Gemini; API key is read only from environment."""
    load_dotenv(override=False)
    results = filter_relevant_results(query, results)
    allowed, score = confidence_gate(results, minimum_score)
    if not allowed:
        return {"answer":"I don’t have enough evidence in the indexed documents to answer that question.","refused":True,"confidence":score,"citations":[]}
    evidence = []
    for result in results:
        evidence.extend(result.get("evidence", []))
    unique = {item["paragraph_id"]: item for item in evidence}
    evidence = list(unique.values())
    if not evidence:
        return {"answer":"I don’t have enough evidence in the indexed documents to answer that question.","refused":True,"confidence":score,"citations":[]}
    source_text = "\n\n".join(f"[{p['paragraph_id']}] {p['text']}" for p in evidence)
    prompt = ("Answer the question from the evidence below. The evidence includes passages retrieved for this question; if a passage directly states an impact or finding that answers it, use that evidence and do not refuse. "
              "Copy 2-4 complete evidence sentences verbatim, without changing wording. After each sentence append the exact paragraph ID in square brackets. "
              "Only return INSUFFICIENT EVIDENCE if none of the passages contain information relevant to the question. Never invent facts or IDs.\n\n"
              f"Question: {query}\n\nEvidence:\n{source_text}")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment. Create a key in Google AI Studio; the key is never stored in EcoRAG files.")
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({"contents":[{"parts":[{"text":prompt}]}],"generationConfig":{"temperature":0.1}}).encode()
    request = urllib.request.Request(endpoint, data=payload, headers={"Content-Type":"application/json","x-goog-api-key":api_key}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = json.loads(response.read().decode())
            generated = body["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Gemini request failed for {model}: {exc}") from exc
    known = {p["paragraph_id"]: p for p in evidence}
    cited_ids = list(dict.fromkeys(re.findall(r"\[([^\]]+)\]", generated)))
    citations = [{"paragraph_id":pid,"document":known[pid]["filename"],"page":known[pid]["page"],"section":known[pid]["section"]} for pid in cited_ids if pid in known]
    valid, issues = validate_citations(generated, citations, evidence)
    if not valid:
        generated, citations, valid, issues = _attach_exact_citations(generated, evidence)
    if not valid:
        repair_prompt = ("Fix the answer so EVERY factual sentence ends with a valid citation ID copied exactly from the evidence. "
                         "Return only the corrected answer. Do not invent IDs.\n\n"
                         f"Validation issues: {issues}\n\nQuestion: {query}\n\nEvidence:\n{source_text}\n\nAnswer to fix:\n{generated}")
        repair_payload = json.dumps({"contents":[{"parts":[{"text":repair_prompt}]}],"generationConfig":{"temperature":0}}).encode()
        repair_request = urllib.request.Request(endpoint,data=repair_payload,headers={"Content-Type":"application/json","x-goog-api-key":api_key},method="POST")
        try:
            with urllib.request.urlopen(repair_request, timeout=180) as response:
                body = json.loads(response.read().decode())
                generated = body["candidates"][0]["content"]["parts"][0]["text"].strip()
            cited_ids = list(dict.fromkeys(re.findall(r"\[([^\]]+)\]", generated)))
            citations = [{"paragraph_id":pid,"document":known[pid]["filename"],"page":known[pid]["page"],"section":known[pid]["section"]} for pid in cited_ids if pid in known]
            valid, issues = validate_citations(generated, citations, evidence)
            if not valid:
                generated, citations, valid, issues = _attach_exact_citations(generated, evidence)
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError):
            pass
    if generated.strip().upper() == "INSUFFICIENT EVIDENCE":
        # Retrieval already passed the evidence gate. If Gemini abstains despite
        # retrieved evidence, return the deterministic cited extractive fallback.
        fallback = answer_from_evidence(query, results, minimum_score=minimum_score)
        fallback["generation_note"] = "Gemini abstained; returned verified extractive evidence instead."
        return fallback
    if not cited_ids or not valid:
        fallback = answer_from_evidence(query, results, minimum_score=minimum_score)
        fallback["generation_note"] = "Gemini output failed exact-source citation checks; returned verified extractive evidence instead."
        return fallback
    return {"answer":generated,"refused":False,"confidence":score,"citations":citations,"verification_issues":[]}


def _attach_exact_citations(answer: str, evidence: list[dict]) -> tuple[str, list[dict], bool, list[str]]:
    """Attach provenance only when each answer sentence is a verbatim evidence excerpt."""
    known = {p["paragraph_id"]:p for p in evidence}
    rewritten, citations = [], []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
    for sentence in sentences:
        claim = re.sub(r"\s*\[[^\]]+\]\s*$", "", sentence).strip()
        match = next((p for p in evidence if claim.casefold() in p["text"].casefold()), None)
        if not match:
            return answer, [], False, ["Generated sentence is not an exact excerpt of retrieved evidence"]
        rewritten.append(f"{claim} [{match['paragraph_id']}]")
        citations.append({"paragraph_id":match["paragraph_id"],"document":match["filename"],"page":match["page"],"section":match["section"]})
    deduped = list({c["paragraph_id"]:c for c in citations}.values())
    return " ".join(rewritten), deduped, bool(rewritten), []
