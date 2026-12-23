"""Deterministic retrieval and citation evaluation helpers."""
from __future__ import annotations

import json
from pathlib import Path


def retrieval_metrics(expected_documents: set[str], retrieved: list[dict], k: int = 5) -> dict:
    """Compute document recall@k and reciprocal rank for one question."""
    docs = [item.get("doc_id", "") for item in retrieved[:k]]
    relevant_rank = next((rank for rank, doc in enumerate(docs, 1) if doc in expected_documents), None)
    return {"recall_at_k": len(set(docs) & expected_documents) / max(1, len(expected_documents)), "reciprocal_rank": 1 / relevant_rank if relevant_rank else 0.0, "relevant_documents_found": sorted(set(docs) & expected_documents)}


def evaluate_dataset(dataset_path: Path, output_dir: Path, k: int = 5, policy_path: Path | None = None) -> dict:
    """Run hybrid retrieval over a JSON golden set and aggregate deterministic metrics."""
    from .indexing import retrieve
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    items, recalls, ranks = [], [], []
    for example in dataset["examples"]:
        results = retrieve(example["question"], output_dir, limit=k)
        metric = retrieval_metrics(set(example["expected_documents"]), results, k)
        recalls.append(metric["recall_at_k"]); ranks.append(metric["reciprocal_rank"])
        items.append({"id":example["id"],"question":example["question"],**metric})
    report = {"dataset_version":dataset.get("version","unknown"),"example_count":len(items),"k":k,"mean_recall_at_k":sum(recalls)/max(1,len(recalls)),"mean_reciprocal_rank":sum(ranks)/max(1,len(ranks)),"results":items}
    if policy_path:
        policy=json.loads(policy_path.read_text(encoding="utf-8"))
        failures=[]
        if report["mean_recall_at_k"] < policy.get(f"minimum_mean_recall_at_{k}",0): failures.append("mean recall gate failed")
        if report["mean_reciprocal_rank"] < policy.get("minimum_mean_reciprocal_rank",0): failures.append("mean reciprocal rank gate failed")
        report["gate"]={"passed":not failures,"failures":failures,"policy":policy}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir / "evaluation-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
