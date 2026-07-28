"""Operational metrics computed from persisted CallResult records (never live).

Cost, latency p50/p95 (reported alongside the run's concurrency, since latency is
meaningless without it), throughput, and error rate by type.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection
from pathlib import Path

import numpy as np


def load_run(run_path: Path) -> tuple[list[dict], dict]:
    records = [json.loads(line) for line in run_path.read_text().splitlines() if line.strip()]
    meta_path = run_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return records, meta


def operational_metrics(records: list[dict], meta: dict) -> dict:
    n = len(records)
    latencies = [r["latency_ms"] for r in records]
    costs = [r["cost_usd"] for r in records]
    errors = Counter(r["error_type"] for r in records if r["error_type"])
    wall = meta.get("wall_clock_s")
    # Issues the run never attempted (interrupted before finishing its intended set) are a coverage
    # failure, not a silent drop: count them as an 'incomplete' error and score error_rate over what
    # we *meant* to run. Old runs without intended_n fall back to n, so missing = 0 (no change).
    intended = meta.get("intended_n") or n
    missing = max(0, intended - n)
    if missing:
        errors["incomplete"] = missing
    denom = intended or n
    return {
        "n_calls": n,
        "concurrency": meta.get("concurrency"),
        "total_cost_usd": round(sum(costs), 6),
        "cost_per_call_usd": round(sum(costs) / n, 8) if n else 0.0,
        # Completion tokens reveal hidden "thinking": a bare label is only a few tokens, so a high average
        # means the model spent budget reasoning before answering (drives cost and latency).
        "avg_prompt_tokens": round(sum((r.get("prompt_tokens") or 0) for r in records) / n, 1)
        if n
        else 0.0,
        "avg_completion_tokens": round(
            sum((r.get("completion_tokens") or 0) for r in records) / n, 1
        )
        if n
        else 0.0,
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1) if n else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1) if n else 0.0,
        "wall_clock_s": wall,
        "throughput_rps": round(n / wall, 2) if wall else None,
        "error_rate": round(sum(errors.values()) / denom, 4) if denom else 0.0,
        "errors_by_type": dict(errors),
    }


def predictions(records: list[dict]) -> dict[str, str | None]:
    """id -> predicted label from a run's records."""
    return {r["id"]: r["predicted_label"] for r in records}


def cost_per_correct(total_cost_usd: float, n_correct: int) -> float | None:
    """Dollars per correct classification within one shared evaluation scope."""
    return round(total_cost_usd / n_correct, 8) if n_correct else None


def scored_cost_metrics(
    records: list[dict], scored_ids: Collection[str], n_correct: int
) -> dict:
    """Cost metrics restricted to the same records used for quality scoring."""
    ids = set(scored_ids)
    scored_cost = sum(
        float(record.get("cost_usd") or 0.0) for record in records if record.get("id") in ids
    )
    return {
        "scored_cost_usd": round(scored_cost, 6),
        "cost_per_correct_usd": cost_per_correct(scored_cost, n_correct),
    }
