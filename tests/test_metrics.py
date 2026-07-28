"""Operational-metrics + run-scope tests — the 'a sanity/interrupted run is not final evidence'
contract. Pure functions where possible; the runner test uses the offline mock (no network)."""

import asyncio
import json

import pytest

from issue_eval.config import ModelConfig, RunConfig, Scope
from issue_eval.dataset import Sample
from issue_eval.metrics import operational_metrics, scored_cost_metrics
from issue_eval.runner import run_model


def _rec(err: str | None = None) -> dict:
    return {"latency_ms": 10.0, "cost_usd": 0.0, "error_type": err}


def test_interrupted_run_counts_missing_as_incomplete_error():
    # intended 5, only 3 completed -> the 2 never-attempted issues are a coverage failure
    ops = operational_metrics([_rec(), _rec(), _rec()], {"intended_n": 5, "wall_clock_s": 1.0})
    assert ops["errors_by_type"]["incomplete"] == 2
    assert ops["error_rate"] == 0.4  # (0 failed + 2 missing) / 5 intended


def test_complete_run_has_no_incomplete_bucket():
    ops = operational_metrics([_rec(), _rec(), _rec()], {"intended_n": 3})
    assert "incomplete" not in ops["errors_by_type"]
    assert ops["error_rate"] == 0.0


def test_missing_and_failed_both_count():
    # 1 real failure completed + 1 ok, intended 4 -> 1 failed + 2 missing over 4
    ops = operational_metrics([_rec("timeout"), _rec()], {"intended_n": 4})
    assert ops["errors_by_type"] == {"timeout": 1, "incomplete": 2}
    assert ops["error_rate"] == 0.75


def test_legacy_meta_without_intended_n_is_unchanged():
    # runs from before scope metadata: fall back to n, so no phantom 'incomplete'
    ops = operational_metrics([_rec("timeout"), _rec()], {})
    assert "incomplete" not in ops["errors_by_type"]
    assert ops["error_rate"] == 0.5  # 1 failed / 2 completed


def test_scored_cost_metrics_exclude_unscored_calls():
    records = [
        {"id": "gold-correct", "cost_usd": 0.02},
        {"id": "gold-wrong", "cost_usd": 0.01},
        {"id": "unscored", "cost_usd": 0.97},
    ]

    cost = scored_cost_metrics(records, {"gold-correct", "gold-wrong"}, n_correct=1)

    assert cost["scored_cost_usd"] == pytest.approx(0.03)
    assert cost["cost_per_correct_usd"] == pytest.approx(0.03)


def test_runner_stamps_scope_and_counts(tmp_path):
    samples = [Sample(id=str(i), input=f"issue {i}") for i in range(4)]
    out = asyncio.run(
        run_model(
            samples,
            ModelConfig(slug="mistral-3-14B"),
            RunConfig(mock=True, scope=Scope.SANITY),
            out_dir=tmp_path,
        )
    )
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["scope"] == "sanity"  # enum serialized to a plain string
    assert meta["intended_n"] == 4
    assert meta["completed_n"] == 4
    assert meta["pipeline_version"] and meta["prompt_version"]
