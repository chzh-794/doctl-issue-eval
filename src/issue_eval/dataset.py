"""Dataset loading.

`issues.jsonl` is the full corpus. `gold.jsonl` is the hand-labeled subset keyed by
issue number. They are joined at load time so the same corpus drives both the scored
view (the labeled subset) and the unscored view (everything).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import GOLD_PATH, ISSUES_PATH


@dataclass
class Sample:
    id: str
    input: str  # the text shown to the model (title + body)
    target: str | None = None  # gold label if this issue is in the eval corpus, else None
    metadata: dict = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.target is not None


def _issue_to_input(row: dict) -> str:
    title = (row.get("title") or "").strip()
    body = (row.get("body") or "").strip()
    return f"Title: {title}\n\nBody:\n{body}".strip()


def load_gold(path: Path = GOLD_PATH) -> dict[str, str]:
    """id -> gold label. Empty dict if the gold set hasn't been built yet."""
    if not path.exists():
        return {}
    gold: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        gold[str(r["number"] if "number" in r else r["id"])] = r["target"]
    return gold


def load_samples(issues_path: Path = ISSUES_PATH, gold_path: Path = GOLD_PATH) -> list[Sample]:
    gold = load_gold(gold_path)
    samples: list[Sample] = []
    for line in issues_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = str(row["number"])
        samples.append(
            Sample(
                id=sid,
                input=_issue_to_input(row),
                target=gold.get(sid),
                metadata={
                    "url": row.get("html_url"),
                    "state": row.get("state"),
                    "raw_labels": row.get("labels", []),
                },
            )
        )
    return samples
