"""Pull doctl issues (excluding PRs) into a stable snapshot.

- Uses the GitHub Search API with `is:issue`, which excludes pull requests natively; the
  plain issues endpoint interleaves PRs (~80% of items on some pages).
- Writes a snapshot JSONL keyed by issue number. Issues are created, closed, and relabeled
  over time, so the eval always reads this snapshot rather than the live API — runs stay
  reproducible and we avoid rate limits.
- Keeps only the fields the eval needs, plus the raw maintainer labels for cross-checking
  (they are not used directly as ground truth).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .config import ISSUES_PATH

REPO = "digitalocean/doctl"


def _gh_get(url: str) -> dict:
    token = os.environ.get("GITHUB_TOKEN")
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "doctl-eval-ingest",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def _fetch_all() -> list[dict]:
    items: list[dict] = []
    page = 1
    while True:
        q = urllib.parse.quote(f"repo:{REPO} is:issue")
        url = f"https://api.github.com/search/issues?q={q}&per_page=100&page={page}"
        data = _gh_get(url)
        batch = data.get("items", [])
        total = data.get("total_count", 0)
        items.extend(batch)
        print(f"page {page}: +{len(batch)} (have {len(items)}/{total})", file=sys.stderr)
        if len(items) >= total or not batch:
            break
        page += 1
        time.sleep(3)  # search API unauth ~10/min; be gentle
    return items


def _normalize(it: dict) -> dict:
    return {
        "number": it["number"],
        "title": it["title"] or "",
        "body": (it.get("body") or "").replace("\r", ""),
        "state": it["state"],
        "labels": [lab["name"] for lab in it.get("labels", [])],
        "created_at": it["created_at"],
        "closed_at": it.get("closed_at"),
        "html_url": it["html_url"],
        "user": (it.get("user") or {}).get("login"),
        "comments": it.get("comments", 0),
    }


def ingest(out_path: Path = ISSUES_PATH) -> int:
    raw = _fetch_all()
    issues = [_normalize(i) for i in raw if "pull_request" not in i]
    issues.sort(key=lambda x: x["number"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for i in issues:
            f.write(json.dumps(i) + "\n")
    print(f"WROTE {out_path}: {len(issues)} issues", file=sys.stderr)
    return len(issues)
