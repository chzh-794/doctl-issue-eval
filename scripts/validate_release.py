"""Release gate: refuse to package unless runs/ holds only final, complete full_corpus runs.

Usage:  make validate   (or: uv run python scripts/validate_release.py)

Prints each check and exits non-zero if any fail, so debug/sanity artifacts can't slip into the
deliverable image or zip. Run it right before `docker build` and before zipping.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from issue_eval.config import DEFAULT_CANDIDATES  # noqa: E402


def main() -> int:
    problems: list[str] = []
    n_corpus = sum(
        1 for line in (ROOT / "data/issues.jsonl").read_text().splitlines() if line.strip()
    )
    print(f"corpus: {n_corpus} issues\n--- runs ---")

    models: list[str] = []
    versions: set[tuple] = set()
    for j in sorted((ROOT / "runs").glob("*.jsonl")):
        meta = j.with_suffix(".meta.json")
        if not meta.exists():
            problems.append(f"{j.name}: missing .meta.json")
            continue
        m = json.loads(meta.read_text())
        model = m.get("model", j.stem)
        models.append(model)
        versions.add((m.get("pipeline_version"), m.get("prompt_version")))
        scope, done, want = m.get("scope"), m.get("completed_n"), m.get("intended_n")
        if scope != "full_corpus":
            problems.append(f"{model}: scope={scope} (debug artifact — expected full_corpus)")
        elif done != want:
            problems.append(f"{model}: incomplete run {done}/{want}")
        elif want != n_corpus:
            problems.append(f"{model}: intended_n={want} != corpus {n_corpus}")
        else:
            print(
                f"  ok  {model}: full_corpus {done}/{n_corpus}  errors={m.get('errors_by_type') or 'none'}"
            )

    if not models:
        problems.append("runs/ is empty")
    if len(versions) > 1:
        problems.append(f"mixed pipeline/prompt versions: {sorted(versions)}")
    missing = [c for c in DEFAULT_CANDIDATES if c not in models]
    if missing:
        problems.append(f"missing full_corpus run(s) for: {missing}")
    if (ROOT / ".env").exists():
        problems.append(".env present in repo root — must not ship")

    print("\n--- result ---")
    if problems:
        for p in problems:
            print(f"  FAIL  {p}")
        print(f"\n{len(problems)} problem(s) — NOT ready to package.")
        return 1
    print(
        f"{len(models)} complete full_corpus runs, single version, all candidates present "
        "— ready to package."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
