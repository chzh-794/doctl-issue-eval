"""Command-line entrypoints: ingest | run | score.

issue-eval ingest
issue-eval run  --model openai-gpt-oss-20b [--concurrency 8] [--limit 20]
issue-eval score --run runs/<file>.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json

from .config import ModelConfig, RunConfig, Scope
from .dataset import load_gold, load_samples
from .ingest import ingest
from .metrics import load_run, operational_metrics, predictions
from .runner import run_model
from .scorer import score_against_gold


def _cmd_ingest(_: argparse.Namespace) -> None:
    ingest()


def _cmd_run(args: argparse.Namespace) -> None:
    samples = load_samples()
    cfg = RunConfig()
    if args.concurrency:
        cfg.concurrency = args.concurrency
    if args.gold:
        samples = [s for s in samples if s.scored][
            : args.gold
        ]  # only gold-labeled issues, so results are scorable
        cfg.scope = Scope.GOLD_SUBSET
    if args.limit:
        cfg.limit = args.limit
        cfg.scope = Scope.SANITY  # an explicit cap is a debug run, regardless of what it hits
    if args.mock:
        cfg.mock = True
    if not cfg.mock and not cfg.api_key:
        raise SystemExit("DO_INFERENCE_KEY is not set (see .env.example), or pass --mock.")
    mc = ModelConfig(slug=args.model)
    out = asyncio.run(run_model(samples, mc, cfg))
    print(f"wrote {out}")


def _cmd_score(args: argparse.Namespace) -> None:
    from pathlib import Path

    records, meta = load_run(Path(args.run))
    ops = operational_metrics(records, meta)
    gold = load_gold()
    result = {"operational": ops}
    if gold:
        acc = score_against_gold(predictions(records), gold)
        result["scored"] = acc
    print(json.dumps(result, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(prog="issue-eval")
    sub = p.add_subparsers(required=True)

    sub.add_parser("ingest", help="pull doctl issues into data/issues.jsonl").set_defaults(
        func=_cmd_ingest
    )

    r = sub.add_parser("run", help="classify the corpus with one model")
    r.add_argument("--model", required=True)
    r.add_argument("--concurrency", type=int)
    r.add_argument("--limit", type=int)
    r.add_argument(
        "--gold",
        type=int,
        help="run only the first N gold-labeled issues (so results are scorable)",
    )
    r.add_argument(
        "--mock", action="store_true", help="use the offline mock provider (no API, no cost)"
    )
    r.set_defaults(func=_cmd_run)

    s = sub.add_parser("score", help="score a run's records + operational metrics")
    s.add_argument("--run", required=True)
    s.set_defaults(func=_cmd_score)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
