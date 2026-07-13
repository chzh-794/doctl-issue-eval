"""Runner: classify the full corpus with one model, bounded and rate-limited, crash-safe.

Two throttles: a concurrency semaphore (how many in flight) and a client-side rate limiter
(requests per minute, matched to the account tier — usually the real ceiling). Transient
failures (rate_limit, timeout) are retried with exponential backoff up to a cap; the terminal
outcome is recorded by type with a short detail message. Results append to
runs/<model>_<run_id>.jsonl as they complete; a per-run log records progress and errors.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

from .config import PIPELINE_VERSION, PRICE_PER_MTOK, RUNS_DIR, ModelConfig, RunConfig
from .dataset import Sample
from .prompt import PROMPT_VERSION
from .solver import CallResult, classify_one

# Transient failures worth retrying with backoff. 4xx client errors are terminal (retrying
# a bad request won't help); param-rejection 400s are handled in the solver by dropping optionals.
RETRYABLE = {"rate_limit", "timeout", "connection", "server_error"}
log = logging.getLogger("issue_eval")


class _RateLimiter:
    """Spaces request starts by 60/rpm seconds. rpm<=0 disables limiting (e.g. mock)."""

    def __init__(self, rpm: int):
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self._interval
        if wait:
            await asyncio.sleep(wait)


def _setup_logging(log_path: Path, level: str) -> logging.Handler:
    """Log to a per-run file and to the console. Returns the file handler so it can be closed."""
    log.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in log.handlers
    ):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        log.addHandler(sh)
    return fh


def _make_client(cfg: RunConfig):
    if cfg.mock:
        from .mock_provider import MockAsyncOpenAI

        return MockAsyncOpenAI()
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.request_timeout_s)


def _new_run_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.urandom(2).hex()}"


async def run_model(
    samples: list[Sample], mc: ModelConfig, cfg: RunConfig, out_dir: Path = RUNS_DIR
) -> Path:
    # Refuse to run a model we can't price — otherwise its cost silently reads $0 and it would look
    # artificially cheapest. Mock runs use fake slugs, so the check is skipped there.
    if not cfg.mock and mc.slug not in PRICE_PER_MTOK:
        raise SystemExit(
            f"No price entry for '{mc.slug}' in config.PRICE_PER_MTOK — add it before running "
            "so cost stays traceable."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = _new_run_id()
    out_path = out_dir / f"{mc.slug.replace('/', '_')}_{run_id}.jsonl"
    fh = _setup_logging(out_path.with_suffix(".log"), cfg.log_level)
    client = _make_client(cfg)
    sem = asyncio.Semaphore(cfg.concurrency)
    limiter = _RateLimiter(0 if cfg.mock else cfg.rpm)
    write_lock = asyncio.Lock()
    if cfg.limit:
        samples = samples[: cfg.limit]
    intended_n = len(
        samples
    )  # what we meant to run; completed_n (below) may be less if interrupted

    log.info(
        "run %s | model=%s scope=%s n=%d concurrency=%d rpm=%s mock=%s prompt=%s",
        run_id,
        mc.slug,
        cfg.scope,
        intended_n,
        cfg.concurrency,
        ("-" if cfg.mock else cfg.rpm),
        cfg.mock,
        PROMPT_VERSION,
    )
    done = 0
    results: list[CallResult] = []  # completed calls, accumulated so a partial run still has data

    async def worker(s: Sample) -> CallResult:
        nonlocal done
        async with sem:
            res = None
            for attempt in range(cfg.max_retries + 1):
                await limiter.acquire()
                res = await classify_one(client, run_id, s.id, s.input, mc)
                if res.error_type not in RETRYABLE or attempt == cfg.max_retries:
                    break
                backoff = min(8.0, 0.5 * 2**attempt)
                log.warning(
                    "#%s %s (attempt %d/%d) — retry in %.1fs: %s",
                    s.id,
                    res.error_type,
                    attempt + 1,
                    cfg.max_retries,
                    backoff,
                    res.error_detail,
                )
                await asyncio.sleep(backoff)
            if res.error_type:
                log.error("#%s FAILED (%s): %s", s.id, res.error_type, res.error_detail)
            else:
                log.debug(
                    "#%s -> %s  (%.0fms, %d+%d tok, conf=%s)",
                    s.id,
                    res.predicted_label,
                    res.latency_ms,
                    res.prompt_tokens,
                    res.completion_tokens,
                    res.confidence,
                )
            async with write_lock:
                with out_path.open("a") as f:
                    f.write(json.dumps(res.to_json()) + "\n")
                results.append(res)
            done += 1
            if done % 50 == 0:
                log.info("progress %d/%d", done, len(samples))
            return res

    wall_start = time.perf_counter()
    try:
        await asyncio.gather(*(worker(s) for s in samples))
    finally:
        # Always write meta — even if the run was interrupted or a worker raised — so every
        # run file on disk carries its pipeline version and stats. `results` holds whatever
        # completed; `n` reflects that honestly rather than the intended sample count.
        wall_s = time.perf_counter() - wall_start
        errors = Counter(r.error_type for r in results if r.error_type)
        total_cost = round(sum(r.cost_usd for r in results), 6)
        log.info(
            "done %s | %d calls in %.1fs | errors=%s | cost=$%.4f",
            run_id,
            len(results),
            wall_s,
            dict(errors) or "none",
            total_cost,
        )
        if errors:
            log.warning("error breakdown: %s", dict(errors))

        meta = {
            "run_id": run_id,
            "model": mc.slug,
            "pipeline_version": PIPELINE_VERSION,
            "prompt_version": PROMPT_VERSION,
            "max_tokens": mc.max_tokens,
            "scope": str(cfg.scope),
            "intended_n": intended_n,
            "completed_n": len(results),
            "concurrency": cfg.concurrency,
            "rpm": None if cfg.mock else cfg.rpm,
            "mock": cfg.mock,
            "wall_clock_s": round(wall_s, 3),
            "total_cost_usd": total_cost,
            "errors_by_type": dict(errors),
            "timestamp": run_id,
        }
        out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
        log.removeHandler(fh)
        fh.close()
    return out_path
