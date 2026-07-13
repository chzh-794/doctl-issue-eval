"""Central config: the label schema, model price table, and run/model settings.

Everything tunable at runtime is here or an env var. No magic elsewhere.
"""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

# --- The customer's schema. Single-label, closed set. Order is fixed so confusion
# matrices and reports are stable across runs. ---
LABELS: list[str] = ["bug", "enhancement", "question", "documentation", "security", "other"]


class Scope(StrEnum):
    """What a run covers — a closed set, so a run's coverage is never ambiguous."""

    FULL_CORPUS = "full_corpus"  # every issue — the real / graded run
    GOLD_SUBSET = "gold_subset"  # only gold-labeled issues (--gold N): fully scorable, cheaper
    SANITY = "sanity"  # a small capped run (--limit N): pipeline debugging


# Bump when anything that affects results changes (prompt, parser, schema, scoring). Stamped
# on every run so results are never compared across pipeline versions unknowingly.
PIPELINE_VERSION = "v1"

# --- Per-model price, USD per 1M tokens (input, output). Transcribed from the DigitalOcean
# Serverless Inference pricing page; slugs checked against the live `GET /v1/models` list. A model
# with no entry here is refused at run start (see runner), so its cost is never silently $0. ---
PRICE_PER_MTOK: dict[str, tuple[float, float]] = {
    "openai-gpt-oss-20b": (0.05, 0.45),
    "mistral-3-14B": (0.20, 0.20),
    "alibaba-qwen3-32b": (0.25, 0.55),
    "llama3.3-70b-instruct": (0.65, 0.65),
    "openai-gpt-oss-120b": (0.10, 0.70),
    "deepseek-r1-distill-llama-70b": (0.99, 0.99),
    "gemma-4-31B-it": (0.18, 0.50),
    "llama-4-maverick": (0.25, 0.87),
    "deepseek-4-flash": (0.112, 0.224),
    "deepseek-3.2": (0.425, 1.36),
    "deepseek-v4-pro": (1.392, 2.784),
}

# The evaluated field: every eligible open-weight Serverless text model.
DEFAULT_CANDIDATES: list[str] = list(PRICE_PER_MTOK)

# When recommending a default model, candidates within this macro-F1 band of the best are treated as
# quality-tied, and the cheapest among them is picked. A practical tolerance for choosing on cost when
# accuracy is effectively level — not a statistical significance threshold.
RECOMMENDATION_F1_TOLERANCE = 0.05

DATA_DIR = Path(os.getenv("ISSUE_EVAL_ROOT", Path.cwd())) / "data"
RUNS_DIR = Path(os.getenv("ISSUE_EVAL_ROOT", Path.cwd())) / "runs"
ISSUES_PATH = DATA_DIR / "issues.jsonl"
GOLD_PATH = DATA_DIR / "gold.jsonl"


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Traceable cost: tokens x per-token rate. Unpriced models are refused before a run starts
    (see runner), so the 0.0 fallback here is only a safety net."""
    inp, out = PRICE_PER_MTOK.get(model, (0.0, 0.0))
    return prompt_tokens / 1_000_000 * inp + completion_tokens / 1_000_000 * out


class ModelConfig(BaseModel):
    """One candidate model on the OpenAI-compatible Serverless Inference endpoint."""

    slug: str
    temperature: float = 0.0
    seed: int = 7
    # 4096-token output budget — the production output cap. Generous for a single-label answer, and
    # ≤ every candidate's ceiling (so no API error). Plain instruct models emit only a few tokens, so the
    # budget costs nothing extra; models that *breach* it (empty/truncated output) are the expensive
    # reasoning models, ruled out on cost/latency.
    max_tokens: int = 4096


class RunConfig(BaseModel):
    """One evaluation run over the corpus with one model."""

    base_url: str = Field(
        default_factory=lambda: os.getenv("DO_INFERENCE_BASE_URL", "https://inference.do-ai.run/v1")
    )
    api_key: str = Field(default_factory=lambda: os.getenv("DO_INFERENCE_KEY", ""))
    # Parallel in-flight requests. The account rate limit (rpm) is usually the real
    # ceiling, so the default is low; raise it on higher tiers.
    concurrency: int = Field(default_factory=lambda: int(os.getenv("CONCURRENCY", "4")))
    # Client-side rate limit, requests per minute, matched to the account tier.
    rpm: int = Field(default_factory=lambda: int(os.getenv("RPM", "110")))
    request_timeout_s: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_S", "30"))
    )
    max_retries: int = Field(default_factory=lambda: int(os.getenv("MAX_RETRIES", "4")))
    limit: int | None = None  # cap number of issues (for sanity/debug runs)
    # What this run covers, so a sanity run is never mistaken for a graded one (see Scope).
    scope: Scope = Scope.FULL_CORPUS
    mock: bool = Field(default_factory=lambda: os.getenv("MOCK", "") not in ("", "0", "false"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
