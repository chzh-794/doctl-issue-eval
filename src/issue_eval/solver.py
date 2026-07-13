"""Classify one issue with one model, returning a single CallResult record.

One API call per issue (no batching), so every classification has its own cost, latency,
and failure that can be retried or routed independently. Cost, latency, and error_type are
recorded at the call site even when the call fails, so error-rate-by-type and latency stats
include failures rather than silently dropping them.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    RateLimitError,
)

from .config import LABELS, ModelConfig, cost_usd
from .prompt import build_messages

_LABELSET = set(LABELS)


@dataclass
class CallResult:
    id: str
    run_id: str
    model: str
    predicted_label: str | None
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    confidence: float | None  # best-effort, from logprobs; None if unavailable
    error_type: str | None  # "rate_limit"|"timeout"|"parse_error"|"api_error"|None
    error_detail: str | None  # short exception/parse message, for debugging
    timestamp: str

    def to_json(self) -> dict:
        return asdict(self)


def parse_label(text: str) -> str | None:
    """Strict parse: normalize formatting noise, accept an exact single label.

    We do NOT scrape a label out of prose (a reply like "it's not a bug, it's documentation"
    would fool a keyword scan) and we do NOT remap synonyms. A reply that isn't essentially
    one valid label returns None -> counted as a parse failure upstream.
    """
    t = (text or "").strip()
    # If the model returned JSON (e.g. from a structured-output probe), read .label.
    if t.startswith("{"):
        try:
            obj = json.loads(t)
            if isinstance(obj, dict) and "label" in obj:
                t = str(obj["label"])
        except Exception:  # noqa: BLE001 - malformed JSON falls through to text handling
            pass
    # Normalize: strip code fences / quotes / trailing punctuation, lowercase.
    t = t.strip().strip("`").strip().strip('"').strip("'").strip().rstrip(".!,:;").strip().lower()
    if t in _LABELSET:
        return t
    # Accept only if the entire reply is a single word that is a label (not a sentence).
    tokens = [w for w in re.split(r"[^a-z]+", t) if w]
    if len(tokens) == 1 and tokens[0] in _LABELSET:
        return tokens[0]
    return None


def _confidence(resp) -> float | None:
    """Best-effort confidence from token logprobs. Any absence/shape mismatch -> None."""
    try:
        content = resp.choices[0].logprobs.content
        if not content:
            return None
        avg = sum(tok.logprob for tok in content) / len(content)
        return round(math.exp(avg), 4)
    except Exception:  # noqa: BLE001 - logprobs optional; never fail a classification over it
        return None


async def classify_one(
    client,
    run_id: str,
    sample_id: str,
    issue_text: str,
    mc: ModelConfig,
    want_logprobs: bool = True,
) -> CallResult:
    t0 = time.perf_counter()
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    raw, ptok, ctok, err, label, conf, detail = "", 0, 0, None, None, None, None

    async def _create(full: bool):
        # `full` sends the optional params (temperature, seed, logprobs) that some newer
        # models reject; the fallback drops them so a rejected optional never fails a call.
        kw = dict(model=mc.slug, messages=build_messages(issue_text), max_tokens=mc.max_tokens)
        if full:
            kw["temperature"] = mc.temperature
            kw["seed"] = mc.seed
            if want_logprobs:
                kw["logprobs"] = True
        return await client.chat.completions.create(**kw)

    try:
        try:
            resp = await _create(True)
        except (
            BadRequestError
        ):  # a param the model rejects (e.g. temperature) → drop optionals, retry once
            resp = await _create(False)
        raw = resp.choices[0].message.content or ""
        usage = resp.usage
        ptok = getattr(usage, "prompt_tokens", 0) or 0
        ctok = getattr(usage, "completion_tokens", 0) or 0
        conf = _confidence(resp)
        label = parse_label(raw)
        if label is None:
            err, detail = "parse_error", f"unparseable output: {raw[:80]!r}"
    # --- transient → retryable by the runner ---
    except RateLimitError as e:
        err, detail = "rate_limit", str(e)[:200]
    except APITimeoutError as e:  # subclass of APIConnectionError — catch first
        err, detail = "timeout", str(e)[:200]
    except APIConnectionError as e:
        err, detail = "connection", str(e)[:200]
    except APIStatusError as e:
        # 5xx = server hiccup (retry); 4xx = our request is wrong (don't retry)
        err = "server_error" if (e.status_code or 0) >= 500 else "client_error"
        detail = str(e)[:200]
    except Exception as e:  # noqa: BLE001 - unknown, recorded not raised
        err, detail = "api_error", str(e)[:200]

    return CallResult(
        id=sample_id,
        run_id=run_id,
        model=mc.slug,
        predicted_label=label,
        raw_output=raw,
        prompt_tokens=ptok,
        completion_tokens=ctok,
        cost_usd=cost_usd(mc.slug, ptok, ctok),
        latency_ms=(time.perf_counter() - t0) * 1000,
        confidence=conf,
        error_type=err,
        error_detail=detail,
        timestamp=ts,
    )
