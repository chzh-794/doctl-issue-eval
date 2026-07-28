# doctl Issue Classification — Model Evaluation

A customer classifies GitHub issues at high volume against a frontier model and suspects they are
overpaying. This evaluates the open-weight models on **DigitalOcean Serverless Inference** on that
exact workload — labeling `doctl` issues into six categories — and recommends what to run in
production, measured on **accuracy, cost, and latency**. `doctl` is the proving ground; the
methodology and recommendation carry to the rest of the customer's classification workload.

The application *is* the eval harness: the same code that produces the numbers below is what runs.

**Live app:** https://doctl-issue-eval-nmi6p.ondigitalocean.app _(DigitalOcean App Platform)_
**Design decisions & methodology depth:** [`DESIGN.md`](./DESIGN.md)

---

## Recommendation

**Run `gemma-4-31B-it` as the default, with `mistral-3-14B` as the low-latency alternative.** Both are
small, non-reasoning, open-weight models — the headline finding, confirmed across the field, is that this
triage task does **not** need a large or a reasoning model. The top of the table is a **31B**: the larger
models don't beat it, and the reasoning models — though competitively accurate — are an order of
magnitude too slow for high-volume triage.

| Recommended | macro-F1 | accuracy | cost / 1k correct | p95 latency | why |
|---|---|---|---|---|---|
| **`gemma-4-31B-it`** (default) | **0.89** | **0.89** | **$0.16** | 2.1 s | best quality *and* near-cheapest; zero errors |
| **`mistral-3-14B`** (low-latency) | 0.86 | 0.88 | $0.17 | **0.97 s** | ~as accurate, **~2× faster** p95, cheapest at its tier — for latency-sensitive slices |

A genuine **quality-vs-latency** tradeoff, not a minor variant: gemma-4 is the most accurate; mistral is
~2× faster at a 3-point quality cost. Against a frontier model, either is a tiny fraction of the cost at
accuracy more than adequate for triage.

---

## What we evaluated

We swept the eligible field — every open-weight, non-preview, Serverless-hosted text model on
DigitalOcean (**11 candidates**, including `deepseek-r1` as a reasoning-class representative) — and let
measured results pick the two, rather than pre-narrowing by assumption. Full standings (scored vs the
138-issue gold set; cost/1k✓ = cost of those scored calls ÷ correct predictions × 1,000):

| model | mF1 | acc | $/1k✓ | p50 ms | p95 ms | err% |
|---|---|---|---|---|---|---|
| **gemma-4-31B-it** | **0.89** | 0.89 | 0.16 | 608 | 2081 | 0.0 |
| **mistral-3-14B** | 0.86 | 0.88 | 0.17 | 446 | 974 | 0.0 |
| deepseek-r1-distill-70b · reasoning | 0.84 | 0.88 | 1.15 | 23954 | 77151 | 1.5 |
| alibaba-qwen3-32b · thinking | 0.83 | 0.86 | 0.47 | 21856 | 76468 | 0.0 |
| deepseek-v4-pro | 0.81 | 0.86 | 1.14 | 627 | 1730 | 0.0 |
| openai-gpt-oss-20b | 0.81 | 0.84 | 0.14 | 1432 | 5489 | 0.0 |
| llama-4-maverick | 0.81 | 0.86 | 0.20 | 515 | **838** | 0.0 |
| deepseek-4-flash | 0.80 | 0.86 | **0.09** | 1911 | 9059 | 0.0 |
| llama3.3-70b-instruct | 0.80 | 0.86 | 0.54 | 1137 | 1980 | 0.0 |
| deepseek-3.2 | 0.80 | 0.85 | 0.36 | 629 | 2455 | 0.0 |
| openai-gpt-oss-120b | 0.77 | 0.83 | 0.17 | 4216 | 9973 | 0.0 |

*Latency at the run's concurrency; live numbers computed in the app. Total sweep cost: **$1.93**.*

**Set aside / excluded, with reasons** ([`DESIGN.md` §2](./DESIGN.md)): the four **largest
reasoning/thinking models** (`nemotron-3-ultra-550b`, `kimi-k2.5`/`k2.6`, `qwen3.5-397b`, 550B–1T) — at
70B, `deepseek-r1` already medians ~24 s/call, so larger reasoning models can only be slower; set aside
on **latency**. The **catalog reasoning class** (GLM, MiMo) on the same basis; **task-mismatched** (code,
vision, multimodal); **commercial / closed-weight** (Anthropic, proprietary OpenAI — credits don't
cover, and the brief scopes to open-weight); and **preview** models (a customer can't deploy them).

---

## What the evaluation showed

- **`gemma-4-31B-it` wins outright** — top macro-F1 (0.89) and accuracy (0.89), near-lowest cost per
  correct, ~2 s p95, zero errors. `mistral-3-14B` is a close second and **~2× faster** (0.97 s p95) at a
  3-point quality cost — hence the two-model recommendation. Both are small non-reasoning models.
- **Bigger is not better.** The largest model in the field, `deepseek-v4-pro`, scores 0.81 — *below* a
  31B — at ~7× the cost per correct; `llama3.3-70b` and `gpt-oss-120b` likewise cost more or run slower
  without beating a 14–31B model. Scale bought nothing on 6-way triage.
- **Reasoning models are competitively accurate, but disqualified on latency.** Given a full output
  budget, `deepseek-r1` (0.84) and `qwen3-32b` (0.83) land right behind the leaders on quality — but
  they median **~22–24 s/call with p95 ~77 s** (vs. <1–2 s for the recommended pair), 20–80× the latency
  a single-label answer needs. The slowness is **structural** — a reasoning model spends tokens
  *thinking* before the label — so we reject the class on latency rather than benchmarking more of it
  (GLM, MiMo). `qwen3-32b` and the `gpt-oss` models are catalog-labeled *non-reasoning*, yet generate
  hundreds-to-thousands of hidden completion tokens here (qwen3-32b's ~22 s median the extreme, gpt-oss
  milder) — catalog metadata doesn't fully predict runtime behavior, so the app reports measured cost,
  latency, and token usage per model rather than trusting labels.
- **`deepseek-r1` also has a format-compliance failure**: on ~1.5% of calls it emits chain-of-thought
  prose instead of a bare label (e.g. `"\n\nThe user is asking..."`), which the strict parser correctly
  counts as a miss. Following the output contract is part of the task; a model that can't is a
  production risk. (Visible in the app's failure inspector as raw output.)
- **The `other` class is hard for everyone** — a rare (n=7), catch-all category; per-class F1 is low
  across the board and reported as directional with support shown, not as a precise number.

---

## Methodology (brief — full detail in [`DESIGN.md`](./DESIGN.md))

- **Corpus.** ~532 `doctl` issues (open + closed) pulled once into a stable snapshot, so runs are
  reproducible. Ingestion is deliberately thin.
- **Ground truth.** A 138-issue **stratified** gold set (a per-class floor so rare classes are
  measurable). Each label is cross-graded by **two independent frontier models** (Claude Opus 4.8
  proposes, GPT-5.6 cross-checks); the ~83% they agreed on stand on that agreement, and a human
  adjudicated every disagreement (28 rows, 9 overrides). Every gold row stores both graders' labels
  and an `agreement` flag, so the answer key is inspectable, not asserted. Maintainer labels are used
  only to *seed* sampling — they are inconsistent and deliberately not trusted as truth.
- **Metrics.** **Macro-F1** is primary (classes are imbalanced; it weights rare classes equally).
  Reported alongside: accuracy, per-class precision/recall/F1 with support, confusion matrices, and a
  **format-compliance** rate. The headline *business* metric is **cost per correct classification**:
  cost on the gold-scored calls divided by correct gold predictions. Full-corpus cost is reported
  separately.
- **Per-issue inference.** Each issue is its own request (no batching), so cost, latency, retries, and
  fallback routing are per-call. One prompt, identical for every model, versioned.

---

## Production path (brief — [`DESIGN.md` §7](./DESIGN.md))

This proves the recommendation on one repository. To carry it to the customer's full workload:
shadow the chosen model against their current frontier model, promote on agreement, and keep a
fallback for low-confidence cases. Throughput is bounded by the inference provider's rate limit, not
by compute — scaling means a durable queue feeding rate-limit-aware, idempotent workers (autoscaled on
queue depth), not larger models. Evaluations are advisory: re-audit a sample before full cutover.

## Caveats

- Rare classes (`security`, `documentation`, `other`) have small support; their per-class numbers are
  directional. `other` (n=7) is the least reliable.
- ~110 of the 138 gold labels stand on two-model agreement, not independent human verification — a
  confidence proxy, not proof (correlated model errors could pass). Disclosed, with the fix noted in
  DESIGN.
- Latency/throughput are observed at the run's concurrency on a low-tier account (rate-limit-bound),
  framed as observed-at-concurrency, not capacity.

---

## Build & run

```bash
make install                                # uv sync  (or: pip install -e .)
cp .env.example .env                        # set DO_INFERENCE_KEY (Serverless Inference key)

make run MODEL=mistral-3-14B CONCURRENCY=8  # classify the corpus with one model -> runs/
make score RUN=runs/<file>.jsonl            # print scored + operational metrics
make ui                                     # dashboard at http://localhost:8501

make docker-build && make docker-run        # or run the container (serves the UI on :8501)
make test lint validate                     # unit tests · lint · release gate
```

The hosted dashboard reads persisted `runs/` and needs **no API key** — it never calls a model. A key
is only needed to *produce* a run via the CLI. Environment variables:

| Var | Purpose |
|---|---|
| `DO_INFERENCE_KEY` | Serverless Inference API key (required only to run the eval, not to view it) |
| `DO_INFERENCE_BASE_URL` | inference endpoint (default `https://inference.do-ai.run/v1`) |
| `CONCURRENCY` | parallel in-flight requests — change without rebuilding |
| `REQUEST_TIMEOUT_S`, `MAX_RETRIES` | per-request timeout and retry budget |
| `GITHUB_TOKEN` | optional; raises the GitHub rate limit during ingestion |

## Project structure

```
src/issue_eval/   config · ingest · dataset · prompt · solver · runner · scorer · metrics · cli
app/              streamlit_app.py — scored view, unscored view, operational metrics (reads artifacts only)
data/             issues.jsonl (corpus) · gold.jsonl (ground truth) · labeling_rubric.md
runs/             persisted per-call results + metadata (one file per model run)
scripts/          validate_release.py — release gate (only complete full_corpus runs ship)
tests/            scoring / metrics unit tests (no network)
```

Data flows one direction — **classify → score → report.** The runner is the only part that calls a
model; scoring is pure functions over saved records; the UI only reads artifacts. Re-scoring never
re-calls the API.
