# Design Decisions
---

## 1. Ground truth

**Context.**
The corpus is 532 `doctl` issues (425 closed, 107 open); 192 have no label and 32 carry only
process/metadata tags. Accuracy can only be measured against trusted "correct" labels, but the
existing maintainer labels are unusable as-is: they are inconsistent (applied by different people
over years), they are not the target schema (`suggestion`≈enhancement, `security vulnerability`≈
security, plus non-category tags like `snap`/`good first issue`), and two of the six target classes —
`documentation` and `other` — barely appear in them at all (~3 and ~1 respectively).

**Options considered (how to produce the answer key).**
- *A. Maintainer labels as truth.* Rejected: inconsistent, not the schema, and `documentation`/`other`
  effectively absent.
- *B. A candidate model labels as truth.* Rejected as circular: the cost-constrained candidates are
  open-weight, so grading a candidate against a peer model's labels rewards "agreeing with the
  labeler," not being correct — and there is no human backstop.
- *C. Pure hand-labeling, unassisted.* Trustworthy but impractical for coverage: finding the scarce
  `documentation`/`other` examples would mean a human reading the whole 532-issue pool.
- *D. Agreement-gated labeling — two frontier models cross-grade a stratified candidate set; a human
  adjudicates only the gaps (the disagreements), and the rest stand on model agreement.*
  Chosen: it puts human effort where truth is actually contested, without pretending to hand-label
  everything (which the brief explicitly does not ask for).

**Decision.**
Build a **stratified candidate set** and label it by **two-model cross-grading with human audit of the
gaps** (rubric: `data/labeling_rubric.md`). The human is the arbiter *on the gaps*; elsewhere agreement
between two independent models is the confidence signal.
- **Stratified, bottom-up sizing.** Candidates are chosen per class (not a fraction of the total),
  seeding common classes from clean maintainer-label mappings and mining the scarce classes
  (`documentation`, `other`) by keyword + model. Skipping the rest costs little — they are
  overwhelmingly bug/enhancement, already well-measured, and still appear in the unscored view.
- **Availability caps.** `security` (~26) and `other` (~5) are all that exist in the repo, so they
  can't hit the floor; their metrics are reported as directional with support shown (see §3).
- **Grading.** One frontier model (Claude Opus 4.8) proposes; a second, independent frontier model (gpt-5.6-sol-ultra) cross-grades. Where
  they agree → the label stands. Where they disagree → a human makes
  the final call. This is decoupled from the production constraint (the graders are one-time/offline,
  not the cheap open-weight models being recommended), and it is *not* circular because the human,
  not a model, decides the contested cases.
- **Provenance per row** so the answer key is auditable and the override rate is measurable:
  ```json
  {"number": 1527, "proposed_label": "bug", "proposed_by": "claude-opus-4-8@2026-01",
   "cross_graded_by": "gpt-5.6-sol-ultra", "target": "documentation", "adjudicated_by": "chen", "adjudicated_at": "..."}
  ```
  Rows not audited carry `adjudicated_by: "two-model-agreement"`.
- **Result (live numbers are computed/shown in the app, not hardcoded here):** a 138-row gold set;
  two-model agreement (Opus vs gpt-5.6-sol) **115/138 (~83%)** — an inter-annotator-agreement
  signal; **28 rows human-adjudicated** (12 initial gaps + 16 surfaced by an independent second-grader
  re-validation); **9 human overrides** of the model proposal. Each row stores both graders' labels
  (`proposed_label`, `cross_grade_label`) and an `agreement` flag, so the answer key is inspectable,
  not asserted.

**Consequences / limitations.**
- **The agreement set is not human-verified.** ~110 rows stand on two models agreeing. Agreement is a
  *confidence proxy, not proof* — two models can share a blind spot (correlated errors), so a
  systematically-wrong-but-agreed label would pass. This is a deliberate cost/coverage tradeoff, and
  the fix is stated below.
- **Single human adjudicator on the gaps → interpretation bias.** Reduced and exposed (written rubric,
  provenance, both graders' labels per row), not eliminated.
- **Production fix for both:** sample-audit the agreement set by hand, and add a second *human*
  annotator with inter-annotator agreement (Cohen's kappa); at scale, a labeling fleet with
  disagreement adjudication.
- **Small rare-class support.** `security`/`other`/`documentation` scores are directional; report with
  support counts.
- **Stratified ≠ production distribution.** Overall accuracy on the balanced set isn't
  production-representative; estimate a realistic figure by reweighting per-class results by real
  prevalence. (Metric choice: §3.)

---

## 2. Model selection

**Context.** The credits cover only DigitalOcean-hosted open-weight models, so the comparison is
scoped to those (no direct frontier-model benchmark). The two recommended models must be a *meaningful*
tradeoff (size / cost / reasoning), not minor variants — and chosen from a broader field.

**Decision.** Evaluate the **full eligible field** and let measured results choose the two — we do
**not** pre-narrow by size or price band, because those don't determine classification quality (borne
out below: the top performer is a 31B model, ahead of ones 10–50× larger). From the ~65-model catalog,
removing non-text (embeddings, rerankers, image/audio/video) and commercial / closed-weight models
(Anthropic + proprietary OpenAI) leaves the eligible open-weight text field. We ran **11 candidates** —
every eligible open-weight, non-preview, Serverless text model *except the four largest reasoning
models* (excluded below), and including `deepseek-r1` as a reasoning-class
representative, so the class is tested, not assumed.
Slugs and Serverless availability were checked against the live `/v1/models` list; prices are
transcribed from DO's published pricing page into `config.PRICE_PER_MTOK`. Full standings are in the app / README.

**What we excluded from the eligible field, and why**:
- **Largest reasoning/thinking models** (`nemotron-3-ultra-550b`, `kimi-k2.5`, `kimi-k2.6`,
  `qwen3.5-397b-a17b`, 550B–1T) — set aside after initial runs on **latency**, below; the reasoning
  class is represented in the scored field by `deepseek-r1`.
- **Catalog reasoning class** (`glm-5`/`5.1`/`5.2`, `mimo-v2.5`/`-pro`) — excluded on the same
  **operational** basis, below.
- **Task-mismatched** — `qwen3-coder-flash` (code), `nemotron-nano-12b-v2-vl` (vision),
  `nemotron-3-nano-omni` (multimodal).
- **Preview / not production-eligible** — `arcee-trinity-large-thinking`, `minimax-m2.5`,
  `nvidia-nemotron-3-super-120b`. Excluded outright: a customer can't deploy a preview model, so it has
  no place in a *production* recommendation.

**Why `deepseek-r1` is the reasoning representative.** A reasoning/thinking model **structurally spends
extra completion budget before producing the one-of-six label**, raising latency *by construction* — for
a task that needs a single token. `deepseek-r1` (a 70B distill) is small enough to complete a full pass
at workable latency, so we **measure** the class rather than assume it: on the 4096-token budget it emits
a valid label, but at **p50/p95 latency far above the <1s a single-token label needs** (live numbers in
the app), and it sometimes leaks chain-of-thought into the output (prose instead of a label). At 70B,
`deepseek-r1` is an order of magnitude smaller than the excluded giants and **already runs far slower
than the <1s a single-token label needs**; the 550B–1T members (`nemotron-3-ultra`, `kimi-k2.5`/`k2.6`,
`qwen3.5-397b`) are larger and reason more, so they can only be slower — **set aside on that basis**,
without a separate full pass (which at that size would itself be impractically slow to produce). The same
argument extends to the untested catalog reasoning models (GLM, MiMo). We make **no accuracy claim** about
them — the ground for setting them aside is **latency**. The behavior isn't unique to `deepseek-r1`:
`qwen3-32b` and the `gpt-oss` models are catalog-labeled non-reasoning yet generated
hundreds-to-thousands of hidden completion tokens here. Catalog metadata does not fully predict runtime
behavior, so the app surfaces measured cost, latency, and token usage per model rather than relying on
labels.

---

## 3. Evaluation methodology

**Context.**
Classes are imbalanced (bug/enhancement dominate; security/documentation/other are rare). Plain
accuracy is dominated by the common classes — a model that nails bug/enhancement but misses every
security issue still scores high accuracy, hiding the expensive failure.

**Decision (metric set).** Primary quality metric is **macro-F1** (per-class F1 averaged with equal
weight) because the classes are imbalanced and the rare ones carry the costliest errors — plain
accuracy would let a model that ignores a rare class still score high. Reported alongside:
- **accuracy** (intuitive headline, on the balanced gold set),
- **per-class precision / recall / F1** with **support (n)** (small-support classes are directional),
- a **confusion-matrix heatmap** (which classes get mistaken for which — the diagonal is correct,
  off-diagonal cells are the actual→predicted errors; over/under-prediction of a class also reads off
  its precision/recall above) plus a **failure inspector** to read the actual misclassified issues,
- **format-compliance rate** (share of calls returning a valid label — an LLM instruction-following signal).

Headline *business* metric is **cost per correct classification** (see §4).

*Dropped after review:* **weighted-F1** (on a stratified gold set its weights are our sampling choices,
not meaningful) and a shown **"production accuracy"** number (it needs a real prevalence estimate over
the un-audited full corpus — presented as a *method*, not a metric). Macro-F1 already handles imbalance
without a prevalence assumption, so it stands alone as primary.

**Deliberately excluded:**
- **Micro-F1** — for single-label classification it is mathematically equal to accuracy; redundant.
- **Cohen's kappa** — measures inter-*annotator* agreement (ground-truth quality, §1), not model performance.
- **Balanced accuracy / MCC** — imbalance is already addressed by macro-F1, which additionally
  decomposes per class (actionable); MCC is a single non-decomposable score.
- **ROC-AUC / log-loss / calibration (ECE)** — require per-class probability scores; a chat model
  emits a single label with no calibrated probabilities, so they are not applicable.

**Consequences.** Macro-F1 makes rare-class failure visible (the point), but on small-support classes
it is noisy — always read with support counts (§1).

**Run scope & comparability.** Every run stamps its `scope` (a closed enum: `full_corpus` /
`gold_subset` / `sanity`) plus `intended_n` and `completed_n`, so a gold-only or sanity run is never
mistaken for a graded full-corpus run. The UI enforces comparability structurally: you select **one**
pipeline version (no cross-version mixing), and the scope column is shown so the choice of what to
compare is explicit. A crash-interrupted run doesn't silently shrink its denominator — the issues it
never attempted (`intended_n − completed_n`) are counted as an `incomplete` **error** and folded into
the error rate, so a partial run reads as the coverage failure it is rather than looking complete.

**Prompt & output.** One prompt, identical for every model (a per-model prompt would rig the
comparison), versioned. It carries the same 6 label definitions and key tie-breaks as the labeling
rubric, so models are judged by the schema we labeled with. Temperature 0 + a fixed `seed` for
reproducibility, sent when the model accepts them and dropped gracefully on models that reject those
params. The model is asked for a **single bare label**; `max_tokens` is a **4096 output budget** — a production
ceiling, not a tight cap — because reasoning/thinking models spend completion tokens before emitting the
label, and too small a budget truncates them to empty output. The budget only costs what's actually
used, and 4096 sits ≤ every candidate's output ceiling, so it never trips the API's max-output error. Completion counts split the field: the plain instruct models
emit ≤4 tokens (cap-irrelevant), while the thinking models — `deepseek-r1`, `qwen3-32b`, and the
`gpt-oss` pair — generate hundreds to ~1,900 hidden tokens before the visible one-word label, which is
what the 4096 budget is for and what their cost and latency reflect (both surfaced per-model in the app). No `stop` sequence is used (it could cut a reasoning model off
mid-thought); output is kept short and cheap by the single-label instruction plus strict parsing. The full issue
text is sent (truncation is the customer's policy, not ours); if an issue exceeds a model's context
window, that is recorded as a per-model limitation, not silently truncated.

**Output parsing.** Normalize formatting noise only (trim/lowercase/strip fences); accept an exact
match to one of the six labels. We do **not** remap synonyms or scrape a label out of prose (a reply
like "it's not a bug, it's documentation" would mislead a keyword scan). A reply that isn't a clean
valid label is a `parse` error **counted as a miss** (following the schema is part of the task), with
no reformat-retry. This is what makes the format-compliance metric honest. A per-label confidence is
read from `logprobs` when available (best-effort; absent → recorded as n/a, never fails the call).

---

## 4. Cost, latency, throughput

**Context.** The customer's motive is cost — so the operational numbers must be visible and traceable,
and the headline must fuse quality with price.

**Decision.**
- **Cost** — read `usage.prompt_tokens`/`completion_tokens` off each response (confirmed present on the
  live endpoint) × a per-model price table (`config.PRICE_PER_MTOK`, from the pricing page). Per-call and
  total are fully traceable (tokens × rate → dollars). **Headline = cost per *correct* classification**
  = `cost of gold-scored calls ÷ #correct gold predictions` — the numerator and denominator cover the
  same requests, while full-corpus total cost is reported separately. A cheap model that's often wrong
  isn't cheap. That drives the default recommendation: among models within a small macro-F1 band of the
  best
  (`config.RECOMMENDATION_F1_TOLERANCE` = 0.05 — a practical tolerance for treating quality as tied, not
  a statistical threshold), the lowest cost-per-correct wins.
- **Latency** — per-request wall time; report **p50 and p95** with the **concurrency shown** (p95 is
  meaningless without the load level). p99 is omitted at n≈500 (too few samples to be stable).
- **Throughput** — `requests ÷ wall-clock` at the run's concurrency, reported as *observed*, not a
  stress-tested ceiling; it feeds a *projected* cost/time at the customer's real volume.
- **Wall-clock** — total run time. **Errors** — rate broken down by type (rate-limit / timeout /
  connection / server / client / parse).

**Consequences.** Cost math rests on real usage tokens (validated against a live API), so every dollar is
auditable. Throughput is rate-limit-bound on a low-tier account, so it's framed as observed-at-concurrency
rather than capacity (finding the true ceiling is a load test — a production-readiness step, out of scope).

---

## 5. Concurrency & error handling

**Context.** The corpus is classified with parallel requests, and concurrency must be configurable
without rebuilding the container. But DigitalOcean caps requests per minute per account (a fresh
account is a low tier ≈ 120 RPM ≈ 2 req/s), so the account rate limit — not the concurrency setting —
is the real throughput ceiling.

**Decision.** One env-configurable concurrency knob (default low), governed by a **client-side rate
limiter** set to the account's RPM, with **exponential backoff** on the documented 429
(`{"id":"too_many_requests"}`). Transient failures (429, timeout) are retried a bounded number of
times (429, timeout, connection, 5xx server); a 4xx client error is terminal (retrying a bad request
won't help), and a param-rejection 400 is handled by dropping the optional param, not retrying. The
**terminal** outcome is recorded by type (`rate_limit` / `timeout` / `connection` / `server_error` /
`client_error` / `parse_error`) so the error-rate breakdown is honest. Issues an interrupted run never
attempted are a distinct `incomplete` bucket (not a per-call outcome) folded into the same error rate,
so a coverage gap can't hide as a smaller denominator. Per-issue, no batching.

**Consequences.** On this account the rate limit binds, so a higher concurrency setting mostly produces
429s, not more throughput — hence the low default. The knob still matters at higher tiers / larger
scale, which is the point of keeping it configurable. Throughput is therefore reported as *observed at
the run's concurrency*, not a stress-tested ceiling.

---

## 6. Build vs. existing framework

**Context.** Classifying issues, scoring against gold, and comparing models is a solved shape — many
eval frameworks exist. The choice is adopt vs. build.

**Options considered.** Inspect AI, promptfoo, OpenAI Evals, lm-evaluation-harness, DeepEval, HELM,
LangSmith/Langfuse — vs. a small purpose-built harness.

**Decision.** Build a **thin purpose-built harness**; adopt **no framework** as a runtime dependency.
Borrow *vocabulary and patterns*, not code: `Sample`/`Solver`/`Scorer` (Inspect AI), the
`providers × cases` comparison model and per-cell cost/latency (promptfoo), the flat per-call **trace
record** (Langfuse), and treating **quality and operational metrics as co-equal axes** (HELM).

**Consequences.**
- **No framework gives the headline for free:** per-class precision/recall/F1 + a confusion/calibration
  view for a *closed-label* classifier is a one-line `sklearn` call every framework would make us wrap
  anyway. Net: a dependency for negative benefit.
- Cost/latency capture and bounded concurrency are ~15 lines each and better owned — every number is
  then defensible line-by-line, and a reviewer runs `pip install` on a handful of libraries, not a JS
  toolchain or a tracing server.
- Trade: we maintain ~a few hundred lines. Given the brief's "understand and defend what you built" and
  its wariness of over-engineering, that's the cheaper side. Choosing *not* to pull a framework — and
  being able to name what each one would/wouldn't add — is itself the strongest signal.

---

## 7. Path to production

**Context.** This evaluation proves a recommendation on one repo (`doctl`). Production is the
customer's broader workload — many repos/products and a continuous stream of new issues.

**Decision (the rollout).**
1. **Shadow** — run the recommended model alongside the incumbent on live traffic, compare, no user
   impact. Gate on measured macro-F1 ≥ the incumbent (within tolerance).
2. **Canary** — route a small % of traffic to it; watch accuracy + cost + latency.
3. **Cutover** — full switch once the canary holds.
4. **Fallback routing** — low-confidence or high-stakes (`security`) predictions escalate to a larger
   model or a human, rather than trusting the cheap model blindly (maps to DO's Inference Router).

**Ground truth / QA — scope here vs. at scale.**
- *Here:* human-audited the disagreement gaps; the agreement set stands on two-model
  agreement (see §1).
- *At scale:* sample-audit the agreement set to bound its error, add a second **human** annotator with
  inter-annotator agreement (kappa), and — post-deploy — continuously **stratified-sample live model
  outputs** with drift monitoring. The review target shifts from "is this label right?" (fixed set) to
  "is the model still right?" (live outputs).

**What must be true at each step.** A fresh labeled sample per new repo (the schema drifts across
products); cost guardrails at real volume; a re-eval cadence when models are updated/deprecated.

**Failure modes to watch.** Schema drift across repos; class-balance shift; correlated-error blind
spots in the agreement set; silent accuracy regressions; rate-limit ceilings at true throughput;
model deprecation.
