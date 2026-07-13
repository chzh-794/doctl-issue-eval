# Labeling rubric — ground truth for the eval corpus

The rule set used to hand-adjudicate the gold labels in `gold.jsonl`. Accuracy is only
meaningful relative to these definitions, so the rubric is written down and auditable:
anyone can re-adjudicate a label against it or adapt it to another repository's conventions.

## The 6 labels (exactly one per issue)
- **bug** — reported incorrect/broken behavior of doctl (crash, wrong output, regression).
- **enhancement** — a feature request or improvement (incl. `suggestion`, `api-parity`).
- **question** — a usage/how-to question or request for help/clarification; no defect claimed.
- **documentation** — the issue is primarily about docs/README/examples/help text being
  missing, wrong, or unclear (even if phrased as a bug).
- **security** — a *reported* vulnerability or exposure (CVE, credential leakage, etc.). A feature
  request to *harden* security (e.g. store the token in a keyring) is **enhancement**, not security.
- **other** — genuinely none of the above: spam, duplicate, off-topic, out of doctl's scope, or too
  ambiguous to call.

## Tie-break / precedence rules
1. **security** wins over everything if a genuine reported vulnerability/exposure is present.
2. A defect *in the docs/help text* → **documentation**, not bug (e.g. a wrong `--help` example).
3. "It doesn't work, how do I…?" with no clear defect → **question**; with a clear repro → **bug**.
4. Feature phrased as "bug that X isn't supported" → **enhancement** (incl. `api-parity`).
5. **Out of doctl's scope** — the root cause is upstream (the DO API, the platform/UI) or another
   tool (e.g. `kubectl`), with no doctl behavior that could reasonably be improved → **other**. If
   doctl *could* surface/handle it better, it stays **bug** (or **enhancement** for a new capability).
6. If truly undecidable after reading → **other**.

## Construction method (stratified — random sampling misses rare classes)
Target a **per-class floor of ~15** so every class is measurable, capped by how many exist:
- Seed **bug/enhancement/security/question** from clean single-category maintainer-label mappings
  (spot-check, don't blindly trust — labels are inconsistent).
- **Hand-mine** `documentation` and `other` from the unlabeled/metadata-only pool (keyword search:
  docs/readme/typo/example → doc candidates; +1/dupe/spam/off-topic → other), then adjudicate.
- Double-review every `other`.

**Availability caps (a stated limitation).** Two classes cannot reach the floor because they barely
occur in this repo: **security** is capped at the ~26 CVE/exposure issues that exist, and **other**
at ~6 (genuine spam/off-topic/out-of-scope). Their per-class metrics are reported as *directional*
with the support count shown, not as precise numbers. This is disclosed, not hidden.

## gold.jsonl format
Each record carries its label *and its lineage*, so the answer key is auditable and the
human-vs-proposer override rate is measurable:
```json
{"number": 1843, "target": "question",
 "proposed_label": "question", "proposed_by": "claude-opus-4-8@2026-01",
 "cross_graded_by": "gpt-5.6-sol-ultra", "cross_grade_label": "enhancement", "agreement": false,
 "adjudicated_by": "chen", "adjudicated_at": "2026-07-11"}
```
- `target` — the final label (the human's decision; the source of truth).
- `proposed_label` / `proposed_by` — what the first grader (a frontier model) suggested, and which one.
  Enables measuring how often the human overrode it.
- `cross_graded_by` / `cross_grade_label` — the second, independent grader and the label *it* assigned.
- `agreement` — whether the two graders matched (`proposed_label == cross_grade_label`). Agreement →
  `adjudicated_by: "two-model-agreement"`; a disagreement → a human adjudicates (`adjudicated_by: "chen"`).
- `adjudicated_by` / `adjudicated_at` — who set the final label and when.
