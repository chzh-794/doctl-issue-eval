"""Streamlit UI: leaderboard + head-to-head, reading persisted run artifacts.

Reads runs/*.jsonl (+ .meta.json) and data/gold.jsonl. Never calls a model — regenerate
runs with `issue-eval run`; re-scoring here is instant. Two models are compared side by side,
with a leaderboard across all runs, a cost-vs-accuracy view, and a failure inspector.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from issue_eval.config import (  # noqa: E402
    ISSUES_PATH,
    LABELS,
    RECOMMENDATION_F1_TOLERANCE,
    RUNS_DIR,
)
from issue_eval.dataset import load_gold  # noqa: E402
from issue_eval.metrics import (  # noqa: E402
    load_run,
    operational_metrics,
    predictions,
    scored_cost_metrics,
)
from issue_eval.scorer import agreement_rate, score_against_gold  # noqa: E402

st.set_page_config(page_title="doctl Issue Classification — Model Eval", layout="wide")


@st.cache_data
def _issues() -> dict[str, dict]:
    if not ISSUES_PATH.exists():
        return {}
    out = {}
    for line in ISSUES_PATH.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["number"])] = r
    return out


def _runs() -> list[str]:
    # not cached — must reflect the current files in runs/ (added/removed between reruns).
    # Sort newest-first by the run_id timestamp (the part after the model slug), not the whole
    # filename — filenames start with the model slug, so name-sorting would group by model.
    return sorted(
        (str(p) for p in RUNS_DIR.glob("*.jsonl")),
        key=lambda p: Path(p).stem.split("_", 1)[1],  # run_id = YYYYMMDD-HHMMSS-<nonce>
        reverse=True,
    )


def parse_run(p: str) -> tuple[str, str, str]:
    """(model, run_id, human-readable timestamp) from a run file path."""
    model, rid = Path(p).stem.split("_", 1)
    d, t = rid.split("-")[0], rid.split("-")[1]
    return model, rid, f"{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}:{t[4:6]}"


def _summary(path: str, gold: dict) -> dict:
    rec, meta = load_run(Path(path))
    ops = operational_metrics(rec, meta)
    preds = predictions(rec)
    s = score_against_gold(preds, gold) if gold else None
    if s and s["n_scored"] == 0:  # no gold overlap → treat as unscored for the UI
        s = None
    cost = scored_cost_metrics(rec, gold, s["n_correct"]) if s else None
    return {
        "path": path,
        "rec": rec,
        "meta": meta,
        "ops": ops,
        "preds": preds,
        "scored": s,
        "scored_cost_usd": cost["scored_cost_usd"] if cost else None,
        "cpc": cost["cost_per_correct_usd"] if cost else None,
    }


gold = load_gold()
issues = _issues()
runs = _runs()

st.title("doctl Issue Classification — Model Evaluation")
st.caption(
    "Comparing models on DigitalOcean Serverless Inference · scored against a hand-audited gold set"
)

if not runs:
    st.info("No runs yet. Generate one with `issue-eval run --model <slug>` (or `--mock`).")
    st.stop()

label = lambda p: f"{parse_run(p)[0]}  ·  {parse_run(p)[2]}"  # noqa: E731 — model · timestamp
summ = {p: _summary(p, gold) for p in runs}


def _ver(p: str) -> str:
    return summ[p]["meta"].get("pipeline_version") or "unversioned"


def _scope_of(p: str) -> str:
    return summ[p]["meta"].get("scope") or "—"


# Filters. Version is single-select (cross-version mixing isn't comparable). Scope is a filter,
# not a gate: the board shows every run by default, and you narrow by coverage when you want to.
fc1, fc2 = st.columns(2)
_versions = sorted({_ver(p) for p in runs}, reverse=True)  # newest first
_vsel = fc1.selectbox(
    "Pipeline version",
    _versions,
    index=0,
    help="Runs are only comparable within one pipeline version, so pick one — cross-version mixing isn't allowed. Bump the version when the prompt, parser, schema, or scoring changes.",
)
_ver_runs = [
    p for p in runs if _ver(p) == _vsel
]  # version first, then scopes *within* that version
_scopes = sorted({_scope_of(p) for p in _ver_runs})
_ssel = fc2.selectbox(
    "Scope",
    ["all"] + _scopes,
    index=0,
    help="Filter the board by run coverage. 'all' shows every run (this is an eval board); pick full_corpus for the graded comparison, or gold_subset / sanity to inspect diagnostics.",
)
runs_shown = [p for p in _ver_runs if _ssel == "all" or _scope_of(p) == _ssel]
if not runs_shown:
    st.info("No runs match this version + scope filter.")
    st.stop()


# ---------- Leaderboard = the run list AND the selector ----------
st.subheader("Leaderboard — all runs")
lb_rows = []
for p in runs_shown:
    s, o = summ[p]["scored"], summ[p]["ops"]
    meta = summ[p]["meta"]
    scope = meta.get("scope", "—")
    if meta.get("completed_n") is not None and meta.get("completed_n") != meta.get("intended_n"):
        scope += f" ({meta['completed_n']}/{meta['intended_n']})"  # partial/interrupted run — show honestly
    lb_rows.append(
        {
            "model": parse_run(p)[0],
            "run date": parse_run(p)[2],
            "pipeline": _ver(p),
            "scope": scope,
            "macro-F1": round(s["macro_f1"], 3) if s else None,
            "accuracy": round(s["accuracy"], 3) if s else None,
            "cost/1k✓": round((summ[p]["cpc"] or 0) * 1000, 3) if s else None,
            "p95 ms": o["latency_p95_ms"],
            "err %": round(o["error_rate"] * 100, 1),
            "n✓": s["n_scored"] if s else 0,
        }
    )
lb_event = st.dataframe(
    pd.DataFrame(lb_rows),
    hide_index=True,
    width="stretch",
    height=min(430, 70 + 35 * len(runs_shown)),
    on_select="rerun",
    selection_mode="multi-row",
    column_config={
        "scope": st.column_config.TextColumn(
            help="What the run covered: full_corpus (every issue) · gold_subset (only scorable gold issues) · sanity (a small capped test). A partial/interrupted run shows completed/intended."
        ),
        "macro-F1": st.column_config.NumberColumn(
            help="Average F1 across all categories, weighted equally so rare categories count as much as common ones. Higher is better."
        ),
        "accuracy": st.column_config.NumberColumn(
            help="Share of the scored (gold) issues labeled correctly."
        ),
        "cost/1k✓": st.column_config.NumberColumn(
            help="Cost of the gold-scored calls ÷ correct gold predictions, × 1,000. Lower is better; full-run cost is reported separately."
        ),
        "p95 ms": st.column_config.NumberColumn(
            help="95th-percentile response time per request, at the run's concurrency."
        ),
        "err %": st.column_config.NumberColumn(
            help="Percent of calls that failed — rate-limit, timeout, or bad format."
        ),
        "n✓": st.column_config.NumberColumn(
            help="How many gold-labeled issues this run was scored against."
        ),
    },
)
picked = lb_event.selection.rows if lb_event and lb_event.selection else []
chosen = (
    [runs_shown[i] for i in picked] if picked else runs_shown
)  # nothing ticked = all shown runs
scored_runs = [p for p in chosen if summ[p]["scored"]]
st.divider()


# ---------- Recommendation + Cost-vs-accuracy (driven by the ticked runs) ----------
rec_c, cost_c = st.columns([1.2, 1])
with rec_c:
    if scored_runs:
        best_acc = max(scored_runs, key=lambda p: summ[p]["scored"]["macro_f1"])
        cheapest_ok = min(
            [
                p
                for p in scored_runs
                if summ[p]["scored"]["macro_f1"]
                >= summ[best_acc]["scored"]["macro_f1"] - RECOMMENDATION_F1_TOLERANCE
            ],
            key=lambda p: summ[p]["cpc"] or 9e9,
        )
        st.markdown("**RECOMMENDATION**")
        st.markdown(f"### {parse_run(cheapest_ok)[0]}")
        m = summ[cheapest_ok]["scored"]
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric(
            "Macro-F1", f"{m['macro_f1']:.2f}", help="Equal-weight avg F1 across the 6 categories."
        )
        mc2.metric(
            "Cost / 1k✓",
            f"${(summ[cheapest_ok]['cpc'] or 0) * 1000:.2f}",
            help="Cost of gold-scored calls ÷ correct gold predictions, × 1,000.",
        )
        mc3.metric(
            "Accuracy", f"{m['accuracy']:.2f}", help="Share labeled correctly (balanced set)."
        )
    else:
        st.info("Tick at least one scored run for a recommendation.")
with cost_c:
    st.subheader(
        "Cost vs. accuracy",
        help="Up = more accurate; left = cheaper. Best trade-offs sit upper-left.",
    )
    pts = [
        {
            "model": parse_run(p)[0],
            "cost/1k✓": (summ[p]["cpc"] or 0) * 1000,
            "macro-F1": summ[p]["scored"]["macro_f1"],
        }
        for p in scored_runs
    ]
    if pts:
        dfp = pd.DataFrame(pts)
        f1s = [p["macro-F1"] for p in pts]
        pad = 0.03  # headroom so the top/bottom dots aren't clipped at the axis edge
        chart = (
            alt.Chart(dfp)
            .mark_circle(size=170, opacity=0.9)
            .encode(
                x=alt.X("cost/1k✓:Q", title="cost per 1k correct ($)"),
                y=alt.Y(
                    "macro-F1:Q",
                    scale=alt.Scale(zero=False, domain=[min(f1s) - pad, max(f1s) + pad]),
                ),
                color=alt.Color(
                    "model:N", legend=alt.Legend(orient="bottom", columns=2, title=None)
                ),
                tooltip=["model", "cost/1k✓", "macro-F1"],
            )
        )
        st.altair_chart(chart, width="stretch")
st.divider()


# ---------- Head-to-head ----------
st.subheader("Head-to-head")
cc1, cc2 = st.columns(2)
run_a = cc1.selectbox("Run A", runs_shown, format_func=label, index=0)
run_b = cc2.selectbox("Run B", runs_shown, format_func=label, index=min(1, len(runs_shown) - 1))
A, B = summ[run_a], summ[run_b]
mA, mB = parse_run(run_a)[0], parse_run(run_b)[0]

t_scored, t_unscored, t_ops = st.tabs(["Scored (vs gold)", "Unscored", "Operational"])

with t_scored:
    if not (A["scored"] and B["scored"]):
        st.warning("No gold overlap for one of the runs.")
    else:
        d1, d2 = st.columns(2)
        for col, m, s in ((d1, mA, A["scored"]), (d2, mB, B["scored"])):
            col.markdown(f"**{m}**")
            col.metric("Macro-F1", f"{s['macro_f1']:.3f}", help="Equal-weight avg of per-class F1.")
            col.metric("Accuracy", f"{s['accuracy']:.3f}")
            pc = (
                pd.DataFrame(s["per_class"])
                .T[["precision", "recall", "f1-score", "support"]]
                .round(2)
            )
            col.dataframe(pc, width="stretch")
        # Confusion matrix per model: rows = true (gold) label, cols = predicted. The diagonal is
        # correct; a bright off-diagonal cell is a specific confusion (e.g. documentation read as bug).
        st.markdown(
            "**Confusion matrix**",
            help="Rows = the true (gold) label, columns = what the model predicted. The diagonal is "
            "correct; a bright off-diagonal cell is a specific confusion. 'none' = a reply that "
            "couldn't be parsed to a valid label.",
        )
        h1, h2 = st.columns(2)
        for col, m, s in ((h1, mA, A["scored"]), (h2, mB, B["scored"])):
            labs, cm = s["cm_labels"], s["confusion_matrix"]
            disp = [lab if lab != "__none__" else "none" for lab in labs]
            y_order = [
                d for d in disp if d != "none"
            ]  # gold never contains 'none' — don't show an empty row
            cells = [
                {"actual": disp[i], "predicted": disp[j], "count": cm[i][j]}
                for i in range(len(labs))
                if labs[i] != "__none__"
                for j in range(len(labs))
            ]
            dfh = pd.DataFrame(cells)
            mx = max((c["count"] for c in cells), default=0)
            x_enc = alt.X("predicted:N", sort=disp, title="predicted")
            y_enc = alt.Y("actual:N", sort=y_order, title="actual (gold)")
            heat = (
                alt.Chart(dfh)
                .mark_rect()
                .encode(
                    x=x_enc,
                    y=y_enc,
                    color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                    tooltip=["actual", "predicted", "count"],
                )
            )
            text = (
                alt.Chart(dfh[dfh["count"] > 0])
                .mark_text(baseline="middle")
                .encode(
                    x=x_enc,
                    y=y_enc,
                    text="count:Q",
                    color=alt.condition(
                        f"datum.count > {mx / 2}", alt.value("white"), alt.value("#222")
                    ),
                )
            )
            col.caption(m)
            col.altair_chart(heat + text, width="stretch")

        recA = {r["id"]: r for r in A["rec"]}
        recB = {r["id"]: r for r in B["rec"]}

        # Where the two models disagree on the *scored* set, with the gold label — the spec's
        # "models disagreed" drill-down; also exposes each model's class-bias at a glance.
        st.markdown("**Where A and B disagree (scored, vs gold)**")
        both_scored = [g for g in gold if g in A["preds"] and g in B["preds"]]
        disagree = [g for g in both_scored if A["preds"][g] != B["preds"][g]]
        st.caption(
            f"{len(disagree)} disagreement(s) of {len(both_scored)} scored issues both models classified"
        )
        if disagree:
            ddf = pd.DataFrame(
                [
                    {
                        "issue": f"#{g}",
                        "title": issues.get(g, {}).get("title", "")[:70],
                        f"A · {mA}": str(A["preds"][g]),
                        f"B · {mB}": str(B["preds"][g]),
                        "gold": gold[g],
                        "winner": "A"
                        if A["preds"][g] == gold[g]
                        else ("B" if B["preds"][g] == gold[g] else "—"),
                    }
                    for g in disagree
                ]
            )
            dev = st.dataframe(
                ddf,
                hide_index=True,
                width="stretch",
                height=min(320, 44 + 35 * len(disagree)),
                on_select="rerun",
                selection_mode="single-row",
            )
            dsel = dev.selection.rows if dev and dev.selection else []
            if dsel:
                g = disagree[dsel[0]]
                it = issues.get(g, {})
                body = (it.get("body") or "").strip()
                st.markdown(f"**#{g} · {it.get('title', '')}**  →  gold: `{gold[g]}`")
                st.text(body[:1500] + ("…" if len(body) > 1500 else "") if body else "(no body)")
                dc1, dc2 = st.columns(2)
                dc1.caption(f"A · {mA} — `{A['preds'][g]}`")
                dc1.code(recA.get(g, {}).get("raw_output", "") or "(empty)")
                dc2.caption(f"B · {mB} — `{B['preds'][g]}`")
                dc2.code(recB.get(g, {}).get("raw_output", "") or "(empty)")
            else:
                st.caption("Tick a row to read the issue and both models' raw replies.")
        else:
            st.success("A and B agree on every scored issue they both classified.")

        # failure inspector — per model; shows the actual issue text in-app.
        st.markdown("**Failure inspector**")
        which = st.radio("Inspect failures for:", [f"A · {mA}", f"B · {mB}"], horizontal=True)
        useA = which.startswith("A ·")
        preds, recs = (A["preds"], recA) if useA else (B["preds"], recB)
        scored_ids = [g for g in gold if g in preds]
        fails = [(g, gold[g], preds[g]) for g in scored_ids if preds[g] != gold[g]]
        st.caption(f"{len(fails)} wrong of {len(scored_ids)} scored")
        if fails:
            fdf = pd.DataFrame(
                [
                    {
                        "issue": f"#{g}",
                        "title": issues.get(g, {}).get("title", "")[:80],
                        "true label": t,
                        "predicted": str(p),
                    }
                    for g, t, p in fails
                ]
            )
            event = st.dataframe(
                fdf,
                hide_index=True,
                width="stretch",
                height=min(360, 44 + 35 * len(fails)),
                on_select="rerun",
                selection_mode="single-row",
            )
            sel = event.selection.rows if event and event.selection else []
            if sel:
                g, t, p = fails[sel[0]]
                it = issues.get(g, {})
                body = (it.get("body") or "").strip()
                raw = recs.get(g, {}).get("raw_output", "")
                lc, rc = st.columns([2, 1])
                with lc:
                    st.markdown(f"**#{g} · {it.get('title', '')}**")
                    st.text(
                        body[:2000] + ("…" if len(body) > 2000 else "") if body else "(no body)"
                    )
                with rc:
                    st.metric("true label", t)
                    st.metric("predicted", str(p))
                    norm = (raw or "").strip().strip("`\"' ").rstrip(".").lower()
                    if norm != str(p).lower():
                        st.caption("model's raw reply (couldn't be parsed to a label)")
                        st.code(raw or "(empty)")
            else:
                st.caption("Tick a row to read that issue.")
        else:
            st.success("No misclassifications for this model in the scored set.")

with t_unscored:
    # Compare only issues BOTH models actually classified (the two runs may cover
    # different sets, e.g. if one was --limit'd).
    both = [g for g in A["preds"] if g not in gold and B["preds"].get(g) is not None]
    ar = agreement_rate({g: A["preds"][g] for g in both}, {g: B["preds"][g] for g in both})
    u1, u2 = st.columns(2)
    u1.metric(
        "Agreement rate (A vs B)",
        f"{ar * 100:.1f}%",
        help="Of the unlabeled issues both models classified, how often they chose the same label — a consistency signal, not correctness.",
    )
    u2.metric(
        "Compared on",
        f"{len(both)}",
        help="Unlabeled issues both runs covered. If the runs used different --limit, only the overlap is compared.",
    )
    unlabeled = both
    st.markdown("**Suggested-label distribution**")
    dist = []
    for m, S in ((mA, A), (mB, B)):
        vc = pd.Series([S["preds"][g] for g in unlabeled if S["preds"].get(g)]).value_counts(
            normalize=True
        )
        for lab in LABELS:
            dist.append({"model": m, "label": lab, "share": round(float(vc.get(lab, 0)), 3)})
    dd = pd.DataFrame(dist)
    st.altair_chart(
        alt.Chart(dd)
        .mark_bar()
        .encode(
            x="share:Q",
            y=alt.Y("label:N", sort=LABELS),
            yOffset="model:N",
            color="model:N",
            tooltip=["model", "label", "share"],
        ),
        width="stretch",
    )

    # Per-issue view of the unlabeled (non-gold) workload — the real production traffic. This is
    # where you see *what* the models do off the gold set, and where they disagree.
    st.markdown("**Per-issue predictions**")
    only_disagree = st.checkbox(
        "Disagreements only",
        value=True,
        help="Show only the unlabeled issues where the two models chose different labels.",
    )
    recA_u = {r["id"]: r for r in A["rec"]}
    recB_u = {r["id"]: r for r in B["rec"]}
    ids_u, rows_u = [], []
    for g in unlabeled:
        pa, pb = A["preds"].get(g), B["preds"].get(g)
        agree = pa == pb
        if only_disagree and agree:
            continue
        ids_u.append(g)
        rows_u.append(
            {
                "issue": f"#{g}",
                "title": issues.get(g, {}).get("title", "")[:80],
                f"A · {mA}": str(pa),
                f"B · {mB}": str(pb),
                "agree": "✓" if agree else "✗",
            }
        )
    st.caption(f"{len(rows_u)} issue(s)")
    if rows_u:
        uevent = st.dataframe(
            pd.DataFrame(rows_u),
            hide_index=True,
            width="stretch",
            height=min(360, 44 + 35 * len(rows_u)),
            on_select="rerun",
            selection_mode="single-row",
        )
        usel = uevent.selection.rows if uevent and uevent.selection else []
        if usel:
            g = ids_u[usel[0]]
            it = issues.get(g, {})
            body = (it.get("body") or "").strip()
            st.markdown(f"**#{g} · {it.get('title', '')}**")
            st.text(body[:1500] + ("…" if len(body) > 1500 else "") if body else "(no body)")
            rr1, rr2 = st.columns(2)
            rr1.caption(f"A · {mA} — predicted `{A['preds'].get(g)}`")
            rr1.code(recA_u.get(g, {}).get("raw_output", "") or "(empty)")
            rr2.caption(f"B · {mB} — predicted `{B['preds'].get(g)}`")
            rr2.code(recB_u.get(g, {}).get("raw_output", "") or "(empty)")
        else:
            st.caption("Tick a row to read that issue and both models' raw replies.")

with t_ops:
    o1, o2 = st.columns(2)
    for col, m, S in ((o1, mA, A), (o2, mB, B)):
        o = S["ops"]
        col.markdown(f"**{m}**")
        col.metric(
            "Cost / 1k correct",
            f"${(S['cpc'] or 0) * 1000:.2f}" if S["cpc"] else "n/a",
            help="Cost of gold-scored calls ÷ correct gold predictions, × 1,000.",
        )
        col.metric(
            "p50 / p95 latency",
            f"{o['latency_p50_ms']:.0f} / {o['latency_p95_ms']:.0f} ms",
            help=f"Per-request, at concurrency {o.get('concurrency')}.",
        )
        col.metric(
            "Avg completion tokens/call",
            f"{o.get('avg_completion_tokens', 0):.0f}",
            help="Average tokens the model generates per call.",
        )
        col.metric(
            "Error rate",
            f"{o['error_rate'] * 100:.1f}%",
            help="Failed calls by type: rate-limit / timeout / parse / other.",
        )
        col.caption(
            f"gold-scored cost ${S['scored_cost_usd']:.4f} · full-run cost "
            f"${o['total_cost_usd']:.4f} · wall-clock {o['wall_clock_s']}s · "
            f"errors {o['errors_by_type']}"
        )
