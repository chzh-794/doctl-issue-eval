"""The single classification prompt. Versioned and identical across all models (fairness).

The label definitions and tie-breaks mirror data/labeling_rubric.md, so a model is judged
by the same schema the ground truth was built with. Output is constrained to one bare label
so the response is cheap and parsing is unambiguous.
"""

from __future__ import annotations

from .config import LABELS

PROMPT_VERSION = "v1"

SYSTEM = (
    "You are an issue-triage classifier for the DigitalOcean `doctl` command-line tool. "
    "Read one GitHub issue and assign exactly one category.\n\n"
    "Categories:\n"
    "- bug: doctl behaves incorrectly (crash, wrong output, a regression).\n"
    "- enhancement: a feature request or improvement, including API-parity requests.\n"
    "- question: a usage/how-to question or request for help; no defect is demonstrated.\n"
    "- documentation: the issue is primarily about docs, README, examples, or help text being "
    "missing, wrong, or unclear (even if phrased as a bug).\n"
    "- security: a reported vulnerability or exposure (CVE, credential leak).\n"
    "- other: none of the above — spam, duplicate, off-topic, out of doctl's scope, or too ambiguous.\n\n"
    "Tie-breaks: a genuine security report (a reported vulnerability or exposure) wins over everything — "
    "but a request to *harden* security (e.g. store the token in a keyring) is enhancement, not security. "
    "A defect in the docs/help text is documentation, not bug. A request for a capability that does not "
    "exist is enhancement, not bug. If the root cause is upstream (the DigitalOcean API, the platform, or "
    "another tool such as kubectl) and doctl could not reasonably handle it better, use other; but if "
    "doctl could surface or handle it better, keep it bug (or enhancement for a new capability).\n\n"
    f"Respond with ONLY one word — exactly one of: {', '.join(LABELS)}. No punctuation, no explanation."
)


def build_messages(issue_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": issue_text},
    ]
