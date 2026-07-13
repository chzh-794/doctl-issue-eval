"""A tiny offline stand-in for the OpenAI-compatible client.

Lets the whole classify -> score -> report pipeline run with no network and no cost, so the
plumbing and metrics can be validated before spending inference credits. It mimics the shape
the solver reads (choices[0].message.content, usage, choices[0].logprobs.content) and returns
plausible, deterministic labels — plus a few deliberately malformed replies to exercise the
parser's failure path.
"""

from __future__ import annotations

import re
from types import SimpleNamespace


def _heuristic_label(text: str) -> str:
    t = text.lower()
    if re.search(r"\bcve\b|vulnerab|security", t):
        return "security"
    if re.search(r"readme|documentation|\bdocs?\b|typo|example|man page", t):
        return "documentation"
    if re.search(r"feature|would be (nice|great)|please add|support for|suggestion|--wait", t):
        return "enhancement"
    if re.search(r"error|fail|crash|broken|panic|does ?n'?t work|unexpected", t):
        return "bug"
    if re.search(r"how (do|to|can)|is it possible|\?$|help", t):
        return "question"
    return "other"


class _Completions:
    async def create(self, *, model, messages, logprobs=False, **_):
        issue = messages[-1]["content"]
        label = _heuristic_label(issue)
        # ~1 in 11 replies is malformed, to exercise the parser's failure path.
        h = sum(ord(c) for c in issue) % 11
        if h == 0:
            content = f"This looks like it is not a bug, more of a {label}."  # prose -> parse fail
        elif h == 1:
            content = f'{{"label": "{label}"}}'  # spontaneous JSON -> should still parse
        else:
            content = label
        msg = SimpleNamespace(content=content)
        lp = None
        if logprobs:
            toks = [SimpleNamespace(token=label, logprob=-0.15 - (h % 5) * 0.1)]
            lp = SimpleNamespace(content=toks)
        choice = SimpleNamespace(message=msg, logprobs=lp)
        usage = SimpleNamespace(
            prompt_tokens=max(1, len(issue) // 4),
            completion_tokens=2,
            total_tokens=max(1, len(issue) // 4) + 2,
        )
        return SimpleNamespace(choices=[choice], usage=usage)


class MockAsyncOpenAI:
    """Drop-in for AsyncOpenAI with just the surface the solver uses."""

    def __init__(self, **_):
        self.chat = SimpleNamespace(completions=_Completions())
