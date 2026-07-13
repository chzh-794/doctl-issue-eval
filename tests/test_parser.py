"""Unit tests for the strict label parser — no network. The negation case is the key one."""

from issue_eval.solver import parse_label


def test_clean_label():
    assert parse_label("bug") == "bug"


def test_case_and_punctuation():
    assert parse_label("Bug.") == "bug"
    assert parse_label("  DOCUMENTATION  ") == "documentation"
    assert parse_label('"security"') == "security"
    assert parse_label("```\nenhancement\n```") == "enhancement"


def test_spontaneous_json():
    assert parse_label('{"label": "question"}') == "question"


def test_prose_with_negation_is_rejected():
    # A keyword scan would wrongly grab "bug"; strict parsing must return None.
    assert parse_label("it is not a bug, this is documentation") is None


def test_invented_label_rejected():
    assert parse_label("feature") is None  # not in the schema; no synonym remap


def test_empty_and_multiword_rejected():
    assert parse_label("") is None
    assert parse_label("label: bug") is None  # prefixed → not a single clean label
    assert parse_label("bug or enhancement") is None
