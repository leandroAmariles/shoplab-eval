"""The ``--focused`` datasets (specs/LAB-35): a small set that probes one aspect of the search."""

from pathlib import Path

import pytest

from helpers import make_case, valid_knowledge_set, write_golden
from shoplab_eval.__main__ import main
from shoplab_eval.errors import InvalidGoldenError
from shoplab_eval.golden import load_golden, validate_golden


@pytest.fixture
def small_set(tmp_path: Path) -> Path:
    cases = valid_knowledge_set()[:5]
    return write_golden(tmp_path / "golden-small.jsonl", cases)


def _codes(error: InvalidGoldenError) -> set[str]:
    return {issue.code for issue in error.issues}


def test_a_small_dataset_is_rejected_by_the_rules_of_the_whole_set(small_set: Path, toy_kb: Path) -> None:
    with pytest.raises(InvalidGoldenError) as error:
        load_golden(small_set, toy_kb)

    assert "G-COUNT" in _codes(error.value)


def test_a_focused_dataset_skips_the_rules_of_the_whole_set(small_set: Path, toy_kb: Path) -> None:
    assert len(load_golden(small_set, toy_kb, focused=True)) == 5
    assert validate_golden(small_set, toy_kb, focused=True).total == 5


def test_a_focused_dataset_keeps_every_rule_of_each_case(tmp_path: Path, toy_kb: Path) -> None:
    cases = [*valid_knowledge_set()[:3], make_case(id="G900", category="not-a-category")]
    path = write_golden(tmp_path / "golden-bad.jsonl", cases)

    with pytest.raises(InvalidGoldenError) as error:
        load_golden(path, toy_kb, focused=True)

    assert "G-CATEGORY" in _codes(error.value)
    assert "G-COUNT" not in _codes(error.value)


def test_a_focused_dataset_still_rejects_a_repeated_question(tmp_path: Path, toy_kb: Path) -> None:
    first = valid_knowledge_set()[0]
    twin = {**first, "id": "G901"}
    path = write_golden(tmp_path / "golden-twin.jsonl", [first, twin])

    with pytest.raises(InvalidGoldenError) as error:
        load_golden(path, toy_kb, focused=True)

    assert _codes(error.value) == {"G-DUPLICATE"}


def test_the_validate_command_accepts_a_small_dataset_only_when_it_is_focused(
    small_set: Path, toy_kb: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", "--golden", str(small_set), "--kb", str(toy_kb)]) == 1
    assert main(["validate", "--golden", str(small_set), "--kb", str(toy_kb), "--focused"]) == 0
    assert "Casos: 5" in capsys.readouterr().out
