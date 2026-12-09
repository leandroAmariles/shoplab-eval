"""The ``intent-compare`` command end to end, with the chat's preview replaced by a fake."""

from pathlib import Path

import pytest

from helpers import valid_default_set, write_golden
from intent_fakes import FakeIntentPreview, Routing
from shoplab_eval import __main__ as cli
from shoplab_eval.golden import parse_golden


def _preview_class(golden: Path, failing: set[str] | None = None) -> type:
    cases = parse_golden(golden).cases
    docs = {case.question: [f"{doc}.md" for doc in case.expected_documents] for case in cases}

    class Preview(FakeIntentPreview):
        def __init__(self, base_url: str, timeout: float = 10.0) -> None:
            answers: dict[str, dict[str, Routing]] = {}
            for variant in ("rules", "model", "llm"):
                fallback = "error" if variant in (failing or set()) else "none"
                answers[variant] = {
                    question: Routing(
                        found, fallback=fallback, model_version="3" if variant == "model" else None, tokens_in=10
                    )
                    for question, found in docs.items()
                }
            super().__init__(answers, docs)

    return Preview


def test_the_command_prints_the_summary_and_writes_the_two_csv_and_the_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_golden(tmp_path / "golden.jsonl", valid_default_set())
    monkeypatch.setattr(cli, "HttpRetrievalPreviewClient", _preview_class(golden))

    code = cli.main(
        ["intent-compare", "--golden", str(golden), "--output-dir", str(tmp_path / "out"), "--model-threshold", "0.7"]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "Clasificador de intención" in output
    assert "umbral del modelo: 0.7" in output
    assert len(list((tmp_path / "out").glob("intent-comparison-*.csv"))) == 2
    assert len(list((tmp_path / "out").glob("intent-comparison-*.md"))) == 1


def test_the_variants_can_be_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_golden(tmp_path / "golden.jsonl", valid_default_set())
    monkeypatch.setattr(cli, "HttpRetrievalPreviewClient", _preview_class(golden))

    code = cli.main(
        ["intent-compare", "--golden", str(golden), "--output-dir", str(tmp_path / "out"), "--variants", "rules"]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "| rules | 1 |" in output
    assert "| llm |" not in output


def test_a_variant_that_cannot_be_measured_fails_with_its_name_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_golden(tmp_path / "golden.jsonl", valid_default_set())
    monkeypatch.setattr(cli, "HttpRetrievalPreviewClient", _preview_class(golden, failing={"model"}))

    code = cli.main(["intent-compare", "--golden", str(golden), "--output-dir", str(tmp_path / "out")])

    assert code == 1
    assert "'model'" in capsys.readouterr().out
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("intent-comparison-*"))


def test_an_invalid_golden_fails_before_asking_the_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text("no es json\n", encoding="utf-8")

    def _never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the chat must not be asked")

    monkeypatch.setattr(cli, "HttpRetrievalPreviewClient", _never)

    assert cli.main(["intent-compare", "--golden", str(golden)]) == 1


def test_an_unknown_variant_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["intent-compare", "--variants", "bert"])

    assert exit_info.value.code == 2
