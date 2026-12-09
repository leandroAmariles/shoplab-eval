"""The ``rerank-compare`` command end to end, with the chat's preview replaced by a fake."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from helpers import valid_default_set, write_golden
from shoplab_eval import __main__ as cli
from shoplab_eval.golden import ConversationTurnInput, parse_golden
from shoplab_eval.retrieval_compare import RetrievalPreviewResult


def _preview_class(fallback: bool):
    class Preview:
        def __init__(self, base_url: str, timeout: float = 10.0) -> None:
            self.base_url = base_url

        def preview(
            self,
            question: str,
            history: Sequence[ConversationTurnInput],
            limit: int,
            search_mode: str = "VECTOR",
            rerank: bool | None = None,
        ) -> RetrievalPreviewResult:
            expected = next(c for c in parse_golden(Preview.golden).cases if c.question == question)
            docs = tuple(f"{doc}.md" for doc in expected.expected_documents)
            if not rerank:
                return RetrievalPreviewResult(question, (question,), False, None, docs)
            return RetrievalPreviewResult(
                question,
                (question,),
                False,
                None,
                docs,
                reranked=not fallback,
                rerank_millis=250,
                rerank_fallback_reason="UNAVAILABLE" if fallback else None,
                candidates=20,
            )

        golden: Path

    return Preview


def test_the_command_prints_the_comparison_and_the_latency_and_writes_three_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_golden(tmp_path / "golden.jsonl", valid_default_set())
    preview = _preview_class(fallback=False)
    preview.golden = golden
    monkeypatch.setattr(cli, "HttpRetrievalPreviewClient", preview)

    code = cli.main(["rerank-compare", "--golden", str(golden), "--output-dir", str(tmp_path / "out")])

    output = capsys.readouterr().out
    assert code == 0
    assert "Reranking con cross-encoder" in output
    assert "reranking step: p50 250.0" in output
    assert len(list((tmp_path / "out").glob("rerank-*.csv"))) == 3


def test_the_command_fails_when_a_case_did_not_go_through_the_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_golden(tmp_path / "golden.jsonl", valid_default_set())
    preview = _preview_class(fallback=True)
    preview.golden = golden
    monkeypatch.setattr(cli, "HttpRetrievalPreviewClient", preview)

    code = cli.main(["rerank-compare", "--golden", str(golden), "--output-dir", str(tmp_path / "out")])

    assert code == 1
    assert "ATENCIÓN" in capsys.readouterr().out
    assert list((tmp_path / "out").glob("rerank-comparison-cases-*.csv"))


def test_the_command_fails_with_a_clear_message_when_the_chat_cannot_be_reached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_golden(tmp_path / "golden.jsonl", valid_default_set())

    code = cli.main(
        ["rerank-compare", "--golden", str(golden), "--chat-url", "http://127.0.0.1:1", "--timeout", "1",
         "--output-dir", str(tmp_path / "out")]
    )  # fmt: skip

    assert code == 1
    assert "Error llamando a http://127.0.0.1:1/api/v1/chat/retrieval-preview" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
