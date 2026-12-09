"""The before/after comparison of the reranking (LAB-38): metrics, latency, fallbacks, files and the request body."""

import json
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from shoplab_eval.golden import ConversationTurnInput, GoldenCase
from shoplab_eval.rerank_compare import (
    compare_rerank,
    format_rerank_report,
    percentile,
    write_rerank_report,
)
from shoplab_eval.retrieval_compare import HttpRetrievalPreviewClient, RetrievalPreviewResult


class FakePreview:
    """Without reranking it answers the order of the search; with it, the order the test says."""

    def __init__(
        self,
        searched: dict[str, list[str]],
        reranked: dict[str, list[str]],
        fallback: dict[str, str] | None = None,
        rerank_millis: int = 300,
    ) -> None:
        self.searched = searched
        self.reranked = reranked
        self.fallback = fallback or {}
        self.rerank_millis = rerank_millis
        self.calls: list[tuple[str, int, bool | None]] = []

    def preview(
        self,
        question: str,
        history: Sequence[ConversationTurnInput],
        limit: int,
        search_mode: str = "VECTOR",
        rerank: bool | None = None,
    ) -> RetrievalPreviewResult:
        self.calls.append((question, limit, rerank))
        if not rerank:
            return RetrievalPreviewResult(question, (question,), False, None, tuple(self.searched[question][:limit]))
        reason = self.fallback.get(question)
        order = self.searched[question] if reason else self.reranked[question]
        return RetrievalPreviewResult(
            question,
            (question,),
            False,
            None,
            tuple(order[:limit]),
            reranked=reason is None,
            rerank_millis=self.rerank_millis,
            rerank_fallback_reason=reason,
            candidates=20,
        )


def _case(case_id: str, question: str, expected: str, category: str = "payments") -> GoldenCase:
    return GoldenCase(
        id=case_id,
        question=question,
        reference_answer="respuesta",
        expected_documents=(expected,),
        category=category,
    )


CASES = [_case("S-01", "q1", "a"), _case("S-02", "q2", "b", "returns")]
SEARCHED = {"q1": ["x.md", "y.md", "a.md"], "q2": ["b.md", "x.md", "y.md"]}
RERANKED = {"q1": ["a.md", "x.md", "y.md"], "q2": ["b.md", "x.md", "y.md"]}


def test_the_reranker_moves_the_expected_document_up_and_the_metrics_show_it() -> None:
    report = compare_rerank(CASES, FakePreview(SEARCHED, RERANKED), ks=(1, 3), limit=3)

    global_k1 = next(row for row in report.scopes if row.scope == "global" and row.k == 1)
    assert global_k1.recall_before == 0.5
    assert global_k1.recall_after == 1.0
    assert global_k1.recall_delta == 0.5
    assert global_k1.mrr_before == pytest.approx((1 / 3 + 1) / 2, abs=1e-4)
    assert global_k1.mrr_after == 1.0
    assert report.fallbacks == 0


def test_each_question_is_asked_once_without_and_once_with_reranking_for_the_same_limit() -> None:
    preview = FakePreview(SEARCHED, RERANKED)

    compare_rerank(CASES, preview, ks=(1, 3), limit=3)

    assert preview.calls == [("q1", 3, False), ("q1", 3, True), ("q2", 3, False), ("q2", 3, True)]


def test_a_case_that_fell_back_is_counted_and_makes_the_measure_invalid() -> None:
    preview = FakePreview(SEARCHED, RERANKED, fallback={"q1": "TIMEOUT"})

    report = compare_rerank(CASES, preview, ks=(1, 3), limit=3)

    assert report.fallbacks == 1
    assert next(row for row in report.cases if row.case_id == "S-01").fallback_reason == "TIMEOUT"
    assert "ATENCIÓN: 1 de 2 casos" in format_rerank_report(report)


def test_the_latency_has_percentiles_of_both_requests_and_of_the_step() -> None:
    report = compare_rerank(CASES, FakePreview(SEARCHED, RERANKED, rerank_millis=300), ks=(1,), limit=3)

    by_name = {latency.name: latency for latency in report.latencies}
    assert by_name["reranking step"].p50 == 300.0
    assert by_name["reranking step"].p95 == 300.0
    assert by_name["reranking step"].samples == 2
    assert by_name["request with reranking"].samples == 2
    assert "p50" in format_rerank_report(report)


def test_the_report_states_the_latency_increase_and_how_many_cases_improved() -> None:
    report = compare_rerank(CASES, FakePreview(SEARCHED, RERANKED), ks=(1,), limit=3)

    text = format_rerank_report(report)

    assert "incremento p50 de la solicitud" in text
    assert "incremento p95 de la solicitud" in text
    assert "Casos que mejoran: 1 | empeoran: 0 | sin cambio: 1" in text


def test_cases_without_expected_documents_are_left_out_and_counted() -> None:
    cases = [*CASES, GoldenCase("O-01", "fuera", "no sé", (), "off_topic")]

    report = compare_rerank(cases, FakePreview(SEARCHED, RERANKED), ks=(1,), limit=3)

    assert len(report.cases) == 2
    assert report.excluded == 1


def test_percentile_is_nearest_rank_and_zero_without_samples() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0


def test_the_three_files_are_written_with_the_columns_of_the_report(tmp_path: Path) -> None:
    report = compare_rerank(CASES, FakePreview(SEARCHED, RERANKED), ks=(1, 3), limit=3)

    summary, cases, latency = write_rerank_report(report, tmp_path)

    assert summary.read_text(encoding="utf-8").splitlines()[0].startswith("scope,k,recall_before")
    assert "rerank_millis" in cases.read_text(encoding="utf-8").splitlines()[0]
    assert latency.read_text(encoding="utf-8").splitlines()[0] == "measure,samples,p50_millis,p95_millis"
    assert len(cases.read_text(encoding="utf-8").splitlines()) == 3


class _Recorder(BaseHTTPRequestHandler):
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 - the name http.server asks for
        length = int(self.headers["Content-Length"])
        _Recorder.bodies.append(json.loads(self.rfile.read(length)))
        reply = json.dumps(
            {"hits": [{"source": "a.md"}], "reranked": True, "rerankMillis": 280, "candidates": 20}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
        return


@pytest.fixture
def chat_url() -> Iterator[str]:
    _Recorder.bodies = []
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_client_sends_the_rerank_flag_only_when_asked_and_reads_the_reranking_fields(chat_url: str) -> None:
    client = HttpRetrievalPreviewClient(chat_url)

    plain = client.preview("q", (), 5)
    asked = client.preview("q", (), 5, rerank=True)

    assert "rerank" not in _Recorder.bodies[0]
    assert _Recorder.bodies[1]["rerank"] is True
    assert plain.reranked is True  # the fake server always says so; what matters is that it is read
    assert asked.rerank_millis == 280
    assert asked.candidates == 20
    assert asked.rerank_fallback_reason is None
