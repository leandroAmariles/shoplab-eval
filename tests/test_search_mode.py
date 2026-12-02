"""The ``--search-mode`` option of the retrieval measurement (specs/LAB-35): vector by default, hybrid on request."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fake_backend import FakeBackend, FakeSearcher, indexed, indexed_documents, ok_search
from helpers import valid_default_set, write_golden
from shoplab_eval.__main__ import main
from shoplab_eval.golden import GoldenCase, parse_golden
from shoplab_eval.retrieval_run import measure_retrieval
from shoplab_eval.search_client import KnowledgeSearchClient
from shoplab_eval.store_payload import AssistantSettings, ServedPrompt, retrieval_payload


@pytest.fixture
def dataset(tmp_path: Path, toy_kb: Path) -> tuple[Path, Path]:
    return write_golden(tmp_path / "golden.jsonl", valid_default_set()), toy_kb


def _serve(backend: FakeBackend, golden: Path) -> None:
    cases = parse_golden(golden).cases
    rankings = {
        case.question: [f"{doc}.md" for doc in case.expected_documents] for case in cases if case.expected_documents
    }
    backend.search_handler = ok_search(rankings)
    backend.documents_reply = (200, indexed_documents(*sorted({d for c in cases for d in c.expected_documents})))


def _retrieval(backend: FakeBackend, dataset: tuple[Path, Path], tmp_path: Path, *extra: str) -> int:
    golden, kb = dataset
    _serve(backend, golden)
    return main(
        [
            "retrieval",
            "--base-url",
            backend.url,
            "--golden",
            str(golden),
            "--kb",
            str(kb),
            "--out",
            str(tmp_path / "out"),
            *extra,
        ]
    )


def test_the_default_mode_sends_the_request_of_before_the_hybrid_search(
    backend: FakeBackend, dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    assert _retrieval(backend, dataset, tmp_path) == 0

    assert len(backend.search_requests) == 68
    assert all("searchMode" not in request for request in backend.search_requests)


def test_an_explicit_vector_mode_is_the_same_request_as_the_default(
    backend: FakeBackend, dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    assert _retrieval(backend, dataset, tmp_path, "--search-mode", "vector") == 0

    assert all("searchMode" not in request for request in backend.search_requests)


def test_the_hybrid_mode_asks_the_backend_for_the_hybrid_search_on_every_question(
    backend: FakeBackend, dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    assert _retrieval(backend, dataset, tmp_path, "--search-mode", "hybrid") == 0

    assert len(backend.search_requests) == 68
    assert {request["searchMode"] for request in backend.search_requests} == {"HYBRID"}
    assert {request["limit"] for request in backend.search_requests} == {"50"}


def test_an_unknown_mode_is_a_usage_error_before_anything_is_searched(
    backend: FakeBackend, dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        _retrieval(backend, dataset, tmp_path, "--search-mode", "fuzzy")

    assert exit_info.value.code == 2
    assert backend.search_requests == []


def test_the_client_adds_the_parameter_only_in_hybrid_mode(backend: FakeBackend) -> None:
    backend.search_handler = ok_search({"plazo": ["returns-01.md"]})
    client = KnowledgeSearchClient(backend.url)

    client.search("plazo", 5)
    client.search("plazo", 5, "vector")
    client.search("plazo", 5, "hybrid")

    assert ["searchMode" in request for request in backend.search_requests] == [False, False, True]
    assert backend.search_requests[2]["searchMode"] == "HYBRID"


def _case(case_id: str, expected: list[str]) -> GoldenCase:
    return GoldenCase(
        id=case_id,
        question=f"Pregunta {case_id}",
        reference_answer="Respuesta de referencia de prueba",
        expected_documents=tuple(expected),
        category="payments",
    )


def test_the_measurement_passes_its_mode_to_every_search_and_records_it_in_the_report() -> None:
    cases = [_case("G001", ["payments-01"]), _case("G002", ["payments-02"])]
    searcher = FakeSearcher({"Pregunta G001": ["payments-01.md"]}, documents=indexed(cases))

    report = measure_retrieval(cases, searcher, (1, 3), 10, "hybrid")

    assert searcher.search_modes == ["hybrid", "hybrid"]
    assert report.search_mode == "hybrid"


def test_the_default_measurement_is_a_vector_one() -> None:
    cases = [_case("G001", ["payments-01"])]
    searcher = FakeSearcher({"Pregunta G001": ["payments-01.md"]}, documents=indexed(cases))

    report = measure_retrieval(cases, searcher, (1,), 10)

    assert searcher.search_modes == ["vector"]
    assert report.search_mode == "vector"


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_the_saved_run_records_the_mode_in_its_retrieval_config(mode: str) -> None:
    cases = [_case("G001", ["payments-01"])]
    report = measure_retrieval(
        cases, FakeSearcher({"Pregunta G001": ["payments-01.md"]}, documents=indexed(cases)), (1,), 10, mode
    )
    moment = datetime(2026, 5, 1, tzinfo=UTC)

    payload = retrieval_payload(
        report,
        run_id="lab35",
        assistant=AssistantSettings(4, 0.6, 8000, (ServedPrompt("rag", None, "default"),)),
        assistant_model=None,
        started_at=moment,
        finished_at=moment,
        origin="local",
        commit_sha=None,
        dataset_digest="abc",
    )

    assert payload["retrieval_config"]["search_mode"] == mode
    assert replace(report, search_mode="vector").search_mode == "vector"
