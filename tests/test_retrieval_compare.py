from pathlib import Path

from shoplab_eval.golden import ConversationTurnInput, GoldenCase, parse_golden
from shoplab_eval.retrieval_compare import (
    RetrievalPreviewResult,
    compare_retrieval,
    format_comparison_report,
    write_comparison_report,
)
from shoplab_eval.search_client import IndexedDocument, SearchHit, SearchResponse


class _FakeSearcher:
    def __init__(self, responses: dict[str, list[str]]) -> None:
        self._responses = responses

    def search(self, query: str, limit: int, search_mode: str = "VECTOR") -> SearchResponse:
        docs = self._responses.get(query, [])[:limit]
        return SearchResponse(model="test-embed", hits=tuple(SearchHit(d, 0.8) for d in docs))

    def list_documents(self) -> list[IndexedDocument]:
        return []


class _FakePreviewClient:
    def __init__(self, responses: dict[str, list[str]]) -> None:
        self._responses = responses

    def preview(self, question: str, history, limit: int, search_mode: str = "VECTOR") -> RetrievalPreviewResult:
        docs = self._responses.get(question, [])[:limit]
        return RetrievalPreviewResult(
            standalone_query=question,
            queries=(question, f"{question} variante"),
            rewritten=bool(history),
            fallback_reason=None,
            sources=tuple(docs),
        )


def test_parse_golden_supports_optional_history(tmp_path: Path) -> None:
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text(
        '{"id":"C-01","question":"¿y si es internacional?","reference_answer":"Tarda 10 días.",'
        '"expected_documents":["envios.md"],"category":"shipping",'
        '"history":[{"question":"¿Cuánto tarda el envío?","answer":"3 a 5 días."}]}\n',
        encoding="utf-8",
    )

    parsed = parse_golden(golden_file)

    assert not parsed.issues
    assert len(parsed.cases) == 1
    assert parsed.cases[0].is_conversational is True
    assert parsed.cases[0].history == (
        ConversationTurnInput("¿Cuánto tarda el envío?", "3 a 5 días."),
    )


def test_compare_retrieval_computes_before_after_and_deltas(tmp_path: Path) -> None:
    cases = [
        GoldenCase(
            id="S-01",
            question="¿Cómo pago con tarjeta?",
            reference_answer="Aceptamos tarjetas.",
            expected_documents=("pagos",),
            category="payments",
        ),
        GoldenCase(
            id="C-01",
            question="¿y si es internacional?",
            reference_answer="Tarda 10 días.",
            expected_documents=("envios",),
            category="shipping",
            history=(ConversationTurnInput("¿Cuánto tarda el envío?", "3 a 5 días."),),
        ),
    ]
    baseline = _FakeSearcher(
        {
            "¿Cómo pago con tarjeta?": ["pagos.md"],
            "¿Cuánto tarda el envío?\n¿y si es internacional?": ["otros.md"],
        }
    )
    preview = _FakePreviewClient(
        {
            "¿Cómo pago con tarjeta?": ["pagos.md"],
            "¿y si es internacional?": ["envios.md"],
        }
    )

    report = compare_retrieval(cases, baseline, preview, ks=(1, 5), depth=5)

    conv_k5 = next(r for r in report.scopes if r.scope == "segment:conversational" and r.k == 5)
    assert conv_k5.recall_before == 0.0
    assert conv_k5.recall_after == 1.0
    assert conv_k5.recall_delta == 1.0

    global_k5 = next(r for r in report.scopes if r.scope == "global" and r.k == 5)
    assert global_k5.recall_before == 0.5
    assert global_k5.recall_after == 1.0
    assert global_k5.recall_delta == 0.5

    summary_csv, cases_csv = write_comparison_report(report, tmp_path)
    assert summary_csv.exists()
    assert cases_csv.exists()
    assert "Comparación Recall@k" in format_comparison_report(report)
