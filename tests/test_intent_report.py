"""The files and the summary of the intent comparison (LAB-121): format of ``rerank-compare`` plus the declarations."""

import csv
from datetime import UTC, datetime
from pathlib import Path

from intent_fakes import FakeIntentPreview, Routing, golden_case
from shoplab_eval.intent_compare import compare_intents
from shoplab_eval.intent_report import format_intent_report, write_intent_report

CASES = [golden_case("S-01", "q1", "a"), golden_case("S-02", "q2", "b", "returns")]
MOMENT = datetime(2026, 12, 9, 10, 30, tzinfo=UTC)


def _report():  # type: ignore[no-untyped-def]
    answers = {
        "rules": {"q1": Routing(["a.md"], classify_millis=1), "q2": Routing(["b.md"], classify_millis=2)},
        "model": {
            "q1": Routing(["a.md"], classify_millis=30, model_version="3", predicted_class="politica"),
            "q2": Routing(["b.md"], fallback="low_confidence", model_version="3", predicted_class="producto"),
        },
        "llm": {
            "q1": Routing(["a.md"], classify_millis=400, tokens_in=100, tokens_out=5),
            "q2": Routing(["b.md"], classify_millis=600, tokens_in=120, tokens_out=6),
        },
    }
    docs = {"q1": ["x.md", "a.md"], "q2": ["b.md", "x.md"]}
    return compare_intents(CASES, FakeIntentPreview(answers, docs), ks=(1, 3), limit=3, price_in=1.0, price_out=2.0)


def test_the_two_csv_files_and_the_summary_are_written_with_the_stamp_of_the_run(tmp_path: Path) -> None:
    scopes, cases, summary = write_intent_report(_report(), tmp_path / "out", Path("golden.jsonl"), 0.7, MOMENT)

    assert scopes.name == "intent-comparison-20261209T103000Z.csv"
    assert cases.name == "intent-comparison-cases-20261209T103000Z.csv"
    assert summary.name == "intent-comparison-20261209T103000Z.md"
    assert all(path.exists() for path in (scopes, cases, summary))


def test_the_scope_file_has_one_row_per_variant_scope_and_k(tmp_path: Path) -> None:
    scopes, _, _ = write_intent_report(_report(), tmp_path, now=MOMENT)

    with scopes.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == [
        "variant", "scope", "k", "recall", "recall_delta", "hit_rate", "hit_rate_delta", "mrr", "mrr_delta", "cases",
    ]  # fmt: skip
    assert {row["variant"] for row in rows} == {"none", "rules", "model", "llm"}
    rules_global = next(r for r in rows if r["variant"] == "rules" and r["scope"] == "global" and r["k"] == "1")
    assert float(rules_global["recall_delta"]) == 0.5


def test_the_case_file_has_one_row_per_variant_and_case_with_the_routing(tmp_path: Path) -> None:
    _, cases, _ = write_intent_report(_report(), tmp_path, now=MOMENT)

    with cases.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    model_q2 = next(r for r in rows if r["variant"] == "model" and r["case_id"] == "S-02")
    assert model_q2["fallback"] == "low_confidence"
    assert model_q2["filtered"] == "False"
    assert model_q2["routed"] == "unfiltered"
    assert model_q2["predicted_class"] == "producto"
    llm_q1 = next(r for r in rows if r["variant"] == "llm" and r["case_id"] == "S-01")
    assert llm_q1["tokens_in"] == "100"
    assert llm_q1["tokens_out"] == "5"


def test_the_summary_declares_the_version_the_threshold_the_dataset_k_limit_and_date() -> None:
    text = format_intent_report(_report(), Path("eval/golden.jsonl"), 0.7, MOMENT)

    assert "Versión del modelo (ml-service): 3" in text
    assert "umbral del modelo: 0.7" in text
    assert "golden.jsonl" in text
    assert "k: 1, 3" in text
    assert "fragmentos entregados: 3" in text
    assert "2026-12-09 10:30 UTC" in text
    assert "no una exactitud de clasificación" in text


def test_the_summary_says_when_the_threshold_or_the_version_is_not_known() -> None:
    report = compare_intents(
        CASES,
        FakeIntentPreview(
            {"rules": {"q1": Routing(["a.md"]), "q2": Routing(["b.md"])}}, {"q1": ["a.md"], "q2": ["b.md"]}
        ),
        ks=(1,),
        limit=3,
        variants=("rules",),
    )

    text = format_intent_report(report, None, None, MOMENT)

    assert "Versión del modelo (ml-service): n/d" in text
    assert "umbral del modelo: n/d" in text


def test_the_summary_has_the_quality_latency_routing_and_agreement_sections() -> None:
    text = format_intent_report(_report(), Path("golden.jsonl"), None, MOMENT)

    assert "## Calidad de la recuperación (global)" in text
    assert "## Latencia (ms) y coste" in text
    assert "## Enrutado" in text
    assert "## Acuerdo de intención entre variantes" in text
    assert "| model | 1 | low_confidence: 1 | 0 |" in text
    assert "| rules / model | 1 | 2 | 0.5000 |" in text
    assert "| llm | 400.0 | 600.0 |" in text
    assert "220/11" in text


def test_the_summary_shows_the_categories() -> None:
    text = format_intent_report(_report(), Path("golden.jsonl"), None, MOMENT)

    assert "category:payments" in text
    assert "category:returns" in text
