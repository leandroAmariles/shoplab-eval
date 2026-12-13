"""The comparison of the intent classifiers (LAB-121): metrics against ``none``, latency, cost, routing and agreement."""

import pytest

from intent_fakes import FakeIntentPreview, Routing, golden_case
from shoplab_eval.errors import MeasurementError
from shoplab_eval.intent_compare import compare_intents

CASES = [golden_case("S-01", "q1", "a"), golden_case("S-02", "q2", "b", "returns")]
# Without a classifier the expected document is third for q1 and first for q2.
DEFAULT_DOCS = {"q1": ["x.md", "y.md", "a.md"], "q2": ["b.md", "x.md", "y.md"]}


def _fake(**overrides: dict[str, Routing]) -> FakeIntentPreview:
    answers: dict[str, dict[str, Routing]] = {
        "rules": {
            "q1": Routing(["a.md", "x.md", "y.md"], intent="policy", classify_millis=1),
            "q2": Routing(["b.md", "x.md", "y.md"], intent="policy", classify_millis=2),
        },
        "model": {
            "q1": Routing(["a.md", "x.md", "y.md"], intent="policy", classify_millis=30, model_version="3"),
            "q2": Routing(["x.md", "b.md", "y.md"], intent="product", classify_millis=50, model_version="3"),
        },
        "llm": {
            "q1": Routing(["a.md", "x.md", "y.md"], intent="policy", classify_millis=400, tokens_in=100, tokens_out=5),
            "q2": Routing(["b.md", "x.md", "y.md"], intent="policy", classify_millis=600, tokens_in=120, tokens_out=6),
        },
    }
    answers.update(overrides)
    return FakeIntentPreview(answers, DEFAULT_DOCS)


def _global(report, variant: str, k: int):  # type: ignore[no-untyped-def]
    summary = next(item for item in report.variants if item.variant == variant)
    return next(row for row in summary.scopes if row.scope == "global" and row.k == k)


def test_every_variant_is_measured_against_the_search_without_a_classifier() -> None:
    report = compare_intents(CASES, _fake(), ks=(1, 3), limit=3)

    assert [item.variant for item in report.variants] == ["none", "rules", "model", "llm"]
    rules = _global(report, "rules", 1)
    assert rules.recall_before == 0.5  # none: only q2 has the expected document first
    assert rules.recall_after == 1.0
    assert rules.recall_delta == 0.5
    model = _global(report, "model", 1)
    assert model.recall_after == 0.5  # the model sent q2 to the wrong place
    assert model.recall_delta == 0.0
    assert _global(report, "none", 1).recall_delta == 0.0


def test_the_metrics_are_given_by_category_too() -> None:
    report = compare_intents(CASES, _fake(), ks=(1,), limit=3)

    rules = next(item for item in report.variants if item.variant == "rules")
    scopes = {row.scope for row in rules.scopes}
    assert {"global", "category:payments", "category:returns", "segment:single_turn"} <= scopes
    payments = next(row for row in rules.scopes if row.scope == "category:payments")
    assert payments.recall_delta == 1.0


def test_none_is_always_measured_first_and_once_even_when_it_is_not_asked_for() -> None:
    preview = _fake()

    report = compare_intents(CASES, preview, ks=(1,), limit=3, variants=("model", "rules", "none", "rules"))

    assert [item.variant for item in report.variants] == ["none", "model", "rules"]
    assert [call[2] for call in preview.calls[:2]] == ["none", "none"]
    assert {call[2] for call in preview.calls} == {"none", "model", "rules"}


def test_the_same_question_is_asked_with_the_same_limit_for_every_variant() -> None:
    preview = _fake()

    compare_intents(CASES, preview, ks=(1,), limit=3)

    assert {call[1] for call in preview.calls} == {3}
    assert sorted({call[0] for call in preview.calls}) == ["q1", "q2"]
    assert len(preview.calls) == 8


def test_the_latency_of_the_classification_comes_from_the_chat_and_the_call_is_timed_here() -> None:
    report = compare_intents(CASES, _fake(), ks=(1,), limit=3)

    model = next(item for item in report.variants if item.variant == "model")
    assert model.classify_p50 == 30.0
    assert model.classify_p95 == 50.0
    assert model.total_p95 >= model.total_p50 >= 0.0


def test_the_tokens_and_the_cost_are_those_of_the_llm_and_zero_for_the_others() -> None:
    report = compare_intents(CASES, _fake(), ks=(1,), limit=3, price_in=2.0, price_out=10.0)

    by_variant = {item.variant: item for item in report.variants}
    assert by_variant["llm"].tokens_in == 220
    assert by_variant["llm"].tokens_out == 11
    assert by_variant["llm"].cost == pytest.approx((220 * 2.0 + 11 * 10.0) / 1_000_000)
    for name in ("none", "rules", "model"):
        assert by_variant[name].tokens_in == 0
        assert by_variant[name].cost == 0.0


def test_the_cost_is_zero_by_default() -> None:
    report = compare_intents(CASES, _fake(), ks=(1,), limit=3)

    assert next(item for item in report.variants if item.variant == "llm").cost == 0.0


def test_the_cases_routed_with_a_filter_and_without_it_are_counted_with_the_reason() -> None:
    answers = {
        "model": {
            "q1": Routing(["a.md"], intent="policy", model_version="3"),
            "q2": Routing(["b.md"], fallback="low_confidence", model_version="3"),
        }
    }
    report = compare_intents(CASES, _fake(**answers), ks=(1,), limit=3, variants=("model",))

    model = next(item for item in report.variants if item.variant == "model")
    assert model.routed == 1
    assert model.unrouted == (("low_confidence", 1),)


def test_a_relaxation_is_counted() -> None:
    answers = {"rules": {"q1": Routing(["a.md"], relaxed=True), "q2": Routing(["b.md"])}}

    report = compare_intents(CASES, _fake(**answers), ks=(1,), limit=3, variants=("rules",))

    assert next(item for item in report.variants if item.variant == "rules").relaxed == 1


def test_the_agreement_is_where_each_pair_sends_the_same_question() -> None:
    report = compare_intents(CASES, _fake(), ks=(1,), limit=3)

    pairs = {(row.first, row.second): row for row in report.agreement}
    assert set(pairs) == {("rules", "model"), ("rules", "llm"), ("model", "llm")}
    assert pairs[("rules", "llm")].agree == 2
    assert pairs[("rules", "model")].agree == 1  # q2: policy vs product
    assert pairs[("rules", "model")].ratio == 0.5


def test_two_unfiltered_answers_agree() -> None:
    answers = {
        "rules": {"q1": Routing(["a.md"], fallback="low_confidence"), "q2": Routing(["b.md"])},
        "model": {"q1": Routing(["a.md"], fallback="unmapped_class", model_version="3"), "q2": Routing(["b.md"])},
    }

    report = compare_intents(CASES, _fake(**answers), ks=(1,), limit=3, variants=("rules", "model"))

    assert report.agreement[0].agree == 2


def test_the_model_version_is_the_one_the_chat_reported() -> None:
    assert compare_intents(CASES, _fake(), ks=(1,), limit=3).model_version == "3"


def test_a_model_that_changed_during_the_run_is_reported_as_mixed() -> None:
    answers = {
        "model": {
            "q1": Routing(["a.md"], model_version="3"),
            "q2": Routing(["b.md"], model_version="4"),
        }
    }

    report = compare_intents(CASES, _fake(**answers), ks=(1,), limit=3, variants=("model",))

    assert report.model_version == "mixed: 3, 4"


def test_without_the_model_variant_there_is_no_version() -> None:
    assert compare_intents(CASES, _fake(), ks=(1,), limit=3, variants=("rules",)).model_version is None


def test_a_variant_that_fails_in_every_case_aborts_and_names_it() -> None:
    answers = {"model": {"q1": Routing(["x.md"], fallback="error"), "q2": Routing(["x.md"], fallback="error")}}

    with pytest.raises(MeasurementError, match="'model'.*falló en los 2 casos"):
        compare_intents(CASES, _fake(**answers), ks=(1,), limit=3)


def test_a_variant_that_times_out_in_every_case_aborts_too() -> None:
    answers = {"llm": {"q1": Routing(["x.md"], fallback="timeout"), "q2": Routing(["x.md"], fallback="timeout")}}

    with pytest.raises(MeasurementError, match="'llm'"):
        compare_intents(CASES, _fake(**answers), ks=(1,), limit=3)


def test_a_variant_that_fails_in_some_cases_is_measured_and_the_failures_are_counted() -> None:
    answers = {"model": {"q1": Routing(["a.md"], model_version="3"), "q2": Routing(["x.md"], fallback="timeout")}}

    report = compare_intents(CASES, _fake(**answers), ks=(1,), limit=3, variants=("model",))

    assert next(item for item in report.variants if item.variant == "model").unrouted == (("timeout", 1),)


def test_a_chat_that_does_not_know_the_classifier_field_is_reported_naming_the_variant() -> None:
    preview = _fake()
    preview.omit_block_for = {"rules"}

    with pytest.raises(MeasurementError, match="'rules'.*bloque 'intent'"):
        compare_intents(CASES, preview, ks=(1,), limit=3)


def test_an_error_of_the_chat_is_reported_with_the_variant_and_the_case() -> None:
    class Broken:
        def preview(self, *args: object, **kwargs: object) -> None:
            raise MeasurementError("conexión rechazada")

    with pytest.raises(MeasurementError, match="'none'.*S-01.*conexión rechazada"):
        compare_intents(CASES, Broken(), ks=(1,), limit=3)  # type: ignore[arg-type]


def test_the_cases_without_expected_documents_are_excluded() -> None:
    from shoplab_eval.golden import GoldenCase

    unanswered = GoldenCase(id="S-03", question="q3", reference_answer="r", expected_documents=(), category="off_topic")

    report = compare_intents([*CASES, unanswered], _fake(), ks=(1,), limit=3)

    assert report.excluded == 1
    assert {row.case_id for row in report.cases} == {"S-01", "S-02"}


def test_two_runs_with_the_same_answers_give_the_same_quality_metrics() -> None:
    first = compare_intents(CASES, _fake(), ks=(1, 3), limit=3)
    second = compare_intents(CASES, _fake(), ks=(1, 3), limit=3)

    assert [item.scopes for item in first.variants] == [item.scopes for item in second.variants]
