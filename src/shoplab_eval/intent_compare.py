"""Comparison of the intent classifiers that route the search (specs/LAB-121, US5).

Every variant (``none``, ``rules``, ``model`` and ``llm``) asks the chat's retrieval preview the same question with the
same history, limit and search mode, so the only difference is what routes the search. The quality metrics are those
of LAB-28 and each variant is measured against ``none``; the latency of the classification comes from the chat and the
latency of the call is measured here, from the caller's side. The golden has no expected intent, so what is reported
is the quality of the retrieval and how much the variants agree on where to send each question, never an accuracy.
"""

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from shoplab_eval.constants import INTENT_FAILED_REASONS, INTENT_UNFILTERED, INTENT_VARIANT_NONE
from shoplab_eval.errors import MeasurementError
from shoplab_eval.golden import GoldenCase
from shoplab_eval.rerank_compare import percentile
from shoplab_eval.retrieval_compare import (
    DEFAULT_SEARCH_MODE,
    ComparisonScopeRow,
    IntentPreviewInfo,
    PreviewClient,
    RetrievalPreviewResult,
    build_scope_rows,
)
from shoplab_eval.retrieval_metrics import compute_case_metrics, distinct_documents


@dataclass(frozen=True)
class IntentCaseRow:
    case_id: str
    category: str
    segment: str
    variant: str
    expected_documents: tuple[str, ...]
    docs: tuple[str, ...]
    recall: float
    routed: str
    predicted_class: str | None
    confidence: float | None
    fallback: str
    filtered: bool
    relaxed: bool
    classify_millis: int
    total_millis: float
    tokens_in: int | None
    tokens_out: int | None


@dataclass(frozen=True)
class VariantSummary:
    variant: str
    cases: int
    # Metrics of this variant against ``none`` (``before`` is ``none``, ``after`` is this variant).
    scopes: tuple[ComparisonScopeRow, ...]
    classify_p50: float
    classify_p95: float
    total_p50: float
    total_p95: float
    tokens_in: int
    tokens_out: int
    cost: float
    routed: int
    unrouted: tuple[tuple[str, int], ...]
    relaxed: int


@dataclass(frozen=True)
class AgreementRow:
    first: str
    second: str
    agree: int
    cases: int

    @property
    def ratio(self) -> float:
        return round(self.agree / self.cases, 4) if self.cases else 0.0


@dataclass(frozen=True)
class IntentComparisonReport:
    ks: tuple[int, ...]
    limit: int
    search_mode: str
    variants: tuple[VariantSummary, ...]
    cases: tuple[IntentCaseRow, ...]
    agreement: tuple[AgreementRow, ...]
    model_version: str | None
    excluded: int
    price_in: float
    price_out: float


def _timed(call: Any) -> tuple[Any, float]:
    started = time.perf_counter()
    result = call()
    return result, (time.perf_counter() - started) * 1000


def _routed(info: IntentPreviewInfo | None) -> str:
    return info.intent if info is not None and info.filtered and info.intent else INTENT_UNFILTERED


def _ordered(variants: Sequence[str]) -> list[str]:
    """``none`` first and once: it is the baseline of every delta."""
    return [INTENT_VARIANT_NONE, *[v for v in dict.fromkeys(variants) if v != INTENT_VARIANT_NONE]]


def _ask(client: PreviewClient, case: GoldenCase, variant: str, limit: int, search_mode: str) -> tuple[Any, float]:
    try:
        return _timed(lambda: client.preview(case.question, case.history, limit, search_mode, classifier=variant))
    except MeasurementError as error:
        raise MeasurementError(f"La variante '{variant}' no se pudo medir en el caso {case.id}: {error}") from error


def _check_answered(variant: str, results: Sequence[RetrievalPreviewResult]) -> None:
    """A variant that never answered measures nothing: no partial report is written for it (FR-026)."""
    if not results or variant == INTENT_VARIANT_NONE:
        return
    if any(result.intent is None for result in results):
        raise MeasurementError(
            f"La variante '{variant}' no se pudo medir: el chat no devolvió el bloque 'intent' "
            "(¿corre una versión anterior a LAB-121 o sin la vista previa activada?)."
        )
    reasons = Counter(result.intent.fallback for result in results if result.intent is not None)
    if all(result.intent is not None and result.intent.fallback in INTENT_FAILED_REASONS for result in results):
        detail = ", ".join(f"{reason}: {count}" for reason, count in sorted(reasons.items()))
        raise MeasurementError(
            f"La variante '{variant}' no se pudo medir: falló en los {len(results)} casos ({detail}). "
            "Comprueba que su clasificador esté disponible (p. ej. ml-service con champion, o la pasarela del LLM)."
        )


def compare_intents(
    cases: Sequence[GoldenCase],
    client: PreviewClient,
    ks: Sequence[int],
    limit: int,
    search_mode: str = DEFAULT_SEARCH_MODE,
    variants: Sequence[str] = ("none", "rules", "model", "llm"),
    price_in: float = 0.0,
    price_out: float = 0.0,
) -> IntentComparisonReport:
    """Asks every variant for every measurable case and computes metrics, latency, cost, routing and agreement."""
    measurable = [case for case in cases if case.expected_documents]
    excluded = sum(1 for case in cases if not case.expected_documents and not case.is_conversation)
    max_k = max(ks) if ks else limit
    names = _ordered(variants)

    metrics_by_variant: dict[str, dict[str, Any]] = {name: {} for name in names}
    rows_by_variant: dict[str, list[IntentCaseRow]] = {name: [] for name in names}
    versions: list[str | None] = []
    for name in names:
        results: list[RetrievalPreviewResult] = []
        for case in measurable:
            result, total_millis = _ask(client, case, name, limit, search_mode)
            results.append(result)
            docs = distinct_documents(result.sources)
            metrics = compute_case_metrics(case.expected_documents, docs, ks)
            metrics_by_variant[name][case.id] = metrics
            info = result.intent
            if info is not None:
                versions.append(info.model_version)
            rows_by_variant[name].append(
                IntentCaseRow(
                    case_id=case.id,
                    category=case.category,
                    segment="conversational" if case.is_conversational else "single_turn",
                    variant=name,
                    expected_documents=case.expected_documents,
                    docs=docs,
                    recall=metrics.recall[max_k],
                    routed=_routed(info),
                    predicted_class=info.predicted_class if info else None,
                    confidence=info.confidence if info else None,
                    fallback=info.fallback if info else "disabled",
                    filtered=info.filtered if info else False,
                    relaxed=info.relaxed if info else False,
                    classify_millis=info.classify_millis if info else 0,
                    total_millis=round(total_millis, 1),
                    tokens_in=info.tokens_in if info else None,
                    tokens_out=info.tokens_out if info else None,
                )
            )
        _check_answered(name, results)

    summaries = tuple(
        _summarize(name, rows_by_variant[name], measurable, metrics_by_variant, ks, price_in, price_out)
        for name in names
    )
    all_rows = tuple(row for name in names for row in rows_by_variant[name])
    return IntentComparisonReport(
        ks=tuple(ks),
        limit=limit,
        search_mode=search_mode,
        variants=summaries,
        cases=all_rows,
        agreement=_agreement(names, rows_by_variant),
        model_version=_model_version(versions),
        excluded=excluded,
        price_in=price_in,
        price_out=price_out,
    )


def _model_version(versions: Sequence[str | None]) -> str | None:
    """The version of the model that answered; ``mixed`` when it changed in the middle of the run."""
    distinct = sorted({version for version in versions if version})
    if not distinct:
        return None
    return distinct[0] if len(distinct) == 1 else "mixed: " + ", ".join(distinct)


def _summarize(
    name: str,
    rows: Sequence[IntentCaseRow],
    measurable: Sequence[GoldenCase],
    metrics_by_variant: dict[str, dict[str, Any]],
    ks: Sequence[int],
    price_in: float,
    price_out: float,
) -> VariantSummary:
    scopes = build_scope_rows(measurable, metrics_by_variant[INTENT_VARIANT_NONE], metrics_by_variant[name], ks)
    classify = [float(row.classify_millis) for row in rows if name != INTENT_VARIANT_NONE]
    totals = [row.total_millis for row in rows]
    tokens_in = sum(row.tokens_in or 0 for row in rows)
    tokens_out = sum(row.tokens_out or 0 for row in rows)
    unrouted = Counter(row.fallback for row in rows if not row.filtered)
    return VariantSummary(
        variant=name,
        cases=len(rows),
        scopes=tuple(scopes),
        classify_p50=round(percentile(classify, 50), 1),
        classify_p95=round(percentile(classify, 95), 1),
        total_p50=round(percentile(totals, 50), 1),
        total_p95=round(percentile(totals, 95), 1),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost=round((tokens_in * price_in + tokens_out * price_out) / 1_000_000, 6),
        routed=sum(1 for row in rows if row.filtered),
        unrouted=tuple(sorted(unrouted.items())),
        relaxed=sum(1 for row in rows if row.relaxed),
    )


def _agreement(names: Sequence[str], rows_by_variant: dict[str, list[IntentCaseRow]]) -> tuple[AgreementRow, ...]:
    """Where each pair of classifiers sends the same question: the same intent, or both without a filter."""
    classifiers = [name for name in names if name != INTENT_VARIANT_NONE]
    result: list[AgreementRow] = []
    for index, first in enumerate(classifiers):
        for second in classifiers[index + 1 :]:
            pairs = list(zip(rows_by_variant[first], rows_by_variant[second], strict=True))
            result.append(AgreementRow(first, second, sum(1 for a, b in pairs if a.routed == b.routed), len(pairs)))
    return tuple(result)
