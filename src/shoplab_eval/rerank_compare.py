"""Before/after comparison of the cross-encoder reranking (specs/LAB-38, US3).

Both sides ask the chat's retrieval preview, so the question is prepared the same way (rewrite, multi-query) and the only
difference is the reranking: *before* is the order of the search cut to ``limit``; *after* is the best ``limit`` of the
candidate pool as the reranker orders them. The latency of each call is measured here, from the caller's side, because
that is the time a person waits for.
"""

import csv
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shoplab_eval.golden import GoldenCase
from shoplab_eval.retrieval_compare import (
    DEFAULT_SEARCH_MODE,
    ComparisonScopeRow,
    PreviewClient,
    build_scope_rows,
)
from shoplab_eval.retrieval_metrics import compute_case_metrics, distinct_documents

PERCENTILES = (50, 95)


@dataclass(frozen=True)
class RerankCaseRow:
    case_id: str
    category: str
    segment: str
    expected_documents: tuple[str, ...]
    before_docs: tuple[str, ...]
    after_docs: tuple[str, ...]
    recall_before: float
    recall_after: float
    recall_delta: float
    before_millis: float
    after_millis: float
    rerank_millis: int | None
    candidates: int
    fallback_reason: str | None


@dataclass(frozen=True)
class LatencyRow:
    """Percentiles of one measured time, in milliseconds."""

    name: str
    samples: int
    p50: float
    p95: float


@dataclass(frozen=True)
class RerankComparisonReport:
    ks: tuple[int, ...]
    limit: int
    scopes: tuple[ComparisonScopeRow, ...]
    cases: tuple[RerankCaseRow, ...]
    latencies: tuple[LatencyRow, ...]
    fallbacks: int
    excluded: int


def percentile(values: Sequence[float], rank: int) -> float:
    """Nearest-rank percentile; 0.0 when there is nothing measured."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(1, math.ceil(rank / 100 * len(ordered)))
    return float(ordered[position - 1])


def _latency(name: str, values: Sequence[float]) -> LatencyRow:
    return LatencyRow(
        name=name,
        samples=len(values),
        p50=round(percentile(values, 50), 1),
        p95=round(percentile(values, 95), 1),
    )


def _timed(call: Any) -> tuple[Any, float]:
    started = time.perf_counter()
    result = call()
    return result, (time.perf_counter() - started) * 1000


def compare_rerank(
    cases: Sequence[GoldenCase],
    preview_client: PreviewClient,
    ks: Sequence[int],
    limit: int,
    search_mode: str = DEFAULT_SEARCH_MODE,
) -> RerankComparisonReport:
    """Runs every measurable case without and with reranking and computes before/after/delta and latency."""
    measurable = [case for case in cases if case.expected_documents]
    excluded = sum(1 for case in cases if not case.expected_documents and not case.is_conversation)
    max_k = max(ks) if ks else limit

    before_by_case: dict[str, Any] = {}
    after_by_case: dict[str, Any] = {}
    rows: list[RerankCaseRow] = []
    for case in measurable:
        before, before_millis = _timed(
            lambda case=case: preview_client.preview(case.question, case.history, limit, search_mode, rerank=False)
        )
        after, after_millis = _timed(
            lambda case=case: preview_client.preview(case.question, case.history, limit, search_mode, rerank=True)
        )
        before_docs = distinct_documents(before.sources)
        after_docs = distinct_documents(after.sources)
        before_metrics = compute_case_metrics(case.expected_documents, before_docs, ks)
        after_metrics = compute_case_metrics(case.expected_documents, after_docs, ks)
        before_by_case[case.id] = before_metrics
        after_by_case[case.id] = after_metrics
        rows.append(
            RerankCaseRow(
                case_id=case.id,
                category=case.category,
                segment="conversational" if case.is_conversational else "single_turn",
                expected_documents=case.expected_documents,
                before_docs=before_docs,
                after_docs=after_docs,
                recall_before=before_metrics.recall[max_k],
                recall_after=after_metrics.recall[max_k],
                recall_delta=round(after_metrics.recall[max_k] - before_metrics.recall[max_k], 4),
                before_millis=round(before_millis, 1),
                after_millis=round(after_millis, 1),
                rerank_millis=after.rerank_millis,
                candidates=after.candidates,
                # A case whose reranker did not answer measures the order of the search, not the reranker.
                fallback_reason=after.rerank_fallback_reason or (None if after.reranked else "NOT_RERANKED"),
            )
        )

    latencies = (
        _latency("request without reranking", [row.before_millis for row in rows]),
        _latency("request with reranking", [row.after_millis for row in rows]),
        _latency("reranking step", [float(row.rerank_millis) for row in rows if row.rerank_millis is not None]),
    )
    return RerankComparisonReport(
        ks=tuple(ks),
        limit=limit,
        scopes=tuple(build_scope_rows(measurable, before_by_case, after_by_case, ks)),
        cases=tuple(rows),
        latencies=latencies,
        fallbacks=sum(1 for row in rows if row.fallback_reason is not None),
        excluded=excluded,
    )


def write_rerank_report(report: RerankComparisonReport, out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    summary_path = out_dir / f"rerank-comparison-{stamp}.csv"
    cases_path = out_dir / f"rerank-comparison-cases-{stamp}.csv"
    latency_path = out_dir / f"rerank-latency-{stamp}.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scope", "k", "recall_before", "recall_after", "recall_delta", "hit_rate_before", "hit_rate_after",
                "hit_rate_delta", "mrr_before", "mrr_after", "mrr_delta", "cases",
            ]
        )  # fmt: skip
        for row in report.scopes:
            writer.writerow(
                [
                    row.scope, row.k, row.recall_before, row.recall_after, row.recall_delta, row.hit_rate_before,
                    row.hit_rate_after, row.hit_rate_delta, row.mrr_before, row.mrr_after, row.mrr_delta, row.cases,
                ]
            )  # fmt: skip

    with cases_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case_id", "category", "segment", "expected_documents", "before_docs", "after_docs", "recall_before",
                "recall_after", "recall_delta", "before_millis", "after_millis", "rerank_millis", "candidates",
                "fallback_reason",
            ]
        )  # fmt: skip
        for case in report.cases:
            writer.writerow(
                [
                    case.case_id, case.category, case.segment, "|".join(case.expected_documents),
                    "|".join(case.before_docs), "|".join(case.after_docs), case.recall_before, case.recall_after,
                    case.recall_delta, case.before_millis, case.after_millis,
                    "" if case.rerank_millis is None else case.rerank_millis, case.candidates,
                    case.fallback_reason or "",
                ]
            )  # fmt: skip

    with latency_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["measure", "samples", "p50_millis", "p95_millis"])
        for latency in report.latencies:
            writer.writerow([latency.name, latency.samples, latency.p50, latency.p95])

    return summary_path, cases_path, latency_path


def format_rerank_report(report: RerankComparisonReport) -> str:
    lines = [
        "=== Reranking con cross-encoder: antes vs. después (LAB-38) ===",
        f"Casos medibles: {len(report.cases)} | Excluidos: {report.excluded} | Fragmentos entregados: {report.limit}",
    ]
    for row in report.scopes:
        lines.append(
            f"[{row.scope} @k={row.k}] recall: {row.recall_before:.4f} -> {row.recall_after:.4f} "
            f"(delta {row.recall_delta:+.4f}) | hit_rate: {row.hit_rate_before:.4f} -> {row.hit_rate_after:.4f} "
            f"({row.hit_rate_delta:+.4f}) | MRR: {row.mrr_before:.4f} -> {row.mrr_after:.4f} "
            f"({row.mrr_delta:+.4f}) | n={row.cases}"
        )
    lines.append("Latencia (ms):")
    for latency in report.latencies:
        lines.append(f"  {latency.name}: p50 {latency.p50:.1f} | p95 {latency.p95:.1f} | n={latency.samples}")
    plain, with_rerank = report.latencies[0], report.latencies[1]
    for label, before, after in (("p50", plain.p50, with_rerank.p50), ("p95", plain.p95, with_rerank.p95)):
        added = after - before
        relative = f"{added / before * 100:+.0f}%" if before else "n/d"
        lines.append(f"  incremento {label} de la solicitud: {added:+.1f} ms ({relative})")
    improved = sum(1 for case in report.cases if case.recall_delta > 0)
    worsened = sum(1 for case in report.cases if case.recall_delta < 0)
    lines.append(
        f"Casos que mejoran: {improved} | empeoran: {worsened} | sin cambio: {len(report.cases) - improved - worsened}"
    )
    if report.fallbacks:
        lines.append(
            f"ATENCIÓN: {report.fallbacks} de {len(report.cases)} casos no pasaron por el reranker (se mantuvo el orden "
            "de la búsqueda); la mejora medida no es válida hasta que el reranker responda en todos."
        )
    return "\n".join(lines)
