"""Before/after retrieval comparison for LAB-37 query rewriting and multi-query (specs/LAB-37, US3)."""

import csv
import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from shoplab_eval.constants import DEFAULT_TIMEOUT_SECONDS
from shoplab_eval.errors import MeasurementError
from shoplab_eval.golden import ConversationTurnInput, GoldenCase
from shoplab_eval.retrieval_metrics import compute_case_metrics, distinct_documents
from shoplab_eval.search_client import Searcher

DEFAULT_SEARCH_MODE = "VECTOR"


@dataclass(frozen=True)
class IntentPreviewInfo:
    """How the requested classifier routed the search (``intent`` block of the preview, LAB-121)."""

    classifier: str
    predicted_class: str | None
    intent: str | None
    confidence: float | None
    model_version: str | None
    fallback: str
    filtered: bool
    relaxed: bool
    classify_millis: int
    tokens_in: int | None = None
    tokens_out: int | None = None


@dataclass(frozen=True)
class RetrievalPreviewResult:
    """Output of ``POST /api/v1/chat/retrieval-preview``."""

    standalone_query: str
    queries: tuple[str, ...]
    rewritten: bool
    fallback_reason: str | None
    sources: tuple[str, ...]
    # LAB-38: what the reranking step did; absent when the request did not ask for it.
    reranked: bool = False
    rerank_millis: int | None = None
    rerank_fallback_reason: str | None = None
    candidates: int = 0
    # LAB-121: how the classifier routed the search; absent when the request did not ask for one.
    intent: IntentPreviewInfo | None = None


class PreviewClient(Protocol):
    """Protocol for retrieval preview so tests can swap HTTP with a deterministic fake."""

    def preview(
        self,
        question: str,
        history: Sequence[ConversationTurnInput],
        limit: int,
        search_mode: str = DEFAULT_SEARCH_MODE,
        rerank: bool | None = None,
        classifier: str | None = None,
    ) -> RetrievalPreviewResult: ...


class HttpRetrievalPreviewClient:
    """Calls ``POST /api/v1/chat/retrieval-preview`` on ``shoplab-chat-service``."""

    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def preview(
        self,
        question: str,
        history: Sequence[ConversationTurnInput],
        limit: int,
        search_mode: str = DEFAULT_SEARCH_MODE,
        rerank: bool | None = None,
        classifier: str | None = None,
    ) -> RetrievalPreviewResult:
        url = f"{self.base_url}/api/v1/chat/retrieval-preview"
        body_to_send: dict[str, Any] = {
            "question": question,
            "history": [{"question": t.question, "answer": t.answer} for t in history],
            "limit": limit,
            "searchMode": search_mode,
        }
        if rerank is not None:
            # Only when asked, so a chat that predates LAB-38 gets exactly the request it always got.
            body_to_send["rerank"] = rerank
        if classifier is not None:
            # Same rule: a chat that predates LAB-121 gets exactly the request it always got.
            body_to_send["classifier"] = classifier
        payload = json.dumps(body_to_send).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise MeasurementError(f"Error llamando a {url}: {error}") from error
        hits = body.get("hits") or []
        return RetrievalPreviewResult(
            standalone_query=str(body.get("standaloneQuery", question)),
            queries=tuple(str(q) for q in (body.get("queries") or (question,))),
            rewritten=bool(body.get("rewritten", False)),
            fallback_reason=body.get("fallbackReason"),
            sources=tuple(str(hit["source"]) for hit in hits),
            reranked=bool(body.get("reranked", False)),
            rerank_millis=body.get("rerankMillis"),
            rerank_fallback_reason=body.get("rerankFallbackReason"),
            candidates=int(body.get("candidates", 0)),
            intent=_intent_info(body.get("intent")),
        )


def _intent_info(block: dict[str, Any] | None) -> IntentPreviewInfo | None:
    if not block:
        return None
    return IntentPreviewInfo(
        classifier=str(block.get("classifier", "")),
        predicted_class=block.get("predictedClass"),
        intent=block.get("intent"),
        confidence=block.get("confidence"),
        model_version=block.get("modelVersion"),
        fallback=str(block.get("fallback", "none")),
        filtered=bool(block.get("filtered", False)),
        relaxed=bool(block.get("relaxed", False)),
        classify_millis=int(block.get("classifyMillis", 0)),
        tokens_in=block.get("tokensIn"),
        tokens_out=block.get("tokensOut"),
    )


@dataclass(frozen=True)
class ComparisonCaseRow:
    case_id: str
    category: str
    segment: str
    expected_documents: tuple[str, ...]
    before_docs: tuple[str, ...]
    after_docs: tuple[str, ...]
    recall_before: float
    recall_after: float
    recall_delta: float
    queries_used: tuple[str, ...]
    fallback_reason: str | None


@dataclass(frozen=True)
class ComparisonScopeRow:
    scope: str
    k: int
    recall_before: float
    recall_after: float
    recall_delta: float
    hit_rate_before: float
    hit_rate_after: float
    hit_rate_delta: float
    mrr_before: float
    mrr_after: float
    mrr_delta: float
    cases: int


@dataclass(frozen=True)
class BeforeAfterComparisonReport:
    ks: tuple[int, ...]
    scopes: tuple[ComparisonScopeRow, ...]
    cases: tuple[ComparisonCaseRow, ...]
    excluded: int


def _baseline_query(case: GoldenCase) -> str:
    if not case.history:
        return case.question
    return f"{case.history[-1].question}\n{case.question}"


def build_scope_rows(
    measurable: Sequence[GoldenCase],
    before_by_case: dict[str, Any],
    after_by_case: dict[str, Any],
    ks: Sequence[int],
) -> list[ComparisonScopeRow]:
    """Averages before/after metrics over the whole set, each segment and each category."""
    scope_groups: list[tuple[str, list[GoldenCase]]] = [("global", measurable)]
    for seg_name, pred in (
        ("segment:single_turn", lambda c: not c.is_conversational),
        ("segment:conversational", lambda c: c.is_conversational),
    ):
        group = [c for c in measurable if pred(c)]
        if group:
            scope_groups.append((seg_name, group))
    for cat in sorted({c.category for c in measurable}):
        scope_groups.append((f"category:{cat}", [c for c in measurable if c.category == cat]))

    scope_rows: list[ComparisonScopeRow] = []
    for scope_name, group in scope_groups:
        n = len(group)
        if n == 0:
            continue
        mrr_b = sum(before_by_case[c.id].reciprocal_rank for c in group) / n
        mrr_a = sum(after_by_case[c.id].reciprocal_rank for c in group) / n
        for k in ks:
            rec_b = sum(before_by_case[c.id].recall[k] for c in group) / n
            rec_a = sum(after_by_case[c.id].recall[k] for c in group) / n
            hit_b = sum(before_by_case[c.id].hit[k] for c in group) / n
            hit_a = sum(after_by_case[c.id].hit[k] for c in group) / n
            scope_rows.append(
                ComparisonScopeRow(
                    scope=scope_name,
                    k=k,
                    recall_before=round(rec_b, 4),
                    recall_after=round(rec_a, 4),
                    recall_delta=round(rec_a - rec_b, 4),
                    hit_rate_before=round(hit_b, 4),
                    hit_rate_after=round(hit_a, 4),
                    hit_rate_delta=round(hit_a - hit_b, 4),
                    mrr_before=round(mrr_b, 4),
                    mrr_after=round(mrr_a, 4),
                    mrr_delta=round(mrr_a - mrr_b, 4),
                    cases=n,
                )
            )
    return scope_rows


def compare_retrieval(
    cases: Sequence[GoldenCase],
    baseline_searcher: Searcher,
    preview_client: PreviewClient,
    ks: Sequence[int],
    depth: int,
    search_mode: str = DEFAULT_SEARCH_MODE,
) -> BeforeAfterComparisonReport:
    """Runs baseline search vs. rewritten+multi-query preview and computes before/after/delta metrics."""
    measurable = [case for case in cases if case.expected_documents]
    excluded = sum(1 for case in cases if not case.expected_documents and not case.is_conversation)
    max_k = max(ks) if ks else 5

    before_by_case: dict[str, Any] = {}
    after_by_case: dict[str, Any] = {}
    case_rows: list[ComparisonCaseRow] = []

    for case in measurable:
        before_resp = baseline_searcher.search(_baseline_query(case), depth, search_mode)
        before_docs = distinct_documents(hit.source for hit in before_resp.hits)
        before_metrics = compute_case_metrics(case.expected_documents, before_docs, ks)

        after_resp = preview_client.preview(case.question, case.history, depth, search_mode)
        after_docs = distinct_documents(after_resp.sources)
        after_metrics = compute_case_metrics(case.expected_documents, after_docs, ks)

        before_by_case[case.id] = before_metrics
        after_by_case[case.id] = after_metrics
        segment = "conversational" if case.is_conversational else "single_turn"
        r_before = before_metrics.recall[max_k]
        r_after = after_metrics.recall[max_k]
        case_rows.append(
            ComparisonCaseRow(
                case_id=case.id,
                category=case.category,
                segment=segment,
                expected_documents=case.expected_documents,
                before_docs=before_docs,
                after_docs=after_docs,
                recall_before=r_before,
                recall_after=r_after,
                recall_delta=round(r_after - r_before, 4),
                queries_used=after_resp.queries,
                fallback_reason=after_resp.fallback_reason,
            )
        )

    scope_rows = build_scope_rows(measurable, before_by_case, after_by_case, ks)

    return BeforeAfterComparisonReport(
        ks=tuple(ks),
        scopes=tuple(scope_rows),
        cases=tuple(case_rows),
        excluded=excluded,
    )


def write_comparison_report(report: BeforeAfterComparisonReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    summary_path = out_dir / f"rewrite-comparison-{stamp}.csv"
    cases_path = out_dir / f"rewrite-comparison-cases-{stamp}.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scope",
                "k",
                "recall_before",
                "recall_after",
                "recall_delta",
                "hit_rate_before",
                "hit_rate_after",
                "hit_rate_delta",
                "mrr_before",
                "mrr_after",
                "mrr_delta",
                "cases",
            ]
        )
        for row in report.scopes:
            writer.writerow(
                [
                    row.scope,
                    row.k,
                    row.recall_before,
                    row.recall_after,
                    row.recall_delta,
                    row.hit_rate_before,
                    row.hit_rate_after,
                    row.hit_rate_delta,
                    row.mrr_before,
                    row.mrr_after,
                    row.mrr_delta,
                    row.cases,
                ]
            )

    with cases_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case_id",
                "category",
                "segment",
                "expected_documents",
                "before_docs",
                "after_docs",
                "recall_before",
                "recall_after",
                "recall_delta",
                "queries_used",
                "fallback_reason",
            ]
        )
        for c in report.cases:
            writer.writerow(
                [
                    c.case_id,
                    c.category,
                    c.segment,
                    "|".join(c.expected_documents),
                    "|".join(c.before_docs),
                    "|".join(c.after_docs),
                    c.recall_before,
                    c.recall_after,
                    c.recall_delta,
                    "|".join(c.queries_used),
                    c.fallback_reason or "",
                ]
            )

    return summary_path, cases_path


def format_comparison_report(report: BeforeAfterComparisonReport) -> str:
    lines = [
        "=== Comparación Recall@k Antes vs. Después (LAB-37) ===",
        f"Casos medibles: {len(report.cases)} | Excluidos: {report.excluded}",
    ]
    for row in report.scopes:
        lines.append(
            f"[{row.scope} @k={row.k}] recall: {row.recall_before:.4f} -> {row.recall_after:.4f} "
            f"(delta {row.recall_delta:+.4f}) | hit_rate: {row.hit_rate_before:.4f} -> {row.hit_rate_after:.4f} "
            f"({row.hit_rate_delta:+.4f}) | MRR: {row.mrr_before:.4f} -> {row.mrr_after:.4f} "
            f"({row.mrr_delta:+.4f}) | n={row.cases}"
        )
    return "\n".join(lines)
