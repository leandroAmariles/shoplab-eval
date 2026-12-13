"""CSV and Markdown output of the intent comparison (specs/LAB-121, US5), in the shape of ``rerank-compare``.

Two CSV files (one row per variant and scope, one per variant and case) and a Markdown summary that declares what the
decision depends on: the model version, the threshold, the golden, k, the limit and the date.
"""

import csv
from datetime import UTC, datetime
from pathlib import Path

from shoplab_eval.constants import INTENT_FILE_PREFIX, INTENT_VARIANT_NONE
from shoplab_eval.intent_compare import IntentComparisonReport


def write_intent_report(
    report: IntentComparisonReport,
    out_dir: Path,
    golden: Path | None = None,
    threshold: float | None = None,
    now: datetime | None = None,
) -> tuple[Path, Path, Path]:
    """Writes the scopes, the cases and the summary; returns their paths in that order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    moment = now or datetime.now(UTC)
    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    scopes_path = out_dir / f"{INTENT_FILE_PREFIX}-{stamp}.csv"
    cases_path = out_dir / f"{INTENT_FILE_PREFIX}-cases-{stamp}.csv"
    summary_path = out_dir / f"{INTENT_FILE_PREFIX}-{stamp}.md"

    with scopes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "variant", "scope", "k", "recall", "recall_delta", "hit_rate", "hit_rate_delta", "mrr", "mrr_delta",
                "cases",
            ]
        )  # fmt: skip
        for variant in report.variants:
            for row in variant.scopes:
                writer.writerow(
                    [
                        variant.variant, row.scope, row.k, row.recall_after, row.recall_delta, row.hit_rate_after,
                        row.hit_rate_delta, row.mrr_after, row.mrr_delta, row.cases,
                    ]
                )  # fmt: skip

    with cases_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case_id", "category", "segment", "variant", "expected_documents", "docs", "recall", "routed",
                "predicted_class", "confidence", "fallback", "filtered", "relaxed", "classify_millis", "total_millis",
                "tokens_in", "tokens_out",
            ]
        )  # fmt: skip
        for case in report.cases:
            writer.writerow(
                [
                    case.case_id, case.category, case.segment, case.variant, "|".join(case.expected_documents),
                    "|".join(case.docs), case.recall, case.routed, case.predicted_class or "",
                    "" if case.confidence is None else case.confidence, case.fallback, case.filtered, case.relaxed,
                    case.classify_millis, case.total_millis, "" if case.tokens_in is None else case.tokens_in,
                    "" if case.tokens_out is None else case.tokens_out,
                ]
            )  # fmt: skip

    summary_path.write_text(format_intent_report(report, golden, threshold, moment), encoding="utf-8")
    return scopes_path, cases_path, summary_path


def format_intent_report(
    report: IntentComparisonReport,
    golden: Path | None = None,
    threshold: float | None = None,
    now: datetime | None = None,
) -> str:
    moment = now or datetime.now(UTC)
    cases = len({case.case_id for case in report.cases})
    lines = [
        "# Clasificador de intención: sin clasificador vs. reglas vs. modelo vs. LLM (LAB-121)",
        "",
        f"- Fecha: {moment.strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Golden: {golden.name if golden else 'n/d'} | casos medibles: {cases} | excluidos: {report.excluded}",
        f"- k: {', '.join(str(k) for k in report.ks)} | fragmentos entregados: {report.limit} | "
        f"búsqueda: {report.search_mode}",
        f"- Versión del modelo (ml-service): {report.model_version or 'n/d'} | "
        f"umbral del modelo: {'n/d' if threshold is None else threshold}",
        f"- Precio del LLM por millón de tokens: entrada {report.price_in} | salida {report.price_out}",
        "",
        "El golden no tiene intención esperada: se informa la calidad de la recuperación y el acuerdo entre variantes,"
        " no una exactitud de clasificación.",
        "",
        "## Calidad de la recuperación (global)",
        "",
        "| variante | k | hit_rate | Δ vs none | recall | Δ vs none | MRR | Δ vs none |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for variant in report.variants:
        for row in variant.scopes:
            if row.scope == "global":
                lines.append(
                    f"| {variant.variant} | {row.k} | {row.hit_rate_after:.4f} | {row.hit_rate_delta:+.4f} | "
                    f"{row.recall_after:.4f} | {row.recall_delta:+.4f} | {row.mrr_after:.4f} | {row.mrr_delta:+.4f} |"
                )
    lines += [
        "",
        "## Latencia (ms) y coste",
        "",
        "| variante | clasificación p50 | clasificación p95 | llamada p50 | llamada p95 | tokens in/out | coste |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant in report.variants:
        classify = "n/d" if variant.variant == INTENT_VARIANT_NONE else None
        lines.append(
            f"| {variant.variant} | {classify or f'{variant.classify_p50:.1f}'} | "
            f"{classify or f'{variant.classify_p95:.1f}'} | {variant.total_p50:.1f} | {variant.total_p95:.1f} | "
            f"{variant.tokens_in}/{variant.tokens_out} | {variant.cost:.6f} |"
        )
    lines += [
        "",
        "## Enrutado",
        "",
        "| variante | con filtro | sin filtro (motivo) | con relajación |",
        "|---|---|---|---|",
    ]
    for variant in report.variants:
        reasons = ", ".join(f"{reason}: {count}" for reason, count in variant.unrouted) or "—"
        lines.append(f"| {variant.variant} | {variant.routed} | {reasons} | {variant.relaxed} |")
    lines += [
        "",
        "## Acuerdo de intención entre variantes",
        "",
        "| par | coinciden | casos | proporción |",
        "|---|---|---|---|",
    ]
    for row in report.agreement:
        lines.append(f"| {row.first} / {row.second} | {row.agree} | {row.cases} | {row.ratio:.4f} |")
    if not report.agreement:
        lines.append("| — | — | — | — |")
    categories = sorted(
        {row.scope for variant in report.variants for row in variant.scopes if row.scope.startswith("category:")}
    )
    if categories:
        lines += [
            "",
            "## Por categoría (recall máximo k, Δ vs none)",
            "",
            "| variante | " + " | ".join(categories) + " |",
        ]
        lines.append("|---|" + "---|" * len(categories))
        max_k = max(report.ks) if report.ks else report.limit
        for variant in report.variants:
            cells = []
            for category in categories:
                row = next((r for r in variant.scopes if r.scope == category and r.k == max_k), None)
                cells.append("n/d" if row is None else f"{row.recall_after:.4f} ({row.recall_delta:+.4f})")
            lines.append(f"| {variant.variant} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
