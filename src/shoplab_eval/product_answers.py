"""Checks of the answers to product questions (specs/LAB-144 of shoplab-helpdesk): deterministic, without a judge.

The golden dataset points to documents of the knowledge base, and products are not among them. These cases only need a
question: what an answer must carry is checked against the sources the same turn delivered. The chat model is not
deterministic, so each case is asked several times.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from shoplab_eval.chat_client import ChatClient, ChatTurn
from shoplab_eval.constants import CITATION_PATTERN
from shoplab_eval.errors import InvalidGoldenError, Issue, MeasurementError
from shoplab_eval.quality_run import request_id_for

DEFAULT_CASES_PATH = Path(__file__).resolve().parents[2] / "product-answers.jsonl"
DEFAULT_REPEAT = 10
MAX_REPEAT = 50
MIN_WORDS = 4
_ANSWER_PREVIEW = 160

_CASE_ID = re.compile(r"P\d{3}")
_CITATION = re.compile(CITATION_PATTERN)
_WORD = re.compile(r"\w{2,}")
_INTERNAL_MECHANICS = re.compile(r"\b(?:contexto|fragmentos?)\b", re.IGNORECASE)
_AVAILABILITY = re.compile(
    r"disponib|dispon[íi]ve|en stock|em estoque|existencias|unidades|agotad|esgotad", re.IGNORECASE
)
_SOURCE_PRICE = re.compile(r"Precio de referencia: (\d+(?:\.\d+)?)")
_AMOUNT = r"(\d{1,3}(?:\.\d{3})+,\d{2}|\d+(?:[.,]\d{1,2})?)"
_SAID_PRICE = re.compile(rf"R\$\s*{_AMOUNT}|{_AMOUNT}\s*(?:R\$|BRL|reales|reais)", re.IGNORECASE)


@dataclass(frozen=True)
class ProductCase:
    id: str
    question: str


@dataclass(frozen=True)
class AttemptResult:
    """One turn of one case. ``defects`` empty means the answer meets the contract."""

    case_id: str
    attempt: int
    request_id: str
    answer: str
    defects: tuple[str, ...]


def load_product_cases(path: Path = DEFAULT_CASES_PATH) -> list[ProductCase]:
    """The cases of ``path``, one JSON object per line. Raises ``InvalidGoldenError`` with every problem found."""
    cases: list[ProductCase] = []
    issues: list[Issue] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        problem = _case_problem(line, seen)
        if problem:
            issues.append(Issue("P-CASE", f"LINE {number}", problem, number))
            continue
        data = json.loads(line)
        seen.add(data["id"])
        cases.append(ProductCase(data["id"], data["question"]))
    if not cases and not issues:
        issues.append(Issue("P-EMPTY", "SET", "no hay ningún caso"))
    if issues:
        raise InvalidGoldenError(issues)
    return cases


def _case_problem(line: str, seen: set[str]) -> str | None:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return "no es JSON"
    if not isinstance(data, dict) or set(data) != {"id", "question"}:
        return "debe ser un objeto con exactamente las claves id y question"
    if not isinstance(data["id"], str) or not _CASE_ID.fullmatch(data["id"]):
        return "id debe ser P seguida de tres dígitos"
    if data["id"] in seen:
        return f"id repetido: {data['id']}"
    if not isinstance(data["question"], str) or not data["question"].strip():
        return "question no puede estar vacía"
    return None


def find_defects(turn: ChatTurn) -> tuple[str, ...]:
    """What the answer of one turn is missing, in the order of the contract."""
    answer = turn.answer
    prices = {float(price) for item in turn.context for price in _SOURCE_PRICE.findall(item.text)}
    said = {_amount(first or second) for first, second in _SAID_PRICE.findall(answer)}
    checks = (
        ("no_sources", not turn.context),
        ("no_content", len(_WORD.findall(_CITATION.sub(" ", answer))) < MIN_WORDS),
        ("internal_mechanics", bool(_INTERNAL_MECHANICS.search(answer))),
        ("no_citation", not _CITATION.search(answer)),
        ("no_price", bool(prices) and not prices & said),
        ("no_availability", not _AVAILABILITY.search(answer)),
    )
    return tuple(name for name, failed in checks if failed)


def _amount(written: str) -> float:
    """``1.299,90``, ``9,99`` and ``9.99`` as numbers."""
    if "," in written:
        written = written.replace(".", "").replace(",", ".")
    return float(written)


def measure_products(
    cases: Sequence[ProductCase],
    chat: ChatClient,
    repeat: int,
    run_id: str,
    progress: Callable[[str], None] = lambda _: None,
) -> list[AttemptResult]:
    """Asks every case ``repeat`` times. Raises ``MeasurementError`` (naming the case) when a turn cannot be had."""
    results = []
    for case in cases:
        for attempt in range(1, repeat + 1):
            progress(f"{case.id} intento {attempt}/{repeat}")
            try:
                turn = chat.ask(case.question, request_id_for(run_id, f"{case.id}-{attempt}"))
            except MeasurementError as error:
                raise MeasurementError(f"Falló el turno del caso {case.id}: {error}") from error
            results.append(AttemptResult(case.id, attempt, turn.request_id, turn.answer, find_defects(turn)))
    return results


def format_products_report(results: Sequence[AttemptResult]) -> str:
    """The failed attempts, one per line, and the totals by defect."""
    failed = [result for result in results if result.defects]
    lines = [
        f"{result.case_id} #{result.attempt}: {', '.join(result.defects)} | "
        f"{' '.join(result.answer.split())[:_ANSWER_PREVIEW]}"
        for result in failed
    ]
    totals = Counter(defect for result in failed for defect in result.defects)
    lines.append(f"{len(results)} intentos, {len(failed)} con defectos")
    lines.extend(f"  {defect}: {count}" for defect, count in totals.most_common())
    return "\n".join(lines)
