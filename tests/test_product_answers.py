"""The checks of the answers to product questions (specs/LAB-144), against a local server that plays the chat."""

import json
from pathlib import Path

import pytest

from fake_backend import FakeBackend, chat_turn, source
from shoplab_eval.__main__ import main
from shoplab_eval.chat_client import ChatTurn, ContextItem
from shoplab_eval.errors import InvalidGoldenError
from shoplab_eval.product_answers import DEFAULT_CASES_PATH, find_defects, load_product_cases

PRICED = "Producto de catálogo. Categoría: perfumery. Precio de referencia: 9.99 BRL. Disponibilidad: en stock (20)."
UNPRICED = "Producto de catálogo. Categoría: perfumery. Disponibilidad: en stock (20 unidades)."
GOOD = "Tenemos un perfume de referencia e7ca7e33 por R$ 9.99, disponible en stock [1]."


def turn(answer: str, *texts: str) -> ChatTurn:
    context = tuple(ContextItem(n, "Perfumery", "", text, None) for n, text in enumerate(texts, start=1))
    return ChatTurn(request_id="eval-x-P001", answer=answer, context=context)


def test_a_sentence_with_price_availability_and_citation_has_no_defects() -> None:
    assert find_defects(turn(GOOD, PRICED)) == ()


@pytest.mark.parametrize("answer", ["[2]", "[1], [2], [3], [4].", "[1, 2]", "[1-4].", "Opción [1] [2]"])
def test_an_answer_of_only_citations_has_no_content(answer: str) -> None:
    assert "no_content" in find_defects(turn(answer, PRICED))


def test_four_words_besides_the_citations_are_enough_content() -> None:
    assert "no_content" not in find_defects(turn("Hay un perfume disponible [1]", PRICED))
    assert "no_content" in find_defects(turn("Hay perfume disponible [1]", PRICED))


@pytest.mark.parametrize("words", ["el fragmento [2]", "según el CONTEXTO", "los fragmentos anteriores"])
def test_naming_the_internal_mechanics_is_a_defect(words: str) -> None:
    assert "internal_mechanics" in find_defects(turn(f"{GOOD} Usaré {words}.", PRICED))


def test_an_answer_without_citation_markers_is_a_defect() -> None:
    assert find_defects(turn(GOOD.replace(" [1]", ""), PRICED)) == ("no_citation",)


@pytest.mark.parametrize("price", ["R$ 9.99", "R$9,99", "9.99 BRL", "9,99 reales"])
def test_the_price_of_a_source_is_recognised_however_it_is_written(price: str) -> None:
    assert find_defects(turn(f"El perfume cuesta {price} y está disponible [1].", PRICED)) == ()


def test_a_price_with_thousands_is_recognised() -> None:
    text = "Precio de referencia: 1299.90 BRL."

    assert find_defects(turn("El reloj cuesta R$ 1.299,90 y está disponible [1].", text)) == ()


@pytest.mark.parametrize("answer", ["Hay un perfume disponible [1].", "Hay uno disponible por R$ 12.00 [1]."])
def test_no_price_of_the_sources_is_a_defect(answer: str) -> None:
    assert find_defects(turn(answer, PRICED)) == ("no_price",)


def test_no_price_is_asked_for_when_no_source_has_one() -> None:
    assert find_defects(turn("Hay un perfume disponible en stock [1].", UNPRICED)) == ()


@pytest.mark.parametrize("words", ["está agotado", "tiene 20 unidades", "está en stock", "no está disponible"])
def test_saying_whether_it_can_be_bought_is_enough(words: str) -> None:
    assert find_defects(turn(f"El perfume cuesta R$ 9.99 y {words} [1].", PRICED)) == ()


def test_not_saying_whether_it_can_be_bought_is_a_defect() -> None:
    assert find_defects(turn("El perfume cuesta R$ 9.99 en la tienda [1].", PRICED)) == ("no_availability",)


def test_a_turn_without_sources_is_a_defect() -> None:
    assert "no_sources" in find_defects(turn("No tengo información sobre ese producto."))


def write_cases(path: Path, *lines: object) -> Path:
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    return path


def test_the_cases_of_the_repository_are_valid_and_include_the_question_of_the_bug() -> None:
    cases = load_product_cases(DEFAULT_CASES_PATH)

    assert "Quiero un perfume barato" in [case.question for case in cases]


@pytest.mark.parametrize(
    "lines",
    [
        [],
        [{"id": "P1", "question": "¿Perfumes?"}],
        [{"id": "P001", "question": "  "}],
        [{"id": "P001"}],
        [{"id": "P001", "question": "a", "extra": 1}],
        [{"id": "P001", "question": "a"}, {"id": "P001", "question": "b"}],
        ["no es un objeto"],
    ],
)
def test_an_invalid_dataset_is_rejected(tmp_path: Path, lines: list[object]) -> None:
    with pytest.raises(InvalidGoldenError):
        load_product_cases(write_cases(tmp_path / "cases.jsonl", *lines))


def run(backend: FakeBackend, tmp_path: Path, *extra: str) -> int:
    cases = write_cases(tmp_path / "cases.jsonl", {"id": "P001", "question": "Quiero un perfume barato"})
    return main(["products", "--base-url", backend.url, "--cases", str(cases), *extra])


def test_the_command_asks_each_case_the_times_requested_without_a_conversation(
    backend: FakeBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backend.chat_handler = lambda message, headers: chat_turn(GOOD, [source(1, "Perfumery", PRICED)])

    code = run(backend, tmp_path, "--repeat", "3")

    assert code == 0
    assert [request["body"] for request in backend.chat_requests] == [{"message": "Quiero un perfume barato"}] * 3
    assert "3 intentos, 0 con defectos" in capsys.readouterr().out


def test_an_answer_of_only_citations_fails_the_run(
    backend: FakeBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backend.chat_handler = lambda message, headers: chat_turn("[2]", [source(1, "Perfumery", PRICED)])

    code = run(backend, tmp_path, "--repeat", "2")

    out = capsys.readouterr().out
    assert code == 1
    assert "P001 #1: no_content" in out
    assert "no_content: 2" in out


def test_a_backend_that_cannot_be_measured_fails_with_its_cause(
    backend: FakeBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backend.chat_handler = lambda message, headers: chat_turn("")

    assert run(backend, tmp_path) == 1
    assert "vacía" in capsys.readouterr().err


@pytest.mark.parametrize("repeat", ["0", "51"])
def test_repeating_outside_one_to_fifty_is_wrong_usage(backend: FakeBackend, tmp_path: Path, repeat: str) -> None:
    assert run(backend, tmp_path, "--repeat", repeat) == 2
    assert backend.chat_requests == []


def test_an_unreadable_dataset_fails_before_asking_anything(backend: FakeBackend, tmp_path: Path) -> None:
    code = main(["products", "--base-url", backend.url, "--cases", str(tmp_path / "missing.jsonl")])

    assert code == 1
    assert backend.chat_requests == []
