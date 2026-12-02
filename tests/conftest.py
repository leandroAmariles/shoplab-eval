from collections.abc import Iterator
from pathlib import Path

import pytest

from fake_backend import FakeBackend
from helpers import write_toy_kb
from shoplab_eval.constants import DEFAULT_KB_DIR


@pytest.fixture
def toy_kb(tmp_path: Path) -> Path:
    return write_toy_kb(tmp_path / "kb")


@pytest.fixture
def backend() -> Iterator[FakeBackend]:
    """A local HTTP server playing the backend; a test sets its handlers and reads the requests it received."""
    server = FakeBackend().start()
    try:
        yield server
    finally:
        server.stop()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skips the tests that read the real corpus and dataset when this repository is checked out on its own.

    Those files live in shoplab-helpdesk (``data/kb``, ``eval/``) next to this repository's checkout, so the CI of
    this repository alone does not have them. The tests run wherever the files are there.
    """
    if DEFAULT_KB_DIR.is_dir():
        return
    skip = pytest.mark.skip(reason=f"el corpus real de shoplab-helpdesk no está en {DEFAULT_KB_DIR}")
    for item in items:
        if "needs_helpdesk_data" in item.keywords:
            item.add_marker(skip)
