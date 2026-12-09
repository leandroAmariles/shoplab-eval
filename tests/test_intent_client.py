"""The HTTP client of the preview with the ``classifier`` field and the ``intent`` block (LAB-121)."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from shoplab_eval.retrieval_compare import HttpRetrievalPreviewClient

BLOCK = {
    "classifier": "ml-service",
    "predictedClass": "politica",
    "intent": "policy",
    "confidence": 0.81,
    "modelVersion": "3",
    "fallback": "none",
    "filtered": True,
    "relaxed": False,
    "classifyMillis": 31,
    "tokensIn": None,
    "tokensOut": None,
}


class _Recorder(BaseHTTPRequestHandler):
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 (name fixed by BaseHTTPRequestHandler)
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        _Recorder.bodies.append(body)
        answer: dict[str, Any] = {"hits": [{"source": "devoluciones.md"}]}
        if "classifier" in body:
            answer["intent"] = BLOCK
        payload = json.dumps(answer).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def chat_url() -> Iterator[str]:
    _Recorder.bodies = []
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_classifier_is_sent_only_when_asked_so_an_older_chat_gets_the_request_it_always_got(chat_url: str) -> None:
    client = HttpRetrievalPreviewClient(chat_url)

    plain = client.preview("q", (), 5)
    asked = client.preview("q", (), 5, classifier="model")

    assert "classifier" not in _Recorder.bodies[0]
    assert _Recorder.bodies[1]["classifier"] == "model"
    assert plain.intent is None
    assert asked.intent is not None


def test_the_intent_block_is_read_field_by_field(chat_url: str) -> None:
    info = HttpRetrievalPreviewClient(chat_url).preview("q", (), 5, classifier="model").intent

    assert info is not None
    assert info.classifier == "ml-service"
    assert info.predicted_class == "politica"
    assert info.intent == "policy"
    assert info.confidence == 0.81
    assert info.model_version == "3"
    assert info.fallback == "none"
    assert info.filtered is True
    assert info.relaxed is False
    assert info.classify_millis == 31
    assert info.tokens_in is None
