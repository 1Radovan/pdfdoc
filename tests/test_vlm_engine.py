"""VLM-движок против локального сервера-заглушки с OpenAI-совместимым API."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from pdfdoc import PipelineConfig, VlmNotAvailableError
from pdfdoc.ocr.vlm_engine import VlmEngine


class _Stub:
    """answers — очередь ответов модели; когда пуста, отвечает «Текст»."""

    def __init__(self, port: int = 0):
        self.answers: list[str] = []
        self.requests: list[dict] = []
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"data": [{"id": "stub-vl"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(body)
                text = stub.answers.pop(0) if stub.answers else "Текст"
                lp = [{"token": t, "logprob": -0.1} for t in text.split()] if body.get("logprobs") else None
                self._send({"choices": [{"message": {"content": text}, "finish_reason": "stop",
                                         "logprobs": {"content": lp} if lp else None}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def _engine(port: int, **kw) -> VlmEngine:
    cfg = PipelineConfig(ocr_engine="vlm", vlm_base_url=f"http://127.0.0.1:{port}", vlm_retries=1, **kw)
    return VlmEngine(cfg)


def _img():
    return np.full((40, 200), 255, np.uint8)


def test_read_text_confidence_and_empty():
    s = _Stub()
    try:
        s.answers = ["Сумма 12 345,67", "ПУСТО", "```\nИтого\n```"]
        e = _engine(s.port, vlm_concurrency=1)  # заглушка отвечает по порядку прихода запросов
        r = e.read([(_img(), "cell"), (_img(), "cell"), (_img(), "text")])
        assert [x.text for x in r] == ["Сумма 12 345,67", "", "Итого"]
        assert r[0].confidence == pytest.approx(np.exp(-0.1))
        assert e.model == "stub-vl"
        assert s.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        s.stop()


def test_orientation_sideways_is_rechecked():
    s = _Stub()
    try:
        e = _engine(s.port)
        s.answers = ["270", "180"]  # «на боку», после поворота на 90° — вверх ногами
        assert e.orientation(_img()) == 270
        s.answers = ["270", "0"]
        assert e.orientation(_img()) == 90
        s.answers = ["180"]
        assert e.orientation(_img()) == 180
    finally:
        s.stop()


def _free_port() -> int:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def test_waits_for_restarted_server():
    port = _free_port()
    s = _Stub(port)
    e = _engine(port, vlm_server_wait_s=20)
    e.ensure()
    s.stop()

    def restart():
        time.sleep(1.5)
        box.append(_Stub(port))

    box: list[_Stub] = []
    threading.Thread(target=restart, daemon=True).start()
    try:
        r = e.read([(_img(), "cell")] * 4)
        assert [x.text for x in r] == ["Текст"] * 4
        assert not any(x.failed for x in r)
    finally:
        for b in box:
            b.stop()


def test_server_not_back_is_an_error():
    port = _free_port()
    s = _Stub(port)
    e = _engine(port, vlm_server_wait_s=1)
    e.ensure()
    s.stop()
    with pytest.raises(VlmNotAvailableError):
        e.read([(_img(), "cell")])


def test_unreachable_server_fails_on_ensure():
    with pytest.raises(VlmNotAvailableError):
        _engine(_free_port()).ensure()
