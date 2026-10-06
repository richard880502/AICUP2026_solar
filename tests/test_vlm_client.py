import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from pvdefect.models.vlm.client import VlmClient, image_part, parse_json, text_part


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"valid": true, "root_cause": "x"}\n```') == {"valid": True, "root_cause": "x"}
    assert parse_json('Sure! Here it is: {"a": {"b": 2}} hope that helps')["a"] == {"b": 2}
    assert parse_json('noise {bad json} then {"ok": 1}') == {"ok": 1}
    with pytest.raises(ValueError):
        parse_json("no braces here")


def test_image_part_is_a_decodable_jpeg_data_url():
    import base64, cv2

    part = image_part(np.full((50, 80, 3), 200, np.uint8), max_side=40)
    url = part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    img = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) == 40


class _Handler(BaseHTTPRequestHandler):
    reject_schema = False
    seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    def do_GET(self):
        self._send(200, {"data": [{"id": "mock-vl"}]}) if self.path == "/v1/models" else self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(body)
        if "response_format" in body and type(self).reject_schema:
            return self._send(400, {"error": "response_format unsupported"})
        self._send(200, {"choices": [{"message": {"content": 'Answer: {"valid": true, "root_cause": "裂縫"}'}}]})


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Handler.seen = []; _Handler.reject_schema = False
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


SCHEMA = {"type": "object", "properties": {"valid": {"type": "boolean"}, "root_cause": {"type": "string"}}, "required": ["valid", "root_cause"]}


def test_model_autodetect_and_multi_image_request(server):
    c = VlmClient(base_url=server)
    img = np.zeros((20, 20, 3), np.uint8)
    out = c.ask_json([text_part("look"), image_part(img), image_part(img)], SCHEMA)
    assert out == {"valid": True, "root_cause": "裂縫"} and c.model == "mock-vl"
    sent = _Handler.seen[-1]
    assert sum(p["type"] == "image_url" for p in sent["messages"][-1]["content"]) == 2
    assert sent["response_format"]["type"] == "json_schema" and sent["temperature"] == 0.0


def test_falls_back_when_server_rejects_structured_output(server):
    _Handler.reject_schema = True
    out = VlmClient(base_url=server, model="m").ask_json([text_part("x")], SCHEMA)
    assert out["valid"] is True
    assert "response_format" in _Handler.seen[0] and "response_format" not in _Handler.seen[1]


def test_http_error_is_explicit():
    with pytest.raises(Exception):
        VlmClient(base_url="http://127.0.0.1:9/v1", model="m", timeout=1).chat([text_part("x")])
