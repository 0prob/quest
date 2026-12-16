"""Zero-dependency HTTP server and JSON API for the quest Web UI."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import engine, llm, storage, strategies

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def _provider_status() -> dict:
    try:
        provider = llm.get_provider()
        avail = provider.available()
        name = type(provider).__name__.replace("Provider", "").lower()
    except llm.LLMUnavailable:
        avail = False
        name = "unavailable"
    return {"available": avail, "provider": name}


def _subject_payload(state, root: str) -> dict:
    return {
        "slug": storage.slugify(state.subject),
        "state": state.to_dict(),
        "report": engine.coverage_report(state),
        "taxonomy": {s: list(angles.keys()) for s, angles in strategies.ALL_STRATEGIES.items()},
        "llm": _provider_status(),
    }


def make_handler(root: str = "runs"):
    class QuestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: str) -> None:
            if not os.path.exists(path):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI asset not found"})
                return
            with open(path, "rb") as f:
                body = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"

            if path == "/":
                self._send_html(os.path.join(_STATIC_DIR, "index.html"))
                return

            if path == "/api/subjects":
                items = []
                for slug in storage.list_runs(root):
                    state = storage.load(slug, root=root)
                    if state:
                        items.append({
                            "slug": slug,
                            "subject": state.subject,
                            "goal": state.goal,
                            "report": engine.coverage_report(state),
                        })
                self._send_json(HTTPStatus.OK, {"subjects": items, "llm": _provider_status()})
                return

            if path.startswith("/api/subjects/"):
                slug = urllib.parse.unquote(path[len("/api/subjects/"):])
                if "/" in slug or not slug:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                state = storage.load(slug, root=root)
                if not state:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown subject: {slug}"})
                    return
                self._send_json(HTTPStatus.OK, _subject_payload(state, root))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/")

            try:
                body = self._read_json_body()
            except ValueError as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return

            if path == "/api/subjects":
                subject = str(body.get("subject", "")).strip()
                if not subject:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "subject is required"})
                    return
                goal = str(body.get("goal", "")).strip() or "understand this subject comprehensively"
                state = storage.load_or_create(subject, goal, root=root)
                storage.save(state, root=root)
                self._send_json(HTTPStatus.OK, _subject_payload(state, root))
                return

            if path.startswith("/api/subjects/"):
                rest = path[len("/api/subjects/"):]
                parts = rest.split("/", 1)
                if len(parts) != 2:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                slug = urllib.parse.unquote(parts[0])
                action = parts[1]
                state = storage.load(slug, root=root)
                if not state:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown subject: {slug}"})
                    return

                if action == "run":
                    try:
                        batch = int(body.get("batch_size", 12))
                    except (TypeError, ValueError):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "batch_size must be an integer"})
                        return
                    if batch <= 0:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "batch_size must be > 0"})
                        return
                    # Temporarily override storage.save root if custom root is used
                    orig_save = storage.save
                    if root != "runs":
                        storage.save = lambda s, root=root: orig_save(s, root=root)
                    try:
                        result = engine.run_round(state, batch_size=batch)
                    finally:
                        storage.save = orig_save
                    payload = _subject_payload(state, root)
                    payload["result"] = result
                    self._send_json(HTTPStatus.OK, payload)
                    return

                if action == "answer":
                    qid = str(body.get("question_id", "")).strip()
                    text = str(body.get("text", "")).strip()
                    if not qid or qid not in state.questions or not text:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "valid question_id and non-empty text are required"},
                        )
                        return
                    q = state.questions[qid]
                    q.answer = text
                    q.status = "answered"
                    q.answered_at = time.time()
                    state.covered_angles.add(f"{q.strategy}:{q.angle}")
                    factor_name = str(body.get("factor", "")).strip()
                    if factor_name:
                        factor_kind = str(body.get("factor_kind", "unknown")).strip() or "unknown"
                        f = engine.merge_factor(state, factor_name, factor_kind, text, 0.6, 0.6, q.id)
                        if f.id not in q.factors_found:
                            q.factors_found.append(f.id)
                    storage.save(state, root=root)
                    self._send_json(HTTPStatus.OK, _subject_payload(state, root))
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return QuestHandler


def create_server(host: str = "127.0.0.1", port: int = 8420, root: str = "runs") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(root=root))
