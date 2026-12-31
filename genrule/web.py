# SPDX-License-Identifier: MIT
"""Local web page for the engine: one rule text, many rule texts, an engine session, or a chat with a language model.

Run:  python3 -m genrule.web            then open http://127.0.0.1:8765
      python3 -m genrule.web --port 9000 --no-browser
      python3 -m genrule.web --record log/other.jsonl     keep the sources of the rules in another file
      python3 -m genrule.web --ollama http://ADDRESS:PORT if Ollama does not run at its usual address

Standard library only. The Chat tab also needs a language model, chosen on the page: Claude (through Claude Code, signed in)
or an open-weight model in Ollama. The question, the gene names and the engine's result go to that model, nothing else does.
The page listens on this computer only (127.0.0.1) and refuses requests that
another web site makes through the browser, because the session tab can read and write files
just as the command line can.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .ask import OLLAMA, AskError, Chat, Claude, Ollama, ollama_models
from .bulk import MODES, read_texts
from .chat import Session
from .sources import DEFAULT

PAGE = os.path.join(os.path.dirname(__file__), "web_page.html")
MAX_BYTES = 50_000_000


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 8765, record: str = None, ollama: str = OLLAMA) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.session = Session(record)
        self.claude = Claude()
        self.ollama = ollama.rstrip("/")
        self.lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *args) -> None:
        pass

    def _start(self, code: int, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()

    def _json(self, code: int, value) -> None:
        self._start(code, "application/json; charset=utf-8")
        self.wfile.write(json.dumps(value).encode())

    def _local(self) -> bool:
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def do_GET(self) -> None:
        if not self._local():
            return self._json(403, {"error": "open this page at http://127.0.0.1"})
        if self.path.split("?")[0] != "/":
            return self._json(404, {"error": "not found"})
        self._start(200, "text/html; charset=utf-8")
        with open(PAGE, "rb") as f:
            self.wfile.write(f.read())

    def do_POST(self) -> None:
        if not self._local() or self.headers.get_content_type() != "application/json":
            return self._json(403, {"error": "request refused"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 <= size <= MAX_BYTES:
                return self._json(413, {"error": "the input is larger than 50 MB"})
            data = json.loads(self.rfile.read(size))
            if self.path in ("/api/chat", "/api/chat/state", "/api/chat/models"):
                return self._chat(data)
            texts = data["texts"]
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                raise ValueError("'texts' must be a list of strings")
            said_in = data.get("sentences")                    # with rules from the page: the text that each one was read from
            if said_in is not None and not (isinstance(said_in, list) and len(said_in) == len(texts)
                                            and all(isinstance(t, str) for t in said_in)):
                raise ValueError("'sentences' must hold one string for each text")
            mode = data.get("mode", "plain")
            if mode not in MODES:
                raise ValueError(f"unknown mode {mode!r}")
        except (ValueError, KeyError, TypeError) as e:
            return self._json(400, {"error": f"bad request: {e}"})
        if self.path == "/api/read":
            self._read(texts, mode)
        elif self.path == "/api/session":
            self._json(200, {"answers": [self._command(t, s) for t, s in zip(texts, said_in or [""] * len(texts))]})
        else:
            self._json(404, {"error": "not found"})

    def _models(self) -> dict:
        """What the person can choose from on this computer. No model is run."""
        here = urllib.parse.urlsplit(self.server.ollama).hostname in ("localhost", "127.0.0.1", "::1")
        found = ollama_models(self.server.ollama)
        return {"models": [{"id": "claude", "name": "Claude", "ready": shutil.which("claude") is not None,
                            "about": "so your question, the gene names and the result go to Claude."}]
                + [{"id": f"ollama:{m}", "name": m, "ready": True,
                    "about": "on this computer, through Ollama. Nothing is sent elsewhere." if here
                    else f"through Ollama at {self.server.ollama}, so your question, the gene names and the result go there."} for m in found or []],
                "ollama": "missing" if found is None else "ready" if found else "empty"}

    def _model(self, wanted):
        if wanted == "claude":
            return self.server.claude
        if isinstance(wanted, str) and wanted.startswith("ollama:") and 7 < len(wanted) <= 200:
            return Ollama(wanted[7:], self.server.ollama)
        raise ValueError("'model' must be claude or ollama:NAME")

    def _chat(self, data) -> None:
        """The record is read afresh each time, so new verdicts count at once."""
        def strings(key):
            x = data.get(key, [])
            if not isinstance(x, list) or not all(isinstance(t, str) for t in x):
                raise ValueError(f"'{key}' must be a list of strings")
            return x
        try:
            if not isinstance(data, dict):
                raise ValueError("the request must be an object")
            if self.path == "/api/chat/models":
                return self._json(200, self._models())
            chat = Chat(self.server.session.sources.path)
            if self.path == "/api/chat/state":
                return self._json(200, chat.state())
            question = data.get("question")
            if not isinstance(question, str) or not question.strip() or len(question) > 2000:
                raise ValueError("'question' must be a text of 1 to 2000 characters")
            out = chat.answer(question.strip(), strings("on"), self._model(data.get("model", "claude")), strings("earlier"))
        except ValueError as e:
            return self._json(400, {"error": f"bad request: {e}"})
        except (AskError, SystemExit) as e:                    # SystemExit: the record has a line that cannot be read
            return self._json(502, {"error": str(e)})
        except Exception as e:  # noqa: BLE001  - shown on the page; the server goes on
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        self._json(200, out)

    def _read(self, texts, mode) -> None:
        """One JSON line per text, sent as soon as it is done; stops when the page hangs up."""
        self._start(200, "application/x-ndjson; charset=utf-8")
        try:
            for row in read_texts(texts, mode):
                self.wfile.write(json.dumps(row).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _command(self, line: str, sentence: str = "") -> str:
        with self.server.lock:
            try:
                session = self.server.session
                return session.add_read(line, sentence) if sentence.strip() else session.handle(line)
            except Exception as e:  # noqa: BLE001  - e.g. a missing file; the session goes on
                return f"Could not do that: {e}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Local web page for the rule engine.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--record", default=DEFAULT, help="file that keeps the sources of the rules (%(default)s)")
    ap.add_argument("--ollama", default=OLLAMA, metavar="URL", help="where Ollama runs (%(default)s)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    a = ap.parse_args(argv)
    try:
        server = Server(a.port, a.record, a.ollama)
    except OSError as e:
        record = "" if a.record == DEFAULT else f" --record {shlex.quote(a.record)}"
        raise SystemExit(f"Cannot use port {a.port} ({e.strerror}). Try: python3 -m genrule.web --port {a.port + 1}{record}")
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"ELURS is at {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
