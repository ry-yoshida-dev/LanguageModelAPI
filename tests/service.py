import json
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import sleep
from types import TracebackType
from typing import Self

type Json = Mapping[str, object]


class Service:
    """
    A local server standing in for a service: it plays one response and keeps the requests the real SDK sent.

    Files are uploaded to it and deleted as at xAI.
    """

    def __init__(self) -> None:
        self.status_code: int = 200
        self.delay_seconds: float = 0.0
        self.events: Sequence[Json] = ()
        self.error: Json = {}
        self.requests: list[dict[str, object]] = []
        self.headers: list[dict[str, str]] = []
        self.uploads: list[bytes] = []
        self.is_deletion_failing: bool = False
        self.deleted_paths: list[str] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/files":
                    service.uploads.append(body)
                    self._answer(200, {"id": f"file_{len(service.uploads)}", "object": "file"})
                    return
                service.requests.append(json.loads(body))
                service.headers.append({name.lower(): value for name, value in self.headers.items()})
                sleep(service.delay_seconds)
                if service.status_code != 200:
                    self._answer(service.status_code, service.error)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in service.events:
                    name = event.get("type") or event.get("event_type")
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(event)}\n\n".encode())

            def do_DELETE(self) -> None:
                service.deleted_paths.append(self.path)
                self._answer(500 if service.is_deletion_failing else 200, {})

            def _answer(self, status_code: int, body: Json) -> None:
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url: str = f"http://127.0.0.1:{self._server.server_port}"

    def __enter__(self) -> Self:
        Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        """Refuse connections from now on."""
        self._server.shutdown()
        self._server.server_close()
