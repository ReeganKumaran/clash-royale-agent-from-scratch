"""Local MJPEG server for the dashboard's live phone view and placement map.

The play loop pushes JPEG frames; the dashboard embeds http://127.0.0.1:8502/phone and /map.
See Streamer for the rules it enforces (loopback only, Host check, viewer cap, timeouts).
"""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import cv2

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

    # What socketserver hands to process_request: a connected socket (TCP) or (data, socket) for UDP.
    _Request = socket.socket | tuple[bytes, socket.socket]
    _Address = tuple[str, int]

log = logging.getLogger(__name__)
STREAM_PORT = 8502
LOOPBACK = frozenset({"127.0.0.1", "localhost"})
MAX_VIEWERS = 4  # concurrent MJPEG viewers; each holds one server thread
STREAM_WRITE_TIMEOUT_S = 5.0
_BUSY_RESPONSE = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"


class _StreamHandler(BaseHTTPRequestHandler):
    """Serves /phone and /map as MJPEG to local viewers; see Streamer for the rules it enforces."""

    timeout = STREAM_WRITE_TIMEOUT_S  # a stalled viewer cannot pin a thread forever
    server_version = "cr-stream"  # the Server header names neither http.server nor the Python version
    sys_version = ""
    server: _BoundedServer  # the only server this handler is registered with

    def log_message(self, *args: object) -> None:
        """Drop the per-request access log: it would flood the agent's own output."""

    def _reject(self, code: int) -> None:
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _embedded_by_other_site(self) -> bool:
        """True for an <img> on a page served by another machine (browsers send Sec-Fetch-Site).

        localhost:8501 and 127.0.0.1:8502 count as different sites to a browser, so a cross-site
        request is still allowed when the page that made it (Origin or Referer) is on this machine.
        """
        if self.headers.get("Sec-Fetch-Site") != "cross-site":
            return False
        source = self.headers.get("Origin") or self.headers.get("Referer") or ""
        try:
            return urlparse(source).hostname not in LOOPBACK
        except ValueError:
            return True

    def do_GET(self) -> None:
        streamer = self.server.streamer
        name = self.path.split("?")[0].strip("/")
        if self._embedded_by_other_site() or not streamer.allowed_host(self.headers.get("Host")):
            self._reject(403)
        elif name not in ("phone", "map"):
            self._reject(404)
        else:
            self._stream(streamer, name)  # the server already holds a viewer slot for this connection

    def _stream(self, streamer: Streamer, name: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            for data in streamer.frames_for(name):
                head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                self.wfile.write(head.encode() + data + b"\r\n")
        except OSError:
            pass  # viewer went away


class _BoundedServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that refuses a connection *before* starting a thread once all slots are taken."""

    daemon_threads = True

    def __init__(self, addr: tuple[str, int], streamer: Streamer) -> None:
        super().__init__(addr, _StreamHandler)
        self.streamer = streamer  # read by _StreamHandler
        self.slots = streamer.slots  # one slot per connection, released when its thread ends

    def process_request(self, request: _Request, client_address: _Address) -> None:
        if not self.slots.acquire(blocking=False):
            if isinstance(request, socket.socket):  # always true for TCP; UDP servers get (data, socket)
                with contextlib.suppress(OSError):
                    request.sendall(_BUSY_RESPONSE)
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request: _Request, client_address: _Address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Streamer:
    """Tiny MJPEG server (http://127.0.0.1:8502/phone and /map) for the dashboard's live view.

    The dashboard shows smooth video straight from the agent instead of reloading a file once a
    second. push() is called from the play loop; each viewer is served on its own daemon thread,
    and `cond` guards `frames` and `seq` between them.

    Hardening: it listens on loopback only, answers only requests whose Host header names this
    machine (blocks DNS-rebinding pages), serves at most MAX_VIEWERS streams at once, sends
    no-sniff / no-store headers, and is shut down by close().
    """

    def __init__(self, port: int = STREAM_PORT) -> None:
        self.frames: dict[str, bytes] = {}
        self.seq: dict[str, int] = {}
        self.cond, self.ok, self.port = threading.Condition(), False, port
        self.slots = threading.BoundedSemaphore(MAX_VIEWERS)
        self.srv: _BoundedServer | None = None
        try:
            self.srv = _BoundedServer(("127.0.0.1", port), self)
        except OSError as e:
            log.warning("stream port %s unavailable (%s); the dashboard will fall back to snapshots", port, e)
            return
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.ok = True

    def allowed_host(self, host: str | None) -> bool:
        """Only requests addressed to this machine (blocks pages that rebind their DNS to 127.0.0.1)."""
        return host in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def frames_for(self, name: str) -> Iterator[bytes]:
        """Yield each new JPEG frame of stream `name` (re-sending the last one every second) until close()."""
        last = -1
        while self.ok:
            data, last = self._next_frame(name, last)
            if data is not None and self.ok:
                yield data

    def _next_frame(self, name: str, last: int) -> tuple[bytes | None, int]:
        """Wait up to 1 s for a frame of `name` newer than sequence `last`; (latest frame, its sequence)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq.get(name, 0) != last or not self.ok, timeout=1.0)
            return self.frames.get(name), self.seq.get(name, 0)

    def push(self, name: str, img: np.ndarray, quality: int = 78) -> None:
        """JPEG-encode ``img`` and hand it to every viewer of stream ``name``."""
        if not self.ok:
            return
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self.cond:
                self.frames[name] = buf.tobytes()
                self.seq[name] = self.seq.get(name, 0) + 1
                self.cond.notify_all()

    def close(self) -> None:
        """Stop serving: end open streams, stop the accept loop and release the port."""
        self.ok = False
        with self.cond:
            self.cond.notify_all()
        if self.srv is not None:
            self.srv.shutdown()
            self.srv.server_close()
