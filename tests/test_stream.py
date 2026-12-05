"""The local MJPEG server: loopback-only Host check, cross-site embeds, viewer cap and safe headers."""

from __future__ import annotations

import http.client

import numpy as np
import pytest

from live import stream


@pytest.fixture
def streamer():
    s = stream.Streamer(port=0)
    assert s.ok
    yield s
    s.close()


def _get(s: stream.Streamer, path: str, host: str | None = None) -> http.client.HTTPResponse:
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
    conn.putrequest("GET", path, skip_host=True)
    conn.putheader("Host", host or f"127.0.0.1:{s.port}")
    conn.endheaders()
    return conn.getresponse()


def test_stream_serves_frames_with_safe_headers(streamer):
    streamer.push("phone", np.zeros((8, 8, 3), np.uint8))
    r = _get(streamer, "/phone")
    assert r.status == 200
    assert r.getheader("X-Content-Type-Options") == "nosniff"
    assert r.getheader("Cache-Control") == "no-store"
    assert r.read(64).startswith(b"--frame")


def test_stream_rejects_foreign_hosts_and_unknown_paths(streamer):
    assert _get(streamer, "/phone", host="evil.example.com").status == 403  # DNS rebinding
    assert _get(streamer, "/secret").status == 404


def test_stream_refuses_cross_site_embeds(streamer):
    conn = http.client.HTTPConnection("127.0.0.1", streamer.port, timeout=5)
    conn.request("GET", "/phone", headers={"Sec-Fetch-Site": "cross-site", "Referer": "https://evil.example.com/"})
    assert conn.getresponse().status == 403


def test_stream_serves_the_dashboard_opened_as_localhost(streamer):
    # localhost:8501 -> 127.0.0.1:8502 is "cross-site" to a browser, but the page is on this machine
    streamer.push("map", np.zeros((8, 8, 3), np.uint8))
    conn = http.client.HTTPConnection("127.0.0.1", streamer.port, timeout=5)
    conn.request("GET", "/map", headers={"Sec-Fetch-Site": "cross-site", "Referer": "http://localhost:8501/"})
    assert conn.getresponse().status == 200


def test_stream_caps_concurrent_viewers(streamer, monkeypatch):
    for _ in range(stream.MAX_VIEWERS):
        assert streamer.slots.acquire(blocking=False)
    assert _get(streamer, "/phone").status == 503


def test_cross_site_request_with_an_unparsable_origin_is_refused(streamer):
    conn = http.client.HTTPConnection("127.0.0.1", streamer.port, timeout=5)
    conn.request("GET", "/phone", headers={"Sec-Fetch-Site": "cross-site", "Origin": "http://["})
    assert conn.getresponse().status == 403


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("127.0.0.1:{port}", True),
        ("localhost:{port}", True),
        ("127.0.0.1", False),
        ("127.0.0.1:1", False),
        ("evil.example.com:{port}", False),
        ("", False),
        (None, False),
    ],
)
def test_only_this_machines_host_and_port_are_allowed(streamer, host, allowed):
    assert streamer.allowed_host(host and host.format(port=streamer.port)) is allowed


def test_viewer_gets_each_new_frame_and_the_stream_ends_on_close():
    s = stream.Streamer(port=0)
    frames = s.frames_for("map")
    s.push("map", np.zeros((8, 8, 3), np.uint8))
    first = next(frames)
    s.push("map", np.full((8, 8, 3), 255, np.uint8))
    second = next(frames)
    assert first.startswith(b"\xff\xd8")  # JPEG start-of-image marker
    assert second != first
    s.close()
    assert list(frames) == []
    s.push("map", np.zeros((8, 8, 3), np.uint8))  # a closed streamer drops frames silently
    assert s.seq["map"] == 2


def test_taken_port_degrades_to_no_stream_instead_of_raising(streamer, caplog):
    second = stream.Streamer(port=streamer.port)
    assert not second.ok
    assert second.srv is None
    assert "unavailable" in caplog.text
    second.push("phone", np.zeros((8, 8, 3), np.uint8))
    assert second.frames == {}
    second.close()  # nothing to shut down
