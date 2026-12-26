"""scripts/serve_site.py: the QA's static server (threaded, listen backlog 128). Run: python -m pytest scripts -q"""

from __future__ import annotations

import concurrent.futures
import functools
import threading
import urllib.error
import urllib.request
from pathlib import Path

import serve_site


def test_backlog_threads_and_burst(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<p>ok</p>", encoding="utf-8")
    handler = functools.partial(serve_site.Handler, directory=str(tmp_path))
    with serve_site.Server(("127.0.0.1", 0), handler) as httpd:
        assert httpd.request_queue_size == serve_site.BACKLOG >= 128  # http.server listens with 5
        assert httpd.daemon_threads
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        fetch = lambda _: urllib.request.urlopen(base + "/", timeout=10).read()  # noqa: E731
        with concurrent.futures.ThreadPoolExecutor(64) as pool:
            bodies = list(pool.map(fetch, range(256)))
        assert all(b == b"<p>ok</p>" for b in bodies)
        try:
            urllib.request.urlopen(base + "/missing.png", timeout=10)
            raise AssertionError("a missing file must answer 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
        httpd.shutdown()
