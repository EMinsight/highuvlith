"""scripts/serve_site.py: the local server of the built site. Run: python -m pytest scripts -q"""

from __future__ import annotations

import concurrent.futures
import contextlib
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


@contextlib.contextmanager
def served(folder: Path):
    with serve_site.Server(("127.0.0.1", 0), functools.partial(serve_site.Handler, directory=str(folder))) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{httpd.server_address[1]}"
        finally:
            httpd.shutdown()


def test_the_sitemap_names_this_server(tmp_path: Path) -> None:
    site = tmp_path / "highuvlith"
    site.mkdir()
    site.joinpath("sitemap.xml").write_text(
        "<urlset><url>\n<loc>https://sonoransun.github.io/highuvlith/history/euv/</loc></url></urlset>", encoding="utf-8"
    )
    with served(tmp_path) as base:
        with urllib.request.urlopen(f"{base}/highuvlith/sitemap.xml", timeout=10) as r:
            body = r.read().decode()
            assert r.headers["Content-Length"] == str(len(body))
    assert f"<loc>{base}/highuvlith/history/euv/</loc>" in body and "github.io" not in body


def test_a_missing_page_gets_the_404_page_of_the_site(tmp_path: Path) -> None:
    site = tmp_path / "highuvlith"
    site.mkdir()
    site.joinpath("404.html").write_text("<p>not here</p>", encoding="utf-8")
    with served(tmp_path) as base:
        for address, text in (("/highuvlith/no/such/page/", "<p>not here</p>"), ("/elsewhere/", "Error response")):
            try:
                urllib.request.urlopen(base + address, timeout=10)
                raise AssertionError("a missing page must answer 404")
            except urllib.error.HTTPError as e:
                assert e.code == 404 and text in e.read().decode()
