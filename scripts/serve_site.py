#!/usr/bin/env python3
"""Serve a built site the way GitHub Pages does, for a look at it and for the headless QA (scripts/docs_gates.sh --qa).

Two things make it behave like the published site:

* ``sitemap.xml`` names this server instead of the public address, as ``mkdocs serve`` does. Material changes pages
  without loading them (``navigation.instant``) only between addresses that the sitemap lists, port included. With the
  public address in it, every click on a local site loads a page, and what readers get is never tested.
* A missing page answers with the site's own ``404.html`` and the status 404.

``python3 -m http.server`` also listens with a backlog of 5 (``socketserver.TCPServer.request_queue_size``). Headless
Chrome opens a burst of parallel connections for every page, and on a loaded machine the kernel then refuses or
resets some of them, which the QA reported as failed requests (net::ERR_CONNECTION_RESET,
ERR_SOCKET_NOT_CONNECTED). This server is the same stdlib handler with threads and a listen backlog of 128.
Standard library only; Python 3.8+ (CI runs 3.12).

    python3 scripts/serve_site.py 8793 --bind 127.0.0.1 --directory site
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import os
import re
import sys

BACKLOG = 128
_ORIGIN = re.compile(rb"(<loc>\s*)https?://[^/<\s]+")


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = BACKLOG  # listen(2) backlog; http.server's default is 5
    daemon_threads = True
    allow_reuse_address = True


class Handler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):  # noqa: ANN201 (stdlib signature)
        path = self.translate_path(self.path)
        host = self.headers.get("Host")
        if os.path.basename(path) != "sitemap.xml" or not os.path.isfile(path) or not host:
            return super().send_head()
        with open(path, "rb") as f:
            body = _ORIGIN.sub(lambda m: m.group(1) + b"http://" + host.encode(), f.read())
        return self._answer(200, "application/xml", body)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        page = self._not_found_page() if code == 404 else None
        if page is None:
            super().send_error(code, message, explain)
            return
        with open(page, "rb") as f:
            body = self._answer(404, "text/html; charset=utf-8", f.read())
        if self.command != "HEAD":
            self.copyfile(body, self.wfile)

    def _answer(self, code: int, kind: str, body: bytes) -> io.BytesIO:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)

    def _not_found_page(self) -> str | None:
        """The nearest 404.html above the address: the site may lie in a folder of what is served."""
        folder = self.translate_path(self.path)
        while folder.startswith(self.directory) and folder != os.path.dirname(folder):
            folder = os.path.dirname(folder.rstrip(os.sep))
            if os.path.isfile(os.path.join(folder, "404.html")):
                return os.path.join(folder, "404.html")
        return None

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 (stdlib signature)
        if os.environ.get("HUV_SERVE_VERBOSE"):
            super().log_message(format, *args)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("port", type=int, nargs="?", default=8000)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--directory", default=os.getcwd())
    a = p.parse_args(argv)
    handler = functools.partial(Handler, directory=a.directory)
    with Server((a.bind, a.port), handler) as httpd:
        print(f"serving {a.directory} on http://{a.bind}:{a.port}/ (backlog {BACKLOG}, threaded)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
