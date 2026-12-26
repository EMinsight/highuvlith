#!/usr/bin/env python3
"""Serve a built site for the headless QA (scripts/docs_gates.sh --qa, the CI QA step).

``python3 -m http.server`` listens with a backlog of 5 (``socketserver.TCPServer.request_queue_size``). Headless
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
import os
import sys

BACKLOG = 128


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = BACKLOG  # listen(2) backlog; http.server's default is 5
    daemon_threads = True
    allow_reuse_address = True


class Handler(http.server.SimpleHTTPRequestHandler):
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
