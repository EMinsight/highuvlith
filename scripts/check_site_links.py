#!/usr/bin/env python3
"""Every address inside a built site must exist: links, images, scripts, stylesheets, fonts, and the places links point to.

    python scripts/check_site_links.py SITE_DIR

MkDocs checks the links written in Markdown, lychee those of the sources. Neither sees what a hook, a template or raw HTML
puts into a page: a lead paragraph with ``<a href="pipeline.md">`` passes both and is a 404 for the reader. This reads the
pages that are published. Links to other sites are not followed. Exit status: 0 nothing dead, 1 something dead, 2 no site.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

NOT_PAGE = re.compile(r"<!--.*?-->|<(script|style)\b[^>]*>.*?</\1>", re.S | re.I)
SCRIPT_TAG = re.compile(r"<script\b[^>]*>", re.I)
ADDRESS = re.compile(r"""\s(href|src|srcset|poster|data-huv-still)=("[^"]*"|'[^']*')""", re.I)
PLACE = re.compile(r"""\s(?:id|name)=("[^"]*"|'[^']*')""", re.I)
CSS_URL = re.compile(r"""url\(\s*(["']?)([^)"']+)\1\s*\)""")
CANONICAL = re.compile(r"""<link[^>]*rel="canonical"[^>]*href="([^"]+)\"""")
ELSEWHERE = re.compile(r"[a-z][a-z0-9+.-]*:|//", re.I)


def base_path(site: Path) -> str:
    """The path the site is published under, from the canonical address of its home page."""
    match = CANONICAL.search((site / "index.html").read_text(encoding="utf-8"))
    return urlsplit(match.group(1)).path if match else "/"


def addresses(page: str) -> list[str]:
    """Every address in one page's markup, without the text of its scripts, styles and comments."""
    found = []
    for name, value in ADDRESS.findall(NOT_PAGE.sub(" ", page) + " ".join(SCRIPT_TAG.findall(page))):
        value = html.unescape(value[1:-1]).strip()
        found += [part.split()[0] for part in value.split(",") if part.strip()] if name.lower() == "srcset" else [value]
    return found


def check(site: Path) -> tuple[int, dict[tuple[str, str], list[str]]]:
    """The number of addresses inside the site, and the dead ones: ``{(address, reason): pages}``."""
    base, places, dead, count = base_path(site), {}, {}, 0

    def places_of(page: Path) -> set[str]:
        if page not in places:
            places[page] = {html.unescape(value[1:-1]) for value in PLACE.findall(page.read_text(encoding="utf-8"))}
        return places[page]

    def look(address: str, here: str) -> None:
        nonlocal count
        if not address or ELSEWHERE.match(address):
            return
        count += 1
        parts = urlsplit(urljoin(here, address))
        path, reason = unquote(parts.path), ""
        target = site / path[len(base):]
        if target.is_dir():
            target = target / "index.html"
        if not path.startswith(base):
            reason = "outside the site"
        elif not target.is_file():
            reason = "no such file"
        elif parts.fragment and target.suffix == ".html" and not parts.fragment.startswith(":~:"):
            reason = "" if unquote(parts.fragment) in places_of(target) else "no such place on the page"
        if reason:
            dead.setdefault((address, reason), []).append(here)

    for page in sorted(site.rglob("*.html")):
        here = base + page.relative_to(site).as_posix().removesuffix("index.html")
        for address in addresses(page.read_text(encoding="utf-8")):
            look(address, here)
    for sheet in sorted(site.rglob("*.css")):
        for _, address in CSS_URL.findall(re.sub(r"/\*.*?\*/", "", sheet.read_text(encoding="utf-8"), flags=re.S)):
            look(address.split("#")[0], base + sheet.relative_to(site).as_posix())
    return count, dead


def main(argv: list[str]) -> int:
    site = Path(argv[0]) if len(argv) == 1 else None
    if site is None or not (site / "index.html").is_file():
        print(__doc__ if site is None else f"check_site_links: no built site in {site}", file=sys.stderr)
        return 2
    count, dead = check(site.resolve())
    for (address, reason), pages in dead.items():
        print(f"{address}: {reason} (on {', '.join(sorted(set(pages))[:3])}{' and more' if len(set(pages)) > 3 else ''})")
    print(f"check_site_links: {count} addresses inside the site, {len(dead)} dead")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
