"""MkDocs hook: links that say what they lead to.

Two kinds of links in the pages lead to one entry of a long list, and a reader often wants only what the entry says:

* a link to a term of the glossary (``glossary.md#pupil``) gets the term's definition as its ``title``;
* a link into the capability matrix whose text is the name of a row (``[Flare](capability-matrix.md#core-imaging)``) gets
  the row's grade and its verdict, and leads to the row itself (``#cm-flare``, the id page_kit.py gives it). In the
  Markdown, and on GitHub, it leads to the section.

Material shows a ``title`` as a tooltip, on hover and on keyboard focus. Both texts are read from the Markdown of the two
pages when the site is built, so they cannot drift from it. Material's own link previews stay off: they open over every
link of the site, print formulas as gaps and press a table into a box of 20 rem.
"""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

GLOSSARY = "reference/glossary.md"
MATRIX = "capability-matrix.md"
TITLE_MAX = 240  #: characters: whole sentences up to here, and always the first one
GRADES = {"✅": "Implemented: ", "🔶": "Simplified: ", "🧪": "Theoretical: ", "🗺️": "Planned: "}  #: a mark that qualifies part of a row, as words

_CELLS = re.compile(r"(?<!\\)\|")
_ENTRY = re.compile(r'^\| <a id="(?P<id>[^"]+)"></a>')
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_A = re.compile(r"""<a\b(?P<attrs>[^>]*)>(?P<text>.*?)</a>""", re.S)
_HREF = re.compile(r"""\bhref="(?P<path>[^"#]*)#(?P<fragment>[^"]+)\"""")
_TAGS = re.compile(r"<[^>]+>")

_titles: dict[str, dict[str, str]] = {"glossary": {}, "matrix": {}}


def plain(markdown: str) -> str:
    """The text of one table cell, with typographic apostrophes and quotes."""
    text = _MD_LINK.sub(r"\1", markdown).replace("**", "").replace("`", "").replace("\\|", "|")
    text = re.sub(r"(^|[\s(])\"", r"\1“", text).replace('"', "”")
    return " ".join(text.replace("'", "’").split())


def excerpt(text: str) -> str:
    """The first sentences of ``text``, as many as fit in :data:`TITLE_MAX` characters."""
    out = ""
    for sentence in _SENTENCE.split(text):
        if out and len(out) + 1 + len(sentence) > TITLE_MAX:
            break
        out = f"{out} {sentence}".strip()
    return out


def glossary_titles(markdown: str) -> dict[str, str]:
    """The id of every entry -> the first sentences of its definition (the formula on its last line stays out)."""
    out = {}
    for line in markdown.splitlines():
        m = _ENTRY.match(line)
        if m:
            out[m.group("id")] = excerpt(plain(_CELLS.split(line)[2].split("<br>")[0]))
    return out


def matrix_titles(markdown: str) -> dict[str, str]:
    """The name of every row -> "Implemented (Simplified: gain). Exact scalar Hopkins, thin mask."."""
    out = {}
    for line in markdown.splitlines():
        cells = _CELLS.split(line)
        verdict = re.match(r"\s*\*\*([^*]+)\*\*", cells[3]) if len(cells) > 4 else None
        if not verdict or not re.match(r"\s*\[", cells[1]):
            continue
        head, _, parts = cells[2].strip().partition(" (")
        for mark, words in GRADES.items():
            head, parts = head.replace(mark, "").strip(), parts.replace(f"{mark} ", words)
        out[plain(cells[1])] = f"{head}{f' ({plain(parts)}' if parts else ''}. {plain(verdict.group(1))}"
    return out


def slug(name: str) -> str:
    """The id of a matrix row without its ``cm-`` (as page_kit.py forms it)."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def apply(html: str, glossary: dict[str, str], matrix: dict[str, str], *, on_glossary: bool = False) -> str:
    """Titles for the links of one page."""

    def link(m: re.Match[str]) -> str:
        attrs = m.group("attrs")
        href = _HREF.search(attrs)
        if not href or "title=" in attrs or "://" in href.group("path"):
            return m.group(0)
        path, title = href.group("path"), None
        if path.endswith("reference/glossary/") or (path.endswith("glossary/") and "reference" not in path) or (on_glossary and not path):
            title = glossary.get(href.group("fragment"))
        elif path.endswith("capability-matrix/"):
            name = html_lib.unescape(" ".join(_TAGS.sub("", m.group("text")).split()))
            title = matrix.get(plain(name))
            if title:
                attrs = f'{attrs[: href.start("fragment")]}cm-{slug(name)}{attrs[href.end("fragment") :]}'
        if not title:
            return m.group(0)
        return f'<a{attrs} title="{html_lib.escape(title)}">{m.group("text")}</a>'

    return _A.sub(link, html)


def on_files(files: Files, config: MkDocsConfig) -> Files:
    docs = Path(config["docs_dir"])
    _titles["glossary"] = glossary_titles((docs / GLOSSARY).read_text(encoding="utf-8"))
    _titles["matrix"] = matrix_titles((docs / MATRIX).read_text(encoding="utf-8"))
    return files


def on_page_content(html: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    return apply(html, _titles["glossary"], _titles["matrix"], on_glossary=page.file.src_uri == GLOSSARY)
