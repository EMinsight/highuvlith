"""MkDocs hook: short quantities written as plain text are set as type.

Tables, captions and running text name quantities in plain characters (``E_c``, ``I_max``, ``(U − 1)^1.67``,
``e^(−t/τ)``), because the same Markdown is read on github.com and a caption is plain HTML there. On the site

* ``E_c`` becomes ``E<sub>c</sub>`` and ``γ^(−2/3)`` becomes ``γ<sup>−2/3</sup>`` (the brackets that only held the
  exponent together go). The base of a subscript is a single letter, so file names and identifiers
  (``litho_tools.csv``, ``snake_case``, ``examples/sim_lpp_sn.toml``) are never touched. The quoted labels of a
  mermaid diagram get the same, as the HTML that mermaid sets its labels from.

Code, pre, script, style, svg, textarea, kbd and math elements, formulas and attributes are left as they are.

Run the tests: python -m pytest docs/hooks -q
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

_TOKEN = re.compile(r"<!--.*?-->|<[^>]*>", re.S)
_OPEN = re.compile(r"<([A-Za-z][A-Za-z0-9-]*)\b")
_CLOSE = re.compile(r"</([A-Za-z][A-Za-z0-9-]*)\s*>")
_SKIP = frozenset({"code", "pre", "script", "style", "svg", "textarea", "kbd", "math", "sub", "sup"})
_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())

_GREEK = "α-ωΑ-Ωħℓ∫"
# base: one Greek letter, or one Latin letter that does not end a word ("ik_z" is i·k_z); body: a word, then ",3D"
_SUB = re.compile(
    rf"(?P<base>[{_GREEK}]|(?<![A-Za-z_])(?:i(?=k_))?[A-Za-z])_"
    rf"(?P<body>[A-Za-z0-9{_GREEK}éπ]+(?:,(?:3D|[a-z])\b)?)(?![A-Za-z0-9{_GREEK}é]*_)(?!\.\w)"
)
_SUP = re.compile(
    r"(?<=[\w)⟩|½])\^(?:\{(?P<brace>[^{}]*)\}|\((?P<paren>(?:[^()]|\([^()]*\))*)\)|(?P<bare>[−-]?\d+(?:\.\d+)?|[A-Za-z½∞]))"
)
_PLANE = re.compile(r"₂π→(?:<abbr\b[^>]*>)?IF(?:</abbr>)?")  # η₂π→IF: there is no subscript π or arrow to type it with
_MERMAID = re.compile(r'(?<=<pre class="mermaid"><code>).*?(?=</code></pre>)', re.S)
_LABEL = re.compile(r'"[^"\n]*"|&quot;(?:(?!&quot;)[^\n])*&quot;')


def set_text(text: str) -> str:
    """One run of plain text with its subscripts and superscripts as elements."""

    def raised(m: re.Match[str]) -> str:
        body = next(g for g in (m.group("brace"), m.group("paren"), m.group("bare")) if g is not None)
        return f"<sup>{body}</sup>"

    if "^" in text:
        text = _SUP.sub(raised, text)
    return _SUB.sub(r"\g<base><sub>\g<body></sub>", text) if "_" in text else text


def set_labels(diagram: str) -> str:
    """The labels of a mermaid diagram (escaped, as the page carries it) with their subscripts and superscripts."""
    return _LABEL.sub(lambda m: re.sub(r"<(/?su[bp])>", r"&lt;\1&gt;", set_text(m.group(0))), diagram)


def set_notation(html: str) -> str:
    """Apply :func:`set_text` to every text run outside code, formulas and markup."""
    html = _MERMAID.sub(lambda m: set_labels(m.group(0)), _PLANE.sub("<sub>2π→IF</sub>", html))
    out: list[str] = []
    stack: list[str] = []  # open elements since entering a skipped one
    pos = 0
    for token in _TOKEN.finditer(html):
        text = html[pos : token.start()]
        out.append(text if stack else set_text(text))
        tag = token.group(0)
        out.append(tag)
        pos = token.end()
        if tag.startswith("<!--"):
            continue
        close = _CLOSE.match(tag)
        if close:
            name = close.group(1).lower()
            if name in stack:
                while stack and stack.pop() != name:
                    pass
            continue
        opened = _OPEN.match(tag)
        if not opened or tag.endswith("/>") or opened.group(1).lower() in _VOID:
            continue
        name = opened.group(1).lower()
        if stack or name in _SKIP or "arithmatex" in tag:
            stack.append(name)
    out.append(html[pos:] if stack else set_text(html[pos:]))
    return "".join(out)


def on_page_content(html: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    return set_notation(html)
