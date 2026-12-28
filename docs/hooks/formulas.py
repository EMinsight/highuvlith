r"""MkDocs hook: display formulas are made ready for the screen they are read on.

MathJax does not break lines, and it arrives after the text. So every display formula (``div.arithmatex``) carries

* ``--huv-formula``: an estimate of its set height in em, which the stylesheet keeps free until the formula is set, so
  that the text below it does not jump;
* ``data-huv-narrow``, when it is wider than a phone: the same formula in lines that fit. Every part (what stands
  between two ``\qquad``) gets a line of its own; a part that is still too wide is broken before a relation, then
  before a plus or minus or its unit. mathjax.js sets this form on a narrow screen, and ``--huv-formula-narrow`` keeps
  its place. The Markdown holds the formula once, as it is set on a wide page.

Widths are estimated from the metrics of MathJax's TeX font (test_formulas.py compares them with measured ones). A
formula that cannot be broken keeps its one form and scrolls sideways.

Run the tests: python -m pytest docs/hooks -q
"""

from __future__ import annotations

import html as html_lib
import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

ROOM = 17.9  # em: just under the text column of a phone 360 px wide, at the size extra.css gives formulas there

_DISPLAY = re.compile(r'<div class="arithmatex">(?=\s*\\\[(?P<tex>.*?)\\\])', re.S)
_ENV = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?")
_ROW = re.compile(r"\\\\(?:\[[^\]]*\])?")
_ROW_GAP = re.compile(r"\\\\\[([\d.]+)em\]")
_FRACTION = re.compile(r"\\d?frac|\\binom|\\(?:sum|prod|iint|int|oint)(?![a-z])")
_BIG_SUM = re.compile(r"\\(?:sum|prod)_(?:\{[^}]*\}|.)\^")
_ALIGNED = re.compile(r"\\begin\{aligned\}(.*)\\end\{aligned\}\s*\Z", re.S)

_TOKEN = re.compile(r"\\\\(?:\[[^\]]*\])?|\\(?:begin|end)\{[^}]*\}|\\[A-Za-z]+\*?|\\.|\s+|.", re.S)
_OPEN = frozenset({"(", "[", r"\{", r"\langle", r"\lvert", r"\lfloor", r"\lceil"})
_CLOSE = frozenset({")", "]", r"\}", r"\rangle", r"\rvert", r"\rfloor", r"\rceil"})
_RELATIONS = frozenset(
    r"= < > \approx \simeq \equiv \propto \le \leq \ge \geq \ll \gg \lesssim \gtrsim \in \to \leftarrow \xrightarrow".split()
) | {r"\Rightarrow", r"\Longrightarrow", r"\Longleftrightarrow"}
_PLUS_MINUS = frozenset({"+", "-", r"\pm", r"\mp"})
_BINARY = _PLUS_MINUS | {r"\cdot", r"\times", r"\odot", r"\circledast", "*"}
_SPACES = {r"\qquad": 2.0, r"\quad": 1.0, r"\;": 0.28, r"\:": 0.22, r"\,": 0.17, r"\ ": 0.25, r"\!": -0.17, "~": 0.25}
_FONTS = frozenset({r"\text", r"\mathrm", r"\mathbf", r"\mathsf", r"\operatorname", r"\operatorname*", r"\boldsymbol"})
_ACCENTS = frozenset({r"\hat", r"\bar", r"\tilde", r"\dot", r"\overline", r"\vec", r"\mathcal"})
_SIZES = frozenset({r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\limits", r"\displaystyle"})
_LIMITS = {r"\sum": 1.44, r"\prod": 1.28, r"\max": 1.9, r"\min": 1.7, r"\operatorname*": 0.0}
# widths of the TeX font in em, where they are far from that of an ordinary letter
_WIDE = {
    **dict.fromkeys("ABCDEFGHJKLNOPQRSTUVXYZ", 0.76), **dict.fromkeys("MW", 1.0), **dict.fromkeys("mw", 0.8),
    **dict.fromkeys("0123456789", 0.5), **dict.fromkeys("ijlt", 0.35), **dict.fromkeys(".,;:!'|", 0.28), **dict.fromkeys("()[]", 0.4),
    r"\Delta": 0.83, r"\Lambda": 0.69, r"\Phi": 0.72, r"\Omega": 0.72, r"\infty": 1.0, r"\partial": 0.57, r"\int": 0.95, r"\iint": 1.4,
    r"\nabla": 0.83, r"\dots": 1.17, r"\hbar": 0.54, r"\omega": 0.62, r"\sin": 1.23, r"\cos": 1.34, r"\tan": 1.39, r"\ln": 0.83, r"\log": 1.28,
    r"\exp": 1.58, r"\arg": 1.45, r"\arcsin": 2.4, r"\Rightarrow": 1.0, r"\Longrightarrow": 1.64, r"\Longleftrightarrow": 1.86, r"\lvert": 0.28, r"\rvert": 0.28, r"\langle": 0.39, r"\rangle": 0.39,
}  # fmt: skip
_CELL_GAP = 1.0
_SPACE = r"(?:\\q?quad|\\[;:,! ]|\s)"
ROW = "\\\\"  # what ends a row


class Line(NamedTuple):
    """One line of a formula: the gap above it (em), what stands before the alignment, what follows, and whether a
    label ("binary:") stands before it."""

    gap: str
    left: str
    right: str
    label: bool = False


def formula_height(tex: str) -> float:
    """The height MathJax will give a display formula, in em, from what its rows hold (to within half an em mostly)."""
    rows = [r for r in _ROW.split(_ENV.sub("", tex)) if r.strip()]
    height = 0.2 * len(rows) + sum(float(gap) for gap in _ROW_GAP.findall(tex))
    for row in rows:
        if _BIG_SUM.search(row) or _FRACTION.search(row):
            height += 3.1 if _BIG_SUM.search(row) else 2.45
            height += 0.5 * ("\\sqrt" in row) + 0.2 * ("\\left" in row)
        else:
            height += 1.35 if re.search(r"[_^]", row) else 1.1
    return round(height, 2)


# --- Width -------------------------------------------------------------------------------------------------------


class _Reader:
    """Reads the tokens of a line of TeX and adds up what they take. ``level``: 0 display, 1 text, 2 and 3 script."""

    SCALE = (1.0, 1.0, 0.71, 0.5)

    def __init__(self, tex: str) -> None:
        self.tokens = _TOKEN.findall(tex)
        self.at = 0

    def peek(self) -> str:
        while self.at < len(self.tokens) and self.tokens[self.at].isspace():
            self.at += 1
        return self.tokens[self.at] if self.at < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        self.at += 1
        return token

    def run(self, level: int, until: tuple[str, ...] = ()) -> float:
        total, before = 0.0, ""
        while (token := self.peek()) and token not in until:
            self.at += 1
            total += self.atom(token, level, before)
            before = token
        return total

    def group(self, level: int) -> float:
        """An argument: ``{…}`` or a single token."""
        token = self.take()
        if token != "{":
            return self.atom(token, level, "")
        width = self.run(level, ("}",))
        self.at += 1
        return width

    def words(self) -> float:
        """The argument of ``\\text`` and its like: letters of the roman font, with their spaces in ``\\text``."""
        if self.peek() != "{":
            return self.group(1)
        depth, body = 0, ""
        while self.at < len(self.tokens):
            token = self.tokens[self.at]
            self.at += 1
            depth += (token == "{") - (token == "}")
            if not depth:
                break
            body += token
        body = body[1:]
        if "\\" in body or "_" in body or "^" in body:
            return _Reader(body).run(1)
        return sum(0.33 if c in "ijlftr .,;:()[]'" else 0.78 if c in "mwMW" else 0.7 if c.isupper() else 0.49 for c in body)

    def scripts(self, level: int) -> float:
        width = 0.0
        while self.peek() in ("_", "^"):
            self.at += 1
            width = max(width, self.group(min(max(level, 1) + 1, 3)))
        return width

    def atom(self, token: str, level: int, before: str) -> float:
        scale = self.SCALE[level]
        tight = level > 1 or before in ("", "(", "[", "{", r"\{", ",") or before in _RELATIONS or before in _BINARY or before in _SIZES
        if token in ("_", "^"):
            self.at -= 1
            return self.scripts(level)
        if token in _SPACES:
            return _SPACES[token] * scale
        if token in _SIZES:
            return {r"\displaystyle": 0.0, r"\limits": 0.0}.get(token, 0.35 if self.peek() in ("(", ")") else 0.15) * scale
        if token == "{":
            self.at -= 1
            width = self.group(level)
        elif token in (r"\frac", r"\dfrac", r"\tfrac", r"\binom"):
            inner = {r"\dfrac": 1, r"\tfrac": 2}.get(token, max(level, 0) + 1)
            width = max(self.group(min(inner, 3)), self.group(min(inner, 3))) + 0.24 + 1.4 * (token == r"\binom")
        elif token == r"\sqrt":
            if self.peek() == "[":
                self.run(3, ("]",))
                self.at += 1
            width = self.group(max(level, 1)) + 1.0 * scale
        elif token in _LIMITS:
            width = self.words() if token == r"\operatorname*" else _LIMITS[token] * scale
            beside = self.scripts(level)
            return max(width, beside) + 0.17 if level == 0 else width + beside + 0.17 * scale
        elif token in _FONTS:
            width = self.words() * scale
        elif token in _ACCENTS:
            width = self.group(level)
        elif token == r"\xrightarrow":
            width = max(self.group(2) + 0.9, 1.4) + 0.56
        elif token.startswith(r"\begin"):
            width = self.table(token[7:-1]) * scale
        elif token in _RELATIONS:
            width = _WIDE.get(token, 0.78) * scale + (0.56 if level < 2 else 0)
        elif token in _BINARY:
            width = (0.5 if token == r"\cdot" else 0.78) * scale - 0.22 * (token == r"\cdot") * scale + (0 if tight else 0.44)
        elif token in ("&", r"\\"):
            width = 0.0
        else:
            width = _WIDE.get(token, 0.54) * scale + (0.17 if token in ",;" and level < 2 else 0)
            if token in (r"\sin", r"\cos", r"\tan", r"\ln", r"\log", r"\exp", r"\arg") and level < 2:
                width += 0.17
        return width + self.scripts(level)

    def table(self, name: str) -> float:
        """An environment inside a line: the widest cell of every column."""
        end = rf"\end{{{name}}}"
        columns: list[float] = []
        column = 0
        while (token := self.peek()) and token != end:
            width = self.run(1, ("&", end, *(t for t in set(self.tokens) if t.startswith(r"\\"))))
            columns += [0.0] * (column + 1 - len(columns))
            columns[column] = max(columns[column], width)
            token = self.peek()
            if token == "&":
                column += 1
                self.at += 1
            elif token.startswith(r"\\"):
                column = 0
                self.at += 1
        self.at += 1
        return sum(columns) + _CELL_GAP * (len(columns) - 1) + (1.0 if name == "cases" else 1.8 if name == "pmatrix" else 0.0)


def line_width(tex: str) -> float:
    """The width MathJax gives one line of a display formula, in em (to within a tenth mostly)."""
    return _Reader(tex).run(0)


# --- Lines -------------------------------------------------------------------------------------------------------


def _cuts(tex: str, wanted: set[str] | frozenset[str], inside: int = 0) -> list[tuple[int, int, str]]:
    """Where the wanted tokens stand: start, end, token. Never in an argument, an environment or ``\\left … \\right``,
    and in no more than ``inside`` brackets."""
    found, held, depth, last = [], 0, 0, ""
    for m in _TOKEN.finditer(tex):
        token = m.group(0)
        if token.isspace():
            continue
        if last in (r"\left", r"\right", "_", "^") and token != "{":  # a delimiter, whichever way it points, or an index
            last = ""
            continue
        if token in ("{", r"\left") or token.startswith(r"\begin"):
            held += 1
        elif token in ("}", r"\right") or token.startswith(r"\end"):
            held = max(held - 1, 0)
        elif not held and token in _OPEN | _CLOSE:
            depth = max(depth + (1 if token in _OPEN else -1), 0)
        elif not held and depth <= inside and (token in wanted or (ROW in wanted and token.startswith(ROW))):
            found.append((m.start(), m.end(), token))
        last = token
    return found


def _split(tex: str, wanted: set[str]) -> list[str]:
    parts, pos = [], 0
    for start, end, _ in _cuts(tex, wanted):
        parts.append(tex[pos:start])
        pos = end
    return [*parts, tex[pos:]]


def _trim(tex: str) -> str:
    """Without the space at its ends, typed or set."""
    return re.sub(rf"^{_SPACE}+|{_SPACE}+$", "", tex)


def _relation_at(tex: str) -> int | None:
    """Where the first relation stands."""
    cuts = _cuts(tex, _RELATIONS)
    return cuts[0][0] if cuts else None


def _rows(tex: str) -> list[tuple[str, list[str]]]:
    """The rows of an aligned formula, or its one row: the gap above, and the cells."""
    whole = _ALIGNED.match(tex.strip())
    if not whole:
        return [("", [tex])]
    rows, pos, gap = [], 0, ""
    body = whole.group(1)
    for start, end, token in [*_cuts(body, {ROW}), (len(body), len(body), "")]:
        if body[pos:start].strip():
            rows.append((gap, _split(body[pos:start], {"&"})))
        pos, gap = end, token[2:].strip("[]") or ".5em"
    return rows


def form_width(tex: str) -> float:
    """The width of a display formula as it is written, in em."""
    rows = [cells for _, cells in _rows(tex)]
    count = max(len(cells) for cells in rows)
    columns = [max(line_width(cells[i]) if i < len(cells) else 0.0 for cells in rows) for i in range(count)]
    return sum(columns) + 2.0 * ((count - 1) // 2)


def _statements(tex: str, fine: bool) -> list[str]:
    r"""The parts of a line, which stand between two ``\qquad``; ``fine``: also two equations with less space between."""
    out = []
    for part in _split(tex, {r"\qquad"}):
        pos = 0
        for start, end, _ in _cuts(part, {r"\quad", r"\ "}) if fine else []:
            wide = re.match(r"\\quad|\\ \s*\\ ", part[start:])
            if wide and start >= pos and None not in (_relation_at(part[pos:start]), _relation_at(part[end:])):
                out.append(part[pos:start])
                pos = end
        out.append(part[pos:])
    return [part for part in map(_trim, out) if part]


def _parts(tex: str, fine: bool) -> list[Line]:
    """The parts of a formula, one to a line, each cut in two where it is aligned: before its first relation. After a
    label the parts stand below each other, uncut."""
    lines: list[Line] = []
    for gap, cells in _rows(tex):
        for i in range(0, len(cells), 2):
            typed = i + 1 < len(cells)
            left, right = (_trim(cells[i]), cells[i + 1]) if typed else ("", cells[i])
            if i and label:
                left, right = "", f"{left} {right}"
            statements = _statements(right, fine)
            label = (i and label) or (typed and _relation_at(statements[0]) != 0 and (left != "" or (bool(lines) and lines[-1].label)))
            for j, part in enumerate(statements):
                if not label and (j or not left):
                    at = _relation_at(part)
                    left, part = (_trim(part[:at]), part[at:]) if at is not None else ("", part)
                lines.append(Line("" if not lines else ".7em" if i or j else gap, "" if label and j else left, part, label))
    return lines


def _is_sign(tex: str) -> bool:
    """Whether a plus or minus after ``tex`` is the sign of what follows, not a sum."""
    tokens = [t for t in _TOKEN.findall(tex) if not t.isspace() and t not in _SPACES]
    return not tokens or tokens[-1] in _RELATIONS or tokens[-1] in _BINARY


def _breaks(tex: str, inside: int = 0) -> list[list[tuple[int, str]]]:
    """Where a line may end and what the next one begins with, the best places first: before a relation, after a comma,
    before a plus, a word or a unit, before a factor (with the sign that a product has at the start of a line); then
    the same inside brackets. The empty group keeps the space around an operator that begins a line."""

    def before(wanted: set[str] | frozenset[str], unless: str) -> list[tuple[int, str]]:
        return [(a, "") for a, b, _ in _cuts(tex, wanted, inside) if not re.search(unless, tex[:a] + "|" + tex[b:])]

    factor = r"\s*(?:\\d?frac|\\left|e\^|\\exp|\\mathcal|\\mathrm\{sinc\})"
    kinds = [
        before(_RELATIONS, r"\A\Z"),
        [(b, "") for _, b, t in _cuts(tex, {",", ":"}, inside) if t == ":" or re.match(r"\\(?:q?quad|[;: ])", tex[b:])],
        [(a, "{}") for a, _ in before(_PLUS_MINUS, r"\A\Z") if not _is_sign(tex[:a])] + before({r"\quad", r"\ "}, r"\d\s*\|"),
        [(a, "{}") for a, _ in before({r"\cdot", r"\times", r"\odot"}, r"\|\s*10\^")],  # not inside 5.24 × 10⁻²⁴
        [(b, r"{}\times ") for _, b, _ in _cuts(tex, {r"\,"}, inside) if re.match(factor, tex[b:])],
    ]
    return kinds if inside == 3 else [*kinds, *_breaks(tex, inside + 1)]


def _broken(tex: str, room: float, below: float = 0.0) -> list[str]:
    """A line in pieces no wider than ``room`` (the later ones, ``below`` narrower). No piece is a lone symbol if that
    can be helped."""
    if line_width(tex) <= room:
        return [_trim(tex)]
    places = [[cut for cut in kind if _trim(tex[: cut[0]]) and _trim(tex[cut[0] :])] for kind in _breaks(tex)]
    for shortest in (2.5, 0.0):
        for kind in places:
            fitting = [cut for cut in kind if shortest <= line_width(tex[: cut[0]]) <= room]
            if fitting:
                at, sign = max(fitting)
                return [_trim(tex[:at]), *_broken(sign + _trim(tex[at:]), room - below)]
    return [_trim(tex)]


def _width(lines: list[Line]) -> float:
    return max(line_width(x.left) for x in lines) + max(line_width(x.right) for x in lines)


def narrow_form(tex: str) -> str | None:
    """The formula in lines that fit a phone, or None: it fits as it is, or cannot be broken."""
    before = form_width(tex)
    if before <= ROOM:
        return None
    parts = _parts(tex, fine=False)
    if _width(parts) > ROOM:
        parts = _parts(tex, fine=True)
    left = max(line_width(p.left) for p in parts)
    aligned: list[Line] = []  # the relations below each other
    hanging: list[Line] = []  # flush left, for a left side that takes the room: what follows it is indented
    for gap, start, rest, label in parts:
        for k, piece in enumerate(_broken(rest, ROOM - left - label)):
            indent = r"\quad " if label or (left and (k or not start) and _relation_at(piece) != 0) else ""
            aligned.append(Line(".45em" if k else gap, "" if k else start, indent + piece))
        follows = not start and bool(hanging) and _trim(rest)[0] in "+-="
        for k, piece in enumerate(_broken(rf"{start}\quad {rest}" if label and start else f"{start} {rest}", ROOM, 1.0)):
            hanging.append(Line(".45em" if k else gap, "", (r"\quad " if k or follows else "") + piece))
    best = min(aligned, hanging, key=lambda lines: (max(_width(lines), ROOM), len(lines)))
    if _width(best) > before - 1:
        return None
    rows = "".join((rf" \\[{x.gap}] " if x.gap else "") + f"{x.left} & {x.right}".strip() for x in best)
    return rf"\begin{{aligned}} {rows} \end{{aligned}}"


def reserve_formulas(html: str) -> str:
    """Write the expected height on every display formula, and its form for a phone when it needs one."""

    def ready(m: re.Match[str]) -> str:
        tex = m.group("tex")
        style = f"--huv-formula:{formula_height(tex)}em"
        narrow = narrow_form(html_lib.unescape(tex))
        if narrow is None:
            return f'<div class="arithmatex" style="{style}">'
        style += f";--huv-formula-narrow:{0.95 * formula_height(narrow):.2f}em"  # extra.css sets it a little smaller
        return f'<div class="arithmatex" style="{style}" data-huv-narrow="{html_lib.escape(narrow)}">'

    return _DISPLAY.sub(ready, html)


def on_page_content(html: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    return reserve_formulas(html)
