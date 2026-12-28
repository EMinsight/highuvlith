"""Readable search results: the built search index is rewritten for the panel that prints it. Pages are not touched.

* TeX becomes plain text and a grade marker a word: ``\\(\\mathrm{NA} = n \\sin\\theta\\)`` reads ``NA = n sin θ``. A command
  without a rule keeps its name, so nothing disappears.
* k₁, F₂ and CO₂ are indexed with the digits people type; layout.js does the same with a query that is pasted in.
* The panel prints the first two blocks of a section that match, whole. So paragraphs, table rows and listings become
  passages of a sentence or two, or of three lines of code: a result shows what was found and not the page around it.

Run the tests: python -m pytest docs/hooks -q
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from mkdocs.plugins import event_priority

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ",
    "Lambda": "Λ", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "hbar": "ħ", "infty": "∞", "partial": "∂",
    "nabla": "∇", "int": "∫", "iint": "∬", "sum": "Σ", "prod": "Π", "cdot": "·", "times": "×", "pm": "±", "mp": "∓",
    "le": "≤", "ge": "≥", "ne": "≠", "neq": "≠", "ll": "≪", "gg": "≫", "approx": "≈", "simeq": "≃", "equiv": "≡",
    "propto": "∝", "lesssim": "≲", "gtrsim": "≳", "to": "→", "xrightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒",
    "Longrightarrow": "⇒", "Longleftrightarrow": "⇔", "in": "∈", "langle": "⟨", "rangle": "⟩", "lvert": "|", "rvert": "|",
    "lVert": "‖", "rVert": "‖", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "lbrace": "{", "rbrace": "}",
    "dots": "…", "odot": "⊙", "circledast": "⊛", "perp": "⊥", "ast": "*", "dagger": "†", "{": "{", "}": "}", "%": "%", "|": "‖",
}
#: Commands that only set type or space: the argument (if any) stays.
SILENT = set("mathrm text mathbf mathcal mathsf mathbb boldsymbol operatorname textstyle displaystyle mathrel left right "
             "big Big bigl bigr Bigl Bigr overline".split())
SPACES = {",", ";", ":", "!", " ", "quad", "qquad"}
ACCENTS = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303", "dot": "\u0307"}
SUPER = str.maketrans("0123456789+-−=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿ")
SUB = str.maketrans("0123456789+-−=()aeijmnoprtuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑᵢⱼₘₙₒₚᵣₜᵤᵥₓ")
TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|&[a-zA-Z#0-9]+;|[{}_^]|\s+|.", re.S)
MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
GRADES = {"✅": "Implemented", "🔶": "Simplified", "🧪": "Theoretical", "🗺️": "Planned", "🗺": "Planned"}


def _group(tokens: list[str]) -> str:
    """The next argument: a braced group or a single token."""
    while tokens and tokens[0].isspace():
        tokens.pop(0)
    if not tokens:
        return ""
    if tokens[0] != "{":
        return _run(tokens, one=True)
    tokens.pop(0)
    return _run(tokens, until="}")


def _paren(s: str) -> str:
    return s if re.fullmatch(r"[\w.∂Δδ′'|₀-ₜ⁰-ⁿ\u0300-\u0308]*|\([^()]*\)|\|[^|]*\|", s) else f"({s})"


def _script(s: str, table: dict[int, str], mark: str) -> str:
    s = s.strip()
    if s and all(ord(ch) in table for ch in s) and not re.search(r"[a-z]{3}", s):
        return s.translate(table)
    return f"{mark}{s}" if len(s) == 1 or (mark == "_" and re.fullmatch(r"\w+", s)) else f"{mark}({s})"


def _run(tokens: list[str], until: str | None = None, one: bool = False) -> str:
    out: list[str] = []
    while tokens:
        tok = tokens.pop(0)
        if tok == until:
            break
        name = tok[1:] if tok.startswith("\\") else None
        if tok == "{":
            out.append(_run(tokens, until="}"))
        elif tok == "_":
            out.append(_script(_group(tokens), SUB, "_"))
        elif tok == "^":
            out.append(_script(_group(tokens), SUPER, "^"))
        elif name is None:
            out.append(" " if tok.isspace() or tok == "~" else ("" if tok in ("&amp;", "&") else tok))
        elif name in ("frac", "dfrac", "tfrac"):
            top, bottom = _group(tokens), _group(tokens)
            out.append(f"{_paren(top)}/{_paren(bottom)}")
        elif name == "binom":
            out.append(f"C({_group(tokens)}, {_group(tokens)})")
        elif name == "sqrt":
            out.append("√" + _paren(_group(tokens)) + " ")
        elif name in ACCENTS:
            out.append(_group(tokens) + ACCENTS[name])
        elif name in ("begin", "end"):
            _group(tokens)
        elif name == "\\":
            out.append("; ")
        elif name in SPACES:
            out.append("" if name == "!" else " ")
        elif name in SYMBOLS:
            out.append(SYMBOLS[name])
        elif name in SILENT:
            if one:
                out.append(_group(tokens))
        else:  # sin, cos, max, ln, … and any command without a rule: its name
            out.append(f" {name} ")
        if one:
            break
    return "".join(out)


def tex_to_text(tex: str) -> str:
    """Unicode text for one formula: ``\\frac{\\lambda}{2\\,\\mathrm{NA}}`` -> ``λ/(2 NA)``."""
    text = re.sub(r"\s+", " ", _run(TOKEN.findall(tex))).strip()
    text = re.sub(r"(?<=[(⟨|]) | (?=[)⟩/,;.²³])|(?<=μ) (?=m\b|m[²³])", "", text)
    return re.sub(r"\b(sin|cos|tan|exp|ln|log|max|min|arg|arcsin|arccos|arctan|cosh|tanh) (?=[(²⁰-ⁿ_^])", r"\1", text)


#: A digit set low after a letter or a bracket, as a character or as an element
LOW_DIGITS = re.compile(r"(?<=[^\W\d_])(?:[₀-₉]+|<sub>\d+</sub>)|(?<=[)\]])(?:[₀-₉]+|<sub>\d+</sub>)")
PLAIN = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789", "<sub>/")
BLOCKS = re.compile(r"(<pre>.*?</pre>)|</?(?:p|ul|ol|li)>", re.S)
WORD = re.compile(r"(?:<(code|sub|sup)>.*?</\1>|<[^>]*>|[^\s<])+", re.S)
SHORT, LONG, LONGEST, LINES = 70, 180, 240, 3  # characters of a passage; lines of code


def _passages(prose: str) -> list[str]:
    """Words of running text in pieces that end with a sentence, a long one at a comma."""
    out, piece, size = [], [], 0
    for word in (m[0] for m in WORD.finditer(prose)):
        if piece and piece[-1][-1:] in ".!?”)" and size >= SHORT and re.match(r"[A-Z0-9“(<]", word) or size > LONGEST:
            out.append(" ".join(piece))
            piece, size = [], 0
        piece.append(word)
        size += len(re.sub("<[^>]*>", "", word)) + 1
        if size > LONG and word[-1] in ",;:":
            out.append(" ".join(piece))
            piece, size = [], 0
    return out + [" ".join(piece)] if piece else out


def passages(text: str) -> str:
    """One indexed text as short blocks. No word is lost and none is split."""
    out, last = [], 0
    for m in [*BLOCKS.finditer(text), None]:
        out += [f"<p>{piece}</p>" for piece in _passages(text[last : m.start() if m else len(text)])]
        if m and m[1]:
            lines = [line for line in re.sub(r"</?(?:pre|code)>", "", m[1]).split("\n") if line.strip()]
            out += ["<pre><code>" + "\n".join(lines[i : i + LINES]) + "</code></pre>" for i in range(0, len(lines), LINES)]
        last = m.end() if m else last
    return "".join(out)


def readable(text: str) -> str:
    """One indexed field with its formulas and grade markers as words, and low digits as people type them."""
    text = MATH.sub(lambda m: tex_to_text(m[1] or m[2]), text)
    text = LOW_DIGITS.sub(lambda m: m[0].translate(PLAIN), text)
    for glyph, word in GRADES.items():
        text = re.sub(re.escape(glyph) + r"\ufe0f?\s*(?=" + word + ")", "", text)
        text = re.sub(re.escape(glyph) + r"\ufe0f?", f"({word.lower()})", text)
    return text


@event_priority(-100)  # after the search plugin has written its index
def on_post_build(config, **kwargs) -> None:
    path = Path(config["site_dir"]) / "search" / "search_index.json"
    if not path.exists():
        return
    index = json.loads(path.read_text(encoding="utf-8"))
    for doc in index.get("docs", []):
        doc["title"], doc["text"] = readable(doc["title"]), passages(readable(doc["text"]))
    path.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
