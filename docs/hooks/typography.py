"""MkDocs hook: the typesetting that a Markdown page cannot carry itself.

Pages are written with straight quotes, "[4]" citations and ordinary spaces, so that they read the same in an
editor and on github.com. This hook runs after the other content hooks (their rules match the markup as the
renderer wrote it) and sets the text of the site's pages:

* **Quotes.** Straight quotes and apostrophes become typographic ones, in the text and in the titles of the page's
  table of contents. Attributes, code and formulas keep theirs.
* **Lines that break in the right place.** A value stays together: a number and its unit, a sign and its number
  ("k₁ ≈ 0.25"), "NA 0.33", "Chapter 3", "18 October", "J. H. Bruning", a grade mark and its word get a no-break
  space (U+00A0). A break after a hyphen or a dash ("28–30", "g-line", "NSR-1505G") can only be prevented by an
  element, ``<span class="huv-nb">``; it is kept for these, because every element splits the sentence for some
  screen readers. A chip, a grade mark and an inline formula are boxes to the line breaker, which may put the full
  stop after one on the next line whatever the characters are: the same element holds them to their punctuation.
  Two attributes that a reader sees get the same quotes and spaces: the names of a table's columns, which the
  stylesheet prints beside every cell on a phone (``data-label``), and the tooltips of links (``title``).
* **References.** The list under a page's "References" (or "Sources") heading gets the class ``huv-refs``, and its
  items the ids ``ref-1``, ``ref-2`` … (``ref-s1`` for the items of a list labelled **S1**). A numbered citation of
  the text ("[4]", "[1, 4]", "[31–33]") becomes a quiet link to its entry, with the entry as its tooltip, unless it
  stands in a link already: links do not nest. A DOI given as plain text ("doi:10.1117/12.720631") becomes a link.
* **Abbreviations.** Python-Markdown marks every occurrence of every known abbreviation, several hundred on a long
  page. ``<abbr>`` stays on the first use in each h2 section and goes from links, bold words and reference lists.

Text inside code, pre, script, style, svg, textarea, kbd, math and button elements and inside formulas is never
touched. The styles live in docs/stylesheets/extra.css.
"""

from __future__ import annotations

import html as html_lib
import re
from bisect import bisect_right
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterator

    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

NBSP = "\u00a0"
#: elements that do not end a run of text; everything else is a block boundary
INLINE = frozenset({"a", "abbr", "b", "bdi", "cite", "code", "data", "del", "em", "i", "img", "ins", "kbd", "mark", "math",
                    "q", "s", "small", "span", "strong", "sub", "sup", "svg", "time", "u", "var", "wbr"})
SKIP = frozenset({"button", "code", "kbd", "math", "option", "pre", "script", "style", "svg", "textarea"})
VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
OBJECT = "\ufffc"  #: stands for a skipped element, so that a quote after code closes and one before it opens
CHAIN_MAX = 26  #: characters a no-break chain may reach; beyond that its comparison signs may break again
CITE_HELD = 8  #: characters of a citation that stays on the line of the word before it
TITLE_MAX = 200  #: characters of a reference shown as a citation's tooltip

_TOKEN = re.compile(r"""<!--.*?-->|<(?P<close>/?)(?P<tag>[A-Za-z][A-Za-z0-9-]*)(?P<attrs>(?:[^<>"']|"[^"]*"|'[^']*')*)>""", re.S)
_ENTITY = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]*|#\d+|#[xX][0-9A-Fa-f]+);")
_TAGS = re.compile(r"<[^>]*>")

# --- what stays on one line -------------------------------------------------------------------------------------
# Every group of these patterns is a run of white space that must not break. The text is one block without its tags.
_UNIT = (r"(?:(?:[nµμmkcp]?m|[pnµμmf]?s|[µμmkn]?J|[pnµμmkMG]?W|[kMGm]?eV|[kMGT]?Hz|[mkMG]?V|[fpnµμmk]?A|[pnµμm]?C|[mµμ]?rad|[mkM]?bar|[kM]?Pa"
         r"|[kMG]i?B|[MG]b|Å|K|T|°C?|wph|px|dB|%|‰|nm-class|masks?/h|wafers/h)(?:[²³]|/[A-Za-zµμ]+[²³]?)*(?![\w])|(?:h|min|percent|inch(?:es)?|degrees?|watts?|nanometres?|million|billion|trillion|minutes?|hours?|days?|weeks?|months?|years?|decades?|times)\b)")
_MONTH = "(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DIGIT = "0-9⁰¹²³⁴-⁹₀-₉"
_VALUE = rf"(?:(?<=[{_DIGIT}])(?<![A-Z][0-9])(?<![A-Z][0-9]{{2}})|(?<=[{_DIGIT}]\))|(?<=[0-9]\.x))"  #: ends a number; "S1 A. Kato" has none
STRONG = [re.compile(p) for p in (
    rf"{_VALUE}(\s+)(?={_UNIT})",  # 13.5 nm, 6.x nm, (6 ± 1) nm, $4 million
    r"[≈~<>≤≥≲≳≪≫±−](\s+)(?=[0-9])",  # ≥ 135
    r"\b(?:NA|NILS|CD|σ|k₁|[Ff]igures?|Fig\.|[Tt]able|[Cc]hapter|[Pp]art|[Ss]ection|Eq\.|No\.|Rev\.|Vol\.|pp?\.|PAS|Intel|Gen|[Ee]xamples?|[Ss]tages?|[Ss]teps?)(\s+)(?=[0-9])",
    r"(?<=[0-9])(\s+)(?=(?:NA|λ|z(?:[AT]|ₜ)?)\b)",  # 0.33 NA, 0.14 λ/NA, 2.5 z_A
    r"(?<=[JW])(\s+)(?=[cmnµ]?m⁻[²³])",  # 3 kJ cm⁻³
    r"√\([^()\s]{1,8}(\s+)(?=[^()]{1,8}\))",  # √(2D t), √(2 ln 2)
    r"\([a-z],(\s+)(?=[a-zα-ω0-9₀-₉/]{1,4}\))",  # panels (b, c), Gamma(k, 1/k), kernels per (z, λ₀)
    r"[\[(][−±]?[0-9.]+,(\s+)(?=[−±]?[0-9.]+[\])])",  # intervals [0, 1), orders (0, ±1)
    r"\([^\s()]{1,4}(\s+)(?=[−+]\s[^\s()]{1,6}\))",  # (U − 1)
    r"\([^\s()]{1,4}\s[−+](\s+)(?=[^\s()]{1,6}\))",
    r"(?<=[0-9])(\s+)(?=[+−]\s[0-9.]+i\b)",  # 0.976 + 0.006i
    r"(?<=[0-9]\s[+−])(\s+)(?=[0-9.]+i\b)",
    r"\bn(\s+)(?=[+−]\sik\b)",  # n + ik
    r"(?<=\bn\s[+−])(\s+)(?=ik\b)",
    rf",(\s+)(?={_UNIT}\s*$)",  # the unit after a definition: "repetition rate, Hz"
    rf"(?<![0-9])[0-9]{{1,2}}(\s+)(?={_MONTH}\b)",  # 18 October
    r"\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec|[1-4]Q|Q[1-4]|[12]H|H[12])(\s+)(?=[12][0-9]{3}\b)",  # Sep 2026, 4Q 2025
    r"\bA[0-9]{1,2}(\s+)(?=eq\b)",  # A7 eq
    r"\b[A-Z]\.(\s+)(?=[A-Z][\w.])",  # J. H. Bruning
    r"\bet(\s+)(?=al\.)",
    r"[✅🔶🧪🗺]\ufe0f?(\s+)(?=[^\s·.,;:)])",  # a grade mark before its word …
    r"(\s+)(?=[✅🔶🧪🗺]\ufe0f?(?:\s*[·.,;:)(]|\s*$))",  # … or after the name it grades
    r"(\s+)(?=[·→](?:\s|$))",  # a separator ends a line, it never starts one
    r"←(\s+)",
    r"(\s+)(?=[—–]\s)",
    r"(?s)^.{50,}(\s+)(?=\S{1,4}\s*$)",  # the last line of a sentence is more than "0." or "key."
)]
_SIGN = "[=≈<>≤≥≲≳≪≫×±∝∈]"
WEAK = [re.compile(p) for p in (
    rf"(?:(?<=\s)|(?<=^)|(?<=\())[^\s{OBJECT}]{{0,8}}[^\s{OBJECT},;:](\s+)(?={_SIGN}\s)",  # k₁ ≈ …
    rf"{_SIGN}(\s+)(?=[^\s{OBJECT}]{{1,12}}(?:\s|$))",  # … ≈ 0.25, … = 1/(2(1+σ))
    r"→(\s+)(?=[~≈≥≤$]?[0-9])",  # 13 → 8 nm
    r"\b(?:sin|cos|tan|ln|log)(\s+)(?=\S)",
    r"(?<=[\w)])(\s+)(?=(?:sin|cos|tan)\b)",
)]
_NOT_IN_NAME = r"(?<![\w/.:=#%&?)-])"
_PREFIX = "(?:[Bb]i|[Cc]o|[Dd]e|[Hh]alf|[Ii]n|[Mm]id|[Nn]on|[Oo]ff|[Oo]n|[Pp]re|[Rr]e|[Ss]ub|[Tt]ri|[Uu]n)"  #: no word on its own at the end of a line
TOKENS = re.compile("|".join((
    rf"{_NOT_IN_NAME}[~≈<>≤≥(−+$€]?[0-9][{_DIGIT},.]*[⁻{_DIGIT}]*(?:[–-][−$€]?[0-9][{_DIGIT},.]*[⁻{_DIGIT}]*)+[%×]?(?![\w-])",  # 28–30, 10⁻³–10⁻⁴
    rf"{_NOT_IN_NAME}(?:[a-z]{{4}}-)?(?:[A-Za-zλ]|[A-Z][a-z]|{_PREFIX})-[a-z]{{2,18}}(?![\w-])",  # g-line, soft-X-ray, N-methylpyrrolidone, Ne-like, half-pitch
    rf"{_NOT_IN_NAME}[a-z]{{3,8}}-λ(?!\w)",  # centre-λ, per-λ
    rf"{_NOT_IN_NAME}[A-Za-z]-[a-z]{{2,10}}(?=-)",  # e-beam-pumped
    rf"{_NOT_IN_NAME}(?:[A-Z]{{2,4}}|[a-z]{{2}})-[A-Z]{{2,4}}(?!\w)",  # LPA-FEL, EUV-IL, ex-ANKA
    r"\w{0,3}\|\w{1,2}\|[²³]",  # N|b|²
    r"\|(?:cos\s)?\w{1,2}\|\s[=≤≥<>≈]\s[0-9.]+",  # |n| ≤ 7: a line may break after a bar, even before a no-break space
    r"(?<![\w.])[0-9][0-9.]*e[-−+][0-9]+(?![\w-])",  # 1e-13
    r"0\.1%BW\b",  # the unit of brightness
    rf"{_NOT_IN_NAME}(?:[Hh]igh|[Hh]yper|[Ll]ow)-(?:NA|n|k₁?)(?!\w)",
    rf"{_NOT_IN_NAME}[A-Z][A-Z0-9]*-[A-Z]{{0,3}}[0-9][\w/]*",  # NSR-1505G, SU-8
    rf"{_NOT_IN_NAME}±?[0-9][0-9.,]*-(?:NA|[nµμpmc]m|[kM]?eV|D|[a-z]{{3,8}})(?:-(?:class|node))?(?!\w)",  # 0.5-NA, 3-D, 2-nm-node, ±10-order
    rf"{_NOT_IN_NAME}[a-z]{{3,8}}-[0-9]-?D(?!\w)",  # mask-3D
    rf"{_NOT_IN_NAME}(?:mid|sub|pre|post)-[0-9][0-9.]*s?(?!\w)",
    rf"{_NOT_IN_NAME}[A-Za-z]–[A-Za-z](?![\w-])",  # panels (b–e), the x–z plane
    r"\b[A-Z][a-z]?[⁰¹²³⁴-⁹]*⁺–[A-Z][a-z]?[⁰¹²³⁴-⁹]*⁺",  # Sn⁸⁺–Sn¹⁴⁺
    rf"{_NOT_IN_NAME}±?[0-9]+/√[0-9A-Za-z]+",  # 1/√2, ±3/√N
    rf"{_NOT_IN_NAME}(?=[^\s/]*/?[^\s/]*[α-ωΑ-Ω])[\w()·+−.]{{1,12}}/[\w()·+−.]{{1,14}}(?![\w/(])",  # λ/NA, 1/φ, λ/(NA(1+σ))
)))

_SPACE = "(?:\u00a0|&nbsp;|&#160;)"
_BOX = (r'(?:<span class="arithmatex">[^<]*</span>|<span class="huv-badge\b[^>]*>[^<]*</span>'
        r'|<span class="huv-chip\b[^>]*><span class="huv-chip__glyph"[^>]*>[^<]*</span>[^<]*</span>)')
#: A box with what must stay beside it: brackets, punctuation, a hyphen ("N-photon"), the word a mark grades (after
#: the mark or, "LER 🔶", before it), the unit of a formula's value.
#: Browsers break between a box and a no-break space; before a link the space is held to the box, and holds the link.
HELD = re.compile(
    rf'(?P<open>(?:(?<![^\s>(\[“‘])(?:[^\s<>&]{{1,14}}|<span class="huv-nb">[^\s<>&]{{1,14}}</span>){_SPACE}(?=<span class="huv-badge\b))?[(\[“‘]*)(?P<box>{_BOX})(?P<close>[.,;:)\]!?”’]+|-(?=\w)|{_SPACE}(?:[^\s<&\u00a0]{{1,16}}|<code>[^<]{{1,12}}</code>|(?=<[a-z]))'
    rf"|(?<=[0-9}}]\\\)</span>)\s+{_UNIT})?")

# --- quotes ----------------------------------------------------------------------------------------------------
_QUOTE = re.compile("[\"']")
_OPENS_AFTER = frozenset("([{—–-/“‘")


def curl(text: str) -> dict[int, str]:
    """The typographic form of every straight quote of one block of text, by position."""
    out: dict[int, str] = {}
    for m in _QUOTE.finditer(text):
        i = m.start()
        before = out.get(i - 1, text[i - 1]) if i else " "
        after = text[i + 1 : i + 2]
        opens = (before.isspace() or before in _OPENS_AFTER) and bool(after) and not after.isspace()
        if m.group(0) == '"':
            out[i] = "“" if opens else "”"
        else:
            out[i] = "‘" if opens and not after.isdigit() else "’"  # the ’90s open with an apostrophe
    return out


def curl_text(text: str) -> str:
    """Plain or HTML-escaped text (a table-of-contents title) with typographic quotes."""
    text = text.replace("&quot;", '"').replace("&#39;", "'").replace("&#x27;", "'")
    quotes = curl(text)
    return "".join(quotes.get(i, c) for i, c in enumerate(text)) if quotes else text


# --- the text of a page, block by block ---------------------------------------------------------------------------


class Block:
    """The text of one block (a paragraph, a cell, a heading …) and where each of its characters sits in the HTML."""

    def __init__(self, tag: str = "") -> None:
        self.tag = tag
        self.text = ""
        self._runs: list[tuple[int, int, int]] = []  # text offset, HTML offset, HTML length per character run

    def add(self, text: str, at: int, length: int) -> None:
        self._runs.append((len(self.text), at, length))
        self.text += text

    @property
    def at(self) -> int:
        """Where the block's text begins in the HTML."""
        return self._runs[0][1]

    def _run(self, i: int) -> int:
        return bisect_right(self._runs, i, key=lambda r: r[0]) - 1

    def html_span(self, start: int, end: int) -> tuple[int, int] | None:
        """Where ``text[start:end]`` sits in the HTML; ``None`` when it crosses a tag or an entity."""
        n = self._run(start)
        if n != self._run(end - 1):
            return None
        text_at, html_at, length = self._runs[n]
        next_at = self._runs[n + 1][0] if n + 1 < len(self._runs) else len(self.text)
        if length != next_at - text_at:  # an entity or a skipped element: one unit
            return (html_at, html_at + length) if (start, end) == (text_at, next_at) else None
        return html_at + start - text_at, html_at + end - text_at

    def html_across(self, start: int, end: int, html: str) -> tuple[int, int] | None:
        """Like :meth:`html_span` for a token that holds whole abbreviations: ``λ/<abbr …>NA</abbr>``."""
        first, last = self.html_span(start, start + 1), self.html_span(end - 1, end)
        if not first or not last:
            return None
        a, b = first[0], last[1]
        if html[:a].endswith(">") and html.startswith("<abbr", html.rfind("<", 0, a)):
            a = html.rfind("<", 0, a)
        if html.startswith("</abbr>", b):
            b += len("</abbr>")
        tags = [t.group(0) for t in _TOKEN.finditer(html, a, b)]
        whole = all(t.startswith("<abbr") if i % 2 == 0 else t == "</abbr>" for i, t in enumerate(tags))
        return (a, b) if tags and len(tags) % 2 == 0 and whole else None


def blocks(html: str) -> Iterator[Block]:
    """The blocks of rendered HTML in order. Skipped elements appear as :data:`OBJECT`."""
    block = Block()
    skip: list[str] = []
    pos = 0

    def text(start: int, end: int) -> None:
        at = start
        for entity in _ENTITY.finditer(html, start, end):
            if entity.start() > at:
                block.add(html[at : entity.start()], at, entity.start() - at)
            char = html_lib.unescape(entity.group(0))
            block.add(char if len(char) == 1 else OBJECT, entity.start(), entity.end() - entity.start())
            at = entity.end()
        if end > at:
            block.add(html[at:end], at, end - at)

    for token in _TOKEN.finditer(html):
        if not skip and token.start() > pos:
            text(pos, token.start())
        pos = token.end()
        name = (token.group("tag") or "").lower()
        if not name:  # a comment
            continue
        if skip:
            if token.group("close") and name == skip[-1]:
                skip.pop()
            elif not token.group("close") and name == skip[-1] and not token.group(0).endswith("/>"):
                skip.append(name)
            continue
        opening = not token.group("close")
        if name not in INLINE:
            if block.text:
                yield block
            block = Block(name if opening else "")
        if opening and name not in VOID and not token.group(0).endswith("/>") and (name in SKIP or "arithmatex" in token.group("attrs")):
            skip.append(name)
            block.add(OBJECT, token.start(), 0)
    if not skip and pos < len(html):
        text(pos, len(html))
    if block.text:
        yield block


# --- references and abbreviations ---------------------------------------------------------------------------------

_REFS_H2 = re.compile(r"<h2\b[^>]*>\s*(?:References\b|Sources(?=\s*<)).*?</h2>", re.S)
_NEXT_H2 = re.compile(r"<h2\b")
_REFS_LIST = re.compile(r'<(?P<tag>ol|ul) class="huv-refs".*?</(?P=tag)>', re.S)
_LIST = re.compile(r"<(?P<tag>ol|ul)>(?P<items>.*?)</(?P=tag)>", re.S)
_ITEM = re.compile(r"<li>(?P<head>\s*(?:<p>\s*)?(?:<strong>(?P<label>S\d{1,3})</strong>)?)(?P<body>.*?)(?=</li>)", re.S)
_REFS_GROUP = re.compile(r'<p>(?P<title><strong>(?:(?!</strong>).)*</strong>)</p>(?=\s*<[ou]l class="huv-refs")', re.S)
_ABBR = re.compile(r"(?P<keep><h[1-6]\b.*?</h[1-6]>|<p class=\"huv-lead\">.*?</p>)|<(?P<set>a|strong|summary)\b[^>]*>.*?</(?P=set)>|<p class=\"huv-note__title\">.*?</p>|<abbr\b[^>]*>(?P<word>.*?)</abbr>", re.S)
_ABBR_TAG = re.compile(r"</?abbr\b[^>]*>")
_CITE = re.compile(r"\[(?P<body>\d{1,3}(?:(?:,\s*|\s*[–-]\s*)\d{1,3})*)\](?!\()")
_LABEL = re.compile(r"(?<![\w-])S\d{1,3}(?![\w-])")
_ANCHOR = re.compile(r"<a\b.*?</a>", re.S)
_DOI = re.compile(r"""\bdoi:(?P<name>10\.\d{4,9}/(?:[^\s()<>"]|\([^\s()<>"]*\))+(?<![.,;:]))""")  #: without the sentence's own full stop or bracket


def _entry(body: str) -> str:
    """The text of a reference, up to its link, as a tooltip."""
    text = " ".join(html_lib.unescape(_TAGS.sub("", re.split(r"doi:|<a\b[^>]*>\s*doi:", body, maxsplit=1)[0])).split()).rstrip(" ,;:")
    text = curl_text(text)
    return text if len(text) <= TITLE_MAX else text[:TITLE_MAX].rsplit(" ", 1)[0].rstrip(" ,;:") + " …"


def mark_references(html: str) -> tuple[str, dict[str, str]]:
    """The reference lists with their class and item ids, and the tooltip of every entry by its label ("4", "S4").

    A list that is split by subheadings counts on: Python-Markdown starts every list at 1, whatever its source says."""
    entries: dict[str, str] = {}
    out: list[str] = []
    pos = 0
    for heading in _REFS_H2.finditer(html):
        following = _NEXT_H2.search(html, heading.end())
        end = following.start() if following else len(html)

        def entry_list(m: re.Match[str]) -> str:
            tag = m.group("tag")
            first = 1 + sum(label.isdigit() for label in entries)
            number = first - 1

            def item(i: re.Match[str]) -> str:
                nonlocal number
                number += 1
                label = i.group("label") or (str(number) if tag == "ol" else "")
                if not label:
                    return i.group(0)
                entries[label] = _entry(i.group("body"))
                return f'<li id="ref-{label.lower()}">{i.group("head")}{i.group("body")}'

            items = _ITEM.sub(item, _ABBR_TAG.sub("", m.group("items")))
            start = f' start="{first}"' if tag == "ol" and first > 1 else ""
            return f'<{tag} class="huv-refs"{start}>{items}</{tag}>'

        section = _LIST.sub(entry_list, html[heading.end() : end])
        out += [html[pos : heading.end()], _REFS_GROUP.sub(r'<p class="huv-refs__group">\g<title></p>', section)]
        pos = end
    out.append(html[pos:])
    return "".join(out), entries


def thin_abbreviations(html: str) -> str:
    """``<abbr>`` on the first use of each h2 section only, never inside a link, bold words or the title of a note."""
    seen: set[str] = set()

    def use(m: re.Match[str]) -> str:
        whole = m.group(0)
        if m.group("keep"):
            if whole.startswith("<h2"):
                seen.clear()
            return whole
        if m.group("word") is None:  # a link, a title
            return _ABBR_TAG.sub("", whole)
        if m.group("word") in seen:
            return m.group("word")
        seen.add(m.group("word"))
        return whole

    return _ABBR.sub(use, html)


_SHOWN = re.compile(r'(?P<before><(?:td\b[^<>]*? data-label|a\b[^<>]*? title)=")(?P<text>[^"]+)')  #: attributes that a reader sees

# --- putting it together --------------------------------------------------------------------------------------------


def _link(label: str, entries: dict[str, str], text: str | None = None, cls: str = "") -> str:
    title = html_lib.escape(entries[label], quote=True)
    return f'<a{cls} href="#ref-{label.lower()}" title="{title}">{text or label}</a>'


def cite(body: str, entries: dict[str, str]) -> str | None:
    """The link form of a citation's inside ("4", "1, 4", "31–33"); ``None`` when a number is not in the list."""
    numbers = re.findall(r"\d+", body)
    if not all(n in entries for n in numbers) or len(set(numbers)) != len(numbers):
        return None  # an interval, a crystal direction, a list of values
    if len(numbers) == 1:
        return _link(numbers[0], entries, f"[{numbers[0]}]", ' class="huv-cite"')
    return '<span class="huv-cite">[' + re.sub(r"\d+", lambda n: _link(n.group(0), entries), body) + "]</span>"


def _glue(text: str) -> set[tuple[int, int]]:
    """The runs of white space that must not break. A chain that grows too long gives up its comparison signs."""
    strong = {m.span(1) for p in STRONG for m in p.finditer(text)}
    weak = {m.span(1) for p in WEAK for m in p.finditer(text)} - strong
    if not weak:
        return strong
    chain: list[tuple[int, int]] = []
    start = 0
    keep = set(strong)
    for gap in [*(m.span() for m in re.finditer(r"\s+", text)), (len(text), len(text))]:
        if gap in strong or gap in weak:
            chain.append(gap)
            continue
        if gap[0] - start <= CHAIN_MAX:
            keep.update(chain)
        chain, start = [], gap[1]
    return keep


def set_text(html: str, entries: dict[str, str]) -> str:
    """Quotes, no-break spaces, no-break tokens, citations and DOIs, as one pass of edits over the text."""
    edits: list[tuple[int, int, int, str]] = []  # HTML start, end, order at the same start, replacement
    labels = {label for label in entries if label.startswith("S")}
    lists = [m.span() for m in _REFS_LIST.finditer(html)]
    links = [m.span() for m in _ANCHOR.finditer(html)]

    def linkable(block: Block, m: re.Match[str]) -> tuple[int, int] | None:
        span = block.html_span(*m.span())
        return None if span and any(a < span[0] < b for a, b in links) else span

    for block in blocks(html):
        text = block.text
        heading = block.tag[:1] == "h" and block.tag[1:].isdigit()
        taken: list[tuple[int, int]] = []
        for i, mark in curl(text).items():
            span = block.html_span(i, i + 1)
            if span:
                edits.append((*span, 2, mark))
        cited: set[tuple[int, int]] = set()
        if entries and not heading and not any(a < block.at < b for a, b in lists):
            for m in [*_CITE.finditer(text), *(_LABEL.finditer(text) if labels else ())]:
                span = linkable(block, m)
                if not span:
                    continue
                if m.re is _CITE:
                    new = cite(m.group("body"), entries)
                else:
                    new = _link(m.group(0), entries, cls=' class="huv-cite"') if m.group(0) in labels else None
                if new is None:
                    continue
                edits.append((*span, 2, new))
                taken.append(m.span())
                before = re.search(r"\s+$", text[: m.start()])
                if before and before.start() and m.re is _CITE and len(m.group(0)) <= CITE_HELD:
                    cited.add(before.span())
        for m in _DOI.finditer(text):  # no huv-external on these links: the text is the address that print would add
            span = linkable(block, m)
            if span:
                edits.append((*span, 2, f'<a href="https://doi.org/{m.group("name")}">{m.group(0)}</a>'))
                taken.append(m.span())
        for gap in _glue(text) | cited:
            if any(a <= gap[0] < b for a, b in taken):
                continue
            span = block.html_span(*gap)
            if span:
                edits.append((*span, 2, NBSP))
        for m in TOKENS.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            span = block.html_span(*m.span()) or block.html_across(*m.span(), html)
            if span:
                edits += [(span[0], span[0], 1, '<span class="huv-nb">'), (span[1], span[1], 0, "</span>")]
    out: list[str] = []
    pos = 0
    for start, end, _, new in sorted(edits):
        out += [html[pos:start], new]
        pos = end
    out.append(html[pos:])
    return "".join(out)


def set_attributes(html: str) -> str:
    def value(m: re.Match[str]) -> str:
        text = curl_text(m.group("text"))
        for start, end in sorted(_glue(text), reverse=True):
            text = text[:start] + NBSP + text[end:]
        return m.group("before") + text

    return _SHOWN.sub(value, html)


def hold_boxes(html: str) -> str:
    """Chips, grade marks and inline formulas on one line with their brackets, punctuation, word or unit."""

    def hold(m: re.Match[str]) -> str:
        return f'<span class="huv-nb">{m.group(0)}</span>' if m.group("open") or m.group("close") else m.group(0)

    return HELD.sub(hold, html)


def apply(html: str) -> str:
    html, entries = mark_references(html)
    return set_attributes(hold_boxes(set_text(thin_abbreviations(html), entries)))


def on_page_content(html: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    titles = list(page.toc)
    while titles:
        link = titles.pop()
        link.title = curl_text(link.title)
        titles += link.children
    return apply(html)
