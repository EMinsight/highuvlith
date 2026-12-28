"""MkDocs hook: the page kit — the site-only attributes the design system needs.

Pages are written in plain Markdown that reads the same on github.com; this hook adds, after
rendering (it runs after ``status_badges.py`` and after the glightbox plugin), what only the
site can use. Nothing here changes the markup the honesty hooks or the verify-example runner
match.

* ``<!-- huv-table: stack|key|compact|grid|fields -->`` on the line before a table (the comment is
  invisible on GitHub) gives the ``<table>`` the class ``huv-<kind>`` and wraps it in Material's
  own scroll wrapper (``div.md-typeset__scrollwrap > div.md-typeset__table``, which Material's
  runtime adds only to ``table:not([class])``), so the overflow cue and the matrix filter work
  unchanged. ``stack``, ``key`` and ``grid`` tables get ``data-label="<th text>"`` on every
  ``td`` (the phone card layout prints it; grid tables stack on phones too); ``grid`` tables also
  get ``tr[data-huv-grade]`` + ``.huv-row--<grade>`` from the first grade glyph of the Status cell
  and, on ``capability-matrix.md`` only, the row id ``cm-<slug>`` and a permalink like a heading's.
* ``fields`` is the form of every list of keys, flags, parameters and result fields: the name first, then type,
  unit and default, then the meaning. The columns get fixed shares of the width by their header word
  (:data:`FIELD_WIDTHS`), so the lists of a page line up with each other. On the reference pages
  (:data:`ROW_LINK_PAGES`) each row also gets an id made of the heading above it and the name
  (``configuration/#optics.flare_fraction``) and a permalink like a heading's.
* a bullet list whose items all open with a few bold words and a colon (``- **Today:** … - **Missing:** … - **Why:** …``)
  becomes ``ul.huv-terms``: the words stand in the label column, the text beside them (``--wide`` for longer labels).
* ``<!-- huv-index -->`` on the line before a list of pages turns it into **the index**, the one form every
  landing page uses for its way in. An item is two paragraphs of plain Markdown: ``**[Title](page.md)** · fact ·
  fact``, then one line of text. Numbers come from an ordered list, a grade from the marker in a fact
  (``· ✅ Implemented (🔶 parameters)``); the row then carries ``huv-row huv-row--<grade>`` and the stylesheet
  sets the grade's mark in the margin, where an ordered list has its number. ``<!-- huv-index: 1960-2027 -->`` or
  ``<!-- huv-index: 500-0.02 nm -->`` adds an axis (years, linear; wavelength, logarithmic) on which each row's
  own numbers are drawn, clipped to the axis: ``1973–2001`` is a span, ``13.5 / 6.7 nm`` are two marks, and a row
  with neither has no axis. A row on the year axis that also names a wavelength takes that wavelength's colour.
  The axis repeats what the facts say and is hidden from assistive technology.
* **Physics-Strip eyebrows**: every ``<figure>`` directly inside
  ``<div class="huv-physics">`` gets ``<span class="huv-eyebrow">Mechanism</span>`` or
  ``<span class="huv-eyebrow">In the engine</span>`` at the start of its ``<figcaption>``. The
  word comes, in order, from the caption's own lead (``<strong>Mechanism.</strong>`` /
  ``<strong>In the engine.</strong>``, which is *replaced* by the span so the word is never shown
  twice; ``<strong>In the engine: rest.</strong>`` becomes the span + ``<strong>Rest.</strong>``),
  then from the caption's trailer (``<em>Model: …</em>`` is engine output; a trailer of the
  mechanism vocabulary — ``Schematic, not to scale``, ``Closed form; not the
  engine``, ``… not simulated``, ``Data chart from …``, ``… nothing is mocked``, ``Drawn from
  the matrix itself`` — is ``Mechanism``), then from position (the first of two or more figures
  is ``Mechanism``, every other figure ``In the engine``). The eyebrow is the strip's only visible
  label of what is engine output, so it must never contradict the trailer under it. Any other lead
  sentence keeps its bold and sentence case and the span is inserted before it. GitHub shows the
  Markdown as written.
* **raw image paths are resolved the way MkDocs resolves Markdown images.** MkDocs rewrites only
  the ``src`` of Markdown images; a raw ``<img>``/``<picture>``/``<source>`` (the registry's narrow
  strips and APNG/still swaps) keeps its source-file-relative path verbatim, which the browser then
  resolves against the page's *directory URL* (``history/euv/`` is one level deeper than
  ``history/euv.md``) and 404s. So every relative ``src``, ``srcset`` candidate, ``data-huv-still``
  and glightbox ``href`` is resolved against the page's source directory (then, for paths MkDocs
  already rewrote, against the page URL; then against the docs root), and if the file exists under
  ``docs/`` it is re-emitted relative to the page URL, query and ``#fragment`` kept. Absolute URLs
  and paths that resolve nowhere are left untouched (MkDocs warns about those itself).
* every ``<img>`` after the first figure image gets ``loading="lazy" decoding="async"``; every
  ``<img>`` whose ``src`` points under ``docs/assets/images/`` gets ``width``/``height`` read
  from the asset file itself (PNG IHDR, GIF header, SVG root ``width``/``height`` in CSS px —
  ``pt``/``in``/``cm``/``mm``/``pc`` converted the way the browser sizes the image, so a
  matplotlib ``width="529pt"`` chart is 705 px wide and fills the column — else the SVG
  ``viewBox``; stdlib only, so the docs venv needs no imaging library); an unreadable file
  gets no size. So does every ``<source>`` with one file: its size takes the place of the ``<img>``'s
  where the browser picks it. **The attributes are CSS px, not device px**: ``docs/figures/sim/style.py``
  renders every PNG under ``assets/images/sim/`` (sheets, crops, animations and their
  stills) at ``EXPORT_SCALE`` (2x) times its designed size, and the browser sizes an
  ``<img>`` by its pixel count — a full sheet is capped by ``max-width: 100%`` anyway, but a crop
  narrower than the column (the 338 px High-NA pupil, the 389 px CLI panel) would render at
  twice its designed size — so a sim PNG's IHDR size is divided by the scale read from
  ``style.py``'s ``EXPORT_SCALE`` line (a regex over the source, no import; 2 when the file is
  unreadable). The captures of the desktop app under ``gui/`` hold two pixels per point of its window.
  GIFs, SVGs and every other PNG keep their own size, which ``max-width: 100%`` caps at the column.
* the lightbox link of an image wider than :data:`LARGER_FROM` gets ``data-huv-larger``: the column shows
  that figure at less than three quarters of its size, and the stylesheet says that it opens larger.
* a glightbox ``<a>`` without ``data-gallery`` (a single-variant image: no ``#gh-*`` fragment,
  so ``auto_themed`` names no gallery) gets ``data-gallery="any"``: GLightbox pages a
  gallery-less anchor through *every* anchor on the page, hidden off-scheme variants included,
  while ``any`` holds only the scheme-neutral images, visible in both schemes.
* an ``<img>`` whose file name contains ``-anim-`` gets the class ``huv-anim`` and
  ``data-huv-still`` = the ``-still-`` twin **without** the ``#gh-*`` fragment (``layout.js``
  re-appends it when it swaps).
* an animated PNG opens larger like every other figure. It stands in a ``<picture>`` whose source is the still
  for reduced motion; the lightbox plugin would set its link inside, where that source no longer counts, so
  the link goes round the ``<picture>`` here.
* the ``**Status:**`` paragraph (``status_badges.py`` has marked it) is split into its parts — label, grade, sentence,
  link — and moves behind the standfirst: the page opens with what it is about, then says how far to trust it.
  In the Markdown, and on GitHub, it stays right under the title.
* a paragraph that opens with a chip and a dash (``**✅ Implemented** — exact thin-mask spectra …``) is the grade line of
  its section: ``p.huv-graded``.
* the bold-led paragraphs ``**Where next:**`` and ``**Read next:**`` become ``p.huv-next``, ``**See also:**``
  becomes ``p.huv-see`` and ``**Five limits:**`` becomes ``p.huv-strip``. The first kind closes a page. On GitHub it is
  the way on (``← [A](a.md) · [B](b.md) → · Related: [C](c.md)``); on the site the cards at the foot of the page name
  the neighbours, so it keeps the other links, under "Related".
* ``**Same thing elsewhere:** Python `…` · CLI `…` · physics → [page](…)`` becomes ``div.huv-elsewhere``, a list
  with one line per front end.
* a readiness rung word in bold inside a table cell (``<td><strong>In production</strong> …``)
  gets ``class="huv-rung"`` (an outlined slate pill — never a grade colour).
* ``<code>`` in a table cell or a sentence (never in a ``<pre>``) gets ``<wbr>`` break
  opportunities after ``_`` (not before a last part of one to three characters, as in ``cd_nm``), ``/``, ``::``,
  after a ``.`` or ``-`` between letters (``sim.toml``, ``dose-range``; not ``0.25``, ``1e-9`` or a leading ``--``) and after ``(``, ``=`` or ``,``
  before a name (``Engine(vector=Settings(…))``) and before the capital of a joined word
  (``LigaEdgeProfile``), so a long identifier wraps at a sensible point instead of widening its column or
  breaking mid-word. It sits in a ``span.huv-name``, which moves to the next line whole and uses those break
  points only when it is wider than its cell (on a phone, in sentences and in a cell of them, ``td.huv-prose``, it
  breaks like the words around it). A shorter one (under :data:`BREAK_FROM` characters: ``--json``,
  ``[source] type``; in a sentence under :data:`PROSE_BREAK_FROM`) stays on one line; in a cell it may still
  break at its spaces.
  Fences are untouched; ``textContent`` (search, copy, the matrix filter) is unchanged.
  ``\\|`` there loses its backslash: GitHub needs it to keep the cell together, Python-Markdown prints it.

* ``<!-- huv-table: bench -->`` turns a table "Light | λ (nm) | NA | Half-pitch …" into the home page's
  bench: every row gets ``--huv-l`` and ``--huv-na`` (its own numbers) and its wavelength's swatch class, and
  the stylesheet draws one micrometre of lines and spaces from them; ``bench.js`` adds the k₁ slider.
* ``<!-- huv-table: glossary -->`` before a table "Term | Definition | Where" turns its rows into entries of a dictionary
  (``table.huv-glossary``): the links of the last cell become one ``span.huv-gloss__link`` each, which the stylesheet
  sets on the line under the definition, and the abbreviations lose their tooltips, because each has its own entry here.
* a long ``p.huv-lead`` keeps its first sentences (up to :data:`LEAD_MAX` characters) as the standfirst; the
  rest follows as ``p.huv-lead__rest`` in the size of the text. A leading "Chapter 3 of 7 — " becomes the
  eyebrow over it.
* the legend table of :mod:`make_legend` (``huv-legend`` markers) becomes ``table.huv-legend`` under the **grade bar**:
  one segment per grade, as wide as its count, then the count, the grade and what it means side by side.
* the colon of the labels the stylesheet sets as small capitals ("Status:", "Where next:") stays in the text
  but moves into ``.huv-sr-only``.
* **notes**: a quoted passage that opens in bold (``> **Myth: no optics means no limit.** …``) is a note beside
  the argument, the form that also reads well on GitHub. The bold words become its title line and a short prefix
  ("Myth:") the label over it; the titles of admonitions get the same label.
* **paragraphs that say what they are** in their first bold words (:data:`LABELLED`: "Verdict (…).", "What
  highuvlith models here.", "Limits.", "Survives as:", "Explore it:", "Default scene:") become ``p.huv-labelled`` with
  those words as the label. A section heading "Stage 2 — Optics" gets its number as an eyebrow in the same way.
* a paragraph in italics directly after a table is the **table's note** (``p.huv-table-note``).
* a name of up to :data:`ROW_NAME_MAX` characters in the first column of a table ("TSMC N7+", "Samsung 14LPE") stays
  on one line: ``td.huv-nb``.
* the words after a dash in a ``<summary>`` ("Validation — 14 tests") are set quieter than its name.
* the strip that shows where a page stands on the axis of light or on the node ladder is a ruler, not a numbered
  figure: ``figure.huv-locator``.

* **accessibility** (WCAG 2.2 AA): ``stack`` and ``grid`` tables carry explicit ARIA table roles
  (``table``, ``rowgroup``, ``row``, ``columnheader``/``rowheader``, ``cell``) because their phone
  card layout sets ``display: block`` on table parts, which drops the native table semantics in some
  browsers; every ``<figure>`` holding an ``-anim-`` image gets a real
  ``<button class="huv-motion">`` before its caption — the same toggle as the footer's, bound by
  ``layout.js`` (WCAG 2.2.2: the pause control sits next to the moving content); pymdownx task-list
  checkboxes (disabled, unlabelled) get ``aria-label="Done"`` / ``"Not done"``; the comment
  ``<!-- huv-shortcuts -->`` (invisible on GitHub) becomes the single-key shortcut switch
  ``<button class="huv-shortcuts">`` that ``layout.js`` binds (WCAG 2.1.4).

Code, pre, script, style, svg, textarea, kbd and math elements are never rewritten: every
rule here matches tags (``<table>``, ``<img>``, ``<p>``, ``<td>``, ``<a>``), and the text of
those elements is escaped by the renderer, so it cannot contain them.
"""

from __future__ import annotations

import html as html_lib
import math
import posixpath
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

TABLE_KINDS = frozenset({"stack", "key", "compact", "grid", "bench", "fields", "glossary"})
#: ``fields`` tables: header word -> share of the width in per cent. The other columns share the rest.
FIELD_WIDTHS = {"type": 11, "unit": 11, "units": 11, "short": 8, "default": 17, "value": 15, "status": 14, "tolerance": 14, "grade": 16, "returns": 20}
FIELD_NAME_WIDTH = 30  #: the first column: room for a 30-character key in the code font …
FLAG_NAME_WIDTH = 20  #: … or for a command line flag, whose table has a "Short" column beside it, …
TEST_NAME_WIDTH = 42  #: … or for the name of a test
#: wavelength (nm) as the bench table prints it -> the swatch class that holds its colour
BENCH_BANDS = {"436": "g", "405": "h", "365": "i", "248": "krf", "193": "arf", "157": "f2", "13.5": "euv", "6.7": "beuv"}
GRADES = {"✅": "implemented", "🔶": "simplified", "🧪": "theoretical", "🗺": "planned"}
RUNGS = ("In production", "Shipping", "Announced", "Demonstrated", "Roadmap", "Proposed", "Speculative")
MATRIX_PAGE = "capability-matrix.md"
ROW_LINK_PAGES = frozenset({"configuration.md", "cli.md", "python-api.md", "python-api-modules.md"})
ASSETS = "assets/images/"
SIM_ASSETS = "sim/"  # under ASSETS: what docs/figures/sim/style.py writes
GUI_ASSETS = "gui/"  # under ASSETS: what docs/figures/gui/make_gui_media.py cuts from the desktop app, …
GUI_SCALE = 2  # … at this many pixels per point
LARGER_FROM = 1042  #: CSS px: the 782 px inside a figure card of the text column are three quarters of it
STYLE_PY = Path("figures") / "sim" / "style.py"  # under docs_dir: declares EXPORT_SCALE
DEFAULT_EXPORT_SCALE = 2  # PNGs at 2x
EYEBROWS = ("Mechanism", "In the engine")

_TABLE_HINT = re.compile(
    r"(?:<p>\s*)?<!--\s*huv-table:\s*(?P<kind>[a-z-]+)\s*-->(?:\s*</p>)?\s*"
    r"(?P<table><table\b(?P<attrs>[^>]*)>.*?</table>)",
    re.S,
)
_THEAD = re.compile(r"<thead\b.*?</thead>", re.S)
_TH = re.compile(r"<th\b[^>]*>(?P<text>.*?)</th>", re.S)
_TBODY = re.compile(r"<tbody\b.*?</tbody>", re.S)
_TR = re.compile(r"<tr\b(?P<attrs>[^>]*)>(?P<body>.*?)</tr>", re.S)
_TD_OPEN = re.compile(r"<td\b")
_TD = re.compile(r"<td\b[^>]*>(?P<text>.*?)</td>", re.S)
_BR = re.compile(r"\s*<br\s*/?>\s*")
_ABBR = re.compile(r"</?abbr\b[^>]*>")
_TAGS = re.compile(r"<[^>]*>")
_GLYPH = re.compile("[" + "".join(GRADES) + "]")
_CLASS_ATTR = re.compile(r"""\bclass\s*=\s*(?P<q>["'])(?P<value>.*?)(?P=q)""", re.S)

_FIG_OR_IMG = re.compile(r"<figure\b|</figure\s*>|<img\b[^>]*>|<source\b[^>]*>|<a\b[^>]*\bglightbox\b[^>]*>", re.S)
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_ATTR = re.compile(r"""\b(?P<name>[A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(?P<q>["'])(?P<value>.*?)(?P=q)""", re.S)
_EMOJI_CLASS = re.compile(r"\b(?:twemoji|emojione|gemoji)\b")

_TABLE_PART = re.compile(r"<(?P<tag>table|thead|tbody|tr|th|td)\b(?P<attrs>[^>]*)>")
_ROLE = {"table": "table", "thead": "rowgroup", "tbody": "rowgroup", "tr": "row", "td": "cell"}
_FIGURE = re.compile(r"<figure\b[^>]*>.*?</figure\s*>", re.S)
_ANIM_IMG = re.compile(r"""<img\b[^>]*\bclass\s*=\s*["'][^"']*\bhuv-anim\b""")
_ANIM_PICTURE = re.compile(r"(?P<link><a\b[^>]*>)?<picture>\s*<source\b[^>]*prefers-reduced-motion[^>]*>\s*(?P<img><img\b[^>]*>)\s*</picture>")
_TASK_BOX = re.compile(r"""(<label class="task-list-control">\s*<input\b)(?![^>]*\baria-label)(?P<attrs>[^>]*)>""")
SHORTCUTS = re.compile(r"(?:<p>)?<!--\s*huv-shortcuts\s*-->(?:</p>)?")
SHORTCUTS_BUTTON = ('<p><button class="huv-shortcuts" type="button" aria-pressed="true">'
                    'Single-key shortcuts<span aria-hidden="true">: on</span></button></p>')
MOTION_BUTTON = '<button class="huv-motion" type="button" aria-pressed="false">Pause animations</button>'
LEAD_MAX = 210  #: characters of a standfirst: three lines at the lead's size
_LEAD = re.compile(r"""<p class=(?P<q>["'])huv-lead(?P=q)>(?P<body>.*?)</p>""", re.S)
_CHAPTER = re.compile(r"^\s*(?P<label>Chapter \d+ of \d+)\s*(?:—|&mdash;|–|:)\s*")
# a sentence starts with a capital, a figure, a code name or the one name written in lower case
_SENTENCE_END = re.compile(
    r"""(?<!\be\.g)(?<!\bi\.e)[.?!]["”’)\]]*(?=\s+(?:(?:<[^>]*>)*(?:["“(\[]?[A-Z0-9]|highuvlith\b)|(?:<[^>]*>)*<code\b))"""
)
_LEGEND = re.compile(r"<!--\s*huv-legend:start\s*-->(?P<body>.*?)<!--\s*huv-legend:end\s*-->", re.S)
_STATUS = re.compile(r"""(?P<open><p class="huv-status\b[^>]*>)\s*<strong>Status:</strong>\s*(?P<body>.*?)</p>""", re.S)
_STATUS_LINKS = re.compile(r"\s*·\s*(?P<links><a\b[^>]*capability-matrix.*)$", re.S)
_BEFORE_LEAD = re.compile(r"""\s*(?P<lead><p class="huv-lead">.*?</p>(?:\s*<p class="huv-lead__rest">.*?</p>)?)""", re.S)
_GRADED = re.compile(r"""<p><strong>(?P<chip><span class="huv-chip\b[^>]*><span\b[^>]*>[^<]*</span>[^<]*</span>)</strong>\s*—\s*(?P<body>.*?)</p>""", re.S)
_LEGEND_COUNT = re.compile(
    r"<th(?P<attrs>(?:\s[^>]*)?)>(?P<chip>(?:(?!</th>).)*huv-chip--(?P<grade>[a-z]+)\b(?:(?!</th>).)*</span>)\s*·\s*(?P<n>\d+)\s*</th>", re.S
)
_INDEX = re.compile(
    r"(?:<p>\s*)?<!--\s*huv-index(?::\s*(?P<axis>[^>]*?))?\s*-->(?:\s*</p>)?\s*<(?P<tag>ol|ul)>(?P<body>.*?)</(?P=tag)>", re.S
)
_INDEX_ROW = re.compile(r"<li>\s*<p>(?P<title>.*?</strong>)(?P<facts>.*?)</p>(?P<rest>.*?)</li>", re.S)
_INDEX_AXIS = re.compile(r"(?P<lo>\d+(?:\.\d+)?)\s*[-–]\s*(?P<hi>\d+(?:\.\d+)?)\s*(?P<nm>nm)?")
_SPAN = re.compile(r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?")
_YEARS = re.compile(r"\d{4}(?:\s*[-–]\s*\d{4})?")
_UNIT_GAP = re.compile(r"(?<=\d) (?=nm\b)")
_BADGE_WORD = re.compile(r'<span class="huv-badge[^>]*>[^<]*</span> [^\s<]+')
#: bold words that open a paragraph and say what it is -> how the stylesheet sets it
LABELLED = {"Verdict": "verdict", "What highuvlith models here": "scope", "Limits": "scope", "Survives as": "line", "Explore it": "line",
            "Default scene": "line"}
_LABELLED = re.compile(r"<p><strong>(?P<label>" + "|".join(map(re.escape, LABELLED)) + r")(?:\s*\((?P<when>[^<]*)\))?(?P<stop>[.:])</strong>(?P<gap>\s*)(?P<word>[a-z][\w-]*)?")
TERM_WORD_MAX = 10  #: characters of a label that fits the narrow column of a labelled list
_TERM_LABEL = r"(?:<abbr\b[^>]*>)?[A-Z](?:[^<:]|</?abbr\b[^>]*>){2,21}"
_TERMS = re.compile(rf"<ul>(?P<items>(?:\s*<li><strong>{_TERM_LABEL}:</strong>(?:(?!</?(?:[uo]l|li|p)\b).)*</li>){{2,}}\s*)</ul>", re.S)
_TERM = re.compile(rf"<li><strong>(?P<label>{_TERM_LABEL}):</strong>\s*(?P<word>[a-z]{{2}}[\w-]*|a\b)?(?P<rest>.*?)</li>", re.S)
_NOTE = re.compile(r"<blockquote>\s*<p><strong>(?P<title>(?:(?!</strong>).)*)</strong>\s*(?P<rest>(?:(?!</p>).)*)</p>", re.S)
_NOTE_TITLE = re.compile(r'(?<=<p class="admonition-title">)(?:(?!</p>).)*(?=</p>)', re.S)
_NOTE_LABEL = re.compile(r"(?P<label>[A-Z][^:<]{2,25}):\s+(?P<rest>\S.*)", re.S)
_LOWER_NAMES = ("highuvlith", "imec", "g-line", "h-line", "i-line")  #: words that keep their small letter at the start of a line
ROW_NAME_MAX = 16
_ROW_NAME = re.compile(r"(?P<row><tr\b[^>]*>\s*)<td\b(?P<attrs>[^>]*)>(?P<text>.*?)</td>", re.S)
_TABLE_NOTE = re.compile(r"(?P<table></table>(?:\s*</div>)*)\s*<p>(?=<em>(?:(?!</?em>|</p>).)*</em></p>)", re.S)
_SUMMARY = re.compile(r"(?P<name><summary>(?:(?!</summary>| — ).)+) — (?P<more>.*?)</summary>", re.S)
_STAGE = re.compile(r"(?P<open><h2\b[^>]*>)(?P<label>Stage \d+) — ")
_LOCATOR = re.compile(r"<figure>(?=(?:(?!</figure>|<figcaption).)*?/(?:spectrum-strip-ribbon-|node-ladder-(?!narrow-|dark|light)))", re.S)
_LABEL_COLON = re.compile(r"(<p class=\"huv-(?:next|strip|see)[^>]*>\s*<strong>[^<]*?):(</strong>)")
_P_NEXT = re.compile(r"<p>(?=<strong>(?:Where next|Read next):</strong>)")
_P_SEE = re.compile(r"<p>(?=<strong>(?:See also|Domains):</strong>)")
_ELSEWHERE = re.compile(r"<p><strong>Same thing elsewhere:</strong>\s*(?P<body>.*?)</p>", re.S)
_ELSEWHERE_LABEL = re.compile(r"\s*(?:<abbr\b[^>]*>)?(?P<label>[A-Za-z]+)(?:</abbr>)?(?:\s*→|:)?\s*")
_HEADING_ID = re.compile(r"""<h[2-6]\b[^>]*\bid="(?P<id>[^"]+)\"""")
_NEXT = re.compile(r'<p class="huv-next"><strong>.*?</strong>(?P<rest>.*?)</p>', re.S)
_NEXT_RELATED = re.compile(r"related:\s*", re.I)
_P_STRIP = re.compile(r"<p>(?=<strong>Five limits:</strong>)")
_CELL = re.compile(r"<td\b[^>]*>.*?</td>", re.S)
_CELL_OR_PRE = re.compile(r"(<t[dh]\b[^>]*>.*?</t[dh]>|<pre\b.*?</pre>)", re.S)
_CODE = re.compile(r"(?P<open><code\b[^>]*>)(?P<body>.*?)</code>", re.S)
_BREAKS_IN = re.compile(r"[-/|\s–]|#\[|:<")  #: where a browser may break a line inside a name
_OPERATORS = frozenset({"=", "==", "≥", "≤", "&lt;", "&gt;", "-&gt;", "+", "×", "·"})  #: words of code that, like a closing brace, never begin a line
_CODE_TEXT = re.compile(r"<[^>]*>|&[#\w]+;|[^<&]+", re.S)  # tags, entities, plain text runs
_HASH = re.compile("[0-9a-f]{16,}")  # no words to break between: groups of eight
BREAK_FROM = 20
PROSE_BREAK_FROM = 25  #: a line of prose is longer than a cell: ``spectral_samples = 1`` stays whole there
PHONE_LINE = 34  #: characters of code that a line of a phone holds
PROSE_FROM = 60  #: characters beside the code: a cell with more holds sentences, not a list of names
_PATH_PARTS = re.compile(r"(?<=/)(?=[\w(\[*])|(?<=::)(?=[\w(\[*])")
_BREAK_AFTER = re.compile(
    r"(?:(?<=_)(?<!\b\w_)(?<!\b\w\w_)(?<!\b\w{3}_)(?![A-Za-z0-9]{1,3}(?!\w))|(?<=[A-Za-z)\]]\.)(?!(?:rs|py|pyi|md|toml|json|svg|png|ya?ml|m?js|css)\b))(?=[A-Za-z0-9_(\[*])"
    r"|(?<=[A-Za-z]-)(?=[A-Za-z])|(?<=[(,])(?=[A-Za-z_\[])|(?<==)(?=\w{8})"
)
_CAMEL = re.compile(r"[A-Za-z0-9]{%d,}" % BREAK_FROM)
_CAMEL_BREAK = re.compile(r"(?<=[a-z][a-z])(?<!\b\w{3})(?=[A-Z][a-z]{2})")
#: a long name of a cell, linked or not, with its punctuation
_NAME = re.compile(r"\(?(?:<a\b[^>]*>)?<code>(?:(?!</code>).)*</code>(?:</a>)?[,;.:)]*", re.S)
_RUNG = re.compile(r"<strong>(?P<word>" + "|".join(re.escape(r) for r in RUNGS) + r")</strong>")

_STRIP_OPEN = re.compile(r"""<div\b[^>]*\bclass\s*=\s*(?P<q>["'])(?P<cls>[^"']*\bhuv-physics\b[^"']*)(?P=q)[^>]*>""", re.S)
_DIV_OR_FIGURE = re.compile(r"<div\b|</div\s*>|<figure\b[^>]*>|</figure\s*>", re.S)
_FIGCAPTION = re.compile(r"(?P<open><figcaption\b[^>]*>)(?P<body>.*?)</figcaption>", re.S)
_CAPTION_LEAD = re.compile(r"^\s*<strong\b[^>]*>(?P<text>.*?)</strong>", re.S)
_EYEBROW_LEAD = re.compile(r"^\s*(?P<word>" + "|".join(re.escape(w) for w in EYEBROWS) + r")\s*[.:]\s*(?P<rest>.*?)\s*$", re.S | re.I)

_SVG_TAG = re.compile(r"<svg\b[^>]*>", re.S)
_VIEWBOX = re.compile(r"""\bviewBox\s*=\s*["']\s*([-\d.eE+]+)[\s,]+([-\d.eE+]+)[\s,]+([-\d.eE+]+)[\s,]+([-\d.eE+]+)\s*["']""")
_DIM = re.compile(r"""\b(?P<name>width|height)\s*=\s*["']\s*(?P<value>\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?P<unit>[a-z%]*)\s*["']""", re.I)
# CSS absolute lengths in px (CSS Values §6.2): what the browser uses as an <img>'s intrinsic size
_UNIT_PX = {"": 1.0, "px": 1.0, "pt": 96 / 72, "pc": 16.0, "in": 96.0, "cm": 96 / 2.54, "mm": 96 / 25.4}
_EXPORT_SCALE = re.compile(r"^EXPORT_SCALE\s*=\s*(?P<value>[1-9]\d*)\s*(?:#.*)?$", re.M)
_TRAILER = re.compile(r"<em\b[^>]*>(?P<text>(?:(?!</em>).)*)</em>\s*$", re.S)  # the last <em>: figcaption > em:last-child
_ENGINE_TRAILER = re.compile(r"^\s*Model\s*:", re.I)
_MECHANISM_TRAILER = re.compile(r"not the engine|schematic|not simulated|wavelengths only|data chart|nothing is mocked|drawn from the matrix", re.I)


# --- image sizes (stdlib only) -----------------------------------------------------------------


def _png_size(head: bytes) -> tuple[int, int] | None:
    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        width, height = struct.unpack(">II", head[16:24])
        return (width, height) if width and height else None
    return None


def _gif_size(head: bytes) -> tuple[int, int] | None:
    if len(head) >= 10 and head[:4] == b"GIF8":
        width, height = struct.unpack("<HH", head[6:10])
        return (width, height) if width and height else None
    return None


def _svg_size(text: str) -> tuple[int, int] | None:
    """The intrinsic CSS-px size of an SVG shown as an ``<img>``: its root ``width``/``height``
    when both are absolute lengths (unitless = px; ``pt`` etc. converted), else its ``viewBox``."""
    tag = _SVG_TAG.search(text)
    if not tag:
        return None
    attrs = tag.group(0)
    dims: dict[str, float] = {}
    for m in _DIM.finditer(attrs):
        factor = _UNIT_PX.get(m.group("unit").lower())
        if factor is not None:  # em, rem, % and friends have no size without a container
            dims[m.group("name").lower()] = float(m.group("value")) * factor
    if dims.get("width", 0) > 0 and dims.get("height", 0) > 0:
        return (round(dims["width"]), round(dims["height"]))
    box = _VIEWBOX.search(attrs)
    if box:
        try:
            width, height = float(box.group(3)), float(box.group(4))
        except ValueError:
            width = height = 0.0
        if width > 0 and height > 0:
            return (round(width), round(height))
    return None


def image_size(path: Path) -> tuple[int, int] | None:
    """Pixel size of a PNG/APNG, GIF or SVG file (SVG: CSS px, see :func:`_svg_size`); ``None`` when unreadable."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return None
    size = _png_size(head) or _gif_size(head)
    if size:
        return size
    if b"<svg" in head[:4096]:
        return _svg_size(head.decode("utf-8", "replace"))
    return None


_scale_cache: dict[tuple[Path, int], int] = {}


def export_scale(docs_dir: Path | None) -> int:
    """``EXPORT_SCALE`` of ``docs/figures/sim/style.py`` (the device px per CSS px of every sim
    PNG), read from the source text, not imported (the docs venv has no matplotlib); the file is
    cached by mtime. :data:`DEFAULT_EXPORT_SCALE` when it is absent, unreadable or silent."""
    if docs_dir is None:
        return DEFAULT_EXPORT_SCALE
    path = docs_dir / STYLE_PY
    try:
        key = (path, path.stat().st_mtime_ns)
    except OSError:
        return DEFAULT_EXPORT_SCALE
    cached = _scale_cache.get(key)
    if cached is not None:
        return cached
    try:
        m = _EXPORT_SCALE.search(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return DEFAULT_EXPORT_SCALE
    scale = int(m.group("value")) if m else DEFAULT_EXPORT_SCALE
    _scale_cache[key] = scale
    return scale


def render_scale(path: Path, docs_dir: Path | None) -> int:
    """Device px per CSS px of one asset file: :func:`export_scale` for a PNG under
    ``assets/images/sim/``, :data:`GUI_SCALE` for one under ``gui/``, 1 for everything else (GIFs,
    SVGs and PNGs of other generators are what they are)."""
    if docs_dir is None or path.suffix.lower() != ".png":
        return 1
    try:
        rel = path.relative_to(docs_dir / "assets" / "images").as_posix()
    except ValueError:
        return 1
    if rel.startswith(GUI_ASSETS):
        return GUI_SCALE
    return export_scale(docs_dir) if rel.startswith(SIM_ASSETS) else 1


def css_size(path: Path, docs_dir: Path | None) -> tuple[int, int] | None:
    """The ``width``/``height`` an ``<img>`` of ``path`` declares: :func:`image_size` divided by
    :func:`render_scale` (rounded half up), so a 2x crop is laid out at its designed 1x size."""
    size = image_size(path)
    if not size:
        return None
    scale = render_scale(path, docs_dir)
    if scale <= 1:
        return size
    width, height = ((v + scale // 2) // scale for v in size)
    return (max(width, 1), max(height, 1))


def asset_path(src: str, docs_dir: Path | None) -> Path | None:
    """The file under ``docs/assets/images/`` an ``<img src>`` points at, or ``None``."""
    if docs_dir is None:
        return None
    clean = src.split("#", 1)[0].split("?", 1)[0]
    pos = clean.find(ASSETS)
    if pos < 0:
        return None
    rest = unquote(clean[pos + len(ASSETS) :])
    if not rest or rest.startswith("/") or ".." in rest.split("/"):
        return None
    return docs_dir / "assets" / "images" / rest


def still_url(src: str) -> str | None:
    """``…/x-anim-light.svg#gh-light-mode-only`` -> ``…/x-still-light.svg`` (no fragment)."""
    clean = src.split("#", 1)[0].split("?", 1)[0]
    head, _, name = clean.rpartition("/")
    if "-anim-" not in name:
        return None
    name = name[::-1].replace("-mina-", "-llits-", 1)[::-1]  # the last "-anim-" only
    return f"{head}/{name}" if head else name


# --- paths: what MkDocs does for Markdown images, applied to raw HTML --------------------------


def relative_url(target: str, page_url: str) -> str:
    """``target`` (docs-root relative) as a URL relative to ``page_url``'s directory, like
    ``mkdocs.utils.get_relative_url`` (a last component with a dot is a file and is dropped)."""
    head, _, tail = (page_url or "").rpartition("/")
    base = head if "." in tail else (page_url or "")
    base_parts = [p for p in posixpath.normpath("/" + base)[1:].split("/") if p]
    dest_parts = [p for p in posixpath.normpath("/" + target)[1:].split("/") if p]
    common = 0
    for a, b in zip(base_parts, dest_parts):
        if a != b:
            break
        common += 1
    rel = [".."] * (len(base_parts) - common) + dest_parts[common:]
    return "/".join(rel) or "."


def resolve_path(path: str, src_uri: str, page_url: str, docs_dir: Path | None) -> str | None:
    """The page-URL-relative form of a relative image ``path``, or ``None`` to leave it alone.

    Candidates, in order: relative to the page's source directory (what MkDocs does for a
    Markdown image), relative to the page URL (a path MkDocs already rewrote — makes the pass
    idempotent), relative to the docs root. The first that names an existing file wins.
    """
    if docs_dir is None or not path:
        return None
    if path.startswith(("/", "#", "data:")) or _SCHEME.match(path):
        return None
    base, hash_sep, fragment = path.partition("#")
    base, q_sep, query = base.partition("?")
    if not base:
        return None
    src_dir = posixpath.dirname(src_uri or "")
    for cand in (
        posixpath.normpath(posixpath.join(src_dir, base)),
        posixpath.normpath(posixpath.join(page_url or "", base)),
        posixpath.normpath(base),
    ):
        if cand.startswith("../") or cand in ("..", ".", ""):
            continue
        if (docs_dir / cand).is_file():
            return relative_url(cand, page_url or "") + q_sep + query + hash_sep + fragment
    return None


def resolve_srcset(srcset: str, src_uri: str, page_url: str, docs_dir: Path | None) -> str | None:
    """Every URL of a ``srcset`` resolved through :func:`resolve_path`; ``None`` when unchanged."""
    changed = False
    out = []
    for cand in srcset.split(","):
        cand = cand.strip()
        if not cand:
            continue
        url, _, descriptor = cand.partition(" ")
        new = resolve_path(url, src_uri, page_url, docs_dir)
        if new is not None:
            changed = True
            url = new
        out.append(url + (" " + descriptor.strip() if descriptor.strip() else ""))
    return ", ".join(out) if changed else None


def _set_attr(tag: str, name: str, value: str) -> str:
    pattern = re.compile(r"""(\b%s\s*=\s*)(?P<q>["'])(?:.*?)(?P=q)""" % re.escape(name), re.S | re.I)
    quoted = html_lib.escape(value, quote=True)
    return pattern.sub(lambda m: f"{m.group(1)}{m.group('q')}{quoted}{m.group('q')}", tag, count=1)


def kit_paths(tag: str, attrs: dict[str, str], src_uri: str | None, page_url: str | None, docs_dir: Path | None) -> str:
    """Rewrite the path-carrying attributes of one ``<img>``/``<source>``/glightbox ``<a>`` tag."""
    if src_uri is None or page_url is None:
        return tag
    for name in ("src", "href", "data-huv-still"):
        if name in attrs:
            new = resolve_path(attrs[name], src_uri, page_url, docs_dir)
            if new is not None and new != attrs[name]:
                tag = _set_attr(tag, name, new)
                attrs[name] = new
    if "srcset" in attrs:
        new = resolve_srcset(attrs["srcset"], src_uri, page_url, docs_dir)
        if new is not None and new != attrs["srcset"]:
            tag = _set_attr(tag, "srcset", new)
            attrs["srcset"] = new
    return tag


# --- tables ------------------------------------------------------------------------------------


def _text(fragment: str) -> str:
    return " ".join(html_lib.unescape(_TAGS.sub("", fragment)).split())


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _with_class(attrs: str, cls: str) -> str:
    m = _CLASS_ATTR.search(attrs)
    if m:
        if cls in m.group("value").split():
            return attrs
        return attrs[: m.start("value")] + m.group("value") + " " + cls + attrs[m.end("value") :]
    return f' class="{cls}"' + attrs


def _label_cells(table: str) -> str:
    head = _THEAD.search(table)
    # a chip or badge span abuts its word ("<span …>✅</span>Implemented"): keep the glyph and the word apart
    labels = [_text(m.group("text").replace("</span>", "</span> ")) for m in _TH.finditer(head.group(0))] if head else []
    if not labels:
        return table

    def row(m: re.Match[str]) -> str:
        n = 0

        def cell(c: re.Match[str]) -> str:
            nonlocal n
            label = labels[n] if n < len(labels) else ""
            n += 1
            if not label or "data-label=" in m.group("body")[c.start() : c.start() + 200]:
                return c.group(0)
            return f'<td data-label="{html_lib.escape(label, quote=True)}"'

        return f"<tr{m.group('attrs')}>{_TD_OPEN.sub(cell, m.group('body'))}</tr>"

    def body(b: re.Match[str]) -> str:
        return _TR.sub(row, b.group(0))

    return _TBODY.sub(body, table)


def _row_link(anchor: str, name: str) -> str:
    """The permalink of a table row; its ¶ is drawn by the stylesheet, so it is never part of the cell's text."""
    return f'<a class="headerlink" href="#{anchor}" title="Link to this row" aria-label="Link to {html_lib.escape(name, quote=True)}"></a>'


def _grade_rows(table: str, ids: bool) -> str:
    seen: dict[str, int] = {}

    def row(m: re.Match[str]) -> str:
        cells = _TD.findall(m.group("body"))
        if len(cells) < 2 or "data-huv-grade" in m.group("attrs"):
            return m.group(0)
        glyph = _GLYPH.search(_TAGS.sub("", cells[1]))
        if not glyph:
            return m.group(0)
        grade = GRADES[glyph.group(0)]
        attrs = _with_class(m.group("attrs"), f"huv-row--{grade}") + f' data-huv-grade="{grade}"'
        if ids:
            slug = _slug(_text(cells[0])) or "row"
            seen[slug] = seen.get(slug, 0) + 1
            if seen[slug] > 1:
                slug = f"{slug}-{seen[slug]}"
            attrs += f' id="cm-{slug}"'
            return f"<tr{attrs}>{m.group('body').replace('</td>', _row_link(f'cm-{slug}', _text(cells[0])) + '</td>', 1)}</tr>"
        return f"<tr{attrs}>{m.group('body')}</tr>"

    def body(b: re.Match[str]) -> str:
        return _TR.sub(row, b.group(0))

    return _TBODY.sub(body, table)


def _table_roles(table: str) -> str:
    """Explicit ARIA roles on every table part (a ``th`` in ``tbody`` is a row header)."""
    in_body = False

    def part(m: re.Match[str]) -> str:
        nonlocal in_body
        tag, attrs = m.group("tag"), m.group("attrs")
        if tag == "tbody":
            in_body = True
        if "role=" in attrs:
            return m.group(0)
        role = ("rowheader" if in_body else "columnheader") if tag == "th" else _ROLE[tag]
        return f'<{tag}{attrs} role="{role}">'

    return _TABLE_PART.sub(part, table)


def _add_style(element: str, css: str) -> str:
    """``css`` in the style attribute of an element's opening tag."""
    tag, rest = element[: element.index(">")], element[element.index(">") :]
    if 'style="' in tag:
        return tag.replace('style="', f'style="{css};', 1) + rest
    return f'{tag} style="{css}"{rest}'


def _field_columns(table: str) -> str:
    """Fixed column shares for a ``fields`` table, from its header words."""
    head = _THEAD.search(table)
    names = [_text(m.group("text")).lower() for m in _TH.finditer(head.group(0))] if head else []
    if len(names) < 2:
        return table
    name = FLAG_NAME_WIDTH if "short" in names else TEST_NAME_WIDTH if names[0] == "test" else FIELD_NAME_WIDTH
    shares = [name] + [FIELD_WIDTHS.get(n, 0) for n in names[1:]]
    if all(shares):  # no column takes the rest: the table ends early instead of moving its columns
        total = sum(shares)
        table = _add_style(table, f"width:{total}%")
        shares = [round(100 * w / total, 1) for w in shares]
    cols = "".join(f'<col style="width:{w}%">' if w else "<col>" for w in shares)
    at = table.index(">") + 1
    return f"{table[:at]}<colgroup>{cols}</colgroup>{table[at:]}"


def _field_ids(table: str, scope: str, seen: dict[str, int]) -> str:
    """An id and a permalink on every row that starts with a name in the code font."""

    def row(m: re.Match[str]) -> str:
        cell = _TD.search(m.group("body"))
        name = re.search(r"<code\b[^>]*>(.*?)</code>", cell.group("text"), re.S) if cell else None
        if not name or "id=" in m.group("attrs"):
            return m.group(0)
        key = re.sub(r"[^\w.-]+", "-", re.split(r"[\s(=<]", _text(name.group(1)), maxsplit=1)[0]).strip("-.")
        if not key:
            return m.group(0)
        anchor = f"{scope}.{key}" if scope else key
        seen[anchor] = seen.get(anchor, 0) + 1
        if seen[anchor] > 1:
            anchor = f"{anchor}-{seen[anchor]}"
        at = m.start("body") - m.start() + cell.end("text")
        whole = m.group(0)
        return f'<tr id="{anchor}"' + whole[3:at] + _row_link(anchor, key) + whole[at:]

    return _TBODY.sub(lambda b: _TR.sub(row, b.group(0)), table)


def _bench_rows(table: str) -> str:
    """The numbers of each bench row as custom properties, and its wavelength's swatch class."""

    def row(m: re.Match[str]) -> str:
        cells = [_text(c) for c in _TD.findall(m.group("body"))]
        if len(cells) < 4:
            return m.group(0)
        nm, na = cells[1], cells[2]
        band = BENCH_BANDS.get(nm, "xray")
        attrs = _with_class(m.group("attrs"), f"huv-swatch--{band}")
        return f'<tr{attrs} style="--huv-l:{float(nm):g};--huv-na:{float(na):g}">{m.group("body")}</tr>'

    return _TBODY.sub(lambda b: _TR.sub(row, b.group(0)), table)


def _glossary_rows(table: str) -> str:
    """The links of an entry's last cell, separated by line breaks in the Markdown, as one element each."""

    def row(m: re.Match[str]) -> str:
        cells = list(_TD.finditer(m.group("body")))
        if len(cells) != 3:
            return m.group(0)
        body, where = m.group("body"), cells[2]
        links = where.group("text").replace('</a> · <span class="huv-chip', '</a> <span class="huv-chip')
        links = links.replace("</strong> ", "</strong>&nbsp;").replace("not modelled", "not&nbsp;modelled")
        links = " ".join(f'<span class="huv-gloss__link">{link.strip()}</span>' for link in _BR.split(links))
        return f"<tr{m.group('attrs')}>{body[: where.start('text')]}{links}{body[where.end('text') :]}</tr>"

    return _ABBR.sub("", _TBODY.sub(lambda b: _TR.sub(row, b.group(0)), table))


def _plain(fragment: str) -> str:
    return " ".join(html_lib.unescape(_TAGS.sub("", fragment)).split())


def split_lead(body: str) -> tuple[str, str]:
    """A long standfirst as (its first sentences, the rest); the cut never falls inside an element."""
    if len(_plain(body)) <= LEAD_MAX * 1.1:
        return body, ""
    cut = 0
    for end in _SENTENCE_END.finditer(body):
        head = body[: end.end()]
        if len(re.findall(r"<[a-z][^>]*>", head)) != len(re.findall(r"</[a-z][^>]*>", head)):
            continue  # inside a link, code or emphasis
        if cut and len(_plain(head)) > LEAD_MAX:
            break
        cut = end.end()
    return (body[:cut], body[cut:].strip()) if cut else (body, "")


def kit_lead(html: str) -> str:
    def lead(m: re.Match[str]) -> str:
        body, eyebrow = m.group("body").strip(), ""
        chapter = _CHAPTER.match(body)
        if chapter:
            eyebrow = f'<span class="huv-eyebrow">{chapter.group("label")}</span> '
            body = body[chapter.end() :]
        head, rest = split_lead(body)
        tail = f'\n<p class="huv-lead__rest">{rest}</p>' if rest else ""
        return f'<p class="huv-lead">{eyebrow}{head}</p>{tail}'

    return _LEAD.sub(lead, html, count=1)


def _capital(fragment: str) -> str:
    """The fragment with a capital first letter, when it starts with a plain lower-case word."""
    m = re.match(r"[a-z](?=[a-z-]*[\s,;])", fragment)
    return fragment[0].upper() + fragment[1:] if m else fragment


def kit_status(html: str) -> str:
    """The Status line in parts, behind the standfirst that follows it."""
    m = _STATUS.search(html)
    if not m:
        return html
    links = _STATUS_LINKS.search(m.group("body"))
    said = m.group("body")[: links.start()] if links else m.group("body")
    grade, dash, text = said.partition(" — ")
    line = f'{m.group("open")}<strong>Status<span class="huv-sr-only">:</span></strong> <span class="huv-status__grade">{grade.strip()}</span>'
    if dash:
        line += f'<span class="huv-sr-only"> — </span> <span class="huv-status__text">{_capital(text.strip())}</span>'
    if links:
        line += f' <span class="huv-status__links">{links.group("links").strip()}</span>'
    line += "</p>"
    lead = _BEFORE_LEAD.match(html, m.end())
    if lead:
        return html[: m.start()] + lead.group("lead") + "\n" + line + html[lead.end() :]
    return html[: m.start()] + line + html[m.end() :]


def kit_graded(html: str) -> str:
    """The grade line under a section heading: chip, then the sentence in the apparatus' type."""
    return _GRADED.sub(
        lambda m: f'<p class="huv-graded">{m.group("chip")}<span class="huv-sr-only"> — </span> {_capital(m.group("body"))}</p>', html
    )


def kit_elsewhere(html: str) -> str:
    """``**Same thing elsewhere:** Python `…` · CLI `…``` as a list: the front end, then its spelling."""

    def block(m: re.Match[str]) -> str:
        rows = []
        for part in re.split(r"\s+·\s+(?![^<]*</(?:code|a)>)", m.group("body").strip()):
            label = _ELSEWHERE_LABEL.match(part)
            if not label:
                return m.group(0)
            name = label.group("label")
            rows.append(f"<div><dt>{name[0].upper() + name[1:]}</dt><dd>{part[label.end() :]}</dd></div>")
        return f'<div class="huv-elsewhere"><p class="huv-kicker">Same thing elsewhere</p><dl>{"".join(rows)}</dl></div>'

    return _ELSEWHERE.sub(block, html)


def kit_legend(html: str) -> str:
    """The generated legend table as the grade bar with its four definitions under it, the count of a grade first,
    as a numeral. The bar is decoration: the table says the same in words."""

    def columns(m: re.Match[str]) -> str:
        attrs = m.group("attrs")
        return _table_roles(f"<table{_with_class(attrs, 'huv-legend')}>" + m.group("table")[len(attrs) + 7 :])

    def legend(m: re.Match[str]) -> str:
        body = m.group("body")
        counts = [(c.group("grade"), c.group("n")) for c in _LEGEND_COUNT.finditer(body)]
        if not counts or "huv-bar" in body:
            return m.group(0)
        parts = "".join(f'<span class="huv-bar__part huv-bar__part--{g}" style="--huv-n:{n}">{n}</span>' for g, n in counts)
        body = _TABLE_HINT.sub(columns, _LEGEND_COUNT.sub(r'<th\g<attrs>><span class="huv-legend__n">\g<n></span> \g<chip></th>', body))
        return m.group(0).replace(m.group("body"), f'<div class="huv-bar" aria-hidden="true">{parts}</div>{body}', 1)

    return _LEGEND.sub(legend, html)


def _index_marks(facts: list[str], axis: re.Match[str]) -> str:
    """The numbers of a row as marks in percent of the axis; what lies outside the axis is cut off."""
    lo, hi = float(axis.group("lo")), float(axis.group("hi"))
    log = bool(axis.group("nm"))

    def place(value: float) -> float:
        return 100 * (math.log(value / lo) / math.log(hi / lo) if log else (value - lo) / (hi - lo))

    out = []
    for fact in facts:
        if (" nm" in fact) if log else _YEARS.match(fact):
            for first, last in _SPAN.findall(fact):
                a, b = sorted((place(float(first)), place(float(last or first))))
                cut = ' class="huv-index__cut"' if a < 0 else ""
                a, b = (round(min(max(x, 0.0), 100.0), 1) for x in (a, b))
                out.append(f'<i{cut} style="--a:{a:g};--b:{b:g}"></i>')
    return "".join(out)


def _index_band(facts: list[str]) -> str:
    """The swatch class of the light a row names ("" when it names none)."""
    names = [n for f in facts for n in (["436"] if "mercury" in f else re.findall(r"\d+(?:\.\d+)?", f) if " nm" in f else [])]
    bands = [BENCH_BANDS[n] for n in names if n in BENCH_BANDS]
    if not bands:
        return ""
    return " huv-swatch--" + ("nodes" if "euv" in bands and bands[0] != "euv" else bands[-1])


def kit_index(html: str) -> str:
    """The list after ``<!-- huv-index -->`` as the kit's index (see the module docstring)."""

    def index(m: re.Match[str]) -> str:
        axis = _INDEX_AXIS.fullmatch(m.group("axis") or "")

        def row(r: re.Match[str]) -> str:
            title = re.sub(r"<a\b([^>]*)>", lambda a: f"<a{_with_class(a.group(1), 'huv-index__link')}>", r.group("title"), count=1)
            facts = [f.strip() for f in re.split(r"\s*·\s+", r.group("facts")) if f.strip()]
            # a line may break beside an inline block even at a no-break space, so a mark and its word share a span
            kept = [_BADGE_WORD.sub(r'<span class="huv-index__keep">\g<0></span>', _UNIT_GAP.sub("&nbsp;", f)) for f in facts]
            glyph = _GLYPH.search(_TAGS.sub("", r.group("facts")))
            cls = f' class="huv-row huv-row--{GRADES[glyph.group(0)]}"' if glyph else ""
            head = title + "".join(f'<span class="huv-index__fact"><span class="huv-index__sep"> · </span>{f}</span>' for f in kept)
            plain = [_text(f) for f in facts]
            marks = _index_marks(plain, axis) if axis else ""
            band = _index_band(plain) if axis and not axis.group("nm") else ""
            scale = f'<span class="huv-index__scale{band}" aria-hidden="true">{marks}</span>' if marks else ""
            return f'<li{cls}><p class="huv-index__head">{head}</p>{scale}{_UNIT_GAP.sub("&nbsp;", r.group("rest").strip())}</li>'

        kind, ends = "huv-index", ""
        if axis:
            unit = "&nbsp;nm" if axis.group("nm") else ""
            kind += " huv-index--scaled" + (" huv-index--light" if unit else "")
            ends = f' data-from="{axis.group("lo")}{unit}" data-to="{axis.group("hi")}{unit}"'
        return f'<{m.group("tag")} class="{kind}" role="list"{ends}>{_INDEX_ROW.sub(row, m.group("body"))}</{m.group("tag")}>'

    return _INDEX.sub(index, html)


def kit_tables(html: str, *, matrix: bool = False, row_links: bool = False) -> str:
    """Apply every ``<!-- huv-table: … -->`` hint to the table that follows it."""
    headings = [(h.start(), h.group("id")) for h in _HEADING_ID.finditer(html)]
    seen: dict[str, int] = {}

    def hint(m: re.Match[str]) -> str:
        kind = m.group("kind")
        if kind not in TABLE_KINDS:
            return m.group(0)
        table = m.group("table")
        attrs = m.group("attrs")
        table = f"<table{_with_class(attrs, f'huv-{kind}')}>" + table[len(attrs) + 7 :]
        if kind in ("stack", "key", "grid", "fields"):
            table = _label_cells(table)
        if kind in ("grid", "fields"):  # a cell that only holds a dash is set back
            table = re.sub(r"<td([^>]*)>\s*—\s*</td>", lambda d: f'<td{_with_class(d.group(1), "huv-none")}>—</td>', table)
        if kind == "fields":
            table = _field_columns(table)
            if row_links:
                table = _field_ids(table, next((name for at, name in reversed(headings) if at < m.start()), ""), seen)
        if kind == "grid":
            table = _grade_rows(table, ids=matrix)
        if kind == "bench":
            table = _bench_rows(table)
        if kind == "glossary":
            table = _glossary_rows(table)
        if kind in ("stack", "grid", "bench", "fields", "glossary"):
            table = _table_roles(table)
        if kind == "bench":
            return f'<div class="huv-bench__frame" data-huv-bench>{table}</div>'
        if kind == "glossary":
            return table
        return f'<div class="md-typeset__scrollwrap"><div class="md-typeset__table">{table}</div></div>'

    return _TABLE_HINT.sub(hint, html)


def kit_row_names(html: str) -> str:
    """A short name at the start of a table row stays on one line, whatever the other columns take."""

    def cell(m: re.Match[str]) -> str:
        name = _text(m.group("text"))
        if len(name) > ROW_NAME_MAX or not _BREAKS_IN.search(name):
            return m.group(0)
        return f'{m.group("row")}<td{_with_class(m.group("attrs"), "huv-nb")}>{m.group("text")}</td>'

    return _ROW_NAME.sub(cell, html)


# --- images ------------------------------------------------------------------------------------


def _attrs(tag: str) -> dict[str, str]:
    return {m.group("name").lower(): html_lib.unescape(m.group("value")) for m in _ATTR.finditer(tag)}


def _add(tag: str, extra: str) -> str:
    end = -2 if tag.endswith("/>") else -1
    return tag[:end].rstrip() + " " + extra + (" />" if end == -2 else ">")


def kit_images(html: str, docs_dir: Path | None = None, src_uri: str | None = None, page_url: str | None = None) -> str:
    """Paths resolved like Markdown images, lazy loading after the first figure image, sizes from
    the files (in CSS px: a 2x sim PNG at half its pixels, :func:`css_size`), ``-anim-`` stills,
    ``data-gallery="any"`` on gallery-less lightbox anchors, ``data-huv-larger`` on those of wide images.
    ``src_uri``/``page_url`` are the page's source path and URL; when either is ``None`` no path is
    rewritten."""
    depth = 0
    first_seen = False

    def visit(m: re.Match[str]) -> str:
        nonlocal depth, first_seen
        tag = m.group(0)
        if tag.startswith("<figure"):
            depth += 1
            return tag
        if tag.startswith("</figure"):
            depth = max(depth - 1, 0)
            return tag
        attrs = _attrs(tag)
        if _EMOJI_CLASS.search(attrs.get("class", "")):
            return tag
        tag = kit_paths(tag, attrs, src_uri, page_url, docs_dir)
        if tag.startswith("<a") and "glightbox" in attrs.get("class", "").split():
            path = asset_path(attrs.get("href", ""), docs_dir)
            size = css_size(path, docs_dir) if path else None
            marks = [] if "data-gallery" in attrs else ['data-gallery="any"']
            if size and size[0] > LARGER_FROM and "data-huv-larger" not in attrs:
                marks.append('data-huv-larger=""')
            return _add(tag, " ".join(marks)) if marks else tag
        if tag.startswith("<source"):
            # the browser keeps the place of the file it picks, and a phone's drawing is taller than the wide one
            path = asset_path(attrs.get("srcset", ""), docs_dir)
            size = css_size(path, docs_dir) if path and not {"width", "height"} & attrs.keys() else None
            return _add(tag, f'width="{size[0]}" height="{size[1]}"') if size else tag
        if not tag.startswith("<img"):
            return tag
        in_figure = depth > 0
        extra: list[str] = []
        if first_seen and "loading" not in attrs:
            extra.append('loading="lazy" decoding="async"')
        if in_figure and not first_seen:
            first_seen = True
        src = attrs.get("src", "")
        if src and "width" not in attrs and "height" not in attrs:
            path = asset_path(src, docs_dir)
            size = css_size(path, docs_dir) if path else None
            if size:
                extra.append(f'width="{size[0]}" height="{size[1]}"')
        still = still_url(src) if src else None
        if still:
            if "huv-anim" not in attrs.get("class", "").split():
                tag = f"<img{_with_class(tag[4:], 'huv-anim')}"
            if "data-huv-still" not in attrs:
                extra.append(f'data-huv-still="{html_lib.escape(still, quote=True)}"')
        return _add(tag, " ".join(extra)) if extra else tag

    return _FIG_OR_IMG.sub(visit, html)


# --- Physics-Strip eyebrows --------------------------------------------------------------------


def _eyebrow_caption(m: re.Match[str], role: str) -> str:
    body = m.group("body")
    if 'class="huv-eyebrow"' in body:
        return m.group(0)
    lead = _CAPTION_LEAD.match(body)
    if lead:
        own = _EYEBROW_LEAD.match(lead.group("text"))
        if own:
            word = next(w for w in EYEBROWS if w.lower() == own.group("word").lower())
            rest = own.group("rest")
            new = f'<span class="huv-eyebrow">{word}</span>'
            tail = body[lead.end() :]
            if rest:
                new += f"<strong>{rest[0].upper() + rest[1:]}</strong>"
            else:
                tail = tail.lstrip()
            return f"{m.group('open')}{new}{tail}</figcaption>"
    return f"{m.group('open')}<span class=\"huv-eyebrow\">{role}</span>{body.lstrip()}</figcaption>"


def trailer_role(caption_body: str) -> str | None:
    """The eyebrow a caption's trailer (its trailing ``<em>``) dictates: ``In the engine`` for a
    ``Model:`` trailer, ``Mechanism`` for the mechanism vocabulary, else ``None``."""
    trailer = _TRAILER.search(caption_body.strip())
    if not trailer:
        return None
    text = _text(trailer.group("text"))
    if _ENGINE_TRAILER.match(text):
        return EYEBROWS[1]
    if _MECHANISM_TRAILER.search(text):
        return EYEBROWS[0]
    return None


def kit_strips(html: str) -> str:
    """``.huv-eyebrow`` spans on the captions of the figures directly inside ``.huv-physics``: the
    word the caption's own lead names, else the one its trailer dictates, else by position."""
    out: list[str] = []
    pos = 0
    for strip in _STRIP_OPEN.finditer(html):
        if strip.start() < pos:
            continue
        depth, fig_start, fig_depth = 1, None, 0
        figures: list[tuple[int, int]] = []
        end = len(html)
        for tok in _DIV_OR_FIGURE.finditer(html, strip.end()):
            text = tok.group(0)
            if text.startswith("<div"):
                depth += 1
            elif text.startswith("</div"):
                depth -= 1
                if depth == 0:
                    end = tok.end()
                    break
            elif text.startswith("<figure"):
                if fig_start is None:
                    if depth == 1:
                        fig_start, fig_depth = tok.start(), 0
                else:
                    fig_depth += 1
            elif fig_start is not None:
                if fig_depth == 0:
                    figures.append((fig_start, tok.end()))
                    fig_start = None
                else:
                    fig_depth -= 1
        out.append(html[pos : strip.start()])
        last = strip.start()
        for i, (fs, fe) in enumerate(figures):
            positional = EYEBROWS[0] if (i == 0 and len(figures) > 1) else EYEBROWS[1]
            caption = _FIGCAPTION.search(html, fs, fe)
            role = (trailer_role(caption.group("body")) if caption else None) or positional
            out.append(html[last:fs])
            out.append(_FIGCAPTION.sub(lambda c, r=role: _eyebrow_caption(c, r), html[fs:fe], count=1))
            last = fe
        out.append(html[last:end])
        pos = end
    out.append(html[pos:])
    return "".join(out)


# --- paragraphs, rungs, code ----------------------------------------------------------------


def kit_zoom(html: str) -> str:
    """The lightbox link round every ``<picture>`` that holds an animated PNG and its still (after :func:`kit_images`)."""

    def link(m: re.Match[str]) -> str:
        if m.group("link"):
            return m.group(0)
        src = _attrs(m.group("img")).get("src", "")
        gallery = next((s for s in ("light", "dark") if src.endswith(f"#gh-{s}-mode-only")), "any")
        return (f'<a class="glightbox" data-type="image" data-width="auto" data-height="auto" '
                f'href="{html_lib.escape(src, quote=True)}" data-gallery="{gallery}">{m.group(0)}</a>')

    return _ANIM_PICTURE.sub(link, html)


def kit_motion(html: str) -> str:
    """A pause button before the caption of every figure that holds an ``-anim-`` image (after :func:`kit_images`)."""

    def figure(m: re.Match[str]) -> str:
        f = m.group(0)
        if not _ANIM_IMG.search(f) or "huv-motion" in f:
            return f
        at = f.find("<figcaption")
        at = at if at >= 0 else f.rfind("</figure")
        return f[:at] + MOTION_BUTTON + f[at:]

    return _FIGURE.sub(figure, html)


def kit_tasks(html: str) -> str:
    """Task-list checkboxes are disabled state indicators with no label: name them by their state."""
    return _TASK_BOX.sub(lambda m: f'{m.group(1)}{m.group("attrs")} aria-label="{"Done" if "checked" in m.group("attrs") else "Not done"}">', html)


def kit_shortcuts(html: str) -> str:
    """The shortcut switch where a page asks for it (layout.js syncs its state on every page load)."""
    return SHORTCUTS.sub(SHORTCUTS_BUTTON, html)


def kit_paragraphs(html: str, page_url: str | None = None, beside: tuple[str, ...] = ()) -> str:
    """``beside``: the URLs of the pages before and after this one, which the cards at the foot of the page name."""
    html = _P_NEXT.sub('<p class="huv-next">', html)
    html = _P_SEE.sub('<p class="huv-see">', html)
    html = _P_STRIP.sub('<p class="huv-strip">', html)
    html = _NEXT.sub(lambda m: _related(m, page_url or "", beside), html)
    return _LABEL_COLON.sub(r'\1<span class="huv-sr-only">:</span>\2', html)


def _related(m: re.Match[str], page_url: str, beside: tuple[str, ...]) -> str:
    """The links that close a page, without those the cards under them repeat."""
    items = []
    for item in re.split(r"\s+·\s+", m.group("rest").strip()):
        item = _NEXT_RELATED.sub("", item, count=1).removeprefix("←").removesuffix("→").strip()
        link = re.search(r'href="([^"#]*)"', item)  # a link to a section says more than the card
        if not link or posixpath.normpath(posixpath.join(page_url, link[1])) not in {posixpath.normpath(u or ".") for u in beside}:
            items.append(item)
    return f'<p class="huv-next"><strong>Related:</strong> <span>{" · ".join(items)}</span></p>' if items else ""


def _note_title(title: str) -> str:
    """``Myth: no optics means no limit`` -> the label "Myth" and the title under it."""
    m = _NOTE_LABEL.fullmatch(title.strip())
    if not m:
        return title.strip()
    rest = m.group("rest")
    if not rest.startswith(_LOWER_NAMES):
        rest = rest[0].upper() + rest[1:]
    return f'<span class="huv-eyebrow">{m.group("label")}<span class="huv-sr-only">:</span></span> {rest}'


def kit_notes(html: str) -> str:
    """Quoted passages that open in bold, and admonitions, with their title set as a line of its own."""

    def note(m: re.Match[str]) -> str:
        title = m.group("title").strip()
        title = title[:-1] if title.endswith(".") else title
        rest = f'\n<p>{m.group("rest")}</p>' if m.group("rest").strip() else ""
        return f'<blockquote class="huv-note">\n<p class="huv-note__title">{_note_title(title)}</p>{rest}'

    return _NOTE_TITLE.sub(lambda m: _note_title(m.group(0)), _NOTE.sub(note, html))


def kit_labelled(html: str) -> str:
    """The paragraphs, table notes, summaries and locator strips whose own first words or place say what they are."""

    def labelled(m: re.Match[str]) -> str:
        kind = LABELLED[m.group("label")]
        when = f' <span class="huv-labelled__when">{m.group("when")}</span>' if m.group("when") else ""
        word = m.group("word") or ""
        if word not in _LOWER_NAMES:  # set as a label, the words before it no longer begin the sentence
            word = word[:1].upper() + word[1:]
        return (f'<p class="huv-labelled huv-labelled--{kind}"><strong>{m.group("label")}{when}'
                f'<span class="huv-sr-only">{m.group("stop")}</span></strong>{m.group("gap")}{word}')

    html = _LABELLED.sub(labelled, html)
    html = _STAGE.sub(r'\g<open><span class="huv-eyebrow">\g<label><span class="huv-sr-only"> — </span></span>', html)
    html = _TABLE_NOTE.sub(r'\g<table>\n<p class="huv-table-note">', html)
    html = _SUMMARY.sub(r'\g<name><span class="huv-sr-only"> — </span> <span class="huv-summary__more">\g<more></span></summary>', html)
    return _LOCATOR.sub('<figure class="huv-locator">', html)


def kit_terms(html: str) -> str:
    """Lists whose items all open with a few bold words and a colon, as a column of labels with the text beside it."""

    def term(m: re.Match[str]) -> str:
        word = m.group("word") or ""
        if word not in _LOWER_NAMES:
            word = word[:1].upper() + word[1:]
        return f'<li><strong>{m.group("label")}<span class="huv-sr-only">:</span></strong> <span>{word}{m.group("rest")}</span></li>'

    def terms(m: re.Match[str]) -> str:
        items = m.group("items")
        wide = any(len(_text(t.group("label"))) > TERM_WORD_MAX for t in _TERM.finditer(items))
        return f'<ul class="huv-terms{" huv-terms--wide" if wide else ""}">{_TERM.sub(term, items)}</ul>'

    return _TERMS.sub(terms, html)


def kit_rungs(html: str) -> str:
    return _CELL.sub(lambda m: _RUNG.sub(r'<strong class="huv-rung">\g<word></strong>', m.group(0)), html)


def code_breaks(code_body: str) -> str:
    """``<wbr>`` after the separators of one ``<code>`` body (text runs only; tags and entities kept). A path breaks at
    its ``/`` and ``::``; a part of it that is short stays whole, as a short word in camel case does (``MaskConfig``), and
    no break comes before a file's extension or leaves up to three characters on their own (``n_``, ``_nm``)."""

    def part(p: str) -> str:
        return _CAMEL.sub(lambda w: _CAMEL_BREAK.sub("<wbr>", w.group(0)), _BREAK_AFTER.sub("<wbr>", p))

    def run(tok: str) -> str:
        if tok.startswith(("<", "&")):
            return tok
        parts = _PATH_PARTS.split(tok)
        return "<wbr>".join(p if len(parts) > 1 and len(p) < BREAK_FROM else part(p) for p in parts)

    return "".join(run(tok) for tok in _CODE_TEXT.findall(code_body.replace(r"\|", "|")))


def _code_words(body: str, cell: bool) -> str:
    """The words of a command or a signature, which breaks at its spaces only: ``--pitch`` stays whole, ``na_eff =``
    stays together, and a long name gets its break points (in a sentence for a phone alone, as ``span.huv-name``)."""
    words: list[str] = []
    for word in body.split(" "):
        held = words and len(html_lib.unescape(words[-1])) < BREAK_FROM
        if words and (word[0:1] == "}" or (held and (word in _OPERATORS or (len(word) < 4 and words[-1].rpartition(" ")[2] in _OPERATORS)))):
            words[-1] += " " + word
        else:
            words.append(word)
    out = []
    for word in words:
        length = len(html_lib.unescape(word))
        if length >= BREAK_FROM and " " not in word:
            named = code_breaks(word) if cell or length >= PROSE_BREAK_FROM else word
            out.append(named if cell or "<wbr>" not in named else f'<span class="huv-name">{named}</span>')
        else:
            out.append(f'<span class="huv-nb">{word}</span>' if _BREAKS_IN.search(word) else word)
    return " ".join(out)


def kit_code_breaks(html: str) -> str:
    """Break points in long names; short code stays on one line, longer code breaks at its spaces."""

    def code(k: re.Match[str], cell: bool) -> str:
        opening, body = k.group("open"), k.group("body")
        text = _text(body)
        short = len(text) < (BREAK_FROM if cell else PROSE_BREAK_FROM)
        if cell:
            body = body.replace(r"\|", "|")
        if " " in text and "<" not in body and not (short and not cell):
            body = _code_words(body, cell)
        elif cell and _HASH.fullmatch(text):
            body = "<wbr>".join(re.findall(".{1,8}", text))
        elif not short and (cell or "<" not in body):
            body = code_breaks(body)
            if "<wbr>" not in body and opening == "<code>" and len(text) < PHONE_LINE and _BREAKS_IN.search(text):
                opening = '<code class="huv-nb">'
        elif short and opening == "<code>" and _BREAKS_IN.search(text) and not (cell and " " in text):
            opening = '<code class="huv-nb">'
        return f"{opening}{body}</code>"

    def whole(n: re.Match[str]) -> str:
        return f'<span class="huv-name">{n.group(0)}</span>' if "<wbr>" in n.group(0) and " " not in _text(n.group(0)) else n.group(0)

    parts = _CELL_OR_PRE.split(html)
    for i, part in enumerate(parts):
        cell = i % 2 == 1
        if not (cell and "<pre" in part):
            parts[i] = _NAME.sub(whole, _CODE.sub(lambda k: code(k, cell), part))
            if cell and "huv-name" in parts[i] and len(_text(_CODE.sub("", part))) >= PROSE_FROM:
                parts[i] = re.sub(r"<td([^>]*)>", lambda m: f"<td{_with_class(m.group(1), 'huv-prose')}>", parts[i], count=1)
    return "".join(parts)


def apply(html: str, *, docs_dir: Path | None = None, matrix: bool = False, src_uri: str | None = None, page_url: str | None = None,
          beside: tuple[str, ...] = ()) -> str:
    """Every kit rule in order (strips before tables, tables before images so the wrapper exists)."""
    html = kit_strips(html)
    html = kit_lead(html)
    html = kit_status(html)
    html = kit_graded(html)
    html = kit_elsewhere(html)
    html = kit_legend(html)
    html = kit_index(html)
    html = kit_tables(html, matrix=matrix, row_links=src_uri in ROW_LINK_PAGES)
    html = kit_row_names(html)
    html = kit_images(html, docs_dir, src_uri, page_url)
    html = kit_zoom(html)
    html = kit_motion(html)
    html = kit_tasks(html)
    html = kit_shortcuts(html)
    html = kit_paragraphs(html, page_url, beside)
    html = kit_notes(html)
    html = kit_labelled(html)
    html = kit_terms(html)
    html = kit_rungs(html)
    return kit_code_breaks(html)


def on_page_content(html: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    docs_dir = Path(config["docs_dir"]) if config and config.get("docs_dir") else None
    src_uri = getattr(getattr(page, "file", None), "src_uri", None)
    page_url = getattr(page, "url", None)
    beside = tuple(p.url for p in (getattr(page, "previous_page", None), getattr(page, "next_page", None)) if p)
    return apply(html, docs_dir=docs_dir, matrix=(src_uri == MATRIX_PAGE), src_uri=src_uri, page_url=page_url, beside=beside)
