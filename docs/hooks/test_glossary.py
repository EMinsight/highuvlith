"""Drift tests for docs/reference/glossary.md against docs/includes/abbreviations.md and the matrix.

Run: python -m pytest docs/hooks -q

The glossary is the readable twin of the hover tooltips (phone and github.com readers never see a
tooltip), so the two must not drift:

* every tooltip abbreviation has a glossary entry, and every abbreviation-type entry (a term cell
  of the form ``**ABBR**<br>expansion``) is a tooltip; the expansion line repeats the tooltip text
  exactly — the definition beside it may say more, never something different;
* every tooltip abbreviation occurs in at least one page, so no tooltip is dead (a short, named
  allowlist keeps the few the glossary lists for readers of the sources);
* every entry has a unique fragment (``<a id="…"></a>`` in its term cell), sits under the H2 of its
  initial letter, in alphabetical order, and the letter index lists exactly the letter headings;
* every relative link resolves to a file, and every same-page fragment to an entry or a heading;
* an ``**Engine:**`` link into the capability matrix names a real row, points at that row's
  section, and copies the row's Status cell verbatim (grades are copied, never typed).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GLOSSARY = DOCS / "reference" / "glossary.md"
ABBREVIATIONS = DOCS / "includes" / "abbreviations.md"
MATRIX = DOCS / "capability-matrix.md"

# Tooltips no page uses as a bare word today (AltPSM and AttPSM occur only in diagram labels, RET only
# as "RETs", CDU only inside a math block); the glossary keeps them for readers of the cited sources.
UNUSED_KEPT = {"AltPSM", "AttPSM", "CDU", "EBL", "FEOL", "ITRS", "RET", "RLS"}

CELL_SPLIT = re.compile(r"(?<!\\)\|")
LINK = re.compile(r"\]\(([^)\s]+)\)")
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def abbreviations() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in ABBREVIATIONS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\*\[([^\]]+)\]:\s*(.+)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def entries() -> list[dict]:
    """One dict per glossary row: id, letter (the H2 above it), term cell, definition, where."""
    rows, letter = [], None
    for n, line in enumerate(GLOSSARY.read_text(encoding="utf-8").splitlines(), 1):
        h2 = re.match(r"^## (\S.*)$", line)
        if h2:
            letter = h2.group(1).strip()
            continue
        if not line.startswith('| <a id="'):
            continue
        cells = [c.strip() for c in CELL_SPLIT.split(line.strip())[1:-1]]
        assert len(cells) == 3, f"glossary.md:{n}: a row needs Term | Definition | Where"
        m = re.match(r'^<a id="([^"]+)"></a>(.*)$', cells[0])
        assert m, f"glossary.md:{n}: the term cell starts with its <a id> anchor"
        term = m.group(2)
        bold = re.findall(r"\*\*([^*]+)\*\*", term)
        expansion = term.split("<br>", 1)[1].strip() if "<br>" in term else None
        rows.append({"line": n, "id": m.group(1), "letter": letter, "term": term, "bold": bold,
                     "expansion": expansion, "definition": cells[1], "where": cells[2]})
    return rows


def sort_key(text: str) -> str:
    s = unicodedata.normalize("NFD", text.translate(SUB)).lower()
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if not unicodedata.combining(c)))


def slug(text: str) -> str:
    return re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", text.lower()).strip())


def matrix_rows() -> dict[str, tuple[str, str]]:
    """Capability (first-column link text) -> (section slug, Status cell)."""
    out, section = {}, None
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        h2 = re.match(r"^## (.+)$", line)
        if h2:
            section = slug(h2.group(1))
            continue
        m = re.match(r"^\| \[([^\]]+)\]\([^)]*\) \| ([^|]+) \|", line)
        if m and section:
            out[m.group(1)] = (section, m.group(2).strip())
    return out


def test_every_tooltip_has_an_entry_and_every_abbreviation_entry_has_a_tooltip() -> None:
    abbr = abbreviations()
    listed = {b for e in entries() if e["expansion"] is not None for b in e["bold"]}
    assert sorted(set(abbr) - listed) == [], "tooltips without a glossary entry"
    assert sorted(listed - set(abbr)) == [], "abbreviation entries (term<br>expansion) without a tooltip"


def test_expansion_line_repeats_the_tooltip_exactly() -> None:
    abbr = abbreviations()
    for e in entries():
        for b in e["bold"] if e["expansion"] is not None else []:
            assert e["expansion"] == abbr[b], f"glossary.md:{e['line']}: {b} expansion differs from its tooltip"


def test_concept_entries_are_not_tooltips() -> None:
    abbr = abbreviations()
    for e in entries():
        if e["expansion"] is None:
            assert not set(e["bold"]) & set(abbr), f"glossary.md:{e['line']}: {e['bold']} is a tooltip; use **ABBR**<br>expansion"


def test_every_tooltip_occurs_in_a_page() -> None:
    abbr = abbreviations()
    text = "\n".join(p.read_text(encoding="utf-8") for p in DOCS.rglob("*.md")
                     if p not in (GLOSSARY, ABBREVIATIONS) and "includes" not in p.parts)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    unused = {a for a in abbr if not re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text)}
    assert unused == UNUSED_KEPT, f"unused tooltips changed: now {sorted(unused)}; update UNUSED_KEPT or the tooltip list"


def test_fragments_are_unique_slugs_under_their_letter_in_order() -> None:
    rows = entries()
    assert len(rows) >= 110, f"only {len(rows)} glossary entries"
    ids = [e["id"] for e in rows]
    assert len(ids) == len(set(ids)), f"duplicate fragments: {sorted({i for i in ids if ids.count(i) > 1})}"
    for e in rows:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", e["id"]) and len(e["id"]) > 1, f"glossary.md:{e['line']}: fragment {e['id']!r}"
        assert e["bold"], f"glossary.md:{e['line']}: no bold term"
        first = sort_key(e["bold"][0])[:1].upper()
        assert e["letter"] == first, f"glossary.md:{e['line']}: {e['bold'][0]} sits under {e['letter']}, not {first}"
    for letter in sorted({e["letter"] for e in rows}):
        keys = [sort_key(e["bold"][0]) for e in rows if e["letter"] == letter]
        assert keys == sorted(keys), f"entries under {letter} are not in alphabetical order"


def test_letter_index_lists_exactly_the_letter_headings() -> None:
    text = GLOSSARY.read_text(encoding="utf-8")
    nav = re.search(r'<nav class="huv-gloss-index"[^>]*>(.*?)</nav>', text, re.S)
    assert nav, "the letter index is a <nav class=\"huv-gloss-index\"> block"
    index = re.findall(r"\[([A-Z])\]\(#([a-z])\)", nav.group(1))
    assert all(a.lower() == b for a, b in index)
    headings = re.findall(r"^## ([A-Z])$", text, re.M)
    assert [a for a, _ in index] == headings
    assert headings == sorted({e["letter"] for e in entries()})


def test_links_resolve() -> None:
    text = GLOSSARY.read_text(encoding="utf-8")
    anchors = {e["id"] for e in entries()} | {h.lower() for h in re.findall(r"^## ([A-Z])$", text, re.M)}
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, frag = target.partition("#")
        if not path:
            assert frag in anchors, f"same-page link #{frag} has no entry or heading"
            continue
        resolved = (GLOSSARY.parent / path).resolve()
        assert resolved.is_file(), f"glossary link {target} does not resolve to a file"


def test_explore_links_point_at_explorers() -> None:
    for e in entries():
        for target in re.findall(r"\*\*Explore:\*\* \[[^\]]+\]\(([^)]+)\)", e["where"]):
            assert target.startswith("../playground/") or target == "../history/tool-data.md", f"glossary.md:{e['line']}: Explore → {target}"


def test_engine_links_copy_the_matrix_row_and_grade() -> None:
    rows = matrix_rows()
    pattern = re.compile(r"\[([^\]]+)\]\(\.\./capability-matrix\.md#([a-z-]+)\)(?: · ([^<]+?))?\s*(?:<br>|$)")
    seen = 0
    for e in entries():
        engine = re.search(r"\*\*Engine:\*\*(.*?)(?:<br>\*\*|$)", e["where"])
        if not engine:
            continue
        for capability, section, grade in pattern.findall(engine.group(1)):
            if capability not in rows:
                assert not grade, f"glossary.md:{e['line']}: a grade follows a link that is not a matrix row ({capability})"
                assert any(s == section for s, _ in rows.values()), f"glossary.md:{e['line']}: #{section} is not a matrix section"
                continue
            seen += 1
            row_section, status = rows[capability]
            assert section == row_section, f"glossary.md:{e['line']}: {capability} is under #{row_section}, not #{section}"
            assert grade.strip() == status, f"glossary.md:{e['line']}: {capability} is {status!r} in the matrix, not {grade.strip()!r}"
    assert seen >= 80, f"only {seen} engine links matched; has the Where-cell form changed?"


def test_definitions_carry_no_grade_glyphs() -> None:
    for e in entries():
        assert not re.search("✅|🔶|🧪|🗺", e["term"] + e["definition"]), f"glossary.md:{e['line']}: grades belong in the Where cell, copied from the matrix"
