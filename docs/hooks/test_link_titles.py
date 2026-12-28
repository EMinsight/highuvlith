"""Tests for docs/hooks/link_titles.py: python -m pytest docs/hooks -q"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
sys.path.insert(0, str(HERE))

import page_kit  # noqa: E402
from link_titles import TITLE_MAX, apply, excerpt, glossary_titles, matrix_titles, plain, slug  # noqa: E402

GLOSSARY = """| Term | Definition | Where |
|---|---|---|
| <a id="pupil"></a>**Pupil** | The lens's aperture: a disc of radius NA/λ, see [NA](#na). It "passes" \\|f\\| below it.<br>P(ρ) = 1 | **Explained:** [Optics](../optics.md) |
"""
MATRIX = """| Capability | Status | Assumptions / limits | Code |
|---|---|---|---|
| [Flare](pipeline.md#flare) | 🔶 Simplified | **Uniform zeroth-order fraction.** More text. | [a.rs](a.rs) |
| [LPP (Sn 13.5 nm)](sources/lpp.md) | ✅ Implemented (🔶 CE defaults, étendue; 🧪 Gd/Tb power) | **Calibrated chain.** More. | [b.rs](b.rs) |
"""


def test_a_definition_is_read_without_its_markup_and_its_formula() -> None:
    assert glossary_titles(GLOSSARY) == {"pupil": "The lens’s aperture: a disc of radius NA/λ, see NA. It “passes” |f| below it."}


def test_a_row_says_its_grade_with_every_qualifier_then_its_verdict() -> None:
    assert matrix_titles(MATRIX) == {
        "Flare": "Simplified. Uniform zeroth-order fraction.",
        "LPP (Sn 13.5 nm)": "Implemented (Simplified: CE defaults, étendue; Theoretical: Gd/Tb power). Calibrated chain.",
    }


def test_only_whole_sentences_are_quoted() -> None:
    long = "A first sentence of some length. " + "The second one fits as well. " * 6 + "The last one does not fit any more, whatever it says."
    out = excerpt(long)
    assert len(out) <= TITLE_MAX and out.endswith("well."), out
    assert excerpt("x" * 300 + ". Next.") == "x" * 300 + ".", "the first sentence always"


def test_links_to_terms_and_to_rows_get_titles() -> None:
    glossary, matrix = glossary_titles(GLOSSARY), matrix_titles(MATRIX)
    html = ('<a href="../reference/glossary/#pupil">pupil</a> <a href="#pupil">here</a> <a href="../capability-matrix/#core-imaging">Flare</a> '
            '<a href="../capability-matrix/#light-sources"><code>LPP</code> (Sn 13.5&nbsp;nm)</a> <a href="../capability-matrix/#core-imaging">matrix</a>')
    out = apply(html, glossary, matrix)
    assert out.count("title=") == 3
    assert '<a href="../reference/glossary/#pupil" title="The lens’s aperture' in out and '<a href="#pupil">here</a>' in out
    assert '<a href="../capability-matrix/#cm-flare" title="Simplified. Uniform zeroth-order fraction.">Flare</a>' in out, "to the row, not to its section"
    assert '<a href="../capability-matrix/#cm-lpp-sn-13-5-nm" title="Implemented (Simplified: CE' in out
    assert '<a href="../capability-matrix/#core-imaging">matrix</a>' in out, "a link that names no row stays as it is"
    assert '<a href="#pupil" title="The lens’s' in apply(html, glossary, matrix, on_glossary=True)
    assert apply(out, glossary, matrix) == out


def test_links_elsewhere_are_left_alone() -> None:
    for link in ('<a href="https://example.org/reference/glossary/#pupil">x</a>', '<a href="../pipeline/#flare">Flare</a>',
                 '<a href="../reference/glossary/#nothing">x</a>', '<a href="../capability-matrix/#x" title="own">Flare</a>'):
        assert apply(link, glossary_titles(GLOSSARY), matrix_titles(MATRIX)) == link


def test_the_real_pages_are_covered() -> None:
    glossary = (DOCS / "reference" / "glossary.md").read_text(encoding="utf-8")
    entries = glossary_titles(glossary)
    assert len(entries) == glossary.count('| <a id="') and min(map(len, entries.values())) > 40
    matrix = (DOCS / "capability-matrix.md").read_text(encoding="utf-8")
    names = re.findall(r"^\| \[([^\]]+)\]\([^)]*\) \|", matrix, re.M)
    rows = matrix_titles(matrix)
    assert set(rows) == {plain(n) for n in names}, "every graded row"
    assert all(re.match(r"(?:Implemented|Simplified|Theoretical|Planned)(?: \([A-Z][^)]*\))?\. \S", t) for t in rows.values())
    assert not re.search("[✅🔶🧪🗺*`]", "".join(rows.values()))


def test_a_row_has_the_id_the_link_names() -> None:
    names = matrix_titles((DOCS / "capability-matrix.md").read_text(encoding="utf-8"))
    rows = "".join(f"<tr><td>{name}</td><td>✅ Implemented</td></tr>" for name in names)
    html = page_kit.kit_tables(f"<!-- huv-table: grid --><table><thead><tr><th>Capability</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table>", matrix=True)
    assert re.findall(r'<tr[^>]* id="([^"]+)"', html) == [f"cm-{slug(name)}" for name in names]
