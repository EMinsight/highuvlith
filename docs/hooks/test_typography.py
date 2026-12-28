"""Tests for typography.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

import typography

N = "\u00a0"
REFS = ('<h2 id="references">References<a class="headerlink" href="#references">¶</a></h2>\n<ol>\n'
        '<li>J. H. Bruning, "Optical lithography … 40 years and holding," <em>Proc. SPIE</em> <strong>6520</strong> (2007), '
        '<a href="https://doi.org/10.1117/12.720631">doi:10.1117/12.720631</a>.</li>\n<li>A. Kato, "Chronology."</li>\n</ol>')


def plain(html: str) -> str:
    """The text of the HTML with straight quotes and ordinary spaces: what the hook must not change."""
    text = re.sub(r"<[^>]*>", "", html).replace(N, " ")
    return re.sub("[“”]", '"', re.sub("[‘’]", "'", text))


@pytest.mark.parametrize(("given", "wanted"), [
    ('<p>He said "no" twice.</p>', "<p>He said “no” twice.</p>"),
    ("<p>ASML's tools, the lenses' mounts, it isn't</p>", "<p>ASML’s tools, the lenses’ mounts, it isn’t</p>"),
    ('<p>("Hyper-NA") and "<em>quoted</em>"</p>', '<p>(“<span class="huv-nb">Hyper-NA</span>”) and “<em>quoted</em>”</p>'),
    ("<p>a 'soft' layer in the '90s</p>", "<p>a ‘soft’ layer in the ’90s</p>"),
    ("<p>an &quot;escaped&quot; one</p>", "<p>an “escaped” one</p>"),
    ("<p>the \"<code>x = 'a'</code>\" call</p>", "<p>the “<code>x = 'a'</code>” call</p>"),
    ("<p>one\"</p><p>\"two</p>", "<p>one”</p><p>“two</p>"),
])
def test_quotes(given: str, wanted: str) -> None:
    assert typography.apply(given) == wanted


@pytest.mark.parametrize("html", [
    "<pre><code>print(\"it's 13.5 nm\")</code></pre>",
    '<p><code>"a" = 1 nm</code></p>',
    '<img alt="The &quot;first&quot; 13.5 nm mask, NA 0.33" src="a.svg">',
    '<p><span class="arithmatex">\\(k_1 = "0.25" nm\\)</span></p>',
    '<div class="arithmatex">\\[x = 1 nm\\]</div>',
    "<script>var a = \"b\";</script>",
    '<svg viewBox="0 0 1 1"><text>5 nm</text></svg>',
    "<!-- \"13.5 nm\" -->",
])
def test_code_formulas_and_attributes_are_left_alone(html: str) -> None:
    assert typography.apply(html) == html


@pytest.mark.parametrize(("given", "wanted"), [
    ("at 13.5 nm", f"at 13.5{N}nm"),
    ("at 13.5\nnm", f"at 13.5{N}nm"),
    ("a dose of 30 mJ/cm² and 16 %", f"a dose of 30{N}mJ/cm² and 16{N}%"),
    ("22 fA is 72 percent of it", f"22{N}fA is 72{N}percent of it"),
    ("12 × 6 inch masks at 6 degrees", f"12{N}×{N}6{N}inch masks at 6{N}degrees"),
    ("(6.5 ± 0.4) × 10⁻⁷ nm", f"(6.5{N}±{N}0.4){N}×{N}10⁻⁷{N}nm"),
    ("for $140 million", f"for $140{N}million"),
    ("71 µW in 10 hours, 4,500 times more", f"71{N}µW in 10{N}hours, 4,500{N}times more"),
    ("at NA 0.33, the 0.33 NA tool", f"at NA{N}0.33, the 0.33{N}NA tool"),
    ("peak 0.811, NILS 3.14", f"peak 0.811, NILS{N}3.14"),
    ("n = 1.7 + 0.03i, 0.99900 + 0.00183i", f"n{N}={N}1.7{N}+{N}0.03i, 0.99900{N}+{N}0.00183i"),
    ("η and (U − 1)^1.67", f"η and (U{N}−{N}1)^1.67"),
    ("the default √(2Dt τ) ≈ 15.5 nm", f"the default √(2Dt{N}τ){N}≈{N}15.5{N}nm"),
    ("a dose of 3 kJ cm⁻³, 143 W mm⁻² sr⁻¹", f"a dose of 3{N}kJ{N}cm⁻³, 143{N}W{N}mm⁻² sr⁻¹"),
    ("FWHM/(2√(2 ln 2))", f"FWHM/(2√(2{N}ln{N}2))"),
    ("the focus of Figure 3 (b, c)", f"the focus of Figure{N}3 (b,{N}c)"),
    ("a factor Gamma(k, 1/k)", f"a factor Gamma(k,{N}1/k)"),
    ("the near field (∝ 1/r³), WPH ∝ P/D", f"the near field (∝{N}1/r³), WPH{N}∝{N}P/D"),
    ("Use it at NA ≳ 0.7, when", f"Use it at NA{N}≳{N}0.7, when"),
    ("kernels per (z, λ₀) and σ ∈ [−2, 2]²", f"kernels per (z,{N}λ₀) and σ{N}∈{N}[−2,{N}2]²"),
    ("b in [0, 1], a radius in (0, 1] or (0, ±1) imaging", f"b in [0,{N}1], a radius in (0,{N}1] or (0,{N}±1) imaging"),
    ("give Δx₋²·Δk₊² = 0.321", f"give Δx₋²·Δk₊²{N}={N}0.321"),
    ("over |n| ≤ 7 at 5 µm", f'over <span class="huv-nb">|n|{N}≤{N}7</span> at 5{N}µm'),
    ("only about |cos 2θ| = 0.12 of", f'only about <span class="huv-nb">|cos{N}2θ|{N}={N}0.12</span> of'),
    ("partially coherent, ≲ 0.02 at", f"partially coherent, ≲{N}0.02 at"),
    ("0.14 λ/NA wide, 0.05 λ of tilt", f'0.14{N}<span class="huv-nb">λ/NA</span> wide, 0.05{N}λ of tilt'),
    ("a film of index n + ik", f"a film of index n{N}+{N}ik"),
    ("time of the front, s", f"time of the front,{N}s"),
    ("agrees to ≤ 1e-13 in the test", f'agrees to{N}≤{N}<span class="huv-nb">1e-13</span> in the test'),
    ("where k₁ ≈ 0.25 holds", f"where k₁{N}≈{N}0.25 holds"),
    ("until k₁ = 1/(2(1+σ)); then", f'until k₁{N}={N}<span class="huv-nb">1/(2(1+σ))</span>; then'),
    ("Chapter 3 of 7", f"Chapter{N}3 of 7"),
    ("Example 3 and stage 2", f"Example{N}3 and stage{N}2"),
    ("What it costs, part 1: focus", f"What it costs, part{N}1: focus"),
    ("60 pC bunches of 1 nC", f"60{N}pC bunches of 1{N}nC"),
    ("near 6.x nm, as of Sep 2026", f"near 6.x{N}nm, as of Sep{N}2026"),
    ("volume in 4Q 2025, ramp in 2H 2027, \"A7 eq\"", f"volume in 4Q{N}2025, ramp in 2H{N}2027, “A7{N}eq”"),
    ("announced 29 Dec 2022, 3 Marks", f"announced 29{N}Dec{N}2022, 3 Marks"),
    ("from 13 → 8 nm, not a → b", f"from 13{N}→{N}8{N}nm, not a{N}→ b"),
    ("on 18 October 2018", f"on 18{N}October 2018"),
    ("J. H. Bruning et al.", f"J.{N}H.{N}Bruning et{N}al."),
    ("one · two →", f"one{N}· two{N}→"),
    ("5 masks, 3 more, a 2 s wait", f"5 masks, 3 more, a 2{N}s wait"),
    ("photons per unit ln ω", f"photons per unit ln{N}ω"),
    ("S1 A. Kato, S12 C. Mack", f"S1 A.{N}Kato, S12 C.{N}Mack"),  # a label and an initial, not 1 ampere
])
def test_values_stay_on_one_line(given: str, wanted: str) -> None:
    assert typography.apply(f"<p>{given}</p>") == f"<p>{wanted}</p>"


def test_a_value_stays_together_across_tags() -> None:
    html = "<p>an <abbr title=\"Numerical aperture\">NA</abbr> of <strong>0.55</strong> nm</p>"
    assert typography.apply(html) == html.replace("</strong> nm", f"</strong>{N}nm")


def test_column_names_and_tooltips_are_set_like_text() -> None:
    cell = '<td class="huv-nb" data-label="Readiness (Sep 2026), &quot;as is&quot;">yes</td>'
    assert typography.apply(cell) == f'<td class="huv-nb" data-label="Readiness (Sep{N}2026), “as is”">yes</td>'
    link = '<a href="../glossary/#beuv" title="Light of 6.7 nm, &quot;beyond EUV&quot;.">BEUV</a>'
    assert typography.apply(link) == f'<a href="../glossary/#beuv" title="Light of 6.7{N}nm, “beyond EUV”.">BEUV</a>'


def test_a_long_equation_may_still_break() -> None:
    out = typography.apply("<p>S = 2.5 × 3.75 × 1.25 = 11.72 × 4.125 = 48.34 nm here</p>")
    assert f"48.34{N}nm" in out  # the unit never leaves its number …
    assert out.count(N) == 1  # … but the signs of so long a chain may


def test_a_sentence_does_not_end_in_a_line_of_one_number() -> None:
    long = "The pulse metadata is live and feeds the dose jitter; the coherence stays"
    assert typography.apply(f"<li>{long} 0.</li>") == f"<li>{long}{N}0.</li>"
    assert typography.apply(f"<li>{long} low.</li>") == f"<li>{long}{N}low.</li>"
    assert typography.apply(f"<li>{long} zero.</li>") == f"<li>{long} zero.</li>"
    assert typography.apply("<td>the coherence stays 0</td>") == "<td>the coherence stays 0</td>"  # a cell needs its breaks


def test_grade_marks_stay_with_their_word() -> None:
    badge = '<span class="huv-badge">🔶</span>'
    assert typography.apply(f"<td>({badge} parameters)</td>") == f'<td><span class="huv-nb">({badge}{N}parameters)</span></td>'
    assert typography.apply(f"<em>Model: imaging {badge} · mirrors {badge}.</em>") == \
        f'<em>Model: <span class="huv-nb">imaging{N}{badge}{N}·</span> <span class="huv-nb">mirrors{N}{badge}.</span></em>'
    assert typography.apply(f"<em>two-grating EUV-IL {badge}.</em>") == \
        f'<em>two-grating <span class="huv-nb"><span class="huv-nb">EUV-IL</span>{N}{badge}.</span></em>'
    assert typography.apply(f"<em>photolithography {badge}.</em>") == f'<em>photolithography{N}<span class="huv-nb">{badge}.</span></em>'


@pytest.mark.parametrize("token", ["28–30", "1796–1973", "g-line", "X-ray", "N-methylpyrrolidone", "bi-directional", "Tri-gate", "co-optimization", "half-pitch", "in-band", "Ne-like", "centre-λ", "λ-independent", "LPA-FEL", "ex-ANKA", "N|b|²", "hard-X-ray", "High-NA", "NSR-1505G", "FPA-1200NZ2C", "0.5-NA", "±10-order", "10,000-watt", "Sn⁸⁺–Sn¹⁴⁺", "0.1%BW", "3-D", "2-nm-node", "mask-3D", "mid-1980s", "b–e", "x–z", "1/√2", "±3/√N", "λ/NA", "1/φ", "λ/(NA(1+σ))"])
def test_tokens_that_would_break_after_a_dash_or_a_slash(token: str) -> None:
    assert f'<span class="huv-nb">{token}</span>' in typography.apply(f"<p>The {token} case</p>")


def test_a_quotient_that_holds_an_abbreviation_stays_whole() -> None:
    na = '<abbr title="Numerical aperture: n·sin θ">NA</abbr>'
    assert f'support (1{N}+{N}<span class="huv-nb">σ)·{na}/λ</span>, dense' in typography.apply(f"<td>support (1 + σ)·{na}/λ, dense</td>")
    assert f'at <span class="huv-nb">λ/{na}</span> wide' in typography.apply(f"<td>at λ/{na} wide</td>")
    assert f'is <span class="huv-nb">{na}/λ</span>' in typography.apply(f"<td>is {na}/λ</td>")
    assert "huv-nb" not in typography.apply("<td>λ/<em>NA</em> wide</td>"), "only abbreviations are crossed"


@pytest.mark.parametrize("text", ["see 10.1016/0167-9317(89)90008-7 now", "a well-known self-aligned step", "a non-chemically-amplified resist", "source–mask", "a TCC/SOCS image and/or a mask"])
def test_other_dashes_and_slashes_may_break(text: str) -> None:
    assert "huv-nb" not in typography.apply(f"<p>{text}</p>")


def test_references_get_ids_and_citations_link_to_them() -> None:
    out = typography.apply(f"<p>It did not [1], as both say [1, 2].</p>{REFS}")
    assert '<ol class="huv-refs">' in out and '<li id="ref-1">' in out and '<li id="ref-2">' in out
    title = f'title="J.{N}H.{N}Bruning, “Optical lithography … 40{N}years and holding,” Proc. SPIE 6520 (2007)"'
    assert f'not{N}<a class="huv-cite" href="#ref-1" {title}>[1]</a>, as both' in out
    assert f'say{N}<span class="huv-cite">[<a href="#ref-1"' in out and f'title="A.{N}Kato, “Chronology.”">2</a>]</span>.' in out


@pytest.mark.parametrize("text", ["the [110] direction", "values in [0, 1]", "a kernel [1, 2, 1]", "[4](#x)"])
def test_brackets_that_are_not_citations(text: str) -> None:
    assert "huv-cite" not in typography.apply(f"<p>{text}</p>{REFS}")


@pytest.mark.parametrize("link", ['<a href="#references">[1]</a>', '<a href="x">table [1, 2] here</a>', '<a href="x"><em>S1</em></a>'])
def test_a_citation_inside_a_link_gets_no_link_of_its_own(link: str) -> None:
    sources = "<h2>Sources</h2><ul><li><strong>S1</strong> Kato</li></ul>"
    for refs in (REFS, sources):
        assert f"<p>as {link} says</p>" in typography.apply(f"<p>as {link} says</p>{refs}").replace(N, " ")


@pytest.mark.parametrize(("before", "doi", "after"), [
    ("(2019), ", "10.1088/1361-6595/ab3302", "."),
    ("(1986), ", "10.1016/0167-9317(86)90004-3", "."),
    ("(Nature Physics 2026, ", "10.1038/s41567-026-03506-x", ")."),
    ("(2026), ", "10.1103/z2d3-bhyt", ": the first"),
    ("", "10.18429/JACoW-IPAC2016-TUXB01", ""),
])
def test_a_plain_doi_becomes_a_link(before: str, doi: str, after: str) -> None:
    link = f'<a href="https://doi.org/{doi}">doi:{doi}</a>'
    assert typography.apply(f"<p>{before}doi:{doi}{after}</p>") == f"<p>{before}{link}{after}</p>"
    assert f'<li id="ref-1">{before}{link}{after}</li>' in typography.apply(f"<h2>References</h2><ol><li>{before}doi:{doi}{after}</li></ol>")


@pytest.mark.parametrize("html", ['<a href="https://doi.org/10.1117/12.720631">doi:10.1117/12.720631</a>', "<code>doi:10.1117/12.720631</code>"])
def test_a_doi_in_a_link_or_in_code_is_left_alone(html: str) -> None:
    assert typography.apply(f"<p>{html}</p>") == f"<p>{html}</p>"


def test_no_reference_list_no_citation() -> None:
    assert typography.apply("<p>so [1]</p>") == "<p>so [1]</p>"


def test_a_split_reference_list_counts_on() -> None:
    html = ('<p>first [2], second [3]</p><h2 id="r">References</h2><p><strong>One</strong></p><ol><li>a</li><li>b</li></ol>'
            "<p><strong>Two</strong></p><ol><li>c</li></ol><h2>Next</h2><ol><li>not a reference</li></ol>")
    out = typography.apply(html)
    assert '<p class="huv-refs__group"><strong>Two</strong></p><ol class="huv-refs" start="3"><li id="ref-3">c</li></ol>' in out
    assert 'href="#ref-3"' in out
    assert out.endswith("<ol><li>not a reference</li></ol>")


def test_a_long_citation_may_start_a_line() -> None:
    refs = "<h2>References</h2><ol>" + "".join(f"<li>entry {n}</li>" for n in range(1, 14)) + "</ol>"
    out = typography.apply(f"<p>single source [10, 11, 13]; at FLASH [8]</p>{refs}")
    assert 'single source <span class="huv-cite">[' in out
    assert f'FLASH{N}<a class="huv-cite"' in out


def test_labelled_sources() -> None:
    html = ("<table><tr><td>1984</td><td>S1, S2</td></tr></table><p>the S3 fab</p><h2>Sources</h2>"
            "<ul><li><strong>S1</strong> <a href=\"x\">Kato</a></li><li><strong>S2</strong> <a href=\"y\">Mack</a></li></ul>")
    out = typography.apply(html)
    assert '<li id="ref-s1"><strong>S1</strong> <a href="x">Kato</a></li>' in out
    assert '<td><a class="huv-cite" href="#ref-s1" title="Kato">S1</a>, <a class="huv-cite" href="#ref-s2" title="Mack">S2</a></td>' in out
    assert "the S3 fab" in out


def test_abbreviations_are_marked_once_per_section() -> None:
    na = '<abbr title="Numerical aperture">NA</abbr>'
    html = f'<p>{na} and {na}</p><h2>Two</h2><p>{na}, <a href="x">{na}</a>, {na}</p>'
    assert typography.apply(html) == f'<p>{na} and NA</p><h2>Two</h2><p>{na}, <a href="x">NA</a>, NA</p>'
    bold = f'<blockquote><p class="huv-note__title">High-{na}</p><p><strong>{na} first.</strong> {na}</p></blockquote>'
    assert typography.apply(bold) == f'<blockquote><p class="huv-note__title"><span class="huv-nb">High-NA</span></p><p><strong>NA first.</strong> {na}</p></blockquote>'


def test_headings_and_the_standfirst_do_not_use_up_the_first_mark() -> None:
    na = '<abbr title="Numerical aperture">NA</abbr>'
    html = f'<p class="huv-lead">{na}</p><h3>{na}</h3><p>{na}</p>'
    assert typography.apply(html) == html


CHIP = '<span class="huv-chip huv-chip--planned"><span class="huv-chip__glyph" aria-hidden="true">🗺️</span>Planned</span>'
MARK = '<span class="huv-badge huv-badge--theoretical" title="Theoretical" role="img" aria-label="Theoretical">🧪</span>'
FORMULA = r'<span class="arithmatex">\(P \approx 7.8\)</span>'


@pytest.mark.parametrize(("given", "held"), [
    (f"<p>the model is {CHIP}.</p>", f"{CHIP}."),
    (f"<p>the model ({MARK}, scalar)</p>", f"({MARK},"),
    (f"<td>{MARK}&nbsp;<code>ssmb</code>: derived</td>", f"{MARK}{N}<code>ssmb</code>"),
    (f'<td>{MARK}&nbsp;<a href="x">derived rows</a></td>', f"{MARK}{N}"),
    (f"<p>{FORMULA} MW of beam</p>", f"{FORMULA} MW"),
    (f"<p>since {FORMULA}, half</p>", f"{FORMULA},"),
    (f"<p>an {FORMULA}-photon resist</p>", f"{FORMULA}-"),
])
def test_boxes_hold_their_punctuation(given: str, held: str) -> None:
    assert f'<span class="huv-nb">{held}</span>' in typography.apply(given)


@pytest.mark.parametrize("html", [f"<td>{CHIP}</td>", f"<p>{CHIP} (scalar)</p>", f"<p>with {FORMULA} at full energy</p>"])
def test_boxes_with_room_beside_them(html: str) -> None:
    assert typography.apply(html) == html


def test_the_text_is_otherwise_unchanged() -> None:
    html = (f'<h1>A 13.5 nm "detour"</h1><p>From <em>1997–2004</em> the NA was 0.33 [1]; <a href="x">ASML\'s</a> k₁ ≈ 0.25.</p>'
            f"<ul><li>28–30 nm</li></ul>{REFS}")
    assert plain(typography.apply(html)) == plain(html)


def test_toc_titles() -> None:
    child = SimpleNamespace(title="ASML&#39;s &quot;plan&quot;", children=[])
    top = SimpleNamespace(title="Moore's law", children=[child])
    page = SimpleNamespace(toc=[top])
    typography.on_page_content("", page, None, None)
    assert (top.title, child.title) == ("Moore’s law", "ASML’s “plan”")
