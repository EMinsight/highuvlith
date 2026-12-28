"""Tests for search_text.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from search_text import MATH, on_post_build, passages, readable, tex_to_text

DOCS = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tex, text", [
    (r"\mathrm{NA} = n \sin\theta_{\max}", "NA = n sin θ_max"),
    (r"k_1", "k₁"),
    (r"R = k_1\,\frac{\lambda}{\mathrm{NA}}", "R = k₁ λ/NA"),
    (r"\frac{\lambda}{2\,\mathrm{NA}}", "λ/(2 NA)"),
    (r"\frac{q (1 - q)}{q + \mu_a}", "(q (1 - q))/(q + μₐ)"),
    (r"a = \sqrt{T}e^{i\phi}", "a = √T e^(iφ)"),
    (r"\sqrt{2D_h t}", "√(2D_h t)"),
    (r"10^{-9}", "10⁻⁹"),
    (r"\lambda^2\,[\mathrm{\mu m^2}]", "λ² [μm²]"),
    (r"\hat{x}\cdot\bar n", "x\u0302·n\u0304"),
    (r"\left\langle e^{-t}\right\rangle", "⟨e^(-t)⟩"),
    (r"\lvert\cos 2\theta\rvert", "|cos 2θ|"),
    (r"\begin{aligned} a &amp;= b \\ c &amp;= d \end{aligned}", "a = b; c = d"),
    (r"\unknowncommand x", "unknowncommand x"),
])
def test_formulas_read_as_text(tex: str, text: str) -> None:
    assert tex_to_text(tex) == text


def test_entities_survive_so_the_index_stays_valid_html() -> None:
    assert readable(r"<p>index \(n &gt; 1\) and \[0 &lt; x\]</p>") == "<p>index n &gt; 1 and 0 &lt; x</p>"


def test_grade_markers_become_words_once() -> None:
    assert readable("✅ Implemented · 🔶 Simplified") == "Implemented · Simplified"
    assert readable("Immersion lithography ✅ fills; etch is 🗺️ Planned") == "Immersion lithography (implemented) fills; etch is Planned"


def test_every_formula_of_the_pages_converts_without_leftovers() -> None:
    pages = [p for p in DOCS.rglob("*.md") if "includes" not in p.parts]
    seen = 0
    for page in pages:
        text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
        for tex in re.findall(r"(?<![\\$`])\$(?!\$)([^$\n`]+?)\$(?![\d$])", text):
            out = tex_to_text(tex.replace("<", "&lt;"))
            assert out and not re.search(r"\\[a-zA-Z]|[{}](?<!\{)(?<!\})", out), (page.name, tex, out)
            seen += 1
    assert seen > 300, "the pages carry several hundred inline formulas"


def test_low_digits_are_indexed_as_people_type_them() -> None:
    assert readable("k₁ λ/NA at F₂, CO<sub>2</sub> and (AlF)₃") == "k1 λ/NA at F2, CO2 and (AlF)3"
    assert readable("n<sub>ph</sub> · 10⁻² · x²") == "n<sub>ph</sub> · 10⁻² · x²", "other marks stay"


def test_a_section_is_indexed_in_passages() -> None:
    first = "A pellicle is a thin membrane stretched above the mask so that particles land out of focus instead of printing."
    second = "For EUV it must be only tens of nanometres thick, <code>x = 1. Y</code> and survive the heat."
    code = "<pre><code>import a\nb = 1\n\nc = 2\nprint(b)</code></pre>"
    out = passages(f"<p>{first} {second}</p> NA 0.33 <ul><li>one point</li><li>two</li></ul>{code}")
    assert out == (f"<p>{first}</p><p>{second}</p><p>NA 0.33</p><p>one point</p><p>two</p>"
                   "<pre><code>import a\nb = 1\nc = 2</code></pre><pre><code>print(b)</code></pre>")
    assert passages("") == ""


def test_long_sentences_break_at_a_comma_and_no_word_is_lost() -> None:
    text = "word " * 36 + "and so on, " + "more " * 60 + "end."
    out = passages(f"<p>{text}</p>")
    assert re.sub(r"</?p>", " ", out).split() == text.split()
    assert out.startswith("<p>" + "word " * 36 + "and so on,</p><p>more") and max(map(len, out.split("</p>"))) < 260


def test_index_file_is_rewritten_in_place(tmp_path: Path) -> None:
    (tmp_path / "search").mkdir()
    path = tmp_path / "search" / "search_index.json"
    path.write_text(json.dumps({"config": {"lang": ["en"]}, "docs": [{"location": "a/", "title": r"\(k_1\)", "text": r"<p>\(\lambda\) ✅</p>"}]}))
    on_post_build({"site_dir": str(tmp_path)})
    index = json.loads(path.read_text(encoding="utf-8"))
    assert index["docs"] == [{"location": "a/", "title": "k1", "text": "<p>λ (implemented)</p>"}]
    assert index["config"] == {"lang": ["en"]} and not MATH.search(path.read_text(encoding="utf-8"))
    on_post_build({"site_dir": str(tmp_path / "nowhere")})  # a build without search: nothing to do
