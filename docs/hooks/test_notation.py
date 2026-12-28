"""Tests for notation.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

import pytest

from notation import set_notation


@pytest.mark.parametrize("text, html", [
    ("the energy E_c, then", "the energy E<sub>c</sub>, then"),
    ("(I_max − I_min)/(I_max + I_min)", "(I<sub>max</sub> − I<sub>min</sub>)/(I<sub>max</sub> + I<sub>min</sub>)"),
    ("E/E_c and 2U_p and 1/(2Δr_N)", "E/E<sub>c</sub> and 2U<sub>p</sub> and 1/(2Δr<sub>N</sub>)"),
    ("ω_β = ω_p/√(2γ)", "ω<sub>β</sub> = ω<sub>p</sub>/√(2γ)"),
    ("P_IF = P_drive · CE · f_étendue", "P<sub>IF</sub> = P<sub>drive</sub> · CE · f<sub>étendue</sub>"),
    ("L_sat,3D ≈ 11 m, F_n(K)", "L<sub>sat,3D</sub> ≈ 11 m, F<sub>n</sub>(K)"),
    ("N_e²|b|²", "N<sub>e</sub>²|b|²"),
    ("η₂π→IF = 0.194", "η<sub>2π→IF</sub> = 0.194"),
    ('η₂π→<abbr title="Intermediate focus">IF</abbr> lumps', "η<sub>2π→IF</sub> lumps"),
    ("ends with E_c.", "ends with E<sub>c</sub>."),
    ("I^N of an image", "I<sup>N</sup> of an image"),
    ("(U − 1)^1.67 and λ^−5.5", "(U − 1)<sup>1.67</sup> and λ<sup>−5.5</sup>"),
    ("e^(−t/τ) and e^{iNφ}", "e<sup>−t/τ</sup> and e<sup>iNφ</sup>"),
    ("e^(−ik_z·z)", "e<sup>−ik<sub>z</sub>·z</sup>"),
    ("e^(2·Im(k_z,s)·Δz)", "e<sup>2·Im(k<sub>z,s</sub>)·Δz</sup>"),
    ("(cos θ_obj/cos θ_img)^½", "(cos θ<sub>obj</sub>/cos θ<sub>img</sub>)<sup>½</sup>"),
    ("(3/2)γ³ħω_β²r_β/c", "(3/2)γ³ħω<sub>β</sub>²r<sub>β</sub>/c"),
])
def test_quantities_are_set_as_type(text: str, html: str) -> None:
    assert set_notation(f"<p>{text}</p>") == f"<p>{html}</p>"


@pytest.mark.parametrize("text", [
    "litho_tools.csv", "snake_case", "make_node_figures.py", "tests/imaging_optics_presets.rs", "examples/sim_lpp_sn.toml",
    "SPARC_LAB", "att_psm", "VUV_resist", "source_models/mod.rs", "x_nm_rad", "a ^ b", "plain words",
])
def test_names_stay_as_they_are(text: str) -> None:
    assert set_notation(f"<p>{text}</p>") == f"<p>{text}</p>"


def test_code_formulas_and_attributes_are_untouched() -> None:
    html = (
        '<p title="E_c"><code>E_c</code> <span class="arithmatex">\\(E_c^2\\)</span></p>'
        '<pre><code>I_max = x^2</code></pre><svg><text>E_c</text></svg><img alt="E_c">'
    )
    assert set_notation(html) == html


def test_the_labels_of_a_diagram_are_set_and_its_names_are_not() -> None:
    diagram = '<pre class="mermaid"><code>flowchart LR\n    A_1["field E_c&lt;br/&gt;at λ_n"] -. "ε_x" .-&gt; B_2</code></pre>'
    out = set_notation(diagram)
    assert 'A_1["field E&lt;sub&gt;c&lt;/sub&gt;&lt;br/&gt;at λ&lt;sub&gt;n&lt;/sub&gt;"] -. "ε&lt;sub&gt;x&lt;/sub&gt;" .-&gt; B_2</code>' in out
    assert set_notation(out) == out


def test_text_after_a_skipped_element_is_set_again() -> None:
    assert set_notation("<p><code>a_b</code> gives E_c</p>") == "<p><code>a_b</code> gives E<sub>c</sub></p>"


def test_setting_twice_changes_nothing() -> None:
    once = set_notation("<p>e^(−t/τ) at E_c</p>")
    assert set_notation(once) == once
