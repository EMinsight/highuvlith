"""Tests for the MkDocs hook docs/hooks/formulas.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

import html
import re

import pytest

from formulas import ROOM, form_width, formula_height, line_width, narrow_form, on_page_content

COMPTON = (
    r"\lambda_X = \lambda_L\,\frac{1 + a_0^2/2 + \gamma^2\theta^2}{4\gamma^2}, \qquad "
    r"\gamma = \sqrt{\frac{\lambda_L\,(1 + a_0^2/2)}{4\,\lambda_X}} = 4.378,\ \ E_\text{kin} = 1.726\ \text{MeV}"
)


def rows(tex: str | None) -> list[str]:
    """The rows of a narrow form, without the gaps between them."""
    assert tex is not None
    body = re.fullmatch(r"\\begin\{aligned\} (.*) \\end\{aligned\}", tex)
    assert body
    return re.split(r" \\\\\[[\d.]+em\] ", body.group(1))


@pytest.mark.parametrize("tex, width, height", [  # in em, measured in the browser
    (r"I(x_\mathrm{edge}; z) = E_\mathrm{th} / d .", 9.4, 1.35),
    (r"n_c = \frac{\varepsilon_0 m_e \omega_L^2}{e^2} = \frac{1.115 \times 10^{21}}{\lambda_L^2}\ \mathrm{cm^{-3}}", 16.6, 3.15),
    (r"\begin{aligned} P_{2\pi} &= P_\mathrm{drive}\,\mathrm{CE}, \\ P_\mathrm{IF} &= P_{2\pi}\,f, \\ E &= \frac{P}{f} \end{aligned}", 8.3, 5.76),
    (COMPTON, 35.0, 3.0),
])  # fmt: skip
def test_the_size_of_a_formula_is_near_its_set_size(tex: str, width: float, height: float) -> None:
    assert abs(formula_height(tex) - height) < 0.6
    assert abs(form_width(tex) / width - 1) < 0.12


def test_a_formula_that_fits_a_phone_has_one_form() -> None:
    assert narrow_form(r"z_T = \frac{2p^2}{\lambda}, \qquad f = \frac{1}{p}") is None
    assert narrow_form(r"\begin{aligned} a &= b, \\ c &= d \end{aligned}") is None


def test_every_part_gets_a_line_of_its_own() -> None:
    lines = rows(narrow_form(COMPTON))
    assert [line.split(" & ")[0] for line in lines] == [r"\lambda_X", r"\gamma", r"E_\text{kin}"]
    assert all(line.split(" & ")[1].startswith("=") for line in lines), "aligned at their relations"
    assert all(line_width(line) <= ROOM for line in lines)


def test_the_rows_and_gaps_of_an_aligned_formula_are_kept() -> None:
    tex = r"\begin{aligned} n &= 1 - \delta + i\beta, &\qquad n_q &= \frac{\rho N_A x_q}{\sum_p x_p A_p},\\[.9em] \delta &= \frac{r_e\lambda^2}{2\pi}\sum_q n_q f_{1,q}(E) \end{aligned}"
    narrow = narrow_form(tex)
    assert [line.split(" & ")[0] for line in rows(narrow)] == ["n", "n_q", r"\delta"]
    assert r"\\[.9em] \delta" in str(narrow)


def test_a_long_part_breaks_before_a_relation_then_before_a_plus() -> None:
    chain = r"z = \frac{\lambda}{1 - \sqrt{1 - \lambda^2/p^2}} = \frac{p^2}{\lambda}\left(1 + \sqrt{1 - \lambda^2/p^2}\right) = \frac{2p^2}{\lambda}"
    assert [line.split("& ")[1][0] for line in rows(narrow_form(chain))] == ["="] * len(rows(narrow_form(chain)))
    total = r"I(x) = \sum_n |c_n|^2 + 2\,\mathrm{Re}\sum_{n>0} c_n c_{-n}^* e^{4\pi i n x/p} + |a_{n}|^2 e^{-x}"
    assert rows(narrow_form(total))[1].startswith(r"& \quad {}+")


def test_a_product_that_breaks_shows_its_sign_and_a_number_stays_whole() -> None:
    product = r"\eta_q = \eta_\text{gas}(800\ \text{nm})\,\left(\frac{\lambda_L}{800\ \text{nm}}\right)^{-5.5} \frac{E_q}{E_\text{max}} f(E_q)"
    assert r"& \quad {}\times \left(" in str(narrow_form(product))
    number = r"U_p\,[\mathrm{eV}] = 9.33\times10^{-14}\; I\,[\mathrm{W/cm^2}]\; \lambda^2\,[\mathrm{\mu m^2}]\ \text{and more}"
    assert r"9.33\times10^{-14}" in str(narrow_form(number))


def test_a_label_stands_before_all_of_its_lines() -> None:
    tex = r"\begin{aligned} \text{binary:}\quad & c_0 = 1 - \frac{w}{p}, & c_m &= -\frac{w}{p}\,\mathrm{sinc}\frac{\pi m w}{p} \end{aligned}"
    assert [line.split("& ")[0].strip() for line in rows(narrow_form(tex))] == [r"\text{binary:}", ""]


def test_an_index_and_brackets_hold_together() -> None:
    tex = r"\Delta x_- = \Delta(x_e - x_\gamma), \qquad \Delta k_+ = \Delta(k_e + k_\gamma), \qquad f(a, b) = 1"
    assert [line.split(" & ")[0] for line in rows(narrow_form(tex))] == [r"\Delta x_-", r"\Delta k_+", "f(a, b)"]


def test_the_hook_writes_the_sizes_and_the_second_form() -> None:
    page = '<div class="arithmatex">\\[\na = b\n\\]</div><p><span class="arithmatex">\\(a\\)</span></p>'
    out = on_page_content(page, None, None, None)  # type: ignore[arg-type]
    assert out == page.replace('<div class="arithmatex">', '<div class="arithmatex" style="--huv-formula:1.3em">')
    out = on_page_content(f'<div class="arithmatex">\\[{html.escape(COMPTON)}\\]</div>', None, None, None)  # type: ignore[arg-type]
    form = re.search(r'--huv-formula-narrow:([\d.]+)em" data-huv-narrow="([^"]*)"', out)
    assert form and float(form.group(1)) > 7
    assert html.unescape(form.group(2)) == narrow_form(COMPTON)
