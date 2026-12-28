"""Tests for page_kit.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

import importlib.util
import re
import struct
import sys
import zlib
from pathlib import Path

import pytest

import page_kit
from page_kit import (
    apply,
    asset_path,
    code_breaks,
    css_size,
    export_scale,
    image_size,
    kit_elsewhere,
    kit_graded,
    kit_images,
    kit_index,
    kit_labelled,
    kit_lead,
    kit_legend,
    kit_motion,
    kit_notes,
    kit_paragraphs,
    kit_paths,
    kit_row_names,
    kit_rungs,
    kit_shortcuts,
    kit_status,
    kit_strips,
    kit_tables,
    kit_tasks,
    kit_zoom,
    relative_url,
    resolve_path,
    resolve_srcset,
    split_lead,
    still_url,
    trailer_role,
)

ROOT = Path(__file__).resolve().parents[2]

TABLE = (
    "<table>\n<thead>\n<tr>\n<th>Process</th>\n<th>Volume production</th>\n</tr>\n</thead>\n"
    "<tbody>\n<tr>\n<td>Intel 90 nm</td>\n<td>2004</td>\n</tr>\n<tr>\n<td>TSMC 28 nm</td>\n<td>2011</td>\n</tr>\n</tbody>\n</table>"
)


# --- tables ------------------------------------------------------------------------------------


def test_table_hint_adds_class_and_material_wrapper() -> None:
    out = kit_tables("<!-- huv-table: compact -->\n" + TABLE)
    assert out.startswith('<div class="md-typeset__scrollwrap"><div class="md-typeset__table"><table class="huv-compact">')
    assert out.endswith("</table></div></div>")
    assert "huv-table" not in out  # the hint comment is consumed


def test_stack_cells_get_data_label_from_the_header() -> None:
    out = kit_tables("<!-- huv-table: stack -->\n\n" + TABLE)
    assert '<td data-label="Process" role="cell">Intel 90 nm</td>' in out
    assert '<td data-label="Volume production" role="cell">2011</td>' in out
    assert out.count("data-label=") == 4


def test_stack_label_keeps_a_space_after_a_chip_glyph() -> None:
    chip = ('<span class="huv-chip huv-chip--implemented"><span class="huv-chip__glyph" aria-hidden="true">✅</span>'
            "Implemented</span> · 44")
    table = f"<table><thead><tr><th>{chip}</th></tr></thead><tbody><tr><td>Computed by code</td></tr></tbody></table>"
    out = kit_tables("<!-- huv-table: stack -->\n" + table)
    assert '<td data-label="✅ Implemented · 44" role="cell">Computed by code</td>' in out


def test_key_table_is_labelled_and_hint_inside_paragraph_is_accepted() -> None:
    out = kit_tables("<p><!-- huv-table: key --></p>\n" + TABLE)
    assert 'class="huv-key"' in out
    assert '<td data-label="Process">' in out
    assert "<p></p>" not in out


def test_unknown_kind_and_plain_tables_are_untouched() -> None:
    assert kit_tables("<!-- huv-table: fancy -->\n" + TABLE) == "<!-- huv-table: fancy -->\n" + TABLE
    assert kit_tables(TABLE) == TABLE


def test_grid_rows_get_grade_from_the_status_cell() -> None:
    table = (
        "<!-- huv-table: grid -->\n<table>\n<thead><tr><th>Capability</th><th>Status</th><th>Code</th></tr></thead>\n"
        '<tbody><tr><td><a href="pipeline/">Hopkins imaging (factorized TCC/SOCS)</a></td>'
        '<td><span class="huv-badge">✅</span></td><td><code>aerial.rs</code></td></tr>\n'
        "<tr><td>Process window / ED analysis</td><td>🔶 (✅ lines)</td><td>x</td></tr>\n"
        "<tr><td>Planned thing</td><td>🗺️</td><td>y</td></tr>\n"
        "<tr><td>No grade</td><td>—</td><td>z</td></tr></tbody></table>"
    )
    out = kit_tables(table, matrix=True)
    assert '<tr class="huv-row--implemented" data-huv-grade="implemented" id="cm-hopkins-imaging-factorized-tcc-socs" role="row">' in out
    assert '<tr class="huv-row--simplified" data-huv-grade="simplified" id="cm-process-window-ed-analysis" role="row">' in out
    assert '<tr class="huv-row--planned" data-huv-grade="planned" id="cm-planned-thing" role="row">' in out
    assert '<tr role="row"><td data-label="Capability" role="cell">No grade</td>' in out
    assert ('Hopkins imaging (factorized TCC/SOCS)</a><a class="headerlink" href="#cm-hopkins-imaging-factorized-tcc-socs" '
            'title="Link to this row" aria-label="Link to Hopkins imaging (factorized TCC/SOCS)"></a></td>') in out
    assert '<td data-label="Code" role="cell"><code>aerial.rs</code></td>' in out  # grid tables stack on phones too
    elsewhere = kit_tables(table, matrix=False)
    assert 'data-huv-grade="implemented"' in elsewhere and "id=\"cm-" not in elsewhere


def test_stack_and_grid_tables_carry_explicit_aria_roles() -> None:
    # the phone card layout sets display:block on table parts, which drops native table semantics in some browsers
    out = kit_tables("<!-- huv-table: stack -->\n" + TABLE)
    assert '<table class="huv-stack" role="table">' in out
    assert out.count('role="rowgroup"') == 2 and out.count('role="row"') == 3 and out.count('role="cell"') == 4
    assert '<th role="columnheader">Process</th>' in out
    rowhead = kit_tables("<!-- huv-table: grid -->\n<table><thead><tr><th>A</th></tr></thead><tbody><tr><th>x</th><td role=\"cell\">1</td></tr></tbody></table>")
    assert '<th role="rowheader">x</th>' in rowhead and rowhead.count('role="cell"') == 1  # an existing role is kept
    for kind in ("key", "compact"):  # these stay tables at every width
        assert "role=" not in kit_tables(f"<!-- huv-table: {kind} -->\n" + TABLE)


def test_animated_figures_get_a_pause_button_before_the_caption() -> None:
    fig = ('<figure><a class="glightbox" href="x-anim-light.svg"><img class="huv-anim" src="x-anim-light.svg#gh-light-mode-only" alt="a"></a>'
           "<figcaption>Cap</figcaption></figure>")
    out = kit_motion(fig + "<figure><img src=\"still-light.svg\" alt=\"b\"><figcaption>Still</figcaption></figure>")
    assert out.count('<button class="huv-motion" type="button" aria-pressed="false">Pause animations</button>') == 1
    assert '</a><button class="huv-motion"' in out and "</button><figcaption>Cap" in out
    assert kit_motion(out) == out  # idempotent
    bare = kit_motion('<figure><img class="x huv-anim" src="y-anim-dark.svg" alt="y"></figure>')
    assert bare.endswith('Pause animations</button></figure>')
    # through apply(): kit_images adds the class from the -anim- file name, then the button follows
    assert 'class="huv-motion"' in apply('<figure><img src="../a/z-anim-light.svg#gh-light-mode-only" alt="z"><figcaption>c</figcaption></figure>')


def test_an_animated_png_opens_larger_from_a_link_round_its_picture() -> None:
    def variant(scheme: str) -> str:
        return (f'<picture><source media="(prefers-reduced-motion: reduce)" srcset="x-still-{scheme}.png">'
                f'<img class="huv-no-zoom huv-anim" src="x-anim-{scheme}.png#gh-{scheme}-mode-only" alt="a" data-huv-still="x-still-{scheme}.png"></picture>')

    out = apply(f"<figure>{variant('light')}{variant('dark')}<figcaption>c</figcaption></figure>")
    for scheme in ("light", "dark"):  # each scheme in its own gallery, the source for reduced motion still beside its image
        assert (f'<a class="glightbox" data-type="image" data-width="auto" data-height="auto" '
                f'href="x-anim-{scheme}.png#gh-{scheme}-mode-only" data-gallery="{scheme}"><picture><source') in out
    assert out.count("</picture></a>") == 2 and "</a><button" in out
    assert kit_zoom(out) == out  # idempotent
    # a drawing with a version of its own for phones stays as it is, animated or not
    narrow = '<picture><source media="(max-width: 600px)" srcset="n.svg"><img class="huv-no-zoom huv-anim" src="x-anim-dark.svg#gh-dark-mode-only" alt="a"></picture>'
    assert kit_zoom(narrow) == narrow


def test_task_list_checkboxes_are_named_by_their_state() -> None:
    li = '<li class="task-list-item"><label class="task-list-control"><input type="checkbox" disabled=""><span class="task-list-indicator"></span></label> todo</li>'
    done = li.replace('disabled=""', 'disabled="" checked=""')
    assert '<input type="checkbox" disabled="" aria-label="Not done">' in kit_tasks(li)
    assert '<input type="checkbox" disabled="" checked="" aria-label="Done">' in kit_tasks(done)
    assert kit_tasks(kit_tasks(li)) == kit_tasks(li)


def test_shortcut_switch_replaces_its_comment() -> None:
    for src in ("<!-- huv-shortcuts -->", "<p><!-- huv-shortcuts --></p>"):
        out = kit_shortcuts(f"<p>a</p>\n{src}\n<p>b</p>")
        assert '<p><button class="huv-shortcuts" type="button" aria-pressed="true">Single-key shortcuts<span aria-hidden="true">: on</span></button></p>' in out
        assert "huv-shortcuts -->" not in out and "<p><p>" not in out
    assert kit_shortcuts("<p>no switch</p>") == "<p>no switch</p>"


def test_grid_duplicate_row_names_get_distinct_ids() -> None:
    table = (
        "<!-- huv-table: grid -->\n<table><thead><tr><th>A</th><th>B</th></tr></thead>"
        "<tbody><tr><td>Same</td><td>✅</td></tr><tr><td>Same</td><td>🧪</td></tr></tbody></table>"
    )
    out = kit_tables(table, matrix=True)
    assert 'id="cm-same"' in out and 'id="cm-same-2"' in out


# --- Physics-Strip eyebrows --------------------------------------------------------------------

STRIP = (
    '<div class="huv-physics">\n'
    '<figure><img src="a.svg"><figcaption><strong>Mechanism.</strong> Poles and orders. <em>Schematic, not to scale.</em></figcaption></figure>\n'
    '<figure><a class="glightbox" href="b.png"><img src="b.png"></a>'
    "<figcaption><strong>How one image is built.</strong> 65 nm lines. <em>Model: Hopkins imaging ✅.</em></figcaption></figure>\n"
    '<div class="md-typeset__scrollwrap"><div class="md-typeset__table"><table><tr><td>x</td></tr></table></div></div>\n'
    "<p><strong>Same thing elsewhere:</strong> Python</p>\n</div>\n"
    "<figure><figcaption><strong>Outside the strip.</strong> Untouched.</figcaption></figure>"
)


def test_strip_captions_get_eyebrows_by_position() -> None:
    out = kit_strips(STRIP)
    # a literal "Mechanism." lead is replaced by the eyebrow (never shown twice); the detail text follows
    assert '<figcaption><span class="huv-eyebrow">Mechanism</span>Poles and orders. <em>' in out
    # a sentence lead keeps its bold and case; the second figure is "In the engine"
    assert '<figcaption><span class="huv-eyebrow">In the engine</span><strong>How one image is built.</strong> 65 nm' in out
    # the nested scroll-wrapper divs do not end the strip early; figures outside it are untouched
    assert "<figcaption><strong>Outside the strip.</strong> Untouched.</figcaption>" in out
    assert out.count("huv-eyebrow") == 2
    assert kit_strips(out) == out  # idempotent


def test_single_strip_and_colon_lead() -> None:
    html = (
        '<div class="huv-physics" markdown="1"><figure><figcaption>'
        "<strong>Your first image: the numbers above, drawn.</strong> 65 nm. <em>Model: X ✅.</em></figcaption></figure></div>"
    )
    out = kit_strips(html)
    assert '<span class="huv-eyebrow">In the engine</span><strong>Your first image: the numbers above, drawn.</strong> 65 nm.' in out
    colon = '<div class="huv-physics"><figure><figcaption><strong>In the engine: four pupils at one unit.</strong> Detail.</figcaption></figure></div>'
    out = kit_strips(colon)
    assert '<span class="huv-eyebrow">In the engine</span><strong>Four pupils at one unit.</strong> Detail.' in out
    # a two-figure strip whose first lead says "In the engine." keeps the author's word
    swapped = '<div class="huv-physics"><figure><figcaption><strong>In the engine.</strong> A.</figcaption></figure><figure><figcaption>B.</figcaption></figure></div>'
    out = kit_strips(swapped)
    assert '<span class="huv-eyebrow">In the engine</span>A.' in out and '<span class="huv-eyebrow">In the engine</span>B.' in out
    assert kit_strips("<p>no strips</p>") == "<p>no strips</p>"


def test_strip_eyebrow_follows_the_caption_trailer() -> None:
    # pipeline.md / masks.md: a --single strip holding a closed-form pupil figure above the
    # engine figure; the eyebrow must not say "In the engine" over a trailer that says
    # "not the engine"
    stacked = (
        '<div class="huv-physics" markdown="1">\n'
        '<figure><img src="p.svg"><figcaption><strong>Three pupils, one rule.</strong> Detail. '
        "<em>Closed form and geometry; not the engine.</em></figcaption></figure>\n"
        '<figure><img src="e.png"><figcaption><strong>How one image is built.</strong> Detail. '
        "<em>Model: Hopkins imaging ✅ · exact thin-mask spectra ✅.</em></figcaption></figure>\n</div>"
    )
    out = kit_strips(stacked)
    assert '<span class="huv-eyebrow">Mechanism</span><strong>Three pupils, one rule.</strong>' in out
    assert '<span class="huv-eyebrow">In the engine</span><strong>How one image is built.</strong>' in out
    # architecture.md: the only figure of a --single strip is a schematic, not engine output
    schematic = ('<div class="huv-physics"><figure><figcaption><strong>One physics crate, thin adapters.</strong> '
                 "Detail. <em>Schematic of the crate layout.</em></figcaption></figure></div>")
    assert '<span class="huv-eyebrow">Mechanism</span><strong>One physics crate' in kit_strips(schematic)
    # the trailer also wins the other way: a first-of-two figure whose trailer is a Model line is engine output
    engine_first = ('<div class="huv-physics"><figure><figcaption><strong>A.</strong> <em>Model: X ✅.</em></figcaption></figure>'
                    '<figure><figcaption><strong>B.</strong> <em>Model: Y ✅.</em></figcaption></figure></div>')
    out = kit_strips(engine_first)
    assert out.count('<span class="huv-eyebrow">In the engine</span>') == 2 and "Mechanism" not in out
    # a literal lead still beats the trailer; a caption without a recognisable trailer falls back to position
    lead_wins = ('<div class="huv-physics"><figure><figcaption><strong>Mechanism.</strong> <em>Model: X ✅.</em></figcaption></figure>'
                 "<figure><figcaption>Bare.</figcaption></figure></div>")
    out = kit_strips(lead_wins)
    assert '<span class="huv-eyebrow">Mechanism</span><em>Model: X ✅.</em>' in out
    assert '<span class="huv-eyebrow">In the engine</span>Bare.' in out
    assert trailer_role("<strong>L.</strong> <em>Reported values from litho_tools.csv, not simulated.</em>") == "Mechanism"
    assert trailer_role("<strong>L.</strong> <em>Real capture, dark theme; nothing is mocked.</em>") == "Mechanism"
    assert trailer_role("<strong>L.</strong> <em>Drawn from the matrix itself.</em>") == "Mechanism"
    assert trailer_role("<strong>L.</strong> <em>Model: process window / ED analysis 🔶.</em>") == "In the engine"
    assert trailer_role("<strong>L.</strong> <em>Something else.</em>") is None
    # only the last <em> is the trailer (figcaption > em:last-child); badge spans inside it are fine
    assert trailer_role('<strong>L.</strong> An <em>earlier</em> emphasis. <em>Model: X <span class="huv-badge">✅</span>.</em>') == "In the engine"
    assert trailer_role("<strong>L.</strong> An <em>earlier</em> emphasis. <em>Schematic, not to scale.</em>") == "Mechanism"
    assert trailer_role("<strong>L.</strong> no trailer <em>early</em> text") is None


def test_apply_runs_strips_before_tables() -> None:
    html = '<div class="huv-physics"><figure><figcaption>Lead.</figcaption></figure>\n<!-- huv-table: compact -->\n' + TABLE + "\n</div>"
    out = apply(html)
    assert '<span class="huv-eyebrow">In the engine</span>Lead.' in out and 'class="huv-compact"' in out


# --- images ------------------------------------------------------------------------------------


def _png(path: Path, width: int, height: int) -> None:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    data = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
    path.write_bytes(data + b"\x00" * 16)


def test_image_size_png_svg_gif(tmp_path: Path) -> None:
    _png(tmp_path / "a.png", 1600, 900)
    assert image_size(tmp_path / "a.png") == (1600, 900)
    (tmp_path / "b.svg").write_text('<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 180.4"><title>t</title></svg>')
    assert image_size(tmp_path / "b.svg") == (960, 180)
    (tmp_path / "c.svg").write_text('<svg width="600px" height="360"></svg>')
    assert image_size(tmp_path / "c.svg") == (600, 360)
    (tmp_path / "d.svg").write_text('<svg width="100%" height="50%"></svg>')
    assert image_size(tmp_path / "d.svg") is None
    (tmp_path / "e.gif").write_bytes(b"GIF89a" + struct.pack("<HH", 800, 450) + b"\x00" * 8)
    assert image_size(tmp_path / "e.gif") == (800, 450)
    (tmp_path / "f.png").write_bytes(b"not an image")
    assert image_size(tmp_path / "f.png") is None
    assert image_size(tmp_path / "missing.png") is None


def test_svg_size_is_the_browser_intrinsic_size(tmp_path: Path) -> None:
    # a matplotlib chart declares pt (1 pt = 96/72 px): the browser shows it 705 px wide, not 529
    (tmp_path / "k1.svg").write_text('<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                                     'width="529.117578pt" height="307.5pt" viewBox="0 0 529.117578 307.5" version="1.1">')
    assert image_size(tmp_path / "k1.svg") == (705, 410)
    # unitless or px declared sizes are already px (the 206 hand-built diagrams); the viewBox agrees
    (tmp_path / "d.svg").write_text('<svg width="960" height="401" viewBox="0 0 960 401">')
    assert image_size(tmp_path / "d.svg") == (960, 401)
    (tmp_path / "mm.svg").write_text('<svg width="254mm" height="127mm">')
    assert image_size(tmp_path / "mm.svg") == (960, 480)
    (tmp_path / "in.svg").write_text('<svg height="2in" width="1in">')
    assert image_size(tmp_path / "in.svg") == (96, 192)
    # a relative or percentage size has no intrinsic px value: the viewBox gives the aspect ratio
    (tmp_path / "pct.svg").write_text('<svg width="100%" height="100%" viewBox="0 0 800 300">')
    assert image_size(tmp_path / "pct.svg") == (800, 300)
    (tmp_path / "em.svg").write_text('<svg width="40em" height="20em" viewBox="0 0 640 320">')
    assert image_size(tmp_path / "em.svg") == (640, 320)
    (tmp_path / "none.svg").write_text('<svg width="auto" height="0">')
    assert image_size(tmp_path / "none.svg") is None


def test_pt_chart_embed_gets_its_px_size(tmp_path: Path) -> None:
    (tmp_path / "assets" / "images" / "nodes").mkdir(parents=True)
    (tmp_path / "assets" / "images" / "nodes" / "k1-vs-pitch-light.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="529.117578pt" height="307.5pt" viewBox="0 0 529.117578 307.5">')
    html = '<figure><img alt="k" src="../assets/images/nodes/k1-vs-pitch-light.svg#gh-light-mode-only" /></figure>'
    assert 'width="705" height="410" />' in kit_images(html, tmp_path)


def test_asset_path_resolves_the_assets_suffix_only() -> None:
    docs = Path("/docs")
    assert asset_path("../assets/images/sim/x-light.png#gh-light-mode-only", docs) == docs / "assets/images/sim/x-light.png"
    assert asset_path("assets/images/a%20b.svg?v=2", docs) == docs / "assets/images/a b.svg"
    assert asset_path("https://example.org/x.png", docs) is None
    assert asset_path("../assets/images/../hooks/x.png", docs) is None
    assert asset_path("assets/images/x.png", None) is None


def test_lazy_loading_after_the_first_figure_image(tmp_path: Path) -> None:
    html = (
        '<p><img alt="inline" src="x.png" /></p>\n'
        '<figure><img alt="a" src="assets/images/sim/one-light.png#gh-light-mode-only" />'
        '<img alt="a" src="assets/images/sim/one-dark.png#gh-dark-mode-only" /><figcaption>c</figcaption></figure>\n'
        '<span class="twemoji"><img class="twemoji" src="icon.svg" /></span>\n'
        '<figure><img alt="b" src="assets/images/sim/two-light.png#gh-light-mode-only" /></figure>'
    )
    out = kit_images(html, tmp_path)
    assert '<img alt="inline" src="x.png" />' in out  # before the first figure: untouched
    assert 'src="assets/images/sim/one-light.png#gh-light-mode-only" />' in out  # the first figure image itself
    assert 'src="assets/images/sim/one-dark.png#gh-dark-mode-only" loading="lazy" decoding="async" />' in out
    assert 'src="assets/images/sim/two-light.png#gh-light-mode-only" loading="lazy" decoding="async" />' in out
    assert '<img class="twemoji" src="icon.svg" />' in out


def test_width_and_height_come_from_the_asset_file(tmp_path: Path) -> None:
    (tmp_path / "assets" / "images" / "sim").mkdir(parents=True)
    _png(tmp_path / "assets" / "images" / "sim" / "fig-light.png", 1600, 1000)
    html = (
        '<figure><img alt="f" src="../assets/images/sim/fig-light.png#gh-light-mode-only" />'
        '<img alt="f" src="../assets/images/sim/fig-dark.png#gh-dark-mode-only" /></figure>'
    )
    out = kit_images(html, tmp_path)
    # a sim PNG is a 2x render (style.py EXPORT_SCALE, no style.py here -> the default): CSS px = IHDR / 2
    assert 'src="../assets/images/sim/fig-light.png#gh-light-mode-only" width="800" height="500" />' in out
    assert 'fig-dark.png#gh-dark-mode-only" loading="lazy" decoding="async" />' in out  # unreadable: no size
    assert kit_images(html, None).count("width=") == 0


def _style_py(docs: Path, scale: int) -> None:
    (docs / "figures" / "sim").mkdir(parents=True, exist_ok=True)
    (docs / "figures" / "sim" / "style.py").write_text(
        f"#: Logical resolution (px per inch) at which sizes are specified; PNGs are\n"
        f"#: written at 2x this for sharp rendering on high-density screens.\n"
        f"LOGICAL_DPI = 100\nEXPORT_SCALE = {scale}\n\nFULL_WIDTH = 8.0\n"
    )


def test_sim_png_crops_are_laid_out_at_their_designed_1x_size(tmp_path: Path) -> None:
    # style.py renders every static sim PNG at EXPORT_SCALE = 2x and cuts crops from that render
    # (style.write_crop); the browser sizes an <img> by its pixels, so without the division the 338 px
    # High-NA pupil crop and the 389 px CLI panel (both narrower than the 688 px column) render at
    # twice their designed size
    _style_py(tmp_path, 2)
    sim = tmp_path / "assets" / "images" / "sim"
    (sim / "anim").mkdir(parents=True)
    _png(sim / "optics-four-pupils-high-na-light.png", 338, 823)  # crop of the 1867 x 932 sheet
    _png(sim / "cli-output-gallery-simulate-light.png", 389, 563)  # crop of the 2086 x 619 sheet
    _png(sim / "home-generations-light.png", 1905, 606)  # a full sheet
    _png(sim / "anim" / "te-tm-still-light.png", 1600, 900)
    _png(sim / "anim" / "through-focus-rest-light.png", 1608, 846)  # the resting frame, a static 2x figure
    _png(sim / "anim" / "te-tm-anim-light.png", 1600, 900)
    (sim / "anim" / "te-tm-anim-dark.gif").write_bytes(b"GIF89a" + struct.pack("<HH", 800, 450) + b"\x00" * 8)
    for folder, name, size in (("gui", "gui-window-light.png", (2244, 1440)), ("reference", "map-light.png", (872, 106))):
        (tmp_path / "assets" / "images" / folder).mkdir()
        _png(tmp_path / "assets" / "images" / folder / name, *size)
    assert css_size(sim / "optics-four-pupils-high-na-light.png", tmp_path) == (169, 412)  # 823 / 2 rounded half up
    assert css_size(sim / "cli-output-gallery-simulate-light.png", tmp_path) == (195, 282)
    assert css_size(sim / "home-generations-light.png", tmp_path) == (953, 303)
    assert css_size(sim / "anim" / "te-tm-still-light.png", tmp_path) == (800, 450)  # = the frames it swaps with
    assert css_size(sim / "anim" / "through-focus-rest-light.png", tmp_path) == (804, 423)
    assert css_size(sim / "anim" / "te-tm-anim-light.png", tmp_path) == (800, 450)
    assert css_size(sim / "anim" / "te-tm-anim-dark.gif", tmp_path) == (800, 450)
    assert css_size(tmp_path / "assets" / "images" / "gui" / "gui-window-light.png", tmp_path) == (1122, 720)  # 2 px per point
    assert css_size(tmp_path / "assets" / "images" / "reference" / "map-light.png", tmp_path) == (872, 106)  # another generator
    assert css_size(sim / "missing.png", tmp_path) is None
    html = (
        '<figure><img alt="p" src="../assets/images/sim/optics-four-pupils-high-na-light.png#gh-light-mode-only" /></figure>'
        '<figure><img alt="c" src="assets/images/sim/cli-output-gallery-simulate-light.png#gh-light-mode-only" /></figure>'
        '<figure><img alt="a" src="../assets/images/sim/anim/te-tm-anim-light.png#gh-light-mode-only" /></figure>'
        '<figure><img alt="g" src="../assets/images/reference/map-light.png#gh-light-mode-only" /></figure>'
    )
    out = kit_images(html, tmp_path)
    assert 'optics-four-pupils-high-na-light.png#gh-light-mode-only" width="169" height="412" />' in out
    assert 'cli-output-gallery-simulate-light.png#gh-light-mode-only" loading="lazy" decoding="async" width="195" height="282" />' in out
    assert 'te-tm-anim-light.png#gh-light-mode-only" loading="lazy" decoding="async" width="800" height="450"' in out
    assert 'map-light.png#gh-light-mode-only" loading="lazy" decoding="async" width="872" height="106" />' in out


def test_links_to_figures_much_wider_than_the_column_are_marked(tmp_path: Path) -> None:
    gui = tmp_path / "assets" / "images" / "gui"
    gui.mkdir(parents=True)
    _png(gui / "window-light.png", 2244, 1440)  # 1122 points: the column shows 0.7 of them
    _png(gui / "view-light.png", 1564, 904)  # 782 points: at their own size
    figure = '<figure><a class="glightbox" href="assets/images/gui/{0}-light.png#gh-light-mode-only" data-gallery="light"><img src="assets/images/gui/{0}-light.png#gh-light-mode-only" /></a></figure>'
    wide, fits = (kit_images(figure.format(name), tmp_path) for name in ("window", "view"))
    assert 'data-gallery="light" data-huv-larger=""><img' in wide and kit_images(wide, tmp_path) == wide
    assert "data-huv-larger" not in fits


def test_export_scale_is_read_from_style_py(tmp_path: Path) -> None:
    assert export_scale(None) == 2
    assert export_scale(tmp_path) == 2  # no style.py: the default
    _style_py(tmp_path, 3)
    assert export_scale(tmp_path) == 3
    sim = tmp_path / "assets" / "images" / "sim"
    sim.mkdir(parents=True)
    _png(sim / "x-light.png", 900, 301)
    assert css_size(sim / "x-light.png", tmp_path) == (300, 100)
    (tmp_path / "figures" / "sim" / "style.py").write_text("LOGICAL_DPI = 100\n")  # silent: the default again
    import os
    os.utime(tmp_path / "figures" / "sim" / "style.py", ns=(1, 1))  # a fresh mtime, not the cached one
    assert export_scale(tmp_path) == 2


def test_existing_sizes_and_loading_are_kept(tmp_path: Path) -> None:
    (tmp_path / "assets" / "images").mkdir(parents=True)
    _png(tmp_path / "assets" / "images" / "p.png", 10, 20)
    html = '<figure><img src="assets/images/p.png" width="5" /></figure><figure><img src="assets/images/p.png" loading="eager" /></figure>'
    out = kit_images(html, tmp_path)
    assert '<img src="assets/images/p.png" width="5" />' in out
    assert '<img src="assets/images/p.png" loading="eager" width="10" height="20" />' in out


def test_unpaired_image_gets_its_own_gallery() -> None:
    # gui.md / getting-started.md: a single-variant capture has no #gh-* fragment, so auto_themed
    # names no gallery and GLightbox would page it through every anchor on the page
    neutral = ('<figure><a class="glightbox" data-type="image" data-width="auto" data-height="auto" href="assets/images/gui/gui-aerial-euv.png" data-desc-position="bottom">'
               '<img alt="g" src="assets/images/gui/gui-aerial-euv.png" /></a><figcaption>c</figcaption></figure>')
    out = kit_images(neutral)
    assert 'data-desc-position="bottom" data-gallery="any"><img' in out
    assert kit_images(out) == out  # idempotent
    paired = ('<figure><a class="glightbox" href="x-light.png#gh-light-mode-only" data-gallery="light"><img src="x-light.png#gh-light-mode-only" /></a>'
              '<a class="glightbox" href="x-dark.png#gh-dark-mode-only" data-gallery="dark"><img src="x-dark.png#gh-dark-mode-only" loading="lazy" /></a></figure>')
    assert kit_images(paired) == paired  # auto_themed galleries are kept
    authored = '<a class="glightbox" href="a.png" data-gallery="tour"><img src="a.png" /></a>'
    assert kit_images(authored) == authored
    plain = '<a class="md-button" href="assets/images/gui/gui-aerial-euv.png">x</a>'
    assert kit_images(plain) == plain  # only lightbox anchors


def test_anim_image_gets_class_and_still_without_fragment() -> None:
    html = (
        '<figure><picture><source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/x-still-light.png">'
        '<img class="huv-no-zoom" src="../assets/images/sim/anim/x-anim-light.png#gh-light-mode-only" alt="a"></picture></figure>'
    )
    out = kit_images(html)
    assert 'class="huv-no-zoom huv-anim" src="../assets/images/sim/anim/x-anim-light.png#gh-light-mode-only" alt="a" data-huv-still="../assets/images/sim/anim/x-still-light.png">' in out
    kept = kit_images('<img src="a-anim-dark.svg#gh-dark-mode-only" data-huv-still="custom.svg">')
    assert 'data-huv-still="custom.svg"' in kept and kept.count("data-huv-still") == 1 and 'class="huv-anim"' in kept
    assert still_url("x-still-light.png") is None
    assert still_url("d/animals-anim-light.svg?v=3#gh-light-mode-only") == "d/animals-still-light.svg"


# --- paragraphs, rungs, code ----------------------------------------------------------------


def test_where_next_see_also_and_strip_paragraphs_get_their_classes() -> None:
    html = (
        "<p><strong>Where next:</strong> ← <a href=\"a/\">a</a> · <a href=\"b/\">b</a> →</p>\n"
        "<p><strong>Read next:</strong> x</p>\n"
        "<p><strong>See also:</strong> Python <code>x</code></p>\n<p><strong>Five limits:</strong> <a href=\"#k\">k₁ ≥ 0.25</a></p>\n"
        "<p><strong>Where next</strong> without the colon</p>"
    )
    out = kit_paragraphs(html)
    assert out.count('<p class="huv-next">') == 2
    colon = '<span class="huv-sr-only">:</span></strong>'  # set as a label: the colon is read, not shown
    assert f'<p class="huv-see"><strong>See also{colon}' in out
    assert f'<p class="huv-strip"><strong>Five limits{colon}' in out
    assert f'<p class="huv-next"><strong>Related{colon}' in out
    assert "<p><strong>Where next</strong> without" in out


CHIP = '<span class="huv-chip huv-chip--implemented"><span class="huv-chip__glyph" aria-hidden="true">✅</span>Implemented</span>'
STATUS = (
    '<p class="huv-status huv-status--implemented" data-huv-grade="implemented"><strong>Status:</strong> ' + CHIP
    + ' (🔶 flare) — every optic is one pupil — exactly · <a href="../capability-matrix/#optical-systems">matrix</a></p>'
)


def test_status_line_is_split_and_follows_the_standfirst() -> None:
    out = kit_status(f'<h1>T</h1>\n{STATUS}\n<p class="huv-lead">One.</p>\n<p class="huv-lead__rest">Two.</p>\n<h2>A</h2>')
    lead, status, rest = out.index("One."), out.index('<p class="huv-status'), out.index("<h2>")
    assert lead < out.index("Two.") < status < rest
    assert f'<span class="huv-status__grade">{CHIP} (🔶 flare)</span><span class="huv-sr-only"> — </span>' in out
    assert '<span class="huv-status__text">Every optic is one pupil — exactly</span>' in out, "only the first dash separates"
    assert '<span class="huv-status__links"><a href="../capability-matrix/#optical-systems">matrix</a></span></p>' in out
    assert '<strong>Status<span class="huv-sr-only">:</span></strong>' in out


def test_status_line_without_a_standfirst_stays_where_it_is() -> None:
    out = kit_status(f"<h1>T</h1>{STATUS}<p>Text.</p>")
    assert out.index("huv-status__text") < out.index("Text.")
    assert kit_status("<h1>T</h1><p>No status.</p>") == "<h1>T</h1><p>No status.</p>"
    keeps_case = kit_status(STATUS.replace("every optic", "<code>LppSource</code> feeds the optic"))
    assert '<span class="huv-status__text"><code>LppSource</code> feeds' in keeps_case


def test_section_grade_lines_are_marked() -> None:
    out = kit_graded(f"<p><strong>{CHIP}</strong> — exact thin-mask spectra; the mask is 🔶 Simplified.</p>")
    assert out == f'<p class="huv-graded">{CHIP}<span class="huv-sr-only"> — </span> Exact thin-mask spectra; the mask is 🔶 Simplified.</p>'
    prose = f"<p>{CHIP} is a grade.</p><p><strong>Bold</strong> — text</p>"
    assert kit_graded(prose) == prose


def test_same_thing_elsewhere_becomes_one_line_per_front_end() -> None:
    out = kit_elsewhere(
        "<p><strong>Same thing elsewhere:</strong> Python <code>a · b</code> · <abbr title=\"x\">CLI</abbr> <code>huv run</code> · GUI not exposed "
        '· physics → <a href="p/">Pipeline</a></p>'
    )
    assert out == (
        '<div class="huv-elsewhere"><p class="huv-kicker">Same thing elsewhere</p><dl>'
        "<div><dt>Python</dt><dd><code>a · b</code></dd></div><div><dt>CLI</dt><dd><code>huv run</code></dd></div>"
        '<div><dt>GUI</dt><dd>not exposed</dd></div><div><dt>Physics</dt><dd><a href="p/">Pipeline</a></dd></div></dl></div>'
    )


FIELDS = """<h2 id="optics">[optics]</h2>
<!-- huv-table: fields -->
<table><thead><tr><th>Key</th><th>Type</th><th>Default</th><th>Units</th><th>Meaning</th></tr></thead>
<tbody><tr><td><code>flare_fraction</code></td><td>float</td><td>0.02</td><td>—</td><td>stray light</td></tr>
<tr><td><code>--config FILE</code></td><td>path</td><td>—</td><td>—</td><td>the file</td></tr>
<tr><td>plain words</td><td>—</td><td>—</td><td>—</td><td>no name, no anchor</td></tr>
<tr><td><code>flare_fraction</code></td><td>float</td><td>0</td><td>—</td><td>again</td></tr></tbody></table>"""


def test_fields_tables_get_columns_labels_and_on_reference_pages_row_links() -> None:
    assert "<tr id=" not in kit_tables(FIELDS) and "<colgroup>" in kit_tables(FIELDS)
    out = kit_tables(FIELDS, row_links=True)
    assert '<table class="huv-fields" role="table"><colgroup><col style="width:30%"><col style="width:11%"><col style="width:17%"><col style="width:11%"><col></colgroup>' in out
    assert '<tr id="optics.flare_fraction" role="row"><td data-label="Key" role="cell"><code>flare_fraction</code><a class="headerlink" href="#optics.flare_fraction"' in out
    assert 'id="optics.config"' in out, "a flag is named without its dashes and its argument"
    assert 'id="optics.flare_fraction-2"' in out, "a second row of the same name gets a number"
    assert out.count("<tr id=") == 3
    assert '<td class="huv-none" data-label="Units" role="cell">—</td>' in out, "a lone dash is set back"
    assert '<td class="huv-none" data-label="Code"' in kit_tables(FIELDS.replace("fields", "grid").replace("Units", "Code"))
    short = kit_tables("<!-- huv-table: fields --><table><thead><tr><th>Key</th><th>Default</th></tr></thead><tbody></tbody></table>")
    assert '<table class="huv-fields" style="width:47%"' in short and '<col style="width:63.8%">' in short, "a short table keeps its columns"


def test_a_table_of_flags_has_a_narrower_name_column() -> None:
    row = "<table><thead><tr><th>Flag</th><th>Short</th><th>Default</th><th>Meaning</th></tr></thead><tbody></tbody></table>"
    assert '<col style="width:20%"><col style="width:8%"><col style="width:17%"><col>' in kit_tables("<!-- huv-table: fields -->" + row)


def test_an_escaped_pipe_in_a_cell_prints_as_a_pipe() -> None:
    out = page_kit.kit_code_breaks("<table><tr><td><code>light\\|dark</code></td></tr></table><p><code>a\\|b</code></p>")
    assert ">light|dark</code></td>" in out and ">a\\|b</code></p>" in out


def test_short_code_stays_on_one_line_and_long_names_get_break_points() -> None:
    out = page_kit.kit_code_breaks(
        "<p><code>--json</code> <code>grid</code> <code>cargo run -p highuvlith-cli</code></p>"
        "<table><tr><td><code>--json</code> <code>[process] focus_nm</code> <code>dose_to_clear_mj_cm2</code></td></tr></table>"
        "<pre><span></span><code>a - b\n</code></pre>"
    )
    assert '<code class="huv-nb">--json</code> <code>grid</code> <code>cargo run <span class="huv-nb">-p</span> <span class="huv-nb">highuvlith-cli</span></code>' in out
    assert '<td><code class="huv-nb">--json</code> <code>[process] focus_nm</code> <span class="huv-name"><code>dose_<wbr>to_' in out
    assert "<pre><span></span><code>a - b\n</code></pre>" in out


def test_a_list_of_labelled_lines_becomes_a_column_of_labels() -> None:
    out = page_kit.kit_terms("<ul>\n<li><strong>Today:</strong> the pupil is <em>ideal</em>.</li>\n<li><strong>Why:</strong> highuvlith needs it.</li>\n<li><strong>Lamps:</strong> g-line, h-line.</li>\n</ul>")
    assert '<ul class="huv-terms">\n<li><strong>Today<span class="huv-sr-only">:</span></strong> <span>The pupil is <em>ideal</em>.</span></li>' in out
    assert "<span>highuvlith needs it.</span>" in out and "<span>g-line, h-line.</span>" in out, "names keep their small letter"
    longer = page_kit.kit_terms("<ul><li><strong>Not modelled:</strong> flare.</li><li><strong><abbr title=\"deep\">LIGA</abbr>:</strong> <code>a</code>.</li></ul>")
    assert '<ul class="huv-terms huv-terms--wide"><li><strong>Not modelled<span' in longer and "<span>Flare.</span>" in longer
    assert '<strong><abbr title="deep">LIGA</abbr><span class="huv-sr-only">:</span></strong>' in longer
    for other in ("<ul><li><strong>One:</strong> a</li></ul>", "<ul><li><strong>One:</strong> a</li><li>two</li></ul>",
                  "<ul><li><strong>A sentence that opens the item:</strong> a</li><li><strong>Why:</strong> b</li></ul>"):
        assert page_kit.kit_terms(other) == other


def test_a_long_name_in_a_cell_moves_to_the_next_line_with_its_punctuation() -> None:
    out = page_kit.kit_code_breaks("<table><tr><td>dose (<code>dose_to_clear_mj_cm2</code>), <code>run --config examples/a_b.toml</code></td></tr></table>")
    assert 'dose <span class="huv-name">(<code>dose_<wbr>to_<wbr>clear_<wbr>mj_cm2</code>),</span> <code>run ' in out
    linked = page_kit.kit_code_breaks('<table><tr><td><a href="x"><code>source.rs::evaluate_illumination</code></a>, <a href="y"><code>a.rs</code></a></td></tr></table>')
    assert '<td><span class="huv-name"><a href="x"><code>source.rs::<wbr>evaluate_<wbr>illumination</code></a>,</span> <a href="y">' in linked


def test_a_long_name_in_a_sentence_moves_whole_too() -> None:
    out = page_kit.kit_code_breaks("<p>The call <code>Grating::to_interference_setup</code>, then <code>carpet</code>.</p>")
    assert out == '<p>The call <span class="huv-name"><code>Grating::<wbr>to_interference_<wbr>setup</code>,</span> then <code>carpet</code>.</p>'


def test_a_closing_brace_stays_with_the_last_word_and_a_hash_breaks_in_eights() -> None:
    out = page_kit.kit_code_breaks("<p>One number, <code>ThresholdResist { dose_to_clear_mj_cm2 }</code>.</p>")
    assert out == '<p>One number, <code>ThresholdResist { <span class="huv-nb">dose_to_clear_mj_cm2 }</span></code>.</p>'
    out = page_kit.kit_code_breaks("<table><tr><td><code>470dd8087b9893e7</code></td></tr></table>")
    assert "<code>470dd808<wbr>7b9893e7</code>" in out


def test_a_cell_of_sentences_is_marked_where_long_names_stand_in_it() -> None:
    name = "<code>test_gaussian_line_sampler_fwhm</code>"
    prose = f"<table><tr><td>the sampled width is pinned to the stated value within 1 % ({name}) and the figure asserts it</td></tr></table>"
    assert '<td class="huv-prose">' in page_kit.kit_code_breaks(prose)
    assert "huv-prose" not in page_kit.kit_code_breaks(f"<table><tr><td>{name}, {name}</td></tr></table>")


def test_a_command_breaks_at_its_spaces_only() -> None:
    out = page_kit.kit_code_breaks("<p><code>process-window --pitch 180 --config examples/immersion_arf.toml</code></p>")
    assert '<code><span class="huv-nb">process-window</span> <span class="huv-nb">--pitch</span> 180 <span class="huv-nb">--config</span> <span class="huv-name">examples/<wbr>immersion_arf.toml</span></code>' in out
    cell = page_kit.kit_code_breaks("<table><tr><td><code>--pitch 180</code> <code>--config examples/immersion_arf.toml</code></td></tr></table>")
    assert '<code><span class="huv-nb">--pitch</span> 180</code>' in cell
    assert '<code><span class="huv-nb">--config</span> examples/<wbr>immersion_arf.toml</code>' in cell
    call = page_kit.kit_code_breaks("<p><code>MaterialsDatabase::refractive_index(name, λ_nm)</code></p>")
    assert '<code><span class="huv-name">MaterialsDatabase::<wbr>refractive_<wbr>index(<wbr>name,</span> λ_nm)</code>' in call, "a phone finds a break in a long word"
    formula = page_kit.kit_code_breaks("<p><code>na_eff = cutoff_frequency(λ)·λ</code> <code>optics.na() ≥ immersion_index()</code> <code>spectral_samples = 1</code></p>")
    assert '<code><span class="huv-nb">na_eff =</span> cutoff_frequency(λ)·λ</code>' in formula, "no line begins with an operator"
    assert '<code><span class="huv-nb">optics.na() ≥</span> immersion_index()</code>' in formula
    assert '<code class="huv-nb">spectral_samples = 1</code>' in formula, "a short expression in a sentence stays whole"
    assert '<code class="huv-nb">#[serde(default)]</code>' in page_kit.kit_code_breaks("<p><code>#[serde(default)]</code></p>")
    for whole in ("henke:&lt;formula&gt;", "&quot;henke:&lt;formula&gt;@&lt;density&gt;&quot;"):
        assert f'<code class="huv-nb">{whole}</code>' in page_kit.kit_code_breaks(f"<p><code>{whole}</code></p>")
    linked = '<p><code>run <a href="a-b/">--with-a-link</a> and more words</code></p>'
    assert page_kit.kit_code_breaks(linked) == linked, "code with tags inside is left alone"


def test_the_closing_links_leave_out_what_the_cards_name() -> None:
    a, b, c, d = (f'<a href="../{x}/">{x}</a>' for x in "abcd")
    line = '<p class="huv-next"><strong>Related<span class="huv-sr-only">:</span></strong> <span>{}</span></p>'
    beside = ("sources/a/", "sources/b/")

    out = kit_paragraphs(f"<p><strong>Where next:</strong> ← {a} · {b} → · Related: {c} ·\n{d}</p>", "sources/x/", beside)
    assert out == line.format(f"{c} · {d}")
    # a page the cards do not name stays, whatever stood before it; so does a section of a page they name
    part = '<a href="../b/#one">b, one</a>'
    out = kit_paragraphs(f"<p><strong>Read next:</strong> {c} → · related: {part}, a part</p>", "sources/x/", beside)
    assert out == line.format(f"{c} · {part}, a part")
    assert kit_paragraphs(f"<p><strong>Where next:</strong> ← {a} · {b} →</p>", "sources/x/", beside) == ""
    assert kit_paragraphs(f"<p><strong>Where next:</strong> {a} · {b}</p>") == line.format(f"{a} · {b}"), "no cards: every link"
    home = '<a href="../..">Home</a>'
    assert kit_paragraphs(f"<p><strong>Where next:</strong> ← {home} · {c}</p>", "sources/x/", ("",)) == line.format(c)


def test_rung_words_become_chips_only_inside_table_cells() -> None:
    html = "<p><strong>In production</strong></p><table><tr><td><strong>In production</strong> (selected layers)</td><td><strong>Roadmap</strong></td><td><strong>Bold</strong></td></tr></table>"
    out = kit_rungs(html)
    assert out.startswith("<p><strong>In production</strong></p>")
    assert '<td><strong class="huv-rung">In production</strong> (selected layers)</td>' in out
    assert '<td><strong class="huv-rung">Roadmap</strong></td>' in out
    assert "<td><strong>Bold</strong></td>" in out


def test_a_glossary_row_becomes_an_entry() -> None:
    head = "<table><thead><tr><th>Term</th><th>Definition</th><th>Where</th></tr></thead>"
    row = ('<tr><td><a id="cd"></a><strong>CD</strong><br>Critical dimension</td><td>The width of an <abbr title="Integrated circuit">IC</abbr> feature.<br>w = 1</td>'
           '<td><strong>Explained:</strong> <a href="m/">Metrics</a><br><strong>Engine:</strong> <a href="c/">CD</a> · <span class="huv-chip huv-chip--implemented">x</span></td></tr>')
    out = kit_tables(f"<!-- huv-table: glossary -->\n{head}<tbody>{row}</tbody></table>")
    assert out.startswith('<table class="huv-glossary" role="table">'), "laid out by the stylesheet: roles, and no frame that scrolls"
    assert '<span class="huv-gloss__link"><strong>Explained:</strong>&nbsp;<a href="m/">Metrics</a></span> <span class="huv-gloss__link"><strong>Engine:</strong>' in out
    assert '<a href="c/">CD</a> <span class="huv-chip huv-chip--implemented">x</span></span></td>' in out, "a mark needs no dot before it"
    assert "<abbr" not in out and "Critical dimension</td>" in out and "feature.<br>w = 1</td>" in out


def test_code_blocks_are_never_rewritten() -> None:
    html = (
        '<pre><code>&lt;!-- huv-table: stack --&gt;\n| a | b |\n&lt;img src="assets/images/x-anim-light.svg"&gt;\n'
        "**Where next:** &lt;td&gt;&lt;strong&gt;Shipping&lt;/strong&gt;</code></pre>"
    )
    assert apply(html) == html


def test_on_page_content_uses_the_page_and_config(tmp_path: Path) -> None:
    class File:
        src_uri = "capability-matrix.md"

    class Page:
        file = File()
        url = "capability-matrix/"

    html = '<!-- huv-table: grid -->\n<table><thead><tr><th>Capability</th><th>Status</th></tr></thead><tbody><tr><td>X</td><td>✅</td></tr></tbody></table>\n<a href="../capability-matrix/#x">m</a>'
    out = page_kit.on_page_content(html, Page(), {"docs_dir": str(tmp_path)}, None)
    assert 'id="cm-x"' in out
    File.src_uri = "pipeline.md"
    Page.url = "pipeline/"
    out = page_kit.on_page_content(html, Page(), {"docs_dir": str(tmp_path)}, None)
    assert 'id="cm-' not in out


# --- the runner finds examples inside the kit's wrappers ---------------------------------------

FIXTURE = '''# Fixture

<div class="huv-rosetta" markdown>

**Python**

<!-- verify-example -->
```python
import highuvlith as huv
result = huv.simulate_line_space(65.0, 180.0, na=0.75)
print(f"Contrast: {result.contrast:.3f}, NILS: {result.nils:.2f}")
```

???+ success "Output"

    ```text
    Contrast: 0.454, NILS: 0.65
    ```

**CLI**

```bash
highuvlith simulate --config examples/sim.toml
```

</div>

<div class="huv-physics" markdown>

<figure markdown="span">

![alt](assets/images/sim/x-light.png#gh-light-mode-only)

<figcaption>c</figcaption>
</figure>

<!-- verify-example -->
```python
print("physics")
```

???+ success "Output"

    ```text
    physics
    ```

</div>

<details markdown="1">
<summary>Validation — 2 tests</summary>

| Claim | Test | Tolerance |
|---|---|---|
| contrast | `test_contrast` | 1e-9 |

<!-- verify-example -->
```python
print("details")
```

???+ success "Output"

    ```text
    details
    ```

</details>

<!-- example-skip: fragment -->
```python
fragment
```
'''


def _runner():
    path = ROOT / "tests" / "docs" / "test_site_examples.py"
    if not path.exists():
        pytest.skip("tests/docs/test_site_examples.py is absent")
    spec = importlib.util.spec_from_file_location("huv_site_examples_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules.setdefault("huv_site_examples_runner", module)
    spec.loader.exec_module(module)
    return module


def test_runner_extracts_examples_inside_wrappers(tmp_path: Path) -> None:
    runner = _runner()
    page = tmp_path / "docs" / "fixture.md"
    page.parent.mkdir()
    page.write_text(FIXTURE, encoding="utf-8")
    blocks = runner.extract(page)
    kinds = [b.kind for b in blocks]
    assert kinds == ["verify", "verify", "verify", "skip"]
    lines = page.read_text(encoding="utf-8").splitlines()
    outputs = [runner.find_output(lines, b) for b in blocks[:3]]
    assert [o.text for o in outputs] == ["Contrast: 0.454, NILS: 0.65", "physics", "details"]
    assert all(b.indent == "" for b in blocks)  # the fences sit at column 0 inside every wrapper
    assert all(o.indent == "    " for o in outputs)  # the admonition's text fence is indented by four
    assert blocks[0].code.startswith("import highuvlith as huv")


# --- raw image paths resolve like Markdown images -----------------------------------------------


def _tree(tmp_path: Path) -> Path:
    for rel in ("assets/images/diagrams/pipeline-stages-light.svg", "assets/images/diagrams/pipeline-stages-narrow-light.svg",
                "assets/images/sim/anim/socs-focus-anim-light.png", "assets/images/sim/anim/socs-focus-still-light.png",
                "assets/images/history/euv-optical-path-light.svg", "history/local.png"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    return tmp_path


def test_relative_url_matches_mkdocs_directory_urls() -> None:
    assert relative_url("assets/images/x.png", "") == "assets/images/x.png"
    assert relative_url("assets/images/x.png", "pipeline/") == "../assets/images/x.png"
    assert relative_url("assets/images/x.png", "history/euv/") == "../../assets/images/x.png"
    assert relative_url("assets/images/x.png", "history/") == "../assets/images/x.png"
    assert relative_url("assets/images/x.png", "history/euv.html") == "../assets/images/x.png"  # use_directory_urls: false
    assert relative_url("history/local.png", "history/euv/") == "../local.png"


def test_top_level_page_raw_src_is_rewritten_to_the_directory_url(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    # an animated raster's <picture> on pipeline.md (URL pipeline/): the source-relative path would 404 in the browser
    src = "assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only"
    assert resolve_path(src, "pipeline.md", "pipeline/", docs) == "../assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only"
    assert resolve_path("assets/images/diagrams/pipeline-stages-light.svg?v=2#gh-light-mode-only", "pipeline.md", "pipeline/", docs) == "../assets/images/diagrams/pipeline-stages-light.svg?v=2#gh-light-mode-only"


def test_nested_page_and_index_page(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    # history/euv.md (URL history/euv/, one level deeper than its source file)
    assert resolve_path("../assets/images/history/euv-optical-path-light.svg#gh-light-mode-only", "history/euv.md", "history/euv/", docs) == "../../assets/images/history/euv-optical-path-light.svg#gh-light-mode-only"
    assert resolve_path("local.png", "history/euv.md", "history/euv/", docs) == "../local.png"
    # history/index.md (URL history/): source directory == URL directory, so the path is unchanged
    assert resolve_path("../assets/images/history/euv-optical-path-light.svg", "history/index.md", "history/", docs) == "../assets/images/history/euv-optical-path-light.svg"
    # the home page (URL "")
    assert resolve_path("assets/images/diagrams/pipeline-stages-light.svg", "index.md", "", docs) == "assets/images/diagrams/pipeline-stages-light.svg"


def test_already_rewritten_markdown_image_paths_are_idempotent(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    done = "../../assets/images/history/euv-optical-path-light.svg#gh-light-mode-only"
    assert resolve_path(done, "history/euv.md", "history/euv/", docs) == done
    done = "../assets/images/diagrams/pipeline-stages-light.svg#gh-dark-mode-only"
    assert resolve_path(done, "pipeline.md", "pipeline/", docs) == done


def test_docs_root_fallback_and_untouched_cases(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    # a docs-root-relative path on a nested page falls back to the root interpretation
    assert resolve_path("assets/images/diagrams/pipeline-stages-light.svg", "history/euv.md", "history/euv/", docs) == "../../assets/images/diagrams/pipeline-stages-light.svg"
    # absolute URLs, root-absolute paths, data URIs and fragments are left alone
    for untouched in ("https://example.org/x.png", "//cdn/x.png", "/highuvlith/assets/x.png", "data:image/png;base64,AAAA", "#gh-light-mode-only", ""):
        assert resolve_path(untouched, "pipeline.md", "pipeline/", docs) is None
    # a path that resolves nowhere is left alone (MkDocs' own validation reports it)
    assert resolve_path("assets/images/missing.png", "pipeline.md", "pipeline/", docs) is None
    assert resolve_path("../../escapes.png", "pipeline.md", "pipeline/", docs) is None
    assert resolve_path("assets/images/diagrams/pipeline-stages-light.svg", "pipeline.md", "pipeline/", None) is None


def test_srcset_with_two_candidates_and_data_huv_still(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    srcset = "assets/images/diagrams/pipeline-stages-narrow-light.svg 600w, assets/images/diagrams/pipeline-stages-light.svg 960w"
    assert resolve_srcset(srcset, "pipeline.md", "pipeline/", docs) == "../assets/images/diagrams/pipeline-stages-narrow-light.svg 600w, ../assets/images/diagrams/pipeline-stages-light.svg 960w"
    assert resolve_srcset("https://example.org/a.svg 600w", "pipeline.md", "pipeline/", docs) is None
    html = (
        '<figure><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/socs-focus-still-light.png">'
        '<img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only" alt="a" '
        'data-huv-still="assets/images/sim/anim/socs-focus-still-light.png"></picture></figure>'
    )
    out = kit_images(html, docs, "pipeline.md", "pipeline/")
    assert '<source media="(prefers-reduced-motion: reduce)" srcset="../assets/images/sim/anim/socs-focus-still-light.png">' in out
    assert 'src="../assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only"' in out
    assert 'data-huv-still="../assets/images/sim/anim/socs-focus-still-light.png"' in out
    assert out.count("data-huv-still") == 1 and out.count("huv-anim") == 1


def test_narrow_strip_picture_on_a_nested_page(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    html = (
        '<figure><picture><source media="(max-width: 600px)" srcset="../assets/images/diagrams/pipeline-stages-narrow-light.svg">'
        '<img class="huv-no-zoom" src="../assets/images/diagrams/pipeline-stages-light.svg#gh-light-mode-only" alt="s"></picture></figure>'
    )
    out = kit_images(html, docs, "history/euv.md", "history/euv/")
    assert 'srcset="../../assets/images/diagrams/pipeline-stages-narrow-light.svg"' in out
    assert 'src="../../assets/images/diagrams/pipeline-stages-light.svg#gh-light-mode-only"' in out
    assert kit_images(out, docs, "history/euv.md", "history/euv/") == out  # idempotent
    assert kit_images(html, docs) == html  # no page given: paths untouched (the fixture files have no readable size)


def test_a_source_keeps_the_place_of_its_own_file(tmp_path: Path) -> None:
    folder = tmp_path / "assets" / "images"
    folder.mkdir(parents=True)
    for name, width, height in (("wide", 804, 326), ("narrow", 360, 543)):
        (folder / f"{name}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"></svg>')
    html = (
        '<figure><picture><source media="(max-width: 600px)" srcset="assets/images/narrow.svg">'
        '<img src="assets/images/wide.svg" alt="s"></picture></figure>'
    )
    out = kit_images(html, tmp_path)
    assert '<source media="(max-width: 600px)" srcset="assets/images/narrow.svg" width="360" height="543">' in out
    assert '<img src="assets/images/wide.svg" alt="s" width="804" height="326">' in out
    assert kit_images(out, tmp_path) == out  # idempotent


def test_glightbox_anchor_href_follows_its_image(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    html = ('<figure><a class="glightbox" href="assets/images/sim/anim/socs-focus-anim-light.png" data-type="image">'
            '<img src="assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only" alt="a"></a></figure>')
    out = kit_images(html, docs, "pipeline.md", "pipeline/")
    assert 'href="../assets/images/sim/anim/socs-focus-anim-light.png"' in out
    assert 'src="../assets/images/sim/anim/socs-focus-anim-light.png#gh-light-mode-only"' in out
    plain = '<a href="assets/images/sim/anim/socs-focus-anim-light.png">x</a>'
    assert kit_images(plain, docs, "pipeline.md", "pipeline/") == plain  # ordinary links are MkDocs' business


def test_kit_paths_rewrites_only_resolvable_attributes(tmp_path: Path) -> None:
    docs = _tree(tmp_path)
    tag = '<img src="assets/images/diagrams/pipeline-stages-light.svg" data-huv-still="assets/images/nope.png">'
    out = kit_paths(tag, {"src": "assets/images/diagrams/pipeline-stages-light.svg", "data-huv-still": "assets/images/nope.png"}, "pipeline.md", "pipeline/", docs)
    assert out == '<img src="../assets/images/diagrams/pipeline-stages-light.svg" data-huv-still="assets/images/nope.png">'


def test_on_page_content_resolves_through_the_page_url(tmp_path: Path) -> None:
    docs = _tree(tmp_path)

    class File:
        src_uri = "history/euv.md"

    class Page:
        file = File()
        url = "history/euv/"

    html = '<figure><img class="huv-no-zoom" src="../assets/images/history/euv-optical-path-light.svg#gh-light-mode-only" alt="e"></figure>'
    out = page_kit.on_page_content(html, Page(), {"docs_dir": str(docs)}, None)
    assert 'src="../../assets/images/history/euv-optical-path-light.svg#gh-light-mode-only"' in out


# --- <wbr> break opportunities in table code cells ------------------------------------------------


def test_code_breaks_at_sensible_points_only() -> None:
    cases = {
        "aerial.rs::sample_source": "aerial.rs::<wbr>sample_source",  # a path breaks between its parts …
        "examples/sim_arf.toml": "examples/<wbr>sim_arf.toml",
        "tests/imaging_source_sampling.rs": "tests/<wbr>imaging_<wbr>source_<wbr>sampling.rs",  # … and inside a long one
        "dose_to_clear_mj.toml": "dose_<wbr>to_<wbr>clear_mj.toml",  # never before the extension
        "--dose-range 20,40,5": "--dose-<wbr>range 20,40,5",  # no break in a leading -- or between digits
        "SimulationEngine(vector=VectorSettings(...))": "SimulationEngine(<wbr>vector=<wbr>VectorSettings(...))",
        "with_paraxial_defocus(enabled=True)": "with_<wbr>paraxial_<wbr>defocus(<wbr>enabled=True)",  # a short value stays with its name
        "MultilayerMirror.mo_si": "MultilayerMirror.<wbr>mo_si",  # a short word in camel case stays whole …
        "bremsstrahlung_power_w": "bremsstrahlung_<wbr>power_w",  # a unit stays with its quantity
        "n_photon_absorption_image": "n_photon_<wbr>absorption_<wbr>image",  # and a letter with its word
        "TwoGratingInterference": "TwoGrating<wbr>Interference",  # … and a long one breaks
        "EuvIlResult": "EuvIlResult",  # no piece shorter than three letters
        "0.25": "0.25",
        "1e-9": "1e-9",
        "x_": "x_",
        "a &lt;first_second&gt;": "a &lt;first_<wbr>second&gt;",  # entities are never split
    }
    for raw, want in cases.items():
        assert code_breaks(raw) == want, raw
    # tags inside the code (inline highlighting) are kept as they are
    assert code_breaks('<span class="n">first_second</span>') == '<span class="n">first_<wbr>second</span>'


def test_wbr_only_in_table_code_cells() -> None:
    html = (
        "<h2>Using compute_through_focus</h2><p>Call <code>compute_through_focus</code> first.</p>"
        '<pre><code>x = mod.rs::run_all()</code></pre>'
        "<table><thead><tr><th><code>[optics.multilayer_pupil]</code></th></tr></thead>"
        "<tbody><tr><td><code>crates/optics/mod.rs</code> and prose_with_underscores, <code>scanned_probe</code></td></tr>"
        "<tr><td><pre><code>a_b</code></pre></td></tr></tbody></table>"
    )
    out = apply(html)
    assert '<th><span class="huv-name"><code>[optics.<wbr>multilayer_<wbr>pupil]</code></span></th>' in out
    assert "<code>crates/<wbr>optics/<wbr>mod.rs</code></span> and prose_with_underscores, " in out
    assert "<code>scanned_probe</code>" in out, "a short name stays whole"
    head, _, rest = out.partition("<table>")
    assert "<wbr>" not in head, "no break opportunity in headings, prose or fences"
    assert "<td><pre><code>a_b</code></pre></td>" in rest, "a fence inside a cell is left alone"
    assert re.sub(r'<wbr>|<span class="huv-name">|(?<=</code>)</span>', "", out) == html, "nothing but the wrapper and <wbr> is added"


# --- the index of a landing page ----------------------------------------------------------------


def _index(hint: str, *rows: tuple[str, str], tag: str = "ol") -> str:
    """What Python-Markdown makes of a list of `**[Title](page.md)** · fact · fact` items with one line each."""
    items = "".join(f'<li>\n<p><strong><a href="{t.lower()}/">{t}</a></strong>{facts}</p>\n<p>About {t}.</p>\n</li>\n' for t, facts in rows)
    return f"<p><!-- {hint} --></p>\n<{tag}>\n{items}</{tag}>"


def test_index_comment_turns_the_list_into_ruled_rows() -> None:
    out = kit_index(_index("huv-index", ("One", " · 1973–2001 · 436 and 365 nm"), ("Two", "")))
    assert "<!--" not in out, "the hint is consumed"
    assert out.startswith('<ol class="huv-index" role="list">'), "a list without markers keeps its list role"
    assert '<strong><a class="huv-index__link" href="one/">One</a></strong>' in out
    assert out.count('<span class="huv-index__fact"><span class="huv-index__sep"> · </span>') == 2
    assert "436 and 365&nbsp;nm</span>" in out, "a number keeps its unit"
    assert "huv-index__scale" not in out, "no axis was asked for"
    assert "<p>About Two.</p>" in out
    assert kit_index(out) == out, "idempotent"


def test_index_needs_its_hint_and_its_grammar() -> None:
    plain = _index("another comment", ("One", " · 1973"))
    assert kit_index(plain) == plain
    loose = "<!-- huv-index -->\n<ul>\n<li>no paragraphs, no title</li>\n</ul>"
    assert kit_index(loose) == '<ul class="huv-index" role="list">\n<li>no paragraphs, no title</li>\n</ul>'


def test_index_row_carries_the_headline_grade_of_its_facts() -> None:
    chip = '<span class="huv-chip huv-chip--implemented"><span class="huv-chip__glyph" aria-hidden="true">✅</span>Implemented</span>'
    badge = '<span class="huv-badge huv-badge--simplified" role="img" aria-label="Simplified">🔶</span>'
    out = kit_index(_index("huv-index", ("Masks", f" · {chip} ({badge} mask model)"), ("Sources", " · 14 families"), tag="ul"))
    assert '<li class="huv-row huv-row--implemented">' in out, "the headline grade, not the qualifier"
    assert out.count("<li>") == 1, "a row without a grade gets none"
    assert f'<span class="huv-index__keep">{badge} mask</span> model)' in out, "a mark is not parted from its word"


def test_index_year_axis_places_spans_and_takes_the_colour_of_the_light() -> None:
    out = kit_index(_index(
        "huv-index: 1960-2025",
        ("Stone", " · 1796–1973 · mercury lamp"), ("Duv", " · 1982–2004 · 248 and 193 nm"), ("Mix", " · 2018–2020 · 193 and 13.5 nm"),
        ("Paths", " · 1960–2025"), ("Always", " · every generation"),
    ))
    assert '<ol class="huv-index huv-index--scaled" role="list" data-from="1960" data-to="2025">' in out
    assert '<span class="huv-index__scale huv-swatch--g" aria-hidden="true"><i class="huv-index__cut" style="--a:0;--b:20"></i></span>' in out
    assert '<span class="huv-index__scale huv-swatch--arf" aria-hidden="true"><i style="--a:33.8;--b:67.7"></i></span>' in out
    assert "huv-swatch--nodes" in out, "a row lit by both DUV and EUV wears both"
    assert '<span class="huv-index__scale" aria-hidden="true"><i style="--a:0;--b:100"></i></span>' in out, "no light named, no colour"
    assert out.count("huv-index__scale") == 4, "a row without years has no axis"


def test_index_wavelength_axis_is_logarithmic() -> None:
    out = kit_index(_index("huv-index: 500-0.05 nm", ("Lpp", " · 13.5 / 5 nm"), ("Tube", " · 0.02–1.2 nm"), ("Loose", " · 25 pages"), tag="ul"))
    assert 'class="huv-index huv-index--scaled huv-index--light"' in out and 'data-from="500&nbsp;nm" data-to="0.05&nbsp;nm"' in out
    assert '<i style="--a:39.2;--b:39.2"></i><i style="--a:50;--b:50"></i>' in out, "two lines, 5 nm in the middle of four decades"
    assert '<i style="--a:65.5;--b:100"></i>' in out, "a span is drawn long to short and cut at the axis"
    assert out.count("huv-index__scale") == 2, "only a wavelength is drawn"


INDEX_PAGES = ("index", "history/index", "nodes/index", "future/index", "simulator/index", "sources/index", "processes/index", "reference/index")
_GRADE_FORM = r"(?:✅ Implemented|🔶 Simplified|🧪 Theoretical|🗺️ Planned)(?: \([^)]*\))?"


@pytest.mark.parametrize("name", INDEX_PAGES)
def test_index_grades_are_the_pages_own(name: str) -> None:
    """A grade beside a title is copied from the Status line of the page it leads to; a link to one section of a
    page may qualify it differently, but not change the headline."""
    import re

    page = ROOT / "docs" / f"{name}.md"
    rows = re.findall(r"^(?:-|\d+\.) +\*\*\[[^\]]+\]\(([^)#\s]+)(#[^)]*)?\)\*\*(.*)$", page.read_text(encoding="utf-8"), re.M)
    assert rows, "the page has an index"
    for target, fragment, facts in rows:
        linked = (page.parent / target).resolve()
        assert linked.is_file(), target
        grade = re.search(_GRADE_FORM, facts)
        if not grade:
            continue
        status = re.search(rf"^\*\*Status:\*\* ({_GRADE_FORM})", linked.read_text(encoding="utf-8"), re.M)
        assert status, target
        if fragment:
            assert grade.group(0).split(" (")[0] == status.group(1).split(" (")[0], target + fragment
        else:
            assert grade.group(0) == status.group(1), target


# --- standfirst, grade bar, bench ---------------------------------------------------------------


def test_long_lead_keeps_its_first_sentences_and_short_leads_are_untouched() -> None:
    short = '<p class="huv-lead">One sentence. Two sentences.</p>'
    assert kit_lead(short) == short
    first = "The first images were shown in 1986, and chips reached consumers in 2019 [1, 2]. "
    second = 'A <a href="x/">scanner of mirrors. Made so.</a> runs in vacuum at 13.5 nm because everything absorbs there. '
    third = "In between, the industry had to solve one of the hardest engineering problems it has taken on, for thirty years."
    out = kit_lead(f'<p class="huv-lead">{first}{second}{third}</p>')
    assert out.startswith('<p class="huv-lead">The first images')
    assert out.count("<p") == 2 and '<p class="huv-lead__rest">In between' in out
    assert '<a href="x/">scanner of mirrors. Made so.</a>' in out, "the cut never falls inside a link"
    assert page_kit._plain(out) == page_kit._plain(f"<p>{first}{second}{third}</p>"), "no word is lost"


def test_lead_cut_ignores_decimals_and_never_empties_the_standfirst() -> None:
    body = "At 13.5 nm, e.g. in vacuum, " + "x " * 200 + "end"
    assert split_lead(body) == (body, "")


def test_lead_cut_knows_sentences_that_start_with_a_name_in_lower_case() -> None:
    first, rest = "Reflections in the film stack, " + "x " * 60 + "as here.", "Then " + "y " * 80 + "end."
    assert split_lead(f"{first} highuvlith solves it. {rest}")[0] == f"{first} highuvlith solves it."
    assert split_lead(f"{first} <code>thinfilm.rs</code> {rest}") == (first, f"<code>thinfilm.rs</code> {rest}")
    assert split_lead(f"Fields, e.g. <code>n</code>, {rest * 2}")[1] == ""


def test_chapter_number_becomes_the_eyebrow() -> None:
    out = kit_lead('<p class="huv-lead">Chapter 6 of 7 — The first images.</p>')
    assert out == '<p class="huv-lead"><span class="huv-eyebrow">Chapter 6 of 7</span> The first images.</p>'


def test_grade_bar_and_its_columns_come_from_the_legend_table() -> None:
    chip = '<th><span class="huv-chip huv-chip--{0}"><span class="huv-chip__glyph" aria-hidden="true">x</span>{0}</span> · {1}</th>'
    legend = (
        "<!-- huv-legend:start --><!-- huv-table: stack -->\n<table><thead><tr>" + chip.format("implemented", 44) + chip.format("planned", 2)
        + "</tr></thead><tbody><tr><td>Computed</td><td>Not in code</td></tr></tbody></table><!-- huv-legend:end -->"
    )
    out = kit_legend(legend)
    assert '<div class="huv-bar" aria-hidden="true"><span class="huv-bar__part huv-bar__part--implemented" style="--huv-n:44">44</span>' in out
    assert 'huv-bar__part--planned" style="--huv-n:2"' in out
    assert '<table class="huv-legend" role="table">' in out and "huv-table" not in out, "the legend has its own layout"
    assert '<th role="columnheader"><span class="huv-legend__n">44</span> <span class="huv-chip huv-chip--implemented">' in out
    assert "·" not in out and '<td role="cell">Computed</td>' in out
    assert kit_legend(out) == out, "idempotent"
    assert kit_legend("<p>no legend</p>") == "<p>no legend</p>"


def test_bench_rows_carry_their_own_numbers_and_swatch() -> None:
    row = '<tr><td>{}</td><td style="text-align: right;">{}</td><td>{}</td><td>{}</td></tr>'
    table = ("<!-- huv-table: bench -->\n<table><thead><tr><th>Light</th><th>λ (nm)</th><th>NA</th><th>Half-pitch</th></tr></thead><tbody>"
             + row.format("KrF laser", "248", "0.80", "109 nm") + row.format("EUV", "13.5", "0.33", "14 nm") + "</tbody></table>")
    out = kit_tables(table)
    assert out.startswith('<div class="huv-bench__frame" data-huv-bench><table class="huv-bench" role="table">')
    assert '<tr class="huv-swatch--krf" style="--huv-l:248;--huv-na:0.8" role="row">' in out
    assert '<tr class="huv-swatch--euv" style="--huv-l:13.5;--huv-na:0.33" role="row">' in out


def test_home_bench_prints_the_half_pitch_its_numbers_give() -> None:
    """docs/index.md: every half-pitch in the bench is k₁·λ/NA at k₁ = 0.35, rounded as bench.js rounds it,
    and every λ/NA pair belongs to a tool in litho_tools.csv."""
    import csv

    text = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    rows = [[c.strip() for c in line.strip("|\n ").split("|")] for line in text.split("<!-- huv-table: bench -->")[1].split("\n\n")[0].splitlines()[3:]]
    assert len(rows) == 7
    with open(ROOT / "docs" / "figures" / "history" / "litho_tools.csv", encoding="utf-8") as fh:
        tools = {(float(t["wavelength_nm"]), float(t["na"])) for t in csv.DictReader(fh) if t["na"] and t["wavelength_nm"]}
    for light, wavelength, na, printed in rows:
        half_pitch = 0.35 * float(wavelength) / float(na)
        want = f"{int(half_pitch + 0.5 + 1e-9)} nm" if half_pitch >= 10 else f"{half_pitch:.1f} nm"
        assert printed == want, light
        assert (float(wavelength), float(na)) in tools, light
    # The link-preview picture shows the same table: its alt text names the first and the last half-pitch.
    alt = re.search(r'og:image:alt" content="([^"]+)"', (ROOT / "docs" / "overrides" / "main.html").read_text(encoding="utf-8")).group(1)
    assert f"from {rows[0][3]} to {rows[-1][3]} half-pitch" in alt
    header = (ROOT / "docs" / "assets" / "brand" / "card.png").read_bytes()[16:24]
    assert (int.from_bytes(header[:4], "big"), int.from_bytes(header[4:], "big")) == (1200, 630)


# --- notes, labelled paragraphs, folded detail --------------------------------------------------


def test_a_quoted_passage_that_opens_in_bold_is_a_note() -> None:
    html = "<blockquote>\n<p><strong>Myth: no optics means no limit.</strong> NIL has none.</p>\n<p>More.</p>\n</blockquote>"
    out = kit_notes(html)
    assert out.startswith('<blockquote class="huv-note">\n<p class="huv-note__title"><span class="huv-eyebrow">Myth')
    assert "</span> No optics means no limit</p>\n<p>NIL has none.</p>\n<p>More.</p>" in out


@pytest.mark.parametrize(("title", "shown"), [
    ("What an FEL does not fix.", "What an FEL does not fix"),
    ("Correction: 1 Hz, not 1 kHz.", '<span class="huv-eyebrow">Correction<span class="huv-sr-only">:</span></span> 1 Hz, not 1 kHz'),
    ("Scope: highuvlith has no resist.", '<span class="huv-eyebrow">Scope<span class="huv-sr-only">:</span></span> highuvlith has no resist'),
])
def test_note_titles(title: str, shown: str) -> None:
    out = kit_notes(f"<blockquote><p><strong>{title}</strong> Text.</p></blockquote>")
    assert f'<p class="huv-note__title">{shown}</p>' in out


def test_an_admonition_gets_the_same_label() -> None:
    out = kit_notes('<div class="admonition warning">\n<p class="admonition-title">Myth: the name is the size</p>\n<p>x</p>\n</div>')
    assert '<p class="admonition-title"><span class="huv-eyebrow">Myth' in out and "</span> The name is the size</p>" in out


def test_a_plain_quotation_stays_a_quotation() -> None:
    html = "<blockquote>\n<p>I have a <strong>dream</strong>.</p>\n</blockquote>"
    assert kit_notes(html) == html


def test_paragraphs_that_say_what_they_are() -> None:
    out = kit_labelled("<p><strong>Verdict (as of September 2026).</strong> Sub-watt.</p>")
    assert out.startswith('<p class="huv-labelled huv-labelled--verdict"><strong>Verdict <span class="huv-labelled__when">as of September 2026</span>')
    assert 'class="huv-labelled huv-labelled--scope"' in kit_labelled("<p><strong>What highuvlith models here.</strong> The optics.</p>")
    assert 'class="huv-labelled huv-labelled--line"' in kit_labelled("<p><strong>Survives as:</strong> LIGA.</p>")
    # behind a label the sentence starts anew: with a capital, except in a name that is written small
    assert kit_labelled("<p><strong>Explore it:</strong> the playground's</p>").endswith("</span></strong> The playground's</p>")
    assert kit_labelled("<p><strong>Explore it:</strong> highuvlith runs</p>").endswith("</strong> highuvlith runs</p>")
    assert 'class="huv-labelled huv-labelled--scope"' in kit_labelled("<p><strong>Limits:</strong> no resist.</p>")
    assert 'class="huv-labelled huv-labelled--line"' in kit_labelled("<p><strong>Default scene:</strong> 16 nm lines.</p>")
    other = "<p><strong>What is designed.</strong> A ring.</p>"
    assert kit_labelled(other) == other


def test_the_number_of_a_stage_is_an_eyebrow_over_its_name() -> None:
    out = kit_labelled('<h2 id="stage-2-optics">Stage 2 — Optics</h2>')
    assert out == '<h2 id="stage-2-optics"><span class="huv-eyebrow">Stage 2<span class="huv-sr-only"> — </span></span>Optics</h2>'
    other = '<h2 id="x">Stages of the bake — a list</h2>'
    assert kit_labelled(other) == other


def test_a_short_name_at_the_start_of_a_row_stays_on_one_line() -> None:
    row = '<tr><td data-label="Process">TSMC N7+</td><td>2 of 4</td></tr>'
    assert kit_row_names(row) == '<tr><td class="huv-nb" data-label="Process">TSMC N7+</td><td>2 of 4</td></tr>'
    for untouched in ("<tr><td>Immersion scanner of 2004</td></tr>", "<tr><td>LELE</td></tr>", "<tr><th>Node name</th></tr>"):
        assert kit_row_names(untouched) == untouched


def test_table_note_only_directly_after_a_table() -> None:
    note = "<p><em>Rung words follow the <a href=\"x\">ladder</a>.</em></p>"
    assert '</table></div></div>\n<p class="huv-table-note"><em>Rung' in kit_labelled(f"<table></table></div></div>\n{note}")
    assert kit_labelled(f"<p>x</p>\n{note}") == f"<p>x</p>\n{note}"
    mixed = "<table></table>\n<p><em>One</em> word.</p>"
    assert kit_labelled(mixed) == mixed


def test_summary_names_are_louder_than_their_detail() -> None:
    out = kit_labelled("<summary>Validation — 14 tests</summary>")
    assert out == '<summary>Validation<span class="huv-sr-only"> — </span> <span class="huv-summary__more">14 tests</span></summary>'
    assert kit_labelled("<summary>Rust</summary>") == "<summary>Rust</summary>"


def test_locator_strips_are_not_figures_with_a_number() -> None:
    strip = '<figure>\n<img src="../a/spectrum-strip-ribbon-euv-dark.svg">\n<figcaption>x</figcaption></figure>'
    chart = (
        '<figure>\n<picture><source srcset="../a/node-ladder-narrow-dark.svg"><img src="../a/node-ladder-dark.svg"></picture>\n'
        "<figcaption>x</figcaption></figure>"
    )
    assert kit_labelled(strip).startswith('<figure class="huv-locator">')
    assert kit_labelled(chart + strip) == chart + strip.replace("<figure>", '<figure class="huv-locator">')
