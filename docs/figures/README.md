# Figure sources

Every image under `docs/assets/images/` is produced by a script in this directory and registered
as a spec; none is hand-drawn or copied from elsewhere. The one exception the registry knows about
is the sixteen GUI captures (the window, its left panel and the six views, each in two themes), registered as `kind="capture"` entries whose sha256 is pinned
(`gui/make_gui_media.py`), so `--check` verifies them instead of regenerating them.

| Directory | What it makes | Output |
|---|---|---|
| `sim/` | Figures computed by the simulator itself (`FigureSpec`s): imaging, masks, sources, deep lithography, optimization, heralded ghost lithography (`fig_ghost.py`), the narrative pages' simulator figures, and the raster animations | `docs/assets/images/sim/` (`site/` narrative, `anim/` animations) |
| `diagrams/` | Scripted SVG (`AssetSpec`s, svgkit): the Spectrum Strip, the pipeline stage strip, architecture layers and power planes, the physics / process / source schematics | `docs/assets/images/diagrams/` |
| `reference/` | The matrix parser, the legend writer and the map of the matrix | `docs/assets/images/reference/` |
| `history/`, `nodes/`, `future/` | Data charts and schematics for the narrative sections; numbers come from cited datasets | `docs/assets/images/{history,nodes,future}/` |
| `gui/`, `playground/` | Annotated real captures; the playground's static fallbacks | `docs/assets/images/{gui,playground}/` |

Shared modules at this level:

| Module | Role |
|---|---|
| `tokens.py` | The one palette / ink / typography source (brand, grades, section hues, chart chrome, categorical series, ramps, the pupil colours, material fills, provenance marks, fonts, the chip geometry). `python docs/figures/tokens.py --css` prints the token block `docs/stylesheets/extra.css` carries between `/* huv-tokens:start */` and `/* huv-tokens:end */`; `docs/hooks/test_tokens.py` pins the two byte for byte. No numpy or matplotlib at import time. |
| `svgkit.py` | The SVG builder (`Svg`), the plate helpers (`Svg.rich`, `Svg.para`, `Svg.heading`, `Svg.light`, `Plot`; see [Plates](#plates-scripted-schematics)), the pupil grammar (`pupil`, `orders`, `support_circle`, `wafer`), the chip (`chip`), the two-layer animation helper (`Anim`, `still_of`), `embed_png` and `write_pair`. Standard library only. `Svg.text(…, halo=True)` paints a surface-coloured outline behind a label (`paint-order="stroke"`) so a leader line or tick passing under it never cuts the glyphs; draw leaders first, labels last, and give labels near leaders a halo. In the dark theme `Svg.c("brand:violet600")` and `"brand:cyan700"` resolve to the 300 steps (`DARK_BRAND_LIFT`; see [Dark theme](#dark-theme-the-palette-and-the-brand-lift)). |
| `plate.py` | The layout of the History, Process Nodes and Future figures on top of `svgkit`: one width, three type sizes, columns, the opening line, keys, marks and the chart axes (`Axes`); see [Plates](#plates-scripted-schematics). Standard library only. |
| `registry.py` | `AssetSpec`, the registry, the file-naming contract, `md_embed()` (the five embed forms), `check_embeds()`, `sync_embeds()`, `catalog()`, `export_json()`. `sim/common.py`'s `FigureSpec` shares the contract. |
| `check_figures.py` | Checks both registries (`--check`), prints embeds (`--catalog`), rewrites them (`--sync-embeds --pages …`), lists the platform-independent subset (`--platform-independent [--regenerate]`), exports a diagnostic JSON (`--export-registry`). |
| `reference/matrix_parse.py` | The one parser of `docs/capability-matrix.md`; every consumer that copies a grade reads it here. |

## Renderer of record

The figure machine is the renderer of record for every PNG, APNG, GIF and matplotlib SVG. CI never
renders a platform-dependent figure: the nightly `docs-figures.yml` runs `make_all.py --verify`
(every `compute()` and the physical asserts inside it, nothing drawn) and regenerates and diffs
only the platform-independent subset (`check_figures.py --platform-independent --regenerate`:
the svgkit SVGs, `diagrams/data/presets.json`, the marker tables through the writers' `--write`).

| | Version |
|---|---|
| Machine | macOS (Darwin 27.2, arm64) — the maintainer's figure machine |
| Python | the project venv's Python 3.14.11 (`.venv/bin/python`); every figure is rendered with it |
| numpy | 2.4.3 |
| matplotlib | 3.10.8 |
| Pillow | 12.1.1 |
| Font | HUV Sans, the site's sans, as two static cuts in `sim/fonts/` (`make_static.py` makes them from the web font); signs it lacks come from `tokens.FONT_MPL`. Scripted SVGs set `tokens.FONT_SVG` and are outlined nowhere |

Anyone who re-renders under other versions updates this table in the same commit. The
reproducibility check (`scripts/docs_gates.sh <checkout> --figures`, local only)
regenerates every generator with these versions and expects `git diff --exit-code docs/assets/images`
to pass; a diff that is only PNG metadata or an APNG timestamp means a writer is non-deterministic —
fix the writer, never commit a re-rendered binary to hide it. A difference in the PNG `Description`
chunk alone is not that: the chunk carries the spec's alt text, so it changes when the alt does and
the committed file is simply stale. Checked on 28 December 2026 with
the versions above: the script computed and drew the whole tree anew and no byte of the committed files
changed, APNGs and GIFs included. `requirements-figures.txt` pins the
three libraries for the nightly's ubuntu runner (so the figure modules import there), not as a
renderer of record.

## Simulator figures (`sim/`)

### Build the extension, then run `make_all.py`

The scripts import the compiled module `highuvlith._native`. Build it in release mode, because a debug
build is more than ten times slower:

```bash
maturin develop --release -m crates/highuvlith-py/Cargo.toml   # or: pip install . from a checkout
python docs/figures/sim/make_all.py                            # every figure -> docs/assets/images/sim/
```

If you only have the built `.so` next to `python/highuvlith/`, set `PYTHONPATH=python` instead of
installing. A full release-build run takes a few minutes.

| Option | Effect |
|---|---|
| `--only NAME …` | Figures whose name contains `NAME` (or matches a glob), e.g. `--only talbot liga` |
| `--group G` | One group: `imaging`, `masks`, `sources`, `deep`, `optim`, `site`, `home`, `anim`, `materials`, `frontends`, `deep_b`, `sources_b`, `ghost` |
| `--fast [--frames N]` | Coarse sampling for a smoke test (animations capped at `N` frames). Writes to `docs/figures/sim/_fast/`, never over the published images |
| `--redraw` | Reuse the cached simulation data in `_cache/` and only redraw (for style or caption work) |
| `--require CAP …` | A missing capability (`cli`, `illumination`, …) is an error, not a skip (the nightly passes `--require cli`) |
| `--verify` | Run every selected `compute()` and its physical asserts; draw nothing, write nothing — the only form CI runs |
| `--out DIR` | Another output directory |
| `--list` | Name, group, kind and the pages that embed each figure |
| `--catalog [--pages …]` | Print the Markdown embed snippet of every figure for every page, to paste into the page |
| `check_figures.py --label-sizes` | Diagnostic: every page figure's smallest label in CSS px at the 782 px column (`LOW` under the floor) |
| `--check [--strict\|--tolerant] [--pages …]` | Both registries: variants exist, sizes within the per-kind caps, SVG hygiene, every listed page embeds the asset with the registry caption, every caption `Model:` clause names a matrix row with its headline glyph, the legend and matrix-map checks, the readiness check |
| `--sync-embeds --pages <paths>` | Rewrite the existing embeds on **those pages** from the current alt and caption. Without `--pages` the command is refused; `--site-wide` rewrites every page, for a maintainer once every branch is merged |
| `--tables [--only NAME] [--write]` | Print the marker tables specs declare through `extra["table"]`; `--write` replaces them in place between `<!-- <marker>:start -->` / `<!-- <marker>:end -->` |
| `--export-registry [PATH]` | The merged registry as JSON with pixel sizes — a diagnostic; `docs/figures/registry.json` is gitignored and nothing reads it |

A figure whose API is missing from the build is skipped with a note, not failed. Each figure declares what
it needs (`requires=`), for example `SourceConfig.with_illumination` / `pupil_fill` / `spectrum` for the
illumination-shape and source-gallery figures, `cli` for the CLI output gallery. A `FIGURE_MODULES` entry
whose file is absent prints `note  <mod>.py not present` and is skipped. The readiness check is skipped with a note
too while `future/check_readiness.py` / `readiness.csv` are absent, which is an error in strict mode.

### Who runs what

* **Whoever changes a figure** edits `alt`, `caption`, `pages=` and `extra["model_rows"]` in its spec, previews the
  embed text with `check_figures.py --catalog --pages …` and runs `make_all.py --check --tolerant` ("page X does not
  embed Y" is only a warning there, until the page has its embed).
* **Whoever changes a page** pastes embeds from `--catalog` and runs `make_all.py --sync-embeds --pages <exactly these pages>`.
* **A maintainer** runs `--sync-embeds --site-wide` when no other branch edits pages, and the marker-table writers with
  `--write`; the nightly run regenerates the marker tables too and reports a difference.

### How a figure is defined

Every figure is a `FigureSpec` (`sim/common.py`) registered in one of the `fig_*.py` modules. A spec has
these parts:

- `compute(fast)` runs the simulator once and returns plain data (this is what gets cached). **Physical
  asserts live here**, never in `draw`, so `--verify` exercises them without rendering.
- `draw(data, theme)` draws one theme. `make_all` calls it twice and writes `<name>-light` and `<name>-dark`:
  a matplotlib figure becomes a 2× optimized PNG (or an SVG) with the source script in the PNG metadata; an SVG
  *string* (svgkit) is written verbatim, and for a two-layer animation the designed still is derived from it;
  a *list of figures* (`fmt="apng"`) becomes the APNG + still + optional GIF set (below).
- `alt` and `caption` are the canonical text of the embed. The caption states what was simulated, with
  which parameters, and ends in the Model trailer (below). **Edit the caption here and run
  `--sync-embeds --pages <the pages of the figure>`; don't hand-edit the copies in the pages.**
- `pages` lists where the figure is embedded. `--check` enforces it. `kind` picks the size cap (`figure` by
  default; `sheet` for contact sheets; `anim` is set automatically for animations).
- `extra` keys: `gif` (also write a README GIF), `crops` (derived `<name>-<crop>` specs, below), `model_rows`
  (caption label → matrix row), `table` (a marker table for `--tables`), `cache_bust`, `max_kb` +
  `max_kb_reason` (a documented size-cap override, printed in every `--check` report), `width` (README
  `<img width>`), `readme_fmt` (a different format for the README embed), `palette` (the most colours a PNG may be
  stored with: 256 by default, `0` keeps every colour), `shown_px` (the width of an SVG that its page sets wider than the text column, for the
  label-size rule below).

`sim/style.py` is the shared matplotlib language: palette, font, line weights, the two themes, the OKLab field
colormap, the page canvas (below) and helpers for panel heads, keys, end labels, limit lines, colour bars and small
tables; the colours come from `tokens.py`. Figures use transparent backgrounds with theme-specific ink. Pages show the
right variant through the `#gh-light-mode-only` / `#gh-dark-mode-only` URL fragments: MkDocs Material and github.com both
honour them.

A PNG is stored with a palette of its own colours when that reproduces the drawing (`style.PALETTE_ERROR`), in less than
half the bytes; the steps of a colour ramp get entries of their own, so a gradient shows no bands. Otherwise it stays
truecolour.

### Narrative, schematic and animated assets (`AssetSpec`)

Everything that is not an engine figure is an `AssetSpec` (`registry.py`) registered by the script that
writes it — `register(AssetSpec(name, kind, alt, caption, pages, generator, subdir, fmt, animated, narrow, …))`
— with the same `alt`/`caption`/`pages` contract, `kind ∈ {figure, sheet, strip, schematic, anim, capture}`
and `platform_independent=True` for svgkit output (the nightly regenerates and diffs exactly those files).
`check_figures.py` imports the generator modules by path (the list `ASSET_MODULES`; an absent one prints a
note) and checks them together with the `FigureSpec`s. The same `--catalog` / `--sync-embeds` / `--check`
commands cover both registries.

### The embed forms

`registry.md_embed(spec, page)` is the only writer of page embeds:

1. a static figure on a docs page — `<figure markdown="span">`, blank line, the two Markdown images with
   `#gh-light-mode-only` / `#gh-dark-mode-only`, blank line, the HTML `<figcaption>`;
2. a strip with a narrow twin (`narrow=True`) — one `<picture>` per variant with a `(max-width: 600px)`
   source and `class="huv-no-zoom"` on the `<img>` (kept out of the lightbox; the class is stripped on GitHub);
3. an animated raster (`fmt="apng"`) — one `<picture>` per variant with a `(prefers-reduced-motion: reduce)`
   source pointing at the still, `class="huv-no-zoom huv-anim"` and `data-huv-still` (the lightbox plugin would set its
   link inside the `<picture>`; `page_kit.py` sets it round the whole);
4. an animated SVG — form 1 (or form 2 when strip-shaped); the file name holds `-anim-`, the still `-still-`;
5. the README — `<picture>` with `prefers-color-scheme` sources; a narrow twin's sources come first, then an
   animated asset's reduced-motion sources (it uses the GIF); `width` is the only sizing.

### File naming and budgets

`<root>/<subdir>/<name>-{light,dark}.<fmt>`; animations `<name>-anim-{light,dark}.{svg,png}` with the
designed still `<name>-still-{light,dark}.{svg,png}` (+ `.gif` for README assets); narrow twins
`<name>-narrow-{light,dark}.svg`; crops `<parent>-<crop>-{light,dark}.<fmt>`; captures `<name>.png`. PNGs at
2×, transparent. Scripted SVGs: transparent, `font-family` = `tokens.FONT_SVG`, `<title>` + `<desc>` = alt,
viewBox 800 wide for [plates](#plates-scripted-schematics) (the home hero and older drawings up to 960; narrow twins
400 to 600), text ≥ 12.5 units, no `<a>`, no `<script>`, no SMIL.

Size caps per variant (`check_figures.py --check` errors above a cap and warns at 80 %): PNG `figure` 400 KB;
`sheet` / `capture` 500 KB; scripted SVG (`schematic`, `strip`) 60 KB, narrow twins 40 KB; matplotlib SVG
120 KB; animated SVG 120 KB; APNG 900 KB; GIF 1 MB (README only, ≤ 48 frames at 1×).

### Animations

* **Animated SVG** — two layers (`.anim` / `.still` groups, `svgkit.Anim`), CSS `@keyframes` only, the
  in-file `prefers-reduced-motion` rule, ≤ 3 loops then rest on the designed state (the home hero plays once),
  no `<script>`, no SMIL (`--check` refuses `<animate`, `<set`, `<animateTransform`, `<script>`). The still is
  derived by `svgkit.still_of`.
* **Raster animation** (`fmt="apng"`) — `draw()` returns a list of at most 48 page canvases (below), and
  `style.write_frames` writes the APNG (`-anim-<theme>.png`) at 2× like every other PNG, the resting frame
  (`still_frame`) as `-still-<theme>.png` (transparent) and, with `extra={"gif": True}`, a README GIF at 1× (≤ 128
  colours, no dithering). The frames are flattened onto the theme surface and share one 8-bit palette; after the first,
  each stores only the pixels that change, so axes and labels cost nothing. Pillow is imported inside the writer only,
  so `--check` and `--verify` never need it. A GIF over 1 MB prints a note: reduce the frame list to 36 before touching
  resolution or colours.
* **Loop policy** (raster): every APNG and GIF plays **three times, then rests on the designed still**
  (`style.ANIM_PLAYS`). The writer appends the `still_frame` with a `style.REST_HOLD_MS` (2 s) hold, or raises
  the last frame's hold when the still is the last frame, so each play ends on the still and playback stops
  there. That one rest frame may take a 48-frame list to 49 written frames. The two formats count
  differently: the APNG `acTL` stores the number of plays (`loop=3`), the GIF `NETSCAPE2.0` block the number of
  repeats after the first play (`loop=2`). `plays=0` restores loop-forever for a one-off; nothing uses it.
* **README GIFs** are flattened onto github.com's page colour, `style.README_SURFACE` (`#ffffff` light,
  `#0d1117` dark), not the site's card (`#1a1a19`); a spec may override it with `extra["gif_surface"]`. A mark drawn
  in the theme's surface colour (a marker ring, a label halo) shows as a faint warm ring on `#0d1117`.
* An animated SVG's README GIF (`extra["readme_frames"]`) follows the same policy and rests on
  `extra["readme_still_frame"]` (default: the last frame).
* The page swaps animated files for their stills under reduced motion, the footer toggle and print
  (`docs/javascripts/layout.js`); the README `<picture>` lists the reduced-motion sources before the moving ones.

### Width and label size

The site's text column is 824 px wide from a 1400 px window up, and a figure card leaves 782 px of it for the picture
(`style.COLUMN_PX`). Every simulator figure is drawn for exactly that width, so its type is never scaled on a desktop
page: panel titles are 14.6 px, labels 13.2 px, ticks and notes 11.8 px, and `style.finish` refuses text under 11 px.

* **The page canvas.** `fig, ground = style.canvas(height_px)` is a page figure measured in CSS pixels: `style.place(fig,
  x, y, w, h)` puts a chart at a pixel box, and `style.heading`, `style.key_row` and `style.table` set titles, the key
  and small tables on the ground. Most figures are laid out this way. A figure that only needs a row of equal panels
  can leave its layout to matplotlib: `style.finish` then widens or narrows it until its content spans the column.
* **The head of a panel** stands above the plot, flush left with the axes: the title, the key if there is one, and the
  unit line (the y label and the colour bar's label, horizontal). Nothing is set sideways, and no legend floats over the
  data. A line that has room at its end is named there (`style.end_labels`) and needs no key; where names have to move
  apart, a leader in the colour of the line joins each to its own. A number that a legend would have carried goes to the
  end label or to a table under the chart.
* **Limits** are thin dashed lines with a horizontal name (`style.limit_line`), or small triangles on the axis
  (`style.pointers`) that the caption explains.
* **Binary pupils** in matplotlib use `style.pupil_disk(ax, theme, …)`: the source region in the pupil
  fill with its stroke, the rim in `ink2`, the dashed support circle, the same colours as `svgkit.pupil`
  (a sampled engine `pupil_fill` array or a drawn disc, annulus or poles).
* **The floor** — `check_figures.py --check` (and `make_all.py --check`) **warns**, in every mode, when a page
  figure's smallest label at the 782 px column is under **10 px for an SVG** (smallest `font-size` × 782 /
  viewBox width) or **9 px for a PNG** (`mpl_small_pt` at 100 dpi × 782 / logical width, half the pixels of the
  file). The dark main variant is measured; captures, GUI composites, narrow twins and README-only assets are not.
  `check_figures.py --label-sizes` prints every figure's value.

### Plates: scripted schematics

A schematic is drawn as a plate: a canvas `svgkit.PLATE_W` = 800 units wide, which the page column shows at about
one CSS pixel per unit, and three label sizes (`HEAD` 15, `BODY` 14, `NOTE` 13 units). `Svg(…, pad=2)` widens the
viewBox by two units on every side, so that a stroke or a glyph on the rim is not cut. A plate that a phone would
shrink past reading gets a twin 400 units wide (`write_pair(…, narrow=…)`, `narrow=True` in its spec).

* **Grid.** Columns with even gutters, each opened by `Svg.heading` (a hairline, the panel's letter, its title);
  notes hang left-aligned from the column's edge (`Svg.para` wraps them). Hairlines and space group things, not
  boxes inside boxes.
* **Labels** go through `Svg.rich`: `q_j`, `D_{clear}` and `e^{i(kz − ωt)}` become real sub- and superscripts, `*z*`
  italic, `**word**` semibold. A label never sits on a line: move it, or name the thing with `Svg.leader`.
  `Svg.eyebrow` sets words in capitals and leaves symbols (`k₁`, `nm`, `KrF`) as they are.
* **Colour identifies something**: a material (`tokens.MATERIAL`), light by its wavelength (`Svg.light(nm)`, legible on
  either surface), a series inside a chart, or, once per plate at most, the amber `accent` for what the plate is
  about. Everything else is ink. The words of a label stay in the ink; the mark beside them carries the colour.
* **Charts inside a plate** use `svgkit.Plot`: a baseline, hairline grid, few ticks, curves 2 units wide.

The History, Process Nodes and Future figures follow the same rules through `plate.py`. Their canvas is 960 units wide
(phone twins 600), so the three label sizes are 18, 16.5 and 15.5 units, which the page shows at the size of the 15, 14
and 13 above. `plate.opening` and `plate.heading` hang what a figure or a panel shows from a hairline, with at most one
quiet remark beside it; what the caption on the page already says is not repeated in the picture. Their charts are drawn
with `plate.Axes` instead of matplotlib: labels are placed by hand where they clear the data, and the files come out the
same on every platform.

### Dark theme: the palette and the brand lift

Figures are transparent and validated against the card they sit on: `#1a1a19` in the dark scheme, `#ffffff` in the
light one.

* **Categorical series** (`tokens.SERIES`, the same hexes as `highuvlith.viz.style`), in slot order:

  | Slot | 1 blue | 2 orange | 3 aqua | 4 yellow | 5 magenta | 6 green | 7 violet | 8 red |
  |---|---|---|---|---|---|---|---|---|
  | Dark | `#4690ea` | `#e5642e` | `#3accab` | `#d8c740` | `#d272a6` | `#2e952e` | `#9a8ff0` | `#ec6f6f` |
  | Contrast on `#1a1a19` | 5.34 | 5.14 | 8.63 | 10.09 | 5.56 | 4.52 | 6.27 | 5.86 |
  | Contrast on github.com `#0d1117` | 5.80 | 5.58 | 9.38 | 10.96 | 6.04 | 4.92 | 6.81 | 6.37 |
  | Light | `#2a78d6` | `#eb6834` | `#116c63` | `#864900` | `#c6669f` | `#008300` | `#4a3aa7` | `#e34948` |
  | Contrast on `#ffffff` | 4.42 | 3.20 | 6.27 | 7.08 | 3.62 | 4.95 | 8.56 | 3.95 |

  Every slot reaches 3:1 as a line, in dark 4.5:1. Areas are tints and need no contrast of their own: aqua, yellow and
  magenta mix them from a plainer hue (`tokens.TINTS`), so metal stays gold and a spacer green.

  | Smallest ΔE (OKLab × 100) between | Vision | Dark | Light |
  |---|---|---|---|
  | neighbouring slots | normal | 17.6 | 16.9 |
  |  | protanopia / deuteranopia / tritanopia | 12.7 / 14.1 / 13.5 | 11.6 / 11.2 / 13.1 |
  | any two of the first five slots | normal | 14.5 | 15.3 |
  |  | protanopia / deuteranopia / tritanopia | 10.4 / 8.3 / 8.6 | 9.3 / 11.2 / 9.1 |
  | any two of all eight | normal | 6.8 | 7.1 |
  |  | protanopia / deuteranopia / tritanopia | 2.2 / 6.1 / 3.8 | 3.2 / 5.3 / 5.0 |

  Colour vision deficiency is simulated with the Machado et al. (2009) matrices at full severity in linear sRGB. The
  floor is ΔE ≥ 8 for neighbouring slots and for any two of the first five, under all three kinds. Assign slots in
  order and never cycle: further apart the distance falls to 2.2, which is why identity comes from the order and the direct
  label or the marker's shape, never from the colour alone. `tests/docs/test_viz_tokens.py` re-runs the checks.
* **Chrome** in dark: ink `#f0efec` (15.2:1), secondary ink `#c3c1b9` (9.7:1), muted `#928f88` (5.4:1), axis `#615f59`
  (2.7:1), grid `#33332f` (1.4:1); the ordinal ramp starts at `#2d68b8` (3.1:1).
* **Fields.** The ramp of a field is the same in both schemes (bright = light), so a line drawn on one takes the dark
  colours in both (`style.ON_FIELD`): between 0.2 and 0.5 of the ramp the light aqua and yellow stay under 2.1:1, the
  dark ones reach 2.2 to 7.5:1. Their swatches in a key get a dark casing, so that they also show on the light card.
* **The brand lift** — violet-600 `#5b36c9` is 2.34:1 on `#1a1a19` and cyan-700 `#0e7490` 3.25:1, too
  dark for a mark. `tokens.theme("dark")` resolves the pupil fill and stroke to violet-300 / cyan-300 (7.9:1 and 9.6:1),
  and `svgkit` does the same for every `brand:violet600` / `brand:cyan700` key (strokes, fills, tints),
  so no generator branches on the theme for it. A literal hex and the `tokens.SPECTRUM` gradient stops are
  not lifted. Where a figure used `brand:cyan700` and `brand:cyan300` as two different marks, the two
  are the same colour in dark: tell them apart by weight or label, or pick another key.

### Crops

A parent spec declares `extra["crops"] = {"<crop>": dict(pages=…, alt=…, caption=…, kind=…, box=…)}`;
`register()` expands each into a derived spec `<parent>-<crop>` with its own pages, alt, caption and kind. The
parent's render writes `<parent>-<crop>-{light,dark}.<fmt>` from the same output (`box` = a pixel box of the
2× PNG, or a sub-viewBox for SVG). A crop page is listed only on the derived spec; `--catalog` prints the
derived embed under its own name.

### The caption grammar and the matrix check

Captions are HTML inside `<figcaption>` (github.com would print Markdown asterisks): a bold lead sentence,
one or two detail sentences, then the trailer in `<em>…</em>` — exactly one of `Model: <capability> <glyph>
[(<qualifier>)] · …` (grades copied from the matrix rows named) or a no-badge trailer (`Schematic, not to
scale.`, `Closed form; not the engine.`, `Reported values from <file>, not simulated.`, `Annotated real capture;
nothing is mocked.`, `Drawn from the matrix itself.`, `Grades copied from the matrix.`, …). Build provenance
lives in the registry and the PNG `Source` chunk / SVG comment, not in the caption.

`check_figures.check_captions()` — run by `make_all.py --check` in every mode and wrapped by
`tests/docs/test_caption_badges.py` — splits the trailer on ` · `, takes each clause's label (the text before
its first glyph) and resolves it in order: (1) the exact Capability text of a matrix row; (2) the spec's own
`extra["model_rows"][label]` (a row name or a list); (3) `matrix_parse.CAPTION_ALIASES`, a frozen
list of the labels of 47 older captions. A label that resolves nowhere, a glyph that differs from the
row's headline, or a glyph in a no-badge trailer is an error. Nobody adds to that list: a new caption uses (1) or (2).

### Data and provenance

- Everything except the data charts comes from the simulator at the parameters given in the caption.
- `sim/data/source_power_vs_wavelength.csv` lists the published source powers on the landscape figure, one
  citation and URL per row (see `sim/data/README.md`); the Future section's landscape charts read the same file.
  It is the only copy of this dataset. `history/litho_tools.csv` is the only tool dataset;
  `future/readiness.csv` the only readiness dataset.
- `diagrams/data/presets.json` holds every `SourceConfig` preset's wavelength, how it is set and the family's
  matrix row; `make_spectrum_strip.py --refresh` rebuilds it from the engine and `--check` compares.
- A chart that mixes measured values with assumed, announced or projected ones tells them apart by the mark (filled
  for measured, hollow or dashed for the rest) or in words in a table beside it, and names the marks in its key or caption.
- The `masks-ls-geometry-fix` figure re-draws the v1 rasterization from the v1 source code. Its caption
  says that it is re-drawn, not simulated.

### Where the picture is seen

| Surface | Light / dark | Animation | Lightbox |
|---|---|---|---|
| The site (Material) | the `#gh-*` fragment or the `<picture>` source; the reader's scheme toggle | CSS keyframes play; `layout.js` swaps to the still under reduced motion, the footer toggle and print | every figure except those with a narrow twin (`huv-no-zoom`) |
| github.com | `#gh-*` fragments honoured; README `<picture>` follows the OS scheme | SVG keyframes play; GIFs loop; the in-file reduced-motion rule applies | none |
| Apps / previews | whichever variant the renderer picks | usually the still | none |

### Adding a figure

1. Write `compute` and `draw` in the matching `fig_*.py` (or a `generator()` in the matching schematic
   script). Use `style` / `svgkit` helpers only, with colours from `tokens`, no ad-hoc values.
2. `register(FigureSpec(...))` / `register(AssetSpec(...))` with alt text, a caption that ends in the Model
   trailer (resolving through `extra["model_rows"]` where a label abbreviates a row), `kind` and `pages`.
3. Run `make_all.py --only <name>` (or the script), look at both variants, then paste the `--catalog` snippet into
   the page and run `make_all.py --sync-embeds --pages <that page>`.
4. Run `make_all.py --check`, `pytest tests/docs/test_caption_badges.py` and `mkdocs build --strict`.

## The legend, the matrix map and the marker tables

* `reference/make_legend.py` prints the four-cell grade legend, led by `<!-- huv-table: stack -->` so it stacks on phones (`--check` compares the two copies in
  `docs/index.md` and `README.md` between `<!-- huv-legend:start -->` /
  `<!-- huv-legend:end -->`; `--write` replaces them).
* `reference/make_matrix_map.py` draws one entry per matrix row, led by the marks of its grade, and a phone twin in
  two columns; `--check` asserts one entry per row, the legend's counts, and labels that end before their neighbour.
* `history/make_history_figures.py --table`, `future/check_readiness.py --table` and `make_all.py --tables`
  print the other marker tables as column-0 GFM (the readiness ladder led by `<!-- huv-table: stack -->`, like the
  legend, so its four columns stack on phones), to paste between the markers; `--write` replaces the table in the
  page, which is what the nightly run does before it compares.
