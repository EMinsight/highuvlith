# Contributing to highuvlith

Thanks for helping. highuvlith is a lithography simulator whose central rule is that
**honesty is the product**: every capability is graded by what the code actually computes,
and the documentation never claims more. Most of this guide is about keeping it that way.

- [Build from source](#build-from-source)
- [Tests and lints](#tests-and-lints)
- [What CI checks and how to run it locally](#what-ci-checks-and-how-to-run-it-locally)
- [The honesty rules](#the-honesty-rules)
- [Scientific rigor](#scientific-rigor)
- [Documentation](#documentation)
- [GitHub-safe math](#github-safe-math)
- [Pull requests](#pull-requests)
- [Documentation backlog](#documentation-backlog)
- [Maintainers: releasing and GitHub Pages](#maintainers-releasing-and-github-pages)

Orientation: [docs/architecture.md](docs/architecture.md) maps the workspace,
[docs/extending.md](docs/extending.md) has step-by-step recipes for new source families,
optical systems and process modules, [docs/capability-matrix.md](docs/capability-matrix.md)
is the status ledger, and [docs/roadmap.md](docs/roadmap.md) lists what is planned.

## Build from source

The five-line build is in the README's [Quick start](README.md#quick-start) and is the same
on the [getting-started page](docs/getting-started.md) and in [examples/](examples/README.md):
a stable Rust toolchain ([rustup](https://rustup.rs)), Python 3.10 to 3.14 (CI tests 3.12
and 3.13), `pip install maturin numpy`, then `maturin develop --release` inside an active
virtualenv. highuvlith is **not published on PyPI yet**. Notes for development:

- `maturin develop` (without `--release`) compiles faster but runs the physics much slower;
  use it for quick edit-test cycles. `maturin develop --extras dev` also installs the test and
  lint tools.
- `pip install ".[viz]"` from the checkout builds an optimized wheel through maturin (this
  still needs the Rust toolchain). The extras in `pyproject.toml` are `viz` (matplotlib),
  `interactive` (plotly, polars), `notebook` (ipywidgets), `hdf5` (h5py), `dev` (pytest,
  pytest-cov, pytest-timeout, ruff, mypy) and `all`.
- The CLI and the desktop GUI are plain Cargo binaries: `cargo build --release -p
  highuvlith-cli` (then `target/release/highuvlith --help` — simulate, sweep, deep, optimize,
  throughput, sources, materials) and `cargo run --release -p highuvlith-gui`.
- `highuvlith-core` has two default Cargo features: `parallel` (Rayon) and `image-export`
  (PNG/TIFF). Both are optional; CI also tests the crate with each of them switched off.

## Tests and lints

CI (`.github/workflows/ci.yml`) runs the following; run them before opening a pull request:

```bash
cargo fmt --check
cargo clippy -- -D warnings                          # library targets of every crate, GUI included
cargo test --workspace --exclude highuvlith-gui
cargo test -p highuvlith-core --no-default-features  # also: --features parallel / image-export
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --exclude highuvlith-gui
cargo audit                                          # accepted advisories, with reasons: .cargo/audit.toml

maturin develop --extras dev,viz && pytest tests/python/ -v --timeout=120
ruff check python/
mypy python/highuvlith/ --ignore-missing-imports
```

The example notebooks are executed headlessly in CI as well
(`pip install matplotlib jupyter nbconvert`, then for each notebook in
`examples/notebooks/`:
`MPLBACKEND=Agg jupyter nbconvert --to notebook --execute --stdout <notebook> > /dev/null`).

Benchmarks are Criterion benches: `cargo bench -p highuvlith-core` (reports land in
`target/criterion/`; the aerial-image bench is
`crates/highuvlith-core/benches/aerial_benchmark.rs`).

What the test tiers pin:

| Tier | Where | What it pins |
|---|---|---|
| Unit tests | `#[cfg(test)]` in every module | Constructors reject bad input; fixture values; invariants (weights sum to 1, symmetry, bounds) |
| Analytical validation | `crates/highuvlith-core/tests/analytical_validation.rs` | Closed forms: Fresnel/Brewster/quarter-wave, the coherent three-beam image through focus |
| Imaging validation | `crates/highuvlith-core/tests/imaging_validation.rs` | SOCS against an independent Abbe summation, resolution limits, focus behaviour, determinism |
| Vector imaging | `crates/highuvlith-core/tests/vector_pupil.rs`, `vector_imaging.rs` | TE/TM two-beam closed forms, energy statements, film entrance, engine-level vector images |
| Property-based | `crates/highuvlith-core/tests/proptest_physics.rs` | Physical bounds over random inputs |
| Python | `tests/python/` | Bindings, the `api` helpers, per-family source physics, error mapping |
| Stub drift | `tests/python/test_stub_drift.py` | `python/highuvlith/_native.pyi` lists every member of the compiled module |
| Docs examples | `tests/docs/test_site_examples.py` | Every verified Python example in `docs/` and `README.md` runs and prints its recorded output (numbers within a small tolerance) |
| Docs consistency | `tests/docs/test_rosetta.py`, `test_toml_keys.py`, `test_caption_badges.py` | The canonical run gives the same numbers in Python, the CLI and the reference page; every TOML key a page lists exists; every figure caption's `Model:` grade equals its matrix row |
| CLI examples | `crates/highuvlith-cli/tests/examples.rs` | Every `examples/*.toml` runs end to end through the CLI |

House rules for tests:

- Keep them fast: a Rust test should take well under ~3 s in a debug build and a Python
  test under ~5 s. Use small grids.
- A test that encodes a past bug (for example `test_default_photon_density_matches_source_trait`,
  which pins a former 1000× photon-density slip) is never weakened; if it must change,
  explain the history in a comment.
- Every new PyO3 class, function or method needs its entry in `_native.pyi`, or the stub
  drift test fails.
- `cargo clippy --all-targets` is not clean yet (a few lints in older test code); please do
  not add new ones. CI enforces clippy on library targets only.

`.pre-commit-config.yaml` wires rustfmt, clippy, `ruff` and `ruff format` into
`pre-commit` (`pip install pre-commit && pre-commit install`). CI does not enforce
`ruff format` yet. The lint rules for the package are listed in `python/ruff.toml`, because
ruff's default set changes from version to version.

## What CI checks and how to run it locally

Every documentation gate runs from the repository root. The docs toolchain lives in its own
virtualenv (`python -m venv .venv-docs && .venv-docs/bin/pip install -r docs/requirements-docs.txt`;
MkDocs stays on 1.x because MkDocs 2 drops the plugin and theme system the site is built on);
the figure checks import the figure modules, so they run with the project venv after
`pip install -r docs/figures/requirements-figures.txt`. `scripts/docs_gates.sh <checkout>
[--examples] [--qa]` runs the whole list and ends with `N failed gate(s)`.

Two jobs can turn red without a change in the repository: the Rust jobs use the stable
toolchain, which gains lints with each release, and Security Audit reads the current advisory
list. Both then tell you something true. `ruff`, `mypy`, lychee and the docs tools are pinned;
raise those versions on purpose.

| CI job · step | Command | What it enforces |
|---|---|---|
| docs-content · Status lines | `for f in $(find docs -name '*.md' ...); do grep -q '^\*\*Status:\*\*' "$f"; done` (the loop is in `ci.yml`) | every technical page outside the index, narrative, playground and infrastructure trees opens with a `**Status:**` line |
| docs-content · GitHub-safe math | `python scripts/check_docs_math.py docs/ README.md CONTRIBUTING.md` | display math in ```` ```math ```` fences, no backslash-punctuation inside `$…$`, no bare dollar signs |
| docs-content · badges and forms | `python scripts/check_docs_badges.py docs/ README.md` (`--strict --pages <your pages>` while you work) | grade glyphs only where the matrix says, Status-line form and matrix link, no `=== "tab"` syntax, mermaid fences only on allow-listed pages (`scripts/mermaid_allowlist.txt`), `<details markdown="1">` form under `docs/`, no silently unchecked example output |
| docs-content · script tests | `python -m pytest scripts -q` | the math and badge linters' own fixtures, and `scripts/publish.sh` in temporary repositories (needs git and rsync) |
| docs-content · links | `lychee --offline --include-fragments --extensions md README.md CONTRIBUTING.md docs/` | every relative link and `#fragment` in Markdown resolves (lychee 0.24) |
| docs-site · hooks | `python -m pytest docs/hooks -q` | the MkDocs hooks (status badges, page kit, repo links, pending nav) and `test_tokens.py` (the CSS token block equals `docs/figures/tokens.py --css`) |
| docs-site · JavaScript | `node --test docs/javascripts/tests/*.test.mjs` | the playground physics and the layout helpers |
| docs-site · strict build | `HUV_DOCS_STRICT_NAV=1 NO_MKDOCS_2_WARNING=true mkdocs build --strict --site-dir site/highuvlith` | any warning fails: a nav entry without a page, a missing image, an unresolved anchor |
| docs-site · built links | `python scripts/check_site_links.py site/highuvlith` | every link, image, script and `#place` inside the built pages exists, whatever a hook, a template or raw HTML wrote |
| docs-site · visual QA | `python3 scripts/serve_site.py 8793 --bind 127.0.0.1 --directory site &` then `node scripts/qa_site.mjs --site http://127.0.0.1:8793/highuvlith --modes light,dark,print,phone,phone-dark --sample --a11y` | no serious axe finding, no horizontal scroll, no MathJax error, no broken image, one visible variant per light/dark pair, every clipped block has its overflow cue, every python fence has its marker (page-form findings warn until `HUV_QA_STRICT=1`) |
| docs-examples · verified examples | `maturin develop --release && cargo build --release -p highuvlith-cli && pytest tests/docs/test_site_examples.py -q` | every `<!-- verify-example -->` block in `docs/` and `README.md` runs and prints its recorded output |
| docs-examples · figure registry | `python docs/figures/sim/make_all.py --check` | both variants of every simulator figure exist within their size caps, every listed page embeds the canonical block, every caption's `Model:` label resolves to a matrix row with the matrix's glyph, the legend blocks and the matrix tile map match the matrix, the readiness CSV matches the matrix |
| docs-examples · assets | `python docs/figures/check_figures.py --check` | the same for the narrative, schematic and animated assets (`AssetSpec`): light/dark pairs, animated files with a still, pinned hashes of the GUI captures |
| docs-examples · legend, map, readiness | `python docs/figures/reference/make_legend.py --check && python docs/figures/reference/make_matrix_map.py --check && python docs/figures/future/check_readiness.py` | the generated legend counts, the tile map and the readiness ladder are regenerated from the matrix and compared |
| docs-examples · consistency | `pytest tests/docs --ignore=tests/docs/test_site_examples.py -q` | the canonical run across front ends, TOML keys, caption grades, the matrix grammar, embed paths, plot colours |
| pages.yml (pushes to `main`) | `scripts/publish.sh --check` | the hooks, the JavaScript tests and the strict build again; the site staged in `docs/` is complete and built from the sources next to it (see [Maintainers](#maintainers-releasing-and-github-pages)) |
| docs-figures (nightly, non-blocking) | `python docs/figures/sim/make_all.py --verify --require cli`, then `python docs/figures/check_figures.py --platform-independent --regenerate && git diff --exit-code -- $(python docs/figures/check_figures.py --platform-independent)` | every figure's `compute()` and its physical asserts run (nothing drawn); the platform-independent SVGs, `presets.json` and the marker tables regenerate byte-identically |
| local only | `scripts/docs_gates.sh <checkout> --figures` | regenerates every figure on the figure machine and diffs `docs/assets/images` (PNG, APNG and GIF depend on font and library versions, so CI never renders them) |

## The honesty rules

Every capability carries one of four grades. [docs/capability-matrix.md](docs/capability-matrix.md)
is the single source of truth for them.

| Badge | Grade | Meaning |
|---|---|---|
| ✅ | Implemented | Computed by code, covered by tests, physics validated against analytical results |
| 🔶 | Simplified | Runs end-to-end with documented approximations or reduced dimensionality; the assumption is stated inline wherever the capability is described |
| 🧪 | Theoretical | Parameterized and runnable, but models speculative physics; outputs are research projections, not validated engineering |
| 🗺️ | Planned | Not in code; roadmap only; never described in prose as if it runs |

The grade shows up in four places, and they must agree:

1. the `//! # Model status` section of the module's header doc (every core module has one,
   next to `//! # Key equations`);
2. the row in [docs/capability-matrix.md](docs/capability-matrix.md);
3. the first line of the capability's documentation page:
   `**Status:** <badge> <Name> — <one-sentence justification>` (CI checks that every
   technical page has it; index pages, the capability matrix and the narrative site
   sections are exempt);
4. the "Model coverage" tables on source and process pages, where every struct field is
   tagged `live` (enters a computation), `stored (inert)` (carried and exposed, no consumer
   yet) or `planned` (not a field yet).

**Same-PR rule:** a change to what a module computes updates the module header, the
capability-matrix row and the page's Status line in the same pull request. When a roadmap
item lands, delete it from [docs/roadmap.md](docs/roadmap.md) in that pull request too.
Never describe a planned capability as if it runs, and never round a Simplified grade up to Implemented.

How a capability changes grade — one pull request, five places:

```mermaid
flowchart LR
    code["Code + tests"] --> header["Module header"]
    header --> row["Matrix row"]
    row --> status["Page Status line"]
    status --> roadmap["Roadmap item deleted"]
    roadmap -. "one pull request" .-> code
```

The same diagram is on [docs/extending.md](docs/extending.md#how-a-capability-changes-grade); the
[reference index](docs/reference/index.md#how-a-capability-changes-grade) gives the steps in
words. Figure captions carry the grade too: every `Model:` clause names a matrix row, and
`make_all.py --check` fails when its glyph differs from the row's, so a regrade that forgets a
caption does not build.

## Scientific rigor

- Use textbook or peer-reviewed physics, and write the key equations into the module header.
- Cite a reference only when you are certain of its details (authors, journal, volume,
  year). If you are not, describe the provenance generically ("standard 1D FEL theory",
  "Kramers' law"). A fabricated citation is the worst possible contribution.
- Every new formula gets a fixture test whose expected numbers were computed independently
  of the implementation (by hand, or with a separate NumPy/SciPy script you mention in the
  test), plus limit or scaling tests (for example "doubling γ quarters λ").
- Use CODATA constants; the shared ones live in
  `crates/highuvlith-core/src/source_models/physics.rs`.
- Prefer quantities derived from machine parameters over stored numbers. When a value is a
  projection or an assumption, say so in the code comment and in the docs.
- Units: lengths in nm unless the field name says otherwise (`_um`, `_mm`, `_m`), energies
  in eV or keV (the name says which), doses in mJ/cm², powers in W.

## Documentation

The site at <https://sonoransun.github.io/highuvlith/> is built with
[MkDocs](https://www.mkdocs.org/) and [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/)
from the `docs/` folder; every page also reads as plain Markdown on github.com, and both
surfaces must look right. The toolchain is pinned in `docs/requirements-docs.txt`; use a
separate virtualenv:

```bash
python -m venv .venv-docs
.venv-docs/bin/pip install -r docs/requirements-docs.txt
.venv-docs/bin/mkdocs serve                   # live preview at http://127.0.0.1:8000
.venv-docs/bin/mkdocs build --strict          # what CI runs; any warning fails
```

- `HUV_DOCS_STRICT_NAV=1` turns nav entries whose page is missing into errors (CI sets
  it); without it the `docs/hooks/pending_nav.py` hook skips them with an INFO message.
  `NO_MKDOCS_2_WARNING=true` silences Material's MkDocs 2 notice.
- New pages need an entry in the `nav:` section of `mkdocs.yml`.
- Link between pages with relative links (`./pipeline.md`, `../sources/lpp.md`). Links to
  code or examples outside `docs/` (`../crates/highuvlith-core/src/aerial.rs`,
  `../../examples/sim.toml`) are rewritten to GitHub URLs on the site by
  `docs/hooks/repo_links.py`, and only when the target exists, so a typo fails the build.
- Never link `CLAUDE.md`; it is not documentation.
- The narrative sections (`docs/history/`, `docs/nodes/`, `docs/future/`) follow
  additional rules: every fact is verifiable and listed under "References", images are our
  own (SVG/PNG written by the scripts under `docs/figures/` — nothing is hand-drawn, see
  `docs/figures/README.md`) and must work in light and dark mode, and simulator examples are
  marked with a `<!-- verify-example -->` comment and run before they are committed.
- Pages that describe a capability link its capability-matrix grade and never imply the
  simulator does more (there is no mask-3D/EMF model, for example).

### Writing a docs page

The one-screen version; the anatomy below is the long form, and `scripts/check_docs_badges.py` enforces most of it.

- [ ] **Grades are copied, never typed.** Only the four names Implemented, Simplified, Theoretical and Planned, each with the glyph and words of its matrix row; no claim exceeds its row. "Roadmap" is a page, never a grade.
- [ ] **Every number has a source:** a recorded output, a figure's `compute()`, a matrix row or a cited reference. Recorded outputs and CLI transcripts come from the runner (`--update-outputs`, diff reviewed), never from the keyboard.
- [ ] **Status line** on every technical page: `**Status:** <glyph> <Grade> — <one clause of at most 40 words> · [matrix](capability-matrix.md#<domain>)`. A split grade is `<headline> (<glyph> <qualifier of at most five words>)`.
- [ ] **Lead** of at most 60 words that ends in a verdict ("use it for …, not for …"); its first sentence is short, holds no code and says what the page is about, because the site sets it large under the title. Symbols and acronyms are defined in words at first use.
- [ ] **Verified examples:** the marker directly above every `python` fence, the output as the next block; marker, fence and output move as one block.
- [ ] **Math:** display math in `math` fences; no `\,` `\;` `\%` inline; no math in table cells.
- [ ] **Headings and links:** the H1 equals the nav title, one H1, no skipped level, no glyph in a heading. Before renaming a heading, grep `<page>.md#<slug>` and keep the slug or add `<a id="old-slug"></a>`. Source TOML keys stay under the H2 `## TOML keys`.
- [ ] **Tables:** at most 6 columns, cells of at most 25 words, one table per H2, units in the header row. A wide table or one with sentences in it takes the `<!-- huv-table: … -->` hint on the line above; a small table of figures needs none. A paragraph in italics directly below is the table's note.
- [ ] **Two surfaces:** the page reads well as plain Markdown on github.com: notes are quotes (rule 8 below), no content tabs, no attr_list, no Markdown inside a figure caption; README and this file use only GitHub Markdown.
- [ ] **Plain characters:** straight quotes, ordinary spaces and `[4]` for a citation. The site sets the typographic quotes, keeps a number beside its unit and links the citation to its entry.
- [ ] **Captions and alt text live in the figure spec;** generated blocks (`huv-legend`, `rosetta`, `dose-table`, `readiness-table`, `tool-table`, `huv-tokens`) are rewritten by their writers. Neither is edited on the page.
- [ ] **Voice:** one name per thing (the matrix's Capability text), no self-praise, at most one `as of <Month Year>` per page.
- [ ] `scripts/docs_gates.sh . --examples` passes.

### Documentation page anatomy

Every page family has a fixed skeleton, identical on the site and on github.com:

1. `description:` front matter; the H1 is the nav title; no badge or parenthetical in any heading.
2. Technical pages open with `**Status:** <badge> <Name> — <justification> · [matrix](capability-matrix.md#<domain>)` (plain Markdown; the site hook styles it).
3. A short lead, then the figure that shows the subject. On a source or process page the block `<div class="huv-physics" markdown>` holds the mechanism drawing, the engine figure, the table "What is modelled" and the line "Same thing elsewhere".
4. Each claim paragraph is followed directly by the one figure that supports it; figures are `<figure markdown="span">` blocks pasted from `make_all.py --catalog`, with a light/dark pair (`#gh-light-mode-only` / `#gh-dark-mode-only`) and an HTML `<figcaption>` ending in `<em>Model: <matrix row> <glyph>; <approximations>.</em>`.
5. Display math in ```` ```math ```` fences, one idea per fence; at most one table per H2, no math in table cells.
6. One coverage table (Field · Unit · Consumed by · Status) per model on technical pages. The front ends follow each other under their own headings (Use it in Python, then CLI and TOML; `## TOML keys` on a source page), Rust in a folded block, never in content tabs.
7. Long-but-necessary content (validation, full formulas, flowchart fallbacks, behaviour changes) goes in `<details markdown="1">`, `<summary>` on the next line, a blank line, the content at column 0, a blank line, `</details>` — the one collapsed-block device; `???+ success "Output"` / `??? success "Output"` is reserved for recorded outputs.
8. A caveat or an aside that stands apart from the argument is a note: a quote that opens with its title in bold, `> **Why 157 nm did not happen.** The F₂ laser …`, or with `**Myth: …**` for a misconception. Never two notes in a row; `success "Output"` is the only admonition.
9. Grade glyphs appear at most once per sentence; glyph + word ("✅ Implemented") only in Status lines, at-a-glance tables, caption trailers and the legend.
10. Mermaid only for process loops, decision trees and `<details>` fallbacks, and only on the pages `scripts/mermaid_allowlist.txt` lists; everything else is a generated SVG or a table.
11. Colour means something. Amber is the voice of the site and marks the reader's place, blue is a link, the four grade colours are only ever a grade, and the violet-to-cyan spectrum is only ever wavelength. A box is something to click or a passage that stands apart; hairline rules and space hold everything else.
12. Pages end with Key takeaways (narrative) and a plain-Markdown **Where next** line, then References. The site shows that line as "Related", without the pages that its Previous and Next cards name.
13. README.md and this file are GitHub-only: `<picture>` for light/dark, bare `<details>`, GFM tables, no admonitions, no attr_list.
14. Animations rest on a designed still, respect `prefers-reduced-motion` and never autoplay sound or video.
15. The docstring of `docs/hooks/page_kit.py` lists every form the site gives to plain Markdown: notes, tables, labelled paragraphs (`**What highuvlith models here.** …`), indexes, closing links. `docs/hooks/typography.py` does the same for quotes, spaces and citations. `scripts/qa_site.mjs` screenshots and asserts the rendered site.

### Verified examples

Every fenced `python` block in `docs/**/*.md` and `README.md` carries a comment on the line
directly above its fence, `<!-- verify-example -->` or `<!-- example-skip: reason -->`. CI
runs the verified ones in a fresh interpreter and compares their printed output with the
recorded one:

```bash
maturin develop --release  # release build required, see below
pytest tests/docs/test_site_examples.py -q
python tests/docs/test_site_examples.py --update-outputs  # after an intended numeric change
```

- The recorded output is the next non-blank block after the fence. On docs pages it is a
  `???+ success "Output"` admonition (`???` when longer than six lines) holding an indented
  ```` ```text ```` fence; in `README.md` it is a bare ```` ```text ```` fence with no lead-in
  line. Nothing is ever placed between a fence and its output, and the rule holds inside
  `<details>` too.
- Build the extension in **release** mode: each example has a 60 s limit, and at least one
  (the volumetric-exposure example) takes longer than that in a debug build. To run them
  against a debug build anyway, raise the limit with `HUV_EXAMPLE_TIMEOUT=300`.
- Run `--update-outputs` only after a deliberate numeric or format change, and review the
  diff line by line; moving an example between pages moves marker, fence and output as one
  block.
- Every API member a page names must appear in a passing verified example or in a figure's
  `compute()`; otherwise the page says "Rust-only" or "not exposed".

### Figures

Every image under `docs/assets/images/` is written by a script under `docs/figures/` — the
simulator figures by `docs/figures/sim/fig_*.py` (`FigureSpec`: a `compute()` that calls
the engine and a `draw()`), the narrative, schematic and animated assets by the section
scripts (`AssetSpec`), the GUI media from real `--screenshot` captures composed by a Pillow
script. Nothing is hand-drawn and nothing is mocked. [docs/figures/README.md](docs/figures/README.md)
is the reference; the rules that matter when you touch a figure:

- `alt` and `caption` live in the spec and are canonical: pages embed the block that
  `make_all.py --catalog` prints, `--sync-embeds --pages <page>` rewrites existing embeds,
  and a hand-edited caption fails `make_all.py --check`. The `pages=` tuple is enforced:
  every listed page must embed the figure.
- Every figure is a light/dark pair rendered through `docs/figures/tokens.py` (one palette
  for CSS, SVG and matplotlib); docs pages use the `#gh-light-mode-only` /
  `#gh-dark-mode-only` idiom, README uses `<picture>`.
- The caption's `Model:` clause names a capability-matrix row (or maps to one through the
  spec's `extra["model_rows"]`); `--check` fails on a glyph that differs from the row's.
- Animations are two-layer animated SVGs (CSS keyframes, a reduced-motion rule inside the
  file) or APNGs written by the frame-list writer, always with a designed still; the README
  may use a GIF. Per-kind size caps and the per-page motion budget are enforced by
  `check_figures.py --check`.
- Regenerate with `python docs/figures/sim/make_all.py` (the extension built in release
  mode, the CLI built for the front-end figures) and the section scripts; the figure machine
  recorded in `docs/figures/README.md` is the renderer of record, and CI never regenerates a
  raster.

The step-by-step recipe for changing one figure (find the spec, re-render it, check, sync the
embeds) is under "Changing a figure" in [docs/extending.md](docs/extending.md#changing-a-figure).

### Dark mode and figures

The site opens in dark mode, so most readers see the dark variant of every figure first.

- **Check both variants at display width, dark first.** A page figure is read about 782 px
  wide, the inside of its card on a 1400 px window, and about 340 px wide on a phone. On the
  desktop aim for labels of 13 px and nothing under 11 px; look at the dark variant at both
  widths, then the light one.
- **Colours come only from `docs/figures/tokens.py`.** The card surface (`#1a1a19` in the dark
  scheme, white in the light one) is also the figure surface, baked into halos and marker
  outlines; never hard-code a colour.
- **Loop policy.** An animation plays at most three times and then rests on its designed
  still; at most one raster animation autoplays per page, and GIFs are for the README only.
  The site shows the still under reduced motion, the footer motion toggle and print. The
  details per format are in [docs/figures/README.md](docs/figures/README.md).
- **Placeholders.** A page that needs a figure that is not registered yet may hold
  `<!-- huv-embed: <spec-name> -->` on its own line, after the sentence that introduces it;
  the figure's spec adds the page to `pages=`, and the placeholder is replaced by the block
  `make_all.py --catalog --pages <page>` prints before the pull request merges
  (`grep -rn "huv-embed:" docs README.md` must print nothing on `main`).
- **Screenshots.** GUI images are real captures: the commands are listed under
  [Running](docs/gui.md#running) on the GUI page, `docs/figures/gui/make_gui_media.py`
  composes the annotated pairs from them and `--check` verifies their pinned hashes. Nothing
  is mocked or retouched. For the site itself,
  `node scripts/qa_site.mjs --site <url> --modes light,dark,print,phone --sample --out <dir>`
  takes headless screenshots per page and mode and asserts the rendered pages.

### Accessibility

The site targets WCAG 2.2 level AA. [docs/reference/accessibility.md](docs/reference/accessibility.md) is
the public statement of what was tested and what is known not to conform; update it in the pull request
that changes something it describes. The gate is axe-core 4.14.1, vendored under `scripts/cdp/vendor/`,
run by `scripts/qa_site.mjs`. `scripts/docs_gates.sh . --qa` and CI run it on the 16-page sample in
every screen mode:

```bash
node scripts/qa_site.mjs --site http://127.0.0.1:8000/highuvlith --sample --a11y        # against mkdocs serve
node scripts/qa_site.mjs --site <url> --all --a11y-only --modes dark,light,phone-dark,phone --out <dir>   # every page
node scripts/qa_site.mjs --self-test                                                    # the asserts fire on fixtures
```

What a rule engine cannot judge has a script of its own, with real key presses; run it after a change to the header,
the menu, the figure viewer or an explorer:

```bash
node scripts/keyboard_walk.mjs --site <url>            # thirteen pages at 1280 px: focus, search, viewer, switches, explorers
node scripts/keyboard_walk.mjs --site <url> --phone    # the same at 390 px, with the menu
```

Both load the pages they test. A reader loads only the first one: after that the theme fetches the page behind a link and
swaps it in. A script that runs once, or that looks for a file beside the page, works in every other test and fails
there, so run this after a change to a script or a template:

```bash
node scripts/swap_check.mjs --site <url> [--phone]     # thirteen pages (--all: every page), loaded and reached by a link: what differs
```

Critical and serious findings fail the build. Moderate and minor findings are warnings, even under
`--strict`. The raw results are in `<out>/a11y-raw.json`. `A11Y_ALLOW` in `scripts/cdp/qa_lib.mjs` is
only for upstream defects the site cannot fix, one commented entry each. Findings inside the explorer
widgets (`.huv-calc`) block like any other. A page author's part:

- **Alt text says what the figure shows**, in the figure spec, never "image of". No figure is decorative.
- **One H1, no skipped heading level, text in every table header cell** (an empty first header fails).
- **Link text names its destination** ("the capability matrix", not "here"). A bare "link" belongs only
  in a reference entry, where the citation around it gives the context.
- **Colour is never the only cue.** Grades are glyph plus word, and the stylesheet underlines text links;
  do not switch the underline off for a new component unless it is a button, card or pill.
- **Motion:** animated figures rest on a still and loop at most three times. `page_kit.py` adds the pause
  button next to each one, so do not add your own.
- **Controls are real `<button type="button">` elements with visible text**, at least 24 × 24 CSS px.

## GitHub-safe math

GitHub applies Markdown backslash-escape processing inside `$…$` and `$$…$$` before the
math is typeset: `\,` becomes `,`, `\{` becomes `{`, `\\` becomes `\`, and `\%` becomes
`%`, which TeX reads as a comment that swallows the rest of the line. The MkDocs site is
not affected, so these breakages only show on github.com. Therefore:

- **Display math** goes in a fenced block that opens with ```` ```math ```` and closes
  with ```` ``` ````. GitHub renders it verbatim, and the site renders it exactly like
  `$$…$$`.
- **Inline math** contains no backslash followed by punctuation: drop `\,` `\;` `\!`
  (use a space or nothing), write `\lbrace` / `\rbrace` instead of `\{` / `\}` and `\Vert`
  instead of `\|`, and never write `\%` — put the percent sign outside the math
  (for example `$0.6$ %`). Letter macros such as `\lambda`, `\frac`, `\sqrt` and
  `\mathrm` are fine.
- A literal dollar sign in prose is written `\$`, so it is not read as math.
- Two equations on one line stand `\qquad` apart. On a phone the site sets them below each other, and it breaks a line
  that is still too wide before a relation, a plus or a factor (`docs/hooks/formulas.py`).

The linter enforces this (CI runs it on `docs/`, `README.md` and this file and fails on any finding):

```bash
python scripts/check_docs_math.py docs/ README.md CONTRIBUTING.md   # report; exit 1 on findings
python scripts/check_docs_math.py --fix --fix-inline docs/my-page.md
```

`--fix` converts `$$` display blocks to `math` fences; `--fix-inline` applies the safe
inline rewrites. Anything else it reports (such as `\%`) is fixed by hand.

## Pull requests

- Branch from `main` and keep pull requests focused.
- In the description, say what changed and why, and give the validation evidence: the
  tests you added, the numbers they pin, and where the independent reference values came
  from.
- New source families, optical systems and process modules follow the recipes in
  [docs/extending.md](docs/extending.md) (model file, trait implementation, `SourceKind`
  wiring, Python factory and stub, CLI TOML, example config, docs page, matrix row, tests).
- Commit messages: a short imperative summary line, then a body that explains why.

Checklist before you open the pull request:

- [ ] the commands under [Tests and lints](#tests-and-lints) pass
- [ ] the same-PR honesty updates are done: module header, matrix row, page Status line, roadmap, captions
- [ ] `_native.pyi` covers new bindings
- [ ] new TOML keys are documented in [docs/configuration.md](docs/configuration.md) and on the family's page
- [ ] if you touched docs: the strict build, the math linter, `check_docs_badges.py`, lychee and the verified examples pass (`scripts/docs_gates.sh . --examples`)
- [ ] if you touched a figure: the generator and its outputs are committed together and `make_all.py --check` passes
- [ ] a corrected number goes to the matrix audit log

By contributing you agree that your contributions are licensed under the
[MIT License](LICENSE).

## Documentation backlog

Open documentation work lives here, not on the public [roadmap](docs/roadmap.md), which lists
simulator capabilities only. None of these items changes a capability claim; pick one up and
delete it in the pull request that fixes it.

**Reading by other means**

- No screen reader has been tried (NVDA, JAWS, VoiceOver, TalkBack), nor the keyboard in Safari, nor Windows High
  Contrast itself, nor a touch device. The scan and the keyboard walk run in headless Chrome.
- Abbreviations explain themselves on hover or tap, never from the keyboard.

**Width**

- Two in three SVG drawings (68 of 104) set their labels at about 5 px on a phone and can be read there only after a
  tap. The section pages have narrow twins; draw more, first for the pages with the most drawings (`nodes/22-to-10nm`,
  `future/beyond-euv`, `nodes/litho-math`, `history/excimer-duv`, `future/accelerator-light-sources`).

**Figures and examples**

- No ghost figure in the notebooks and no ghost panel in the CLI output gallery.
- GUI capture pairs set `single = False` after the `AssetSpec` is built (`make_gui_media.py`); give the registry an
  explicit pair flag for captures.

## Maintainers: releasing and GitHub Pages

<details>
<summary>Releasing</summary>

1. Before the first release, configure a trusted publisher for the `highuvlith` project on
   PyPI (repository `sonoransun/highuvlith`, workflow `release.yml`). The package has not
   been published yet, and without this the last job fails.
2. Check that the runner labels in `release.yml` are still offered by GitHub, notably
   `macos-26-intel`, used for the x86_64 macOS wheel. GitHub retires older macOS images
   periodically (`actionlint .github/workflows/*.yml` knows the current labels).
3. Bump `version` in `pyproject.toml` and in the four `crates/*/Cargo.toml` manifests
   together.
4. Tag the release commit `vX.Y.Z` and push the tag. `.github/workflows/release.yml` then
   builds optimized wheels with `PyO3/maturin-action` (x86_64 and aarch64 Linux manylinux,
   aarch64 and x86_64 macOS, x86_64 Windows; `--find-interpreter` within `requires-python`,
   no sdist) and publishes them to PyPI with trusted publishing (`id-token: write`, no API token).
5. In the notes of the first release, name the physics fix of 10 October 2026: the Gaussian
   spectral-line sampler used a width √2 too large (σ = FWHM/(2√ln 2) instead of
   FWHM/(2√(2 ln 2))). It is pinned by `test_gaussian_line_sampler_fwhm` and recorded in the
   capability matrix's audit log.

The Rust crates are not published to crates.io.

</details>

<details>
<summary>Publishing the repository and the site</summary>

The repository <https://github.com/sonoransun/highuvlith> is a published copy of the development tree, and
<https://sonoransun.github.io/highuvlith/> is served from it. `scripts/publish.sh` prepares both in a local
clone of the repository; committing and pushing stay manual:

```bash
git -C ../highuvlith-public pull --ff-only            # start from what GitHub has
scripts/publish.sh ../highuvlith-public --dry-run     # list what would change
scripts/publish.sh ../highuvlith-public               # copy the tree, build the site, stage it
cd ../highuvlith-public && git add -A && git commit -m "Update" && git push
```

- It publishes every file git would track, dotfiles included, so `.gitignore` decides. Files that the project
  no longer has are removed from the clone and listed.
- It builds the site with `mkdocs build --strict` from exactly these files and puts the result into the clone's
  `docs/`, next to the sources. Images, styles and scripts are already there and are not copied twice. The first
  real run installs the docs toolchain into `.venv-docs`; until then a dry run uses a temporary copy.
- If the build fails, or if the clone has uncommitted changes, it stops before it writes anything.
- `docs/` of the development tree never holds built files. In the clone nobody edits them; `docs/site-build.json`
  lists them.
- Pushing with SSH needs nothing special. Over HTTPS the token needs the `workflow` scope, or GitHub refuses the push
  because it contains files of `.github/workflows/`.

The site is live after the push with either setting of **Settings → Pages → Build and deployment → Source**. Changing
the setting publishes nothing by itself: after a switch to GitHub Actions, run the workflow once (Actions → Docs site →
Run workflow).

- **Deploy from a branch** (`main`, `/docs`): GitHub publishes `docs/` as it is (`docs/.nojekyll` switches its own
  Markdown rendering off). Its run is called "pages build and deployment". `.github/workflows/pages.yml` deploys
  nothing then. It fails if the built site is missing or incomplete, and warns if the sources have changed since
  the build.
- **GitHub Actions**: `pages.yml` builds the site from the sources and deploys it. The staged files are not used.

A change made on GitHub, such as a merged pull request, has to reach the development tree before the next publish,
which would overwrite it. With the branch setting the site shows a change to a page only after the next publish; a
style, script or image changes at once, because the pages use the file in `docs/` itself.

- GitHub Pages on a **private** repository needs a paid GitHub plan (Pro, Team or
  Enterprise); on GitHub Free, Pages is available for public repositories only. While the
  repository is private, the site's "view/edit on GitHub" links and source links do not
  resolve for visitors.
- If the repository or its default branch is renamed, update `site_url`, `repo_url`,
  `repo_name` and `edit_uri` in `mkdocs.yml`; `docs/hooks/repo_links.py` derives its GitHub
  links from them.

</details>
