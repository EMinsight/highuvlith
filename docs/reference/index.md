---
description: "The reference section: reading order, the evidence behind every grade, the Rosetta table for the canonical run on every front end, the defaults each front end applies, and how a capability changes grade."
---

# Reference

<p class="huv-lead">The part of this site that is checked rather than read: the capability matrix grades every model, the four front ends are documented against the code, and one canonical run threads them so their numbers can be compared.</p>

## Look it up

<!-- huv-index -->
-   **[Capability matrix](../capability-matrix.md)** · every grade on this site

    The single source of truth: one graded row per capability with its stated approximations and the code that implements it.

-   **[Glossary](glossary.md)** · 150 terms in plain words

    k₁, NILS, SOCS, swing curve, étendue: each linked to where it is explained, graded and explored. Filter as you type.

## Run it

<!-- huv-index -->
-   **[TOML configuration](../configuration.md)** · ✅ Implemented

    Every table and key the CLI reads, its default, its validation and the Python name beside it.

-   **[CLI](../cli.md)** · ✅ Implemented

    Seven subcommands with real transcripts and the files each one writes.

-   **[GUI](../gui.md)** · ✅ Implemented

    The desktop app, panel by panel, on genuine captures.

-   **[Python API](../python-api.md)** · ✅ Implemented

    The package, class by class, with every example executed in CI.

-   **[Python API modules](../python-api-modules.md)** · ✅ Implemented

    The entry points by physics area, once the image exists: sources and throughput, LIGA and materials, the volumetric chain, Talbot, stochastics, the research models and plotting.

## Build on it

<!-- huv-index -->
-   **[Extending highuvlith](../extending.md)** · recipes and conventions

    Where a new source family, process or optic touches the code, with the same-PR rule.

-   **[Roadmap](../roadmap.md)** · 🗺️ Planned

    What is missing, what it would unblock, and what bounds it today.

## About this site

<!-- huv-index -->
-   **[Accessibility](accessibility.md)** · WCAG 2.2 AA is the target

    What was tested and how, keyboard use, the known limitations and how to report a problem.

Start with the matrix, then the front end you use; nothing here claims more than a matrix row, and the matrix is parsed by the build, not retyped. Every capability is graded in it as ✅ Implemented, 🔶 Simplified, 🧪 Theoretical or 🗺️ Planned ([what the grades mean](../capability-matrix.md#status-taxonomy)), and the grades above are copied from its rows.

<figure markdown="span">

<picture><source media="(max-width: 600px)" srcset="../assets/images/reference/matrix-map-narrow-light.svg"><img class="huv-no-zoom" src="../assets/images/reference/matrix-map-light.svg#gh-light-mode-only" alt="Map of the capability matrix: one entry per row in eleven domain bands, each led by the mark of its headline grade (green check implemented, orange half-filled diamond simplified, purple flask theoretical, blue dashed ring planned); split grades carry a second or third mark."></picture>
<picture><source media="(max-width: 600px)" srcset="../assets/images/reference/matrix-map-narrow-dark.svg"><img class="huv-no-zoom" src="../assets/images/reference/matrix-map-dark.svg#gh-dark-mode-only" alt="Map of the capability matrix: one entry per row in eleven domain bands, each led by the mark of its headline grade (green check implemented, orange half-filled diamond simplified, purple flask theoretical, blue dashed ring planned); split grades carry a second or third mark."></picture>

<figcaption><strong>One entry per matrix row; the row text is authoritative.</strong> More than one mark is a split grade (first mark = headline grade). <em>Drawn from the matrix itself.</em></figcaption>
</figure>

## How we know

A grade is a claim about evidence. Four kinds of evidence stand behind the Implemented rows, each one sentence here and in full under [Architecture → Validation layering](../architecture.md#validation-layering):

<!-- huv-table: stack -->
| Evidence | What it pins |
|---|---|
| Closed-form fixtures | Each core module's unit tests compare against values computed independently of the code, with NumPy, SciPy, mpmath or the CXRO and NIST tables. |
| Analytical limits | Integration tests hold the engine to closed forms: Fresnel and Brewster, the coherent three-beam image, TE/TM two-beam contrast, SOCS against a direct Abbe sum. |
| Regression and property tests | A test that encodes a past bug is never weakened, random inputs are checked against physical bounds, and the [audit log](../capability-matrix.md#audit-log) keeps every corrected number. |
| CI over examples, figures and the strict build | Every verified Python example runs and its printed output is compared, every caption's grade must equal its row, and any build warning fails. |

Each technical page keeps its own evidence in a collapsed **Validation** block — for example on [Simulation pipeline](../pipeline.md), [Vector imaging](../vector-imaging.md), [Masks](../masks.md) and [Materials](../materials.md). Resist parameters are illustrative, the mask is thin, and the simulation stops at the developed resist. All of it is validation against physics, not calibrated to wafers.

## The Rosetta table

The canonical run is set out once, front end by front end, under [Simulator → The canonical run](../simulator/index.md#the-canonical-run); this table is its ledger. The numbers below are recorded outputs (the Python line from the executed getting-started example, the CLI line from the transcript on the CLI page); `tests/docs/test_rosetta.py` asserts that Python and the CLI agree within the example runner's tolerances and that this table quotes the same numbers.

<!-- rosetta:start -->
<!-- huv-table: stack -->
| Front end | The same run | Where the numbers appear | Contrast | Printed CD | NILS |
|---|---|---|---|---|---|
| Python | `huv.simulate_line_space(65.0, 180.0, na=0.75)` | [getting started, example 1](../getting-started.md) (printed to three decimals) | 0.454 | — | 0.65 |
| CLI | `highuvlith simulate --config examples/sim.toml` | [the `simulate` transcript](../cli.md) | 0.4545 | 41.20 nm | 0.654 |
| TOML | `[mask] cd_nm = 65.0`, `pitch_nm = 180.0` · `[optics] na = 0.75` · `[source] sigma = 0.7` | [`examples/sim.toml`](../../examples/sim.toml), the file the CLI line reads | same run | same run | same run |
| GUI | `cargo run --release -p highuvlith-gui -- --preset f2 --cd 65 --pitch 180` | the status bar of the [Aerial view](../gui.md) | same engine | same engine | same engine |
| Notebook | `examples/notebooks/01_quickstart_aerial.ipynb` | executed headlessly in CI | same call as Python | — | same call as Python |
<!-- rosetta:end -->

The Python wrapper and the CLI both snap the 1 nm pixel to 0.703125 nm so the 180 nm field holds one whole period (the CLI prints a note); the printed CD is the width of the dark feature at I = 0.3 on the y = 0 cut. The Python example prints its contrast to three decimals, which is why 0.454 and 0.4545 are the same number.

## Defaults by front end

The volumetric chain (z-resolved exposure, bake, development) is the one place where the front ends start from different defaults. This table is the single statement of them; [configuration](../configuration.md#mode-volumetric), the [CLI](../cli.md), the [GUI](../gui.md) and the [Python API](../python-api.md) link it rather than restate it.

<!-- huv-table: stack -->
| Setting | Python | CLI | GUI |
|---|---|---|---|
| Dose | 30 mJ/cm² | `[process] dose_mj_cm2`, else 30 mJ/cm² | 15 mJ/cm² |
| Resist thickness | the `FilmStackConfig` you pass (default stack: 150 nm resist on Si) | 150 nm (`resist_thickness_nm`) | 150 nm |
| Depth slices `nz` · defocus planes | 32 · 4 | 64 · 8 | 32 · 8 |
| Post-exposure bake | Gaussian, σ = the resist `peb_diffusion_nm` (30 nm) on both axes | Gaussian, 30 nm on both axes (`peb = "gaussian"`; `"none"` turns it off) | Gaussian, σxy 10 nm / σz 20 nm |
| Development | fast marching (`develop="fmm"`) | per-slice threshold (`develop = "threshold"`); `fmm` / `level_set` opt in | fast marching (level set selectable) |
| Development time | 60 s | 60 s (`dev_time_s`, read by `fmm` / `level_set`) | 30 s |
| Surface inhibition | ratio 1.0, depth 0 nm (off) | off unless `surface_rate_ratio` / `inhibition_depth_nm` are set | off |

*Values read from `python/highuvlith/api.py` (`simulate_volumetric`), `crates/highuvlith-cli/src/commands/deep.rs` (`[deep] mode = "volumetric"`) and `crates/highuvlith-gui/src/compute.rs` (`VolumetricParams`, the Volume tab).*

The three sets differ on purpose: the GUI's tuned set exists because the core's default resist is illustrative and low-contrast, so the default 30 mJ/cm² over-develops the default stack within 60 s — see [choosing the dose](../configuration.md#mode-volumetric) for the measured window. Before 2026-10-01 the CLI defaulted to no bake and 300 nm of resist; the [audit log](../capability-matrix.md#audit-log) records the change.

## How a capability changes grade

A grade is copied, never typed. A capability moves between the four grades only when all of this changes together, in one pull request:

1. the code and its tests;
2. the module's `# Model status` header;
3. the row in the [capability matrix](../capability-matrix.md);
4. the `**Status:**` line of the page;
5. the [roadmap](../roadmap.md), where the item is deleted.

[Extending highuvlith](../extending.md#how-a-capability-changes-grade) has the steps for a contributor. CI checks the mechanical half of this — every page outside the index and narrative trees carries a Status line, every Python example on the site runs and its printed output is compared, the figure captions' `Model:` clauses are resolved against matrix rows, and the legend counts are regenerated from the matrix.

**Where next:** [Capability matrix](../capability-matrix.md) · [TOML configuration](../configuration.md) · [Python API](../python-api.md) · [Simulator](../simulator/index.md)
