---
description: "Build highuvlith from source and run the canonical 65 nm / 180 nm aerial image from Python, the command line, the desktop GUI and the notebooks, with every snippet verified in CI."
---

# Getting started

**Status:** ✅ Implemented — build-and-run steps for the Python, CLI, GUI and notebook front ends; every snippet on this page is a verified example that runs in CI against the public API · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">This page takes you from a clone to a first aerial image in Python, the CLI, the GUI and the notebooks. The canonical run is F<sub>2</sub> at 157.63 nm because highuvlith began as a 157 nm simulator (<a href="history/157nm-detour.md">the 157 nm detour</a>). Example 3 images at 13.5 nm through a Schwarzschild micro-exposure objective. For the physics behind the runs, read the <a href="pipeline.md">simulation pipeline</a>.</p>

The run is 65 nm lines on a 180 nm pitch at NA 0.75, σ 0.7, the contents of
`examples/sim.toml`. Every front end reproduces its numbers; the
[simulator index](simulator/index.md#the-canonical-run) shows the same run side by side in
Python, the CLI, TOML and the GUI. Keep the [capability matrix](capability-matrix.md) open for what the
engine does and does not compute.

<div class="huv-physics" markdown>

<figure markdown="span">

![The first run drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, its aerial image at 157.63 nm and NA 0.75, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, NILS 0.65.](assets/images/sim/start-first-image-light.png#gh-light-mode-only)
![The first run drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, its aerial image at 157.63 nm and NA 0.75, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, NILS 0.65.](assets/images/sim/start-first-image-dark.png#gh-dark-mode-only)

<figcaption><strong>Your first image: the numbers the examples below print, drawn.</strong> 65 nm lines at 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7 — the same run as <code>examples/sim.toml</code>; contrast, NILS and the printed CD at the 0.3 threshold are computed at figure time by the same call. <em>Model: Hopkins imaging (factorized TCC/SOCS) ✅; thin mask, 2 % uniform flare, no resist.</em></figcaption>
</figure>

</div>

## Install

highuvlith is not published on PyPI yet, so build it from source. You need a Rust toolchain,
1.88 or newer ([rustup](https://rustup.rs/)), and Python 3.10 to 3.14; the bindings do not build for
3.15 yet. The Python extension is built with [maturin](https://www.maturin.rs/).

```bash
git clone https://github.com/sonoransun/highuvlith.git
cd highuvlith
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release  # Rust core + Python package
```

Plotting helpers need matplotlib (`pip install matplotlib`); the optional extras declared
in [`pyproject.toml`](../pyproject.toml) (`viz`, `interactive`, `notebook`, `hdf5`,
`all`) list the packages each front end feature uses.

### Check it worked

<!-- verify-example -->
```python
import highuvlith as huv

print(huv.__version__)
```

???+ success "Output"

    ```text
    0.2.0
    ```

## First images in Python

Four examples build up from the one-liner to explicit objects and a focus sweep; each prints
numbers that CI checks against the recorded output.

### 1. Your first image

The one-liner simulates a line/space pattern with the default 157 nm F₂ source and
returns image metrics — contrast 0.454 and NILS 0.65 for 65 nm lines on a 180 nm pitch,
the figure at the top of this page:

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

This is the canonical run of the whole site: the same case as [`examples/sim.toml`](../examples/sim.toml)
on the [command line](#the-command-line), the GUI's `--preset f2 --cd 65 --pitch 180`, and the
quick start of the [Python API](python-api.md#quick-start). [`simulate_line_space`](python-api.md#high-level-functions)
returns the aerial image with its metrics, a `.status` grade and `.notes`.

**Takeaway:** the 180 nm pitch is below λ/NA = 210 nm, so this image exists only because the
σ 0.7 fill tilts part of the light far enough to bring a first diffraction order into the lens.

### 2. Build the objects yourself

For full control, build the [`SourceConfig`](python-api.md#sourceconfig),
[`OpticsConfig`](python-api.md#opticsconfig), [`MaskConfig`](python-api.md#maskconfig) and
[`GridConfig`](python-api.md#maskconfig) yourself and hand them to a
[`SimulationEngine`](python-api.md#simulationengine). The engine precomputes the TCC/SOCS
decomposition once, so evaluating many focus or dose conditions afterwards is cheap.

Two helpers size the field:

- `GridConfig(size, pixel_nm)` sets the pixel directly, so you must make the field a whole
  number of periods yourself. Here 128 pixels of 1.875 nm make 240 nm, two periods of 120 nm.
- `mask.commensurate_grid(size, target_pixel_nm)`, used in example 3, picks the nearest pixel
  that makes the field commensurate for you.

<!-- verify-example -->
```python
import highuvlith as huv

source = huv.SourceConfig.f2_laser(sigma=0.7)
optics = huv.OpticsConfig(numerical_aperture=0.85)
mask = huv.MaskConfig.line_space(cd_nm=45.0, pitch_nm=120.0)
# 240 nm field = 2 periods (FFTs make it periodic)
grid = huv.GridConfig(size=128, pixel_nm=1.875)

engine = huv.SimulationEngine(source, optics, mask, grid=grid)
aerial = engine.compute_aerial_image(focus_nm=0.0)
print(f"Contrast: {aerial.image_contrast():.4f}")
```

???+ success "Output"

    ```text
    Contrast: 0.0896
    ```

**Takeaway:** a contrast of 0.0896 means the pattern barely resolves. The 120 nm pitch sits just
above the partially coherent cutoff λ/(NA(1 + σ)) = 157.63/(0.85 × 1.7) ≈ 109 nm, so only source
points near the edge of the σ 0.7 fill put a first order inside the pupil; the rest of the light
lands as unmodulated background.

### 3. Schwarzschild EUV

At 13.5 nm no lens material transmits, so an EUV source is imaged through a two-mirror
[Schwarzschild objective](optics.md#schwarzschild-objective) instead of refractive optics; the
mask's `commensurate_grid` helper keeps the field at whole periods. A Schwarzschild objective is
a micro-exposure objective, the small-field optic of EUV research tools, not a production
scanner; scanner optics are the separate
[EUV scanner projection optics](optics.md#euv-scanner-projection-optics) model, used in README
example 3.

<!-- verify-example -->
```python
import highuvlith as huv

source = huv.SourceConfig.lpp_sn_13nm5(sigma=0.9)
optics = huv.OpticsConfig.schwarzschild(numerical_aperture=0.33)
mask = huv.MaskConfig.line_space(cd_nm=22.0, pitch_nm=44.0)
grid = mask.commensurate_grid(size=128, target_pixel_nm=1.0)  # field = whole periods

engine = huv.SimulationEngine(source, optics, mask, grid=grid)
print(f"Contrast: {engine.compute_aerial_image(focus_nm=0.0).image_contrast():.4f}")
```

???+ success "Output"

    ```text
    Contrast: 0.7045
    ```

### 4. Through focus

Once the engine is built, `compute_through_focus` evaluates the same image at several focus
planes without redoing the decomposition. Conventional σ 0.7 illumination loses almost all of
its contrast by ±500 nm of defocus, while an x-dipole matched to the pitch (σ_c = λ/(2·pitch·NA)
≈ 0.58) keeps most of it — the numbers the animation below prints at those three planes:

<!-- verify-example -->
```python
import highuvlith as huv

optics = huv.OpticsConfig(numerical_aperture=0.75, flare_fraction=0.0)
mask = huv.MaskConfig.line_space(90.0, 180.0)
grid = huv.GridConfig(size=128, pixel_nm=360.0 / 128)  # two periods, commensurate
sigma_c = 157.63 / (2 * 180.0 * 0.75)  # λ / (2 · pitch · NA) ≈ 0.58
sources = {
    "conventional σ 0.7": huv.SourceConfig.f2_laser(0.7),
    "x-dipole": huv.SourceConfig.f2_laser().with_illumination(
        "dipole", sigma_c, 0.1, 0.0
    ),
}
for name, source in sources.items():
    engine = huv.SimulationEngine(source, optics, mask, grid=grid)
    planes = engine.compute_through_focus([-500.0, 0.0, 500.0])
    print(name, " ".join(f"{p.image_contrast():.2f}" for p in planes))
```

???+ success "Output"

    ```text
    conventional σ 0.7 0.01 0.59 0.01
    x-dipole 0.69 0.90 0.69
    ```

<figure markdown="span">

<picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/through-focus-still-light.png"><img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/through-focus-anim-light.png#gh-light-mode-only" alt="Animated focus sweep of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional sigma 0.7 lose nearly all contrast by 500 nm of defocus while an x-dipole keeps most of it; a third panel traces contrast against focus for both with a moving marker." data-huv-still="assets/images/sim/anim/through-focus-still-light.png"></picture>
<picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/images/sim/anim/through-focus-still-dark.png"><img class="huv-no-zoom huv-anim" src="assets/images/sim/anim/through-focus-anim-dark.png#gh-dark-mode-only" alt="Animated focus sweep of 90 nm lines at 180 nm pitch, F2 157.63 nm, NA 0.75: the aerial image and its cut under conventional sigma 0.7 lose nearly all contrast by 500 nm of defocus while an x-dipole keeps most of it; a third panel traces contrast against focus for both with a moving marker." data-huv-still="assets/images/sim/anim/through-focus-still-dark.png"></picture>

<figcaption><strong>Defocus erases the conventional image's contrast; the dipole keeps most of it.</strong> 90 nm lines on a 180 nm pitch at 157.63 nm, NA 0.75 (k<sub>1</sub> ≈ 0.43), from −500 to +500 nm of defocus: a strip of each image over its cut, on one intensity scale, and the contrast of both against focus. Hollow dots: the three planes that the example above prints. <em>Model: defocus / through-focus imaging ✅ (exact non-paraxial phase in the pupil per source point) · scalar, thin mask, no flare, no resist.</em></figcaption>
</figure>

The [Python API reference](python-api.md) documents every class, the batch simulator and
the plotting helpers; the [simulation pipeline](pipeline.md) explains what each stage
computes.

## The command line

The `highuvlith` CLI runs the same engine from TOML configuration files. Build it once from
the repository root and run the canonical configuration:

```bash
cargo build --release -p highuvlith-cli
target/release/highuvlith simulate --config examples/sim.toml --output aerial.png
```

<figure markdown="span">

![The 256 × 256 px aerial-image PNG that highuvlith simulate --config examples/sim.toml --output writes for 65 nm lines on a 180 nm pitch, through the CLI's Inferno colormap, with its printed contrast.](assets/images/sim/cli-output-gallery-simulate-light.png#gh-light-mode-only)
![The 256 × 256 px aerial-image PNG that highuvlith simulate --config examples/sim.toml --output writes for 65 nm lines on a 180 nm pitch, through the CLI's Inferno colormap, with its printed contrast.](assets/images/sim/cli-output-gallery-simulate-dark.png#gh-dark-mode-only)

<figcaption><strong>The aerial image as the command line saves it, in its own colormap.</strong> <code>highuvlith simulate --config examples/sim.toml --output aerial.png</code> saves the aerial image of the canonical run (65 nm lines, 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7) as a min–max normalized RGB PNG through its own Inferno colormap; the contrast under the panel is the one it prints. <em>The CLI's own file; the same run as the Python example above.</em></figcaption>
</figure>

The report goes to stderr; its last lines for this run are the numbers of example 1 at the
CLI's 256-pixel grid:

```text
Results:
  Contrast:  0.4545
  I_max:     0.6631
  I_min:     0.2487
  Printed CD (dark feature at I = 0.3000): 41.20 nm
  NILS:      0.654
```

Every example configuration lives in [`examples/`](../examples/); the
[configuration reference](configuration.md) lists every field and the [CLI page](cli.md)
every subcommand with its full transcript.

## The desktop GUI

```bash
cargo run --release -p highuvlith-gui -- --preset f2 --cd 65 --pitch 180
```

The app opens on the Aerial image tab with the source, optics and mask of the canonical run;
`--preset lpp-sn --optics nxe --cd 16 --pitch 32` opens an EUV case instead.

<!-- gui-window -> getting-started.md -->
<figure markdown="span">

![The app with the canonical run: source, optics and imaging controls on the left, on the right the Aerial image tab with 65 nm lines on a 180 nm pitch at 157.63 nm, its colour scale and the rows contrast 0.4540, printed CD 41.201 nm, NILS 0.6544; a status bar along the bottom.](assets/images/gui/gui-window-light.png#gh-light-mode-only)
![The app with the canonical run: source, optics and imaging controls on the left, on the right the Aerial image tab with 65 nm lines on a 180 nm pitch at 157.63 nm, its colour scale and the rows contrast 0.4540, printed CD 41.201 nm, NILS 0.6544; a status bar along the bottom.](assets/images/gui/gui-window-dark.png#gh-dark-mode-only)

<figcaption><strong>The canonical run in the app: printed CD 41.20 nm and NILS 0.654, as in Python and the CLI.</strong> 65 nm lines on a 180 nm pitch, F<sub>2</sub> 157.63 nm, NA 0.75: the controls on the left, the aerial image and its metrics on the right, a summary in the status bar. The contrast reads 0.4540 on the app's 128-pixel grid and 0.4545 on the CLI's finer one. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

The [GUI page](gui.md) describes the sliders and presets, and what the live view does and
does not show.

## Notebooks

Six Jupyter notebooks under [`examples/notebooks/`](../examples/notebooks/) run the same
engine with plots (install matplotlib and Jupyter alongside the package); CI executes every one
of them headlessly.

| Notebook | What it does |
|---|---|
| [`01_quickstart_aerial.ipynb`](../examples/notebooks/01_quickstart_aerial.ipynb) | The one-liner, the explicit engine on a commensurate grid, through-focus imaging, a dose-aware process window and a 2D resist profile |
| [`02_source_gallery.ipynb`](../examples/notebooks/02_source_gallery.ipynb) | Every preset of the fourteen source families: spectra, pupil fills, the same pattern through each, the per-family status |
| [`03_deep_litho.ipynb`](../examples/notebooks/03_deep_litho.ipynb) | LIGA depth dose and exposure time, the Fresnel edge, an X-ray tube as LIGA source, interference lattices, volumetric exposure and level-set development, heralded ghost lithography (🧪) |
| [`04_imaging_physics.ipynb`](../examples/notebooks/04_imaging_physics.ipynb) | Partial coherence, off-axis illumination and depth of focus, vector TE/TM imaging, immersion, broadband HHG imaging, EUV NA 0.33 against 0.55 |
| [`05_source_physics.ipynb`](../examples/notebooks/05_source_physics.ipynb) | The power-versus-wavelength landscape, derived quantities, dose-limited throughput, parameter sensitivities, the stated gaps, photon shot noise |
| [`06_process_and_optimization.ipynb`](../examples/notebooks/06_process_and_optimization.ipynb) | Dose-aware process windows, ILT, OPC, SRAFs, level-set against fast-marching development, Talbot and EUV interference lithography |

**Read next:** [Simulator index](simulator/index.md) · [Simulation pipeline](pipeline.md) · [Python API](python-api.md) · [Architecture](architecture.md) · [Extending highuvlith](extending.md) · [Playground](playground/index.md) · [Capability matrix](capability-matrix.md#frontends-and-infrastructure)
