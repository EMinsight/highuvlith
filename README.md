<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo.svg">
  <img alt="highuvlith" width="96" src="docs/assets/brand/favicon.svg">
</picture></p>
<h1 align="center">highuvlith</h1>
<p align="center">A lithography simulator that tells you exactly what it computes — 436 nm → 13.5 nm → X-ray.</p>
<p align="center"><a href="https://github.com/sonoransun/highuvlith/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sonoransun/highuvlith/actions/workflows/ci.yml/badge.svg"></a> <a href="https://sonoransun.github.io/highuvlith/"><img alt="Docs" src="https://img.shields.io/badge/docs-sonoransun.github.io%2Fhighuvlith-ecbd62?labelColor=1a1a19"></a> <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-8a867c?labelColor=1a1a19"></a> <a href="docs/capability-matrix.md"><img alt="capability matrix" src="https://img.shields.io/badge/capability%20matrix-%E2%9C%85%20%F0%9F%94%B6%20%F0%9F%A7%AA%20%F0%9F%97%BA%EF%B8%8F-35342f?labelColor=1a1a19"></a></p>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/spectrum-strip-hero-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/images/diagrams/spectrum-strip-hero-narrow-light.svg">
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/spectrum-strip-hero-still-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/images/diagrams/spectrum-strip-hero-still-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/spectrum-strip-hero-anim-dark.svg">
  <img alt="A spectrum from 500 to 0.05 nm on a log axis, the exposure lines glowing at their wavelengths: mercury g, h and i, KrF, ArF, F₂, Ar₂, EUV, beyond-EUV and the X-rays of LIGA. Rows beneath give the year each line's first tool model appears and the optic each band needs, from lenses to mirrors to none." width="800" src="docs/assets/images/diagrams/spectrum-strip-hero-anim-light.svg">
</picture>

*One axis of light: the exposure wavelengths of lithography, used and proposed, the optic each one needs and the year of its first tool model, where the data set has one (86 tools, [`litho_tools.csv`](docs/figures/history/litho_tools.csv)).*

**[Documentation site](https://sonoransun.github.io/highuvlith/) · [Capability matrix](docs/capability-matrix.md) · [Quick start](#quick-start)**

## What it is

highuvlith is a Rust physics engine that images a mask through partially coherent projection optics — refractive, immersion, EUV mirrors, Schwarzschild or zone plate — from the mercury g-line to hard X-rays. A Python package, a TOML-driven CLI, a GUI and six Jupyter notebooks all run the same engine, which carries the aerial image into resist and development, process-window analysis, stochastics and mask optimization. Its ✅ Implemented models are validated against closed forms and independent numerical references; nothing is calibrated to wafers: resist parameters are illustrative, the mask is thin, and the engine stops at the developed resist (etch is 🗺️ Planned).

<!-- huv-legend:start -->
<!-- huv-table: stack -->
| ✅ Implemented · 44 | 🔶 Simplified · 23 | 🧪 Theoretical · 8 | 🗺️ Planned · 2 |
|---|---|---|---|
| Computed by code, covered by tests, physics validated against analytical results | Runs end-to-end but with documented approximations or reduced dimensionality; the assumption is stated inline wherever the capability is described | Parameterized and runnable, but models speculative physics; outputs are research projections, not validated engineering | Not in code; roadmap only. Never described in prose as if it runs |
<!-- huv-legend:end -->

Every capability is graded in the [capability matrix](docs/capability-matrix.md), and nothing in this README claims more than it.

## Quick start

highuvlith is not published on PyPI yet. Build it from source, with a stable Rust toolchain ([rustup](https://rustup.rs)) and Python 3.10 to 3.14 (PyO3 0.25, which the bindings use, does not build for 3.15 yet).

```bash
git clone https://github.com/sonoransun/highuvlith.git
cd highuvlith
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release    # Rust core + Python package
```

CI runs every Python snippet below and checks what it prints against the output shown. The examples start from the canonical run, 65 nm lines on a 180 nm pitch with an F₂ laser at 157.63 nm, because the project began as a 157 nm simulator ([the 157 nm detour](docs/history/157nm-detour.md)); examples 2 and 3 move to 193 nm immersion and 13.5 nm EUV.

### 1. A first aerial image

<!-- verify-example -->
```python
import highuvlith as huv

result = huv.simulate_line_space(65.0, 180.0, na=0.75)
print(f"Contrast: {result.contrast:.3f}, NILS: {result.nils:.2f}")
```

```text
Contrast: 0.454, NILS: 0.65
```

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/images/sim/home-first-run-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/images/sim/home-first-run-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/home-first-run-dark.svg">
  <img alt="The code example's result drawn on one x axis: a mask with 65 nm lines on a 180 nm pitch, the aerial image it forms at the wafer, and the intensity along x, which falls below the 0.3 threshold over 41.2 nm; contrast 0.454, NILS 0.65." width="528" src="docs/assets/images/sim/home-first-run-light.svg">
</picture>

*What that call returns, drawn: the 65 nm line of the mask prints 41.2 nm wide, where the light stays under the 0.3 threshold (Hopkins imaging ✅; thin mask, 2 % flare, no resist). [`examples/sim.toml`](examples/sim.toml) and the GUI's `--preset f2 --cd 65 --pitch 180` are the same run.*

### 1b. Partial coherence

<!-- verify-example -->
```python
import highuvlith as huv

# 65 nm lines on a 180 nm pitch, F2 laser (157.63 nm), NA 0.75. The pitch is
# below lambda/NA = 210 nm, so only off-axis (partially coherent) light resolves it.
for sigma in (0.1, 0.7):
    r = huv.simulate_line_space(65.0, 180.0, na=0.75, sigma=sigma)
    nils = "n/a" if r.nils is None else f"{r.nils:.2f}"
    print(f"sigma {sigma}: contrast {r.contrast:.3f}, NILS {nils}")
```

```text
sigma 0.1: contrast 0.000, NILS n/a
sigma 0.7: contrast 0.454, NILS 0.65
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/imaging-resolution-vs-pitch-dark.png">
  <img alt="Aerial-image contrast versus pitch for coherent, sigma 0.4 and sigma 0.8 illumination at 157.63 nm and NA 0.75; each curve drops to zero at its cutoff pitch lambda/(NA(1+sigma))." width="782" src="docs/assets/images/sim/imaging-resolution-vs-pitch-light.png">
</picture>

The first diffraction orders of a 180 nm pitch fall outside the pupil for a
nearly coherent source; with σ = 0.7 the off-axis source points steer one of
them back in. The same case matches an independent Abbe reference (0.456).

<details>
<summary>2. Immersion: a pitch dry optics cannot print</summary>

<!-- verify-example -->
```python
import highuvlith as huv

# 45 nm lines on a 90 nm pitch with an ArF laser (193.4 nm): below the dry
# NA 0.93 limit lambda/((1 + sigma) NA) = 109 nm, resolved by water immersion.
source = huv.SourceConfig.arf_laser(sigma=0.9)
mask = huv.MaskConfig.line_space(cd_nm=45.0, pitch_nm=90.0)
grid = mask.commensurate_grid(256, 1.0)  # field = whole number of pitches

for optics in (huv.OpticsConfig(numerical_aperture=0.93), huv.OpticsConfig.immersion_193i()):
    engine = huv.SimulationEngine(source, optics, mask, grid=grid)
    images = engine.compute_through_focus([0.0, 50.0, 100.0])
    contrast = [round(image.image_contrast(), 3) for image in images]
    print(f"NA {optics.numerical_aperture:.2f}: contrast at 0/50/100 nm defocus {contrast}")
```

```text
NA 0.93: contrast at 0/50/100 nm defocus [0.0, 0.0, 0.0]
NA 1.35: contrast at 0/50/100 nm defocus [0.201, 0.177, 0.118]
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/imaging-immersion-193i-dark.png">
  <img alt="Contrast versus pitch at 193 nm: dry NA 0.93 stops imaging near 109 nm pitch, water immersion at NA 1.35 keeps imaging down to about 75 nm; vector imaging shows unpolarized light losing contrast and TE polarization keeping it." width="782" src="docs/assets/images/sim/imaging-immersion-193i-light.png">
</picture>

*Dry NA 0.93 against water immersion at NA 1.35, both scalar (immersion lithography ✅). The two vector curves repeat the 193i sweep with unpolarized and TE-polarized light (vector high-NA imaging ✅).*

</details>

<details>
<summary>3. EUV at NA 0.33 and 0.55</summary>

<!-- verify-example -->
```python
import highuvlith as huv

# 9 nm lines on an 18 nm pitch at 13.5 nm (Sn laser-produced plasma): below the
# NA 0.33 limit, resolved at NA 0.55 (isotropic High-NA model, no anamorphic mask side).
source = huv.SourceConfig.lpp_sn_13nm5(sigma=0.9)
mask = huv.MaskConfig.line_space(cd_nm=9.0, pitch_nm=18.0)
grid = mask.commensurate_grid(128, 0.5)
for optics in (huv.OpticsConfig.euv_nxe(), huv.OpticsConfig.euv_high_na()):
    engine = huv.SimulationEngine(source, optics, mask, grid=grid)
    print(f"{optics.kind} NA {optics.numerical_aperture}: contrast {engine.image_contrast(0.0):.3f}")
```

```text
euv_projection NA 0.33: contrast 0.000
euv_projection NA 0.55: contrast 0.447
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/site/site-euv-nxe-vs-high-na-dark.png">
  <img alt="Contrast versus pitch from 12 to 40 nm for 0.33 and 0.55 NA EUV optics with a tin plasma source: the 0.33 NA curve reaches zero near 22 nm pitch, the 0.55 NA curve near 13 nm." width="782" src="docs/assets/images/sim/site/site-euv-nxe-vs-high-na-light.png">
</picture>

*Contrast against pitch for NA 0.33 and NA 0.55 EUV optics (EUV scanner projection optics 🔶: isotropic, no anamorphic mask side).*

</details>

<details>
<summary>4. Polarization at high NA</summary>

<!-- verify-example -->
```python
import highuvlith as huv
from highuvlith import api

# Two-beam interference at NA 0.9: TE (y-polarized) keeps full contrast,
# TM (x-polarized) falls to |1 - 2 NA^2|, unpolarized light to 1 - NA^2.
for pol in ("y", "x", "unpolarized"):
    print(pol, round(api.vector_two_beam_contrast(0.9, pol), 3))

# The same physics in the imaging engine: vertical 64/128 nm lines at NA 0.9.
source = huv.SourceConfig.f2_laser(sigma=0.9)
optics = huv.OpticsConfig(numerical_aperture=0.9)
mask = huv.MaskConfig.line_space(cd_nm=64.0, pitch_nm=128.0)
grid = mask.commensurate_grid(64, 2.0)
print("scalar", round(huv.SimulationEngine(source, optics, mask, grid=grid).image_contrast(0.0), 3))
for pol in ("y", "x"):
    engine = huv.SimulationEngine(source, optics, mask, grid=grid,
                                  vector=api.VectorSettings(polarization=pol))
    print(pol, round(engine.image_contrast(0.0), 3))
```

```text
y 1.0
x 0.62
unpolarized 0.19
scalar 0.414
y 0.441
x 0.088
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/imaging-vector-te-tm-dark.png">
  <img alt="Two charts versus numerical aperture: TE contrast stays at one while TM contrast falls to zero at NA 0.71 and reverses; unpolarized sits in between; the same ordering appears in simulated dense line images." width="782" src="docs/assets/images/sim/imaging-vector-te-tm-light.png">
</picture>

*TE keeps its contrast, TM loses it at NA 1/√2 (vector high-NA imaging ✅).*

</details>

<details>
<summary>5. Source power and throughput</summary>

<!-- verify-example -->
```python
import highuvlith as huv

src = huv.SourceConfig.lpp_sn_13nm5()
print(f"{src.average_power_w:.0f} W in band at intermediate focus")
for name, value, unit, note in src.derived_quantities()[:3]:
    print(f"  {name} = {value:.4g} {unit}")
tp = src.wafer_throughput(dose_mj_cm2=30.0)  # illustrative EUV scanner defaults
print(f"{tp['wafers_per_hour']:.0f} wafers/h, {tp['power_at_wafer_w']:.2f} W at the wafer")
```

```text
250 W in band at intermediate focus
  photon_energy = 91.84 eV
  in_band_emission_2pi = 1290 W
  drive_laser_wavelength = 10.6 um
154 wafers/h, 4.59 W at the wafer
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/sources-throughput-dark.png">
  <img alt="Dot plot on a log axis of wafers per hour for every source preset at 30 mJ/cm2: excimer lasers and CO₂-driven tin LPP reach about 150 to 185, accelerator designs are similar; harmonics, X-ray lasers, inverse Compton and Smith–Purcell fall hundreds of thousands to tens of billions of times short." width="782" src="docs/assets/images/sim/sources-throughput-light.png">
</picture>

*Wafers per hour for every source preset at 30 mJ/cm² (dose-limited wafer throughput 🔶: one optics-train transmission, lumped overheads, illustrative scanner parameters).*

</details>

<details>
<summary>6. LIGA deep X-ray</summary>

<!-- verify-example -->
```python
import highuvlith as huv

# 500 um of PMMA behind a 20 um Au mask, bending-magnet beamline 15 m from the
# source, 50 mm vertical scan: depth dose, beam hardening and exposure time.
bm = huv.SourceConfig.synchrotron_liga_bending_magnet()
liga = huv.simulate_liga(resist_thickness_um=500.0, source=bm, source_distance_m=15.0,
                         vertical_scan_mm=50.0, cd_nm=3200.0, pitch_nm=6400.0,
                         grid_size=128, pixel_nm=100.0)
print(f"top/bottom dose {liga.dose_ratio:.1f}, exposure {liga.exposure_time_s:.0f} s")
print(f"mean photon energy {liga.mean_energy_top_kev:.2f} keV (top) -> "
      f"{liga.mean_energy_bottom_kev:.2f} keV (bottom)")

# The same physics with a laboratory X-ray tube (W anode, 60 kV, 30 mA, 100 mm away)
tube = huv.SourceConfig.xray_tube("W")
flux = tube.spectral_flux_density(distance_mm=100.0)  # photons / s / mm^2 / keV
lab = huv.simulate_liga(resist_thickness_um=100.0, flux_density=flux, cd_nm=3200.0,
                        pitch_nm=6400.0, grid_size=128, pixel_nm=50.0)
print(f"X-ray tube, 100 um PMMA: exposure {lab.exposure_time_s / 3600:.1f} h")
```

```text
top/bottom dose 20.8, exposure 605 s
mean photon energy 2.85 keV (top) -> 7.57 keV (bottom)
X-ray tube, 100 um PMMA: exposure 39.5 h
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/liga-fresnel-edge-dark.png">
  <img alt="Left: dose across an absorber edge at 8 keV, where Fresnel diffraction gives the knife-edge 0.25 at the edge and ringing up to 1.37, unlike the smooth legacy Gaussian blur; right: dose across the edge at five depths of the polychromatic beam, the developed edge moving about 300 nm over 500 µm." width="782" src="docs/assets/images/sim/liga-fresnel-edge-light.png">
</picture>

*Fresnel knife-edge ringing against the legacy Gaussian blur, and the edge through 500 µm of PMMA (LIGA proximity diffraction ✅, with a thin-screen absorber as its documented simplification). The pixel resolves the Fresnel scale √(λ·gap). The tube's absolute flux rests on an empirical bremsstrahlung efficiency (🔶, about ±20 %).*

</details>

## See it

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/images/sim/anim/photon-to-pattern-still-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/images/sim/anim/photon-to-pattern-still-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/anim/photon-to-pattern-anim-dark.svg">
  <img alt="Animation in nine stages for 150 nm lines at 300 nm pitch: pupil fill, mask orders, aerial image through focus, standing waves in the resist, latent image, bake, a level-set front clearing the spaces to leave 131 nm lines, then a labelled schematic etch and strip." width="782" src="docs/assets/images/sim/anim/photon-to-pattern-anim-light.svg">
</picture>

*From photon to pattern: one exposure from pupil fill to developed resist, every stage computed by the engine with the grade chip of its model on each frame. The etch and strip at the end are a labelled schematic, because etch and pattern transfer is 🗺️ Planned. Walkthrough on the [pipeline page](docs/pipeline.md#from-photon-to-pattern).*

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/images/sim/home-generations-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/images/sim/home-generations-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/home-generations-dark.svg">
  <img alt="Five computed aerial images of equal lines and spaces that look alike: KrF 248 nm at NA 0.80 printing a 217 nm pitch, ArF 193 nm at NA 0.93 (146 nm), ArF immersion NA 1.35 (100 nm), EUV 13.5 nm at NA 0.33 (28.6 nm) and High-NA EUV at NA 0.55 (17.2 nm), all at k1 = 0.35 with contrast about 0.9." width="820" src="docs/assets/images/sim/home-generations-light.svg">
</picture>

*Five generations, one pattern: KrF, dry ArF, immersion ArF, EUV and High-NA EUV each print equal lines and spaces at k₁ = 0.35. The pitch shrinks 12.6×, from 217 nm to 17.2 nm, and the computed image barely changes, with a contrast of 0.90 every time. Hopkins imaging ✅; thin mask, no resist. The two EUV images go through EUV projection optics 🔶 (isotropic pupil, assumed 0.2·NA obscuration at NA 0.55, no mask 3D).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/sim/talbot-carpet-dark.png">
  <img alt="A Talbot carpet: the intensity behind a 100 nm grating, 25 percent open, lit at 13.5 nm repeats itself at the Talbot length and shows shifted and frequency-doubled images in between; beside it, the displacement Talbot image averaged over the gap has half the grating period." width="782" src="docs/assets/images/sim/talbot-carpet-light.png">
</picture>

*A Talbot carpet: the light behind a 100 nm grating at 13.5 nm repeats the grating at the Talbot length, and averaging over the gap halves the period (Talbot/DTL 🔶). More on the [Talbot page](docs/processes/talbot.md).*

More pictures in the pages: [off-axis illumination below λ/NA](docs/pipeline.md), [inverse lithography of a contact array](docs/research-modules.md#ilt-inverse-lithography), [a development front moving through the resist](docs/processes/volumetric-exposure.md#development-tier-3-level-set).

## Four ways in

**Python.** The [quick start](#quick-start) above; the [Python API](docs/python-api.md) documents every class and function.

**CLI.** Build it once, then run any example configuration end to end (its test suite runs each one):

```bash
cargo build --release -p highuvlith-cli
B=target/release/highuvlith

$B simulate --config examples/sim.toml --output aerial.png      # F2, 65/180 nm, NA 0.75
$B simulate --config examples/sim_lpp_sn.toml --output euv.png  # 13.5 nm Sn LPP
$B deep --config examples/liga.toml --output liga.png           # LIGA with an Al filter
$B deep --config examples/volumetric.toml --output profile.png  # bake + level-set develop
$B deep --config examples/talbot.toml --output talbot.png       # achromatic Talbot
$B deep --config examples/ghost.toml                            # ghost lithography (theoretical)
$B optimize --config examples/optimize_opc.toml                 # fragment OPC
$B throughput --config examples/sim_lpp_sn.toml                 # dose-limited wafers/hour
$B sources                                                      # every preset, with badges
$B materials --wavelength 13.5                                  # CXRO-derived constants
```

Unknown or misspelled TOML keys are rejected with a suggestion; the schema is in [docs/configuration.md](docs/configuration.md). The canonical run, `examples/sim.toml`, prints the numbers of example 1 on the CLI's 256-pixel grid, and [`tests/docs/test_rosetta.py`](tests/docs/test_rosetta.py) asserts that the Python, CLI and reference-page numbers agree:

```text
Results:
  Contrast:  0.4545
  Printed CD (dark feature at I = 0.3000): 41.20 nm
  NILS:      0.654
```

**GUI.** `cargo run --release -p highuvlith-gui -- --preset f2 --cd 65 --pitch 180` opens the same run in a desktop app with six views: aerial image, cross-section, process window, volume, LIGA depth dose and source.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/gui/gui-window-dark.png">
  <img alt="The app with the canonical run: source, optics and imaging controls on the left, on the right the Aerial image tab with 65 nm lines on a 180 nm pitch at 157.63 nm, its colour scale and the rows contrast 0.4540, printed CD 41.201 nm, NILS 0.6544; a status bar along the bottom." width="820" src="docs/assets/images/gui/gui-window-light.png">
</picture>

*That run in the app (Hopkins imaging ✅): the same printed CD and NILS, and a contrast of 0.4540 on its coarser 128-pixel grid. A real capture, nothing mocked; the other five views are on the [GUI page](docs/gui.md).*

**Notebooks.** Six notebooks run in CI: [quickstart](examples/notebooks/01_quickstart_aerial.ipynb) · [source gallery](examples/notebooks/02_source_gallery.ipynb) · [deep lithography](examples/notebooks/03_deep_litho.ipynb) · [imaging physics](examples/notebooks/04_imaging_physics.ipynb) · [source physics](examples/notebooks/05_source_physics.ipynb) · [process and optimization](examples/notebooks/06_process_and_optimization.ipynb) — see [examples/](examples/README.md).

## What it computes

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/images/reference/matrix-map-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/images/reference/matrix-map-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/reference/matrix-map-dark.svg">
  <img alt="Map of the capability matrix: one entry per row in eleven domain bands, each led by the mark of its headline grade (green check implemented, orange half-filled diamond simplified, purple flask theoretical, blue dashed ring planned); split grades carry a second or third mark." width="820" src="docs/assets/images/reference/matrix-map-light.svg">
</picture>

*The [capability matrix](docs/capability-matrix.md) on one page: one entry per row, led by the mark of its grade, drawn from the matrix itself.*

Grades are copied row by row from the [capability matrix](docs/capability-matrix.md), split grades included: the headline badge comes first and the qualified part follows in parentheses with its own badge, so `✅ (🔶 coherence bound)` is a tested capability whose coherence bound rests on a stated approximation.

| Area | What it computes |
|---|---|
| Imaging | Hopkins imaging, factorized TCC/SOCS ✅ · defocus / through-focus ✅ · vector (polarized) high-NA imaging ✅ · broadband per-wavelength imaging ✅ · narrow-band polychromatic shortcut 🔶 · illumination pupil fills ✅ · flare 🔶 |
| Optics | refractive dry ✅ · 193 nm immersion ✅ · Schwarzschild ✅ · Fresnel zone plate ✅ · Zernike aberrations ✅ · EUV projection NA 0.33 / High-NA 0.55 🔶 · opt-in multilayer pupil 🔶 |
| Masks and metrics | exact thin-mask spectrum ✅ · commensurate periodic grids ✅ · antialiased rasterization ✅ · CD / ILS / NILS / MEEF ✅ · mask model and types 🔶 · process window / ED analysis 🔶 |
| Sources | VUV excimer ✅ (🧪 Ar₂ preset) · DUV/UV heritage ✅ (🔶 representative parameters) · Sn laser-produced plasma ✅ (🔶 CE defaults, étendue; 🧪 Gd/Tb power) · synchrotron ✅ (🔶 coherence bound) · XFEL ✅ (🧪 CW-SC and ERL presets) · high-harmonic generation ✅ (🔶 harmonic intensities) · soft-X-ray laser ✅ (🔶 assumed splits, no gain) · machine-parameter physics layer ✅ · X-ray tube 🔶 (✅ lines, edges, Duane–Hunt, Be window) · discharge plasma 🔶 · LPA-FEL 🔶 · dose-limited throughput 🔶 · inverse Compton 🧪 · betatron 🧪 · SSMB 🧪 · Smith–Purcell 🧪 · entangled-photon 🧪 |
| Resist | anisotropic Gaussian bake ✅ · 3D development by fast marching ✅ · 3D development by level set ✅ (🔶 first-order front) · 2D Dill exposure 🔶 · 2D Mack development 🔶 · chemically amplified bake 🔶 · volumetric exposure 🔶 · grayscale 🔶 |
| Deep layers | LIGA depth dose and exposure time ✅ · LIGA proximity diffraction ✅ (🔶 thin-screen absorber) · multi-beam interference / two-photon ✅ (🔶 two-photon, scalar absorption) · Talbot / DTL / ATL 🔶 · two-grating EUV interference 🔶 · heralded ghost lithography (electron–photon pairs) 🧪 |
| Optimization and stochastics | ILT mask optimization ✅ · OPC ✅ · photon shot noise ✅ · dose jitter ✅ · SRAF insertion 🔶 · multiple patterning (LELE, SADP, SAQP) 🔶 · DSA 🔶 · LER/LWR Monte Carlo 🔶 |
| Materials | CXRO/Henke optical constants ✅ · NIST X-ray attenuation ✅ · EUV/BEUV multilayer mirrors ✅ · thin-film transfer matrix ✅ · materials database 🔶 |
| Research | ptychography (ePIE) 🔶 · quantum lithography (N-photon / N00N) 🧪 · MNSL moiré nanosphere emission 🧪 |
| Roadmap | GPU compute backend 🗺️; etch and pattern transfer 🗺️ (the engine stops at the developed resist); depth-resolved vector imaging in the resist stack, a Jones-pupil lens model, the anamorphic High-NA mask side, a stochastic resist Monte Carlo and resist models inside OPC/ILT are listed in [docs/roadmap.md](docs/roadmap.md); rigorous mask 3D (EMF) is an explicit non-goal |

A 🧪 row is a projection, not engineering: heralded electron–photon ghost lithography, for example, is modelled although no writer for it exists ([page](docs/processes/ghost-lithography.md)).

## Architecture

All physics lives in one Rust crate, `highuvlith-core`. The Python package (PyO3, GIL-free compute, zero-copy NumPy results), the CLI and the GUI are thin adapters over it.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/architecture-layers-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/images/diagrams/architecture-layers-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/architecture-layers-dark.svg">
  <img alt="Notebooks call the Python package, which reaches the physics crate through the PyO3 bindings; the command line and the desktop app link it directly. The crate lists its modules in five rows (imaging, optics and materials, sources, processes, optimization and research) and its two traits." width="820" src="docs/assets/images/diagrams/architecture-layers-light.svg">
</picture>

An image passes through seven stages: source, optics, mask, aerial image, film, resist, metrics. The deep-layer modules bypass projection.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/pipeline-stages-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/images/diagrams/pipeline-stages-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/diagrams/pipeline-stages-dark.svg">
  <img alt="The seven stages of a simulation in a row, Source, Optics, Mask, Image, Film, Resist and Metrics, each with a small picture and its grade; dashed routes for LIGA, interference and Talbot leave the source and join at the film or resist stage without passing the optics." width="820" src="docs/assets/images/diagrams/pipeline-stages-light.svg">
</picture>

[docs/architecture.md](docs/architecture.md) has the module map, the data flow and the validation layers.

## Documentation

**[sonoransun.github.io/highuvlith](https://sonoransun.github.io/highuvlith/)** tells the story the simulator sits in (how chips have been printed, node by node, and what comes next) beside the simulator's own pages. The same pages live in [`docs/`](docs/) and read on GitHub.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/history/resolution-story-still-dark.svg">
  <img alt="Vendor-stated resolution of 75 tool models on a log axis against their year, from 1000 nm in 1980 to 8 nm with High-NA EUV in 2023; dry, water-immersion and EUV tools have different marks. Beside it, the smallest value, 8 nm at NA 0.55, and six milestones from the wafer steppers of 1978 on." width="820" src="docs/assets/images/history/resolution-story-still-light.svg">
</picture>

*From the [history](https://sonoransun.github.io/highuvlith/history/): the resolution vendors state for 75 tool models, from 1000 nm in 1980 to 8 nm with High-NA EUV.*

**Where to start:** a process question → [the table on the home page](docs/index.md#ask-it-a-process-question); a first run → [getting started](docs/getting-started.md); what is real → [the capability matrix](docs/capability-matrix.md).

| Section | Pages |
|---|---|
| [**History**](https://sonoransun.github.io/highuvlith/history/) | [From stone to silicon](https://sonoransun.github.io/highuvlith/history/origins/) · [The projection era](https://sonoransun.github.io/highuvlith/history/projection-era/) · [Excimer lasers & deep UV](https://sonoransun.github.io/highuvlith/history/excimer-duv/) · [The 157 nm detour](https://sonoransun.github.io/highuvlith/history/157nm-detour/) · [Immersion & multipatterning](https://sonoransun.github.io/highuvlith/history/immersion-multipatterning/) · [The road to EUV](https://sonoransun.github.io/highuvlith/history/euv/) · [Parallel paths](https://sonoransun.github.io/highuvlith/history/parallel-paths/) · [The tool data](https://sonoransun.github.io/highuvlith/history/tool-data/) |
| [**Process Nodes**](https://sonoransun.github.io/highuvlith/nodes/) | [90 nm to 28 nm](https://sonoransun.github.io/highuvlith/nodes/90-to-28nm/) · [22 nm to 10 nm](https://sonoransun.github.io/highuvlith/nodes/22-to-10nm/) · [7 nm and 5 nm](https://sonoransun.github.io/highuvlith/nodes/7-and-5nm/) · [3 nm and 2 nm](https://sonoransun.github.io/highuvlith/nodes/3nm-and-2nm/) · [The Ångström era](https://sonoransun.github.io/highuvlith/nodes/angstrom-era/) · [Lithography arithmetic](https://sonoransun.github.io/highuvlith/nodes/litho-math/) |
| [**The Future**](https://sonoransun.github.io/highuvlith/future/) | [High-NA and Hyper-NA EUV](https://sonoransun.github.io/highuvlith/future/high-na-and-hyper-na/) · [Beyond EUV (6.x nm and X-rays)](https://sonoransun.github.io/highuvlith/future/beyond-euv/) · [Accelerator light sources](https://sonoransun.github.io/highuvlith/future/accelerator-light-sources/) · [The stochastic frontier](https://sonoransun.github.io/highuvlith/future/stochastic-frontier/) · [Alternatives to projection](https://sonoransun.github.io/highuvlith/future/alternative-patterning/) · [Quantum and exotic lithography](https://sonoransun.github.io/highuvlith/future/quantum-and-exotic/) |
| [**Playground**](https://sonoransun.github.io/highuvlith/playground/) | [Resolution and depth of focus](https://sonoransun.github.io/highuvlith/playground/resolution/) · [Aerial image (1D)](https://sonoransun.github.io/highuvlith/playground/aerial-image/) · [Phase-shift masks](https://sonoransun.github.io/highuvlith/playground/phase-shift-masks/) · [Process window](https://sonoransun.github.io/highuvlith/playground/process-window/) · [Talbot carpet](https://sonoransun.github.io/highuvlith/playground/talbot-carpet/) · [Photon shot noise](https://sonoransun.github.io/highuvlith/playground/shot-noise/) · [Stochastic failures](https://sonoransun.github.io/highuvlith/playground/stochastic-failures/) · [Dose and throughput](https://sonoransun.github.io/highuvlith/playground/throughput/) · [EUV mirrors](https://sonoransun.github.io/highuvlith/playground/euv-mirrors/) · [Standing waves](https://sonoransun.github.io/highuvlith/playground/thin-film/) · [Resist blur](https://sonoransun.github.io/highuvlith/playground/resist-blur/) · [Multipatterning](https://sonoransun.github.io/highuvlith/playground/multipatterning/) (closed-form teaching toys in the browser, not the engine) |
| [**Simulator**](https://sonoransun.github.io/highuvlith/simulator/) | [Getting started](https://sonoransun.github.io/highuvlith/getting-started/) · [Simulation pipeline](https://sonoransun.github.io/highuvlith/pipeline/) · [Optical systems](https://sonoransun.github.io/highuvlith/optics/) · [Vector imaging](https://sonoransun.github.io/highuvlith/vector-imaging/) · [Masks](https://sonoransun.github.io/highuvlith/masks/) · [Metrics & process window](https://sonoransun.github.io/highuvlith/metrics-and-process-window/) · [Materials](https://sonoransun.github.io/highuvlith/materials/) · [Optimization & research](https://sonoransun.github.io/highuvlith/research-modules/) · [Architecture](https://sonoransun.github.io/highuvlith/architecture/) |
| [**Sources**](https://sonoransun.github.io/highuvlith/sources/) | [DUV/UV heritage](https://sonoransun.github.io/highuvlith/sources/duv-heritage/) · [VUV excimer](https://sonoransun.github.io/highuvlith/sources/vuv-excimer/) · [Laser-produced plasma](https://sonoransun.github.io/highuvlith/sources/lpp/) · [Discharge-produced plasma](https://sonoransun.github.io/highuvlith/sources/dpp/) · [Synchrotron](https://sonoransun.github.io/highuvlith/sources/synchrotron/) · [XFEL](https://sonoransun.github.io/highuvlith/sources/xfel/) · [LPA-FEL](https://sonoransun.github.io/highuvlith/sources/lpa-fel/) · [SSMB](https://sonoransun.github.io/highuvlith/sources/ssmb/) · [Inverse Compton](https://sonoransun.github.io/highuvlith/sources/inverse-compton/) · [Smith–Purcell](https://sonoransun.github.io/highuvlith/sources/smith-purcell/) · [High-harmonic generation](https://sonoransun.github.io/highuvlith/sources/hhg/) · [Soft X-ray laser](https://sonoransun.github.io/highuvlith/sources/soft-xray-laser/) · [X-ray tube](https://sonoransun.github.io/highuvlith/sources/xray-tube/) · [Betatron](https://sonoransun.github.io/highuvlith/sources/betatron/) · [Entangled photons](https://sonoransun.github.io/highuvlith/sources/entangled-photon/) |
| [**Processes**](https://sonoransun.github.io/highuvlith/processes/) | [Thin film](https://sonoransun.github.io/highuvlith/processes/thin-film/) · [Resist models](https://sonoransun.github.io/highuvlith/processes/resist-models/) · [Volumetric exposure](https://sonoransun.github.io/highuvlith/processes/volumetric-exposure/) · [LIGA deep X-ray](https://sonoransun.github.io/highuvlith/processes/liga-deep-xray/) · [Grayscale](https://sonoransun.github.io/highuvlith/processes/grayscale/) · [Interference & two-photon](https://sonoransun.github.io/highuvlith/processes/interference-volumetric/) · [Talbot lithography](https://sonoransun.github.io/highuvlith/processes/talbot/) · [Heralded ghost lithography](https://sonoransun.github.io/highuvlith/processes/ghost-lithography/) |
| [**Reference**](https://sonoransun.github.io/highuvlith/reference/) | [Capability matrix](https://sonoransun.github.io/highuvlith/capability-matrix/) · [TOML configuration](https://sonoransun.github.io/highuvlith/configuration/) · [CLI](https://sonoransun.github.io/highuvlith/cli/) · [GUI](https://sonoransun.github.io/highuvlith/gui/) · [Python API](https://sonoransun.github.io/highuvlith/python-api/) · [Python API modules](https://sonoransun.github.io/highuvlith/python-api-modules/) · [Glossary](https://sonoransun.github.io/highuvlith/reference/glossary/) · [Accessibility](https://sonoransun.github.io/highuvlith/reference/accessibility/) |
| **Develop** | [Extending highuvlith](https://sonoransun.github.io/highuvlith/extending/) · [Roadmap](https://sonoransun.github.io/highuvlith/roadmap/) · [Contributing](CONTRIBUTING.md) |

<details>
<summary>Validation and performance (test counts as of 2026-12-28; benchmarks as of 2026-09-30)</summary>

Validation is layered; every tier pins something the one above it cannot. The counts below were last refreshed on 2026-12-28.

| Layer | Where | What it pins |
|---|---|---|
| Closed-form fixtures | `crates/highuvlith-core/tests/analytical_validation.rs` | Fresnel/Brewster/quarter-wave, the coherent three-beam image through focus, computed independently of the code |
| Analytical limits | `tests/vector_pupil.rs`, `vector_imaging.rs`, `imaging_validation.rs` | Two-beam TE/TM contrast, energy statements, resolution limits, a direct Abbe sum the SOCS engine matches to 1e-8 |
| Regression and property tests | unit tests in every module, `proptest_physics.rs` | Every corrected defect kept as a test; physical bounds over random inputs |
| CI matrix and docs | `.github/workflows/ci.yml` | Rust on Ubuntu/macOS/Windows, Python 3.12/3.13, the six notebooks, every verified example in `docs/` and this README, the figure registries, a strict site build |

<!-- TEST-COUNTS: final full test run on 2026-12-28. -->
| Suite | Count (2026-12-28) |
|---|---|
| Rust core unit tests | 753 passed, 3 ignored (high-statistics Monte Carlo runs) |
| Rust core integration tests | 90 (analytical 8, imaging validation 18, source sampling 2, optics presets 13, vector pupil 26, vector imaging 8, MNSL 13, property-based 2) + 1 doctest |
| CLI tests | 126 unit + 37 end-to-end (every `examples/*.toml` included) |
| GUI tests | 70 |
| Python tests | 426 passed |
| Docs tests | 127 site examples, 129 tests (`tests/docs/test_site_examples.py`, release build); 115 consistency tests in the other files of `tests/docs`, 1 skipped |
| Site tests | 387 for the build hooks (`docs/hooks`), 102 for the publishing and checking scripts (`scripts`), 364 for the pages' JavaScript (`docs/javascripts/tests`) |
<!-- /TEST-COUNTS -->

Performance, measured with `cargo bench -p highuvlith-core` ([`benches/aerial_benchmark.rs`](crates/highuvlith-core/benches/aerial_benchmark.rs); criterion, release build, 20 SOCS kernels) on an Apple M3 Pro (11 cores) shared with other build jobs — treat the numbers as ±20 %. VUV = F₂, σ 0.7, NA 0.75, 2 nm pixels; EUV = 13.5 nm, σ 0.7, Schwarzschild NA 0.33, 1 nm pixels. Measured on 2026-09-30 when the current imaging engine was merged and not re-benchmarked since; later additions (clear-field normalization, vector and multilayer options) are not in these numbers.

| Operation | Time |
|---|---|
| Engine creation (source sampling + TCC decomposition), VUV 128² / 256² | 0.26 ms / 1.4 ms |
| Engine creation, EUV 128² / 256² | 2.9 ms / 21 ms |
| One aerial image, VUV 128² / 256² / 512² | 0.56 ms / 2.7 ms / 21 ms |
| One aerial image, EUV 256² | 3.0 ms |
| 21-plane focus sweep with exact defocus (kernels rebuilt per plane), VUV / EUV 256² | 34 ms / 307 ms |
| 21-plane sweep with the legacy kernel-phase defocus, VUV 256² | 28 ms |
| Exact per-wavelength imaging of a 5-line comb, EUV 128² / 256² | 11 ms / 97 ms |

Image computation parallelizes over kernels, focus planes and wavelengths with Rayon and is bit-reproducible regardless of thread count.

</details>

## Contributing · License

Build, test and documentation conventions — including the rule that a capability change updates the module header, the capability matrix and the page's Status line in the same PR — are in [CONTRIBUTING.md](CONTRIBUTING.md).
MIT — see [LICENSE](LICENSE).
