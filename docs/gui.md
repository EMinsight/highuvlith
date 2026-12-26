---
description: "The egui GUI: theme-matched captures of all six views beside the text that explains them, the source panel with its fidelity badges, optics and imaging settings, and what the GUI does not show."
---

# GUI

**Status:** ✅ Implemented — the [egui](https://github.com/emilk/egui) app in [`crates/highuvlith-gui`](../crates/highuvlith-gui/src) drives the same core models as the CLI and Python API on background threads and adds no physics of its own; every number it shows carries the grade of the core model behind it · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">An interactive front end for the whole pipeline: pick any of the fourteen light-source families or their presets, watch the physics derived from the machine parameters, choose optics and imaging settings, and look at the aerial image, its cross-section, the dose-aware process window, 3-D resist / LIGA / Talbot volumes and the LIGA depth dose. It is for exploring; batch runs belong to the CLI and arrays to Python.</p>

**Same thing elsewhere:** Python [`simulate_line_space`](python-api.md#quick-start) · CLI [`simulate`](cli.md#simulate) · TOML [`examples/sim.toml`](../examples/sim.toml) · physics [Simulation pipeline](pipeline.md)

<!-- gui-layout-annotated -> gui.md -->
<figure markdown="span">

![The GUI on its Aerial image tab with three numbered overlays: 1 the Source, Optics and Imaging controls, 2 the tab bar and the EUV aerial image with its metrics, 3 the status bar reporting 21 kernels, the captured TCC fraction and the contrast 0.4544.](assets/images/gui/gui-layout-annotated-light.png#gh-light-mode-only)
![The GUI on its Aerial image tab with three numbered overlays: 1 the Source, Optics and Imaging controls, 2 the tab bar and the EUV aerial image with its metrics, 3 the status bar reporting 21 kernels, the captured TCC fraction and the contrast 0.4544.](assets/images/gui/gui-layout-annotated-dark.png#gh-dark-mode-only)

<figcaption><strong>Controls on the left, six views on the right, the run's numbers along the bottom.</strong> 1 controls, 2 the tab bar and the active view, 3 the status bar with kernels, captured TCC fraction and contrast; the capture's theme follows the page's. <em>Annotated real capture; nothing is mocked.</em></figcaption>
</figure>

**Every image on this page is the GUI's own frame, in the theme of the page you are reading.** Each view was captured twice by the app's `--offscreen` mode — once with egui's light visuals, once with its dark — so switching the site's colour scheme switches the captures too. `--offscreen` runs the same UI code as the window but renders it without opening one, and every number this page quotes from a capture is recomputed through the Python API by `docs/figures/gui/make_gui_media.py --check`, which also pins each capture's hash.

## Find by task

| I want to … | Where |
|---|---|
| start the app with a preset, optics and a mask | [Running](#running) |
| know what each region of the window does | [Layout](#layout) |
| pick a source family and read its fidelity badge | [Source panel](#source-panel) |
| choose a lens, mirror optics or the multilayer pupil | [Optics](#optics) |
| switch defocus, vector or polychromatic imaging | [Imaging settings](#imaging-settings) |
| set the mask, grid and threshold | [Mask, grid, focus](#mask-grid-focus) |
| read a view (aerial, cross-section, process window, volumes, LIGA, source) | [Views](#views) |
| save an image | [Export](#export) |
| check what is not in the GUI | [What the GUI does not show](#what-the-gui-does-not-show) |

## At a glance

<!-- huv-table: stack -->

| View (tab) | Shows | Core model | Grade | Captured |
|---|---|---|---|---|
| Aerial image | heatmap, contrast, printed CD, NILS, k₁ | Hopkins/SOCS imaging | ✅ Implemented | [yes](#views) |
| Cross-section | the y = 0 intensity row with the threshold and printed edges | the same image | ✅ Implemented | [yes](#views) |
| Process window | Bossung curves, ED window, EL vs DOF | dose-aware `ProcessWindow::compute` | 🔶 Simplified constant-threshold resist | [yes](#views) |
| Volume viewer | latent, developed, LIGA and Talbot volumes | volumetric chain, LIGA, Talbot | 🔶 Simplified chain; LIGA depth dose ✅ Implemented; Talbot 🔶 Simplified | [yes](#views) (Talbot) |
| LIGA depth dose | absorbed dose vs depth, exposure time | LIGA depth dose | ✅ Implemented | [yes](#views) |
| Source | badge, derived quantities, spectrum, pupil fill | the source factories | grade per family | [yes](#views) |

## Running

```bash
cargo run -p highuvlith-gui --release
```

A debug build works but is noticeably slower on the process-window and volume views. Command-line options (all optional):

| Option | Meaning |
|---|---|
| `--preset NAME` | source preset, e.g. `arf`, `f2`, `lpp-sn`, `lpp-sn-500w`, `xfel-flash`, `hhg-ne`, `tube-w`, `betatron` (the full list is the `cli_name` table in [`sources.rs`](../crates/highuvlith-gui/src/sources.rs)) |
| `--optics NAME` | optics preset: `193i` (NA 1.35 water immersion), `nxe` (EUV NA 0.33), `high-na` (EUV NA 0.55) |
| `--tab NAME` | `aerial`, `cross-section`, `process-window`, `volume`, `liga`, `source` |
| `--dataset NAME` | volume dataset: `latent`, `developed`, `liga`, `talbot` |
| `--cd NM`, `--pitch NM` | mask line CD and pitch |
| `--size WxH` | window size in points (default 1500x950; 1500x835 for `--offscreen`) |
| `--theme light\|dark` | egui's light or dark visuals (default: follow the system) |
| `--screenshot FILE.png` | open the window, save a PNG of it once the view has been computed, then exit |
| `--offscreen FILE.png` | render the UI to a PNG **without opening a window**, once the view has been computed, then exit |
| `--scale F` | pixels per point for `--offscreen` (default 2) |

The canonical run of the [CLI](cli.md#simulate) and the [Python quick start](python-api.md#quick-start) is `--preset f2 --cd 65 --pitch 180` with the default refractive optics at NA 0.75.

<details markdown="1">
<summary>Screenshots — how the twelve captures on this page are made</summary>

Each capture is `--offscreen` at 2× (3000 px wide), downscaled to 1500 px wide (835 px tall; 1000 px for the process window and the volume viewer, so their plots and data rows are not cut off) and quantised to 256 colours by the media script, which then pins its sha256. `--offscreen` drives an `egui::Context` with synthetic frames and rasterises egui's own triangle meshes on the CPU ([`offscreen.rs`](../crates/highuvlith-gui/src/offscreen.rs)), so no window, event loop or GPU surface is created. Pixels can differ slightly from the window's GPU rendering (no dithering); layout, text and numbers are the app's own. The status bar's millisecond timings vary from run to run.

```bash
cargo build -p highuvlith-gui --release
B=target/release/highuvlith-gui
for t in light dark; do
  $B --preset lpp-sn --optics nxe --cd 16 --pitch 32 --tab aerial     --theme $t --offscreen gui-tab-aerial-$t.png
  $B --preset arf --optics 193i --cd 60 --pitch 130 --tab cross-section  --theme $t --offscreen gui-tab-cross-section-$t.png
  $B --preset arf --optics 193i --cd 60 --pitch 130 --tab process-window --size 1500x1000 --theme $t --offscreen gui-tab-process-window-$t.png
  $B --preset lpp-sn --optics nxe --cd 75 --pitch 100 --tab volume --dataset talbot --size 1500x1000 --theme $t --offscreen gui-tab-volume-$t.png
  $B --preset tube-w --tab liga                                        --theme $t --offscreen gui-tab-liga-$t.png
  $B --preset ssmb --optics nxe --tab source                           --theme $t --offscreen gui-tab-source-$t.png
done
```

`python docs/figures/gui/make_gui_media.py --capture [NAME …]` runs exactly these commands (all twelve, or the named captures), ingests the results and prints the new pins; `--check` verifies the pins and recomputes every quoted number through the Python API.

</details>

## Layout

- **Left panel** (1) — collapsible sections: Source, Optics, Imaging settings, Mask, Grid, Focus & threshold (and LIGA exposure when an X-ray source is selected).
- **Central panel** (2) — six tabs: Aerial image, Cross-section, Process window, Volume viewer, LIGA depth dose, Source. Tabs that make no sense for the selected source are disabled (projection views for LIGA sources and vice versa).
- **Bottom bar** (3) — wavelength, NA, grid, number of SOCS kernels and the fraction of the TCC they capture, engine/image times and the contrast; a spinner while a computation runs.

All physics runs on worker threads with latest-wins coalescing: dragging a slider never queues a backlog and the UI never blocks. Engines are cached by everything that defines them (source, optics, imaging settings, grid), so moving focus, CD or threshold reuses the engine. Errors from the core (an HHG harmonic beyond the cutoff, an unreachable FEL set-point, NA above the immersion limit, …) are shown in place of the result and clear when the inputs become valid.

## Source panel

A dropdown selects the family; buttons below it load the family's presets. Every preset is built from the corresponding core factory, so its numbers are the core's, and every family shows the grade of its [matrix row](capability-matrix.md#light-sources) in the app itself:

<!-- gui-source-badge -> gui.md -->
<figure markdown="span">

![The Source tab header for the SSMB storage ring: the TOML type tag, the Theoretical badge and its one-line justification (the 1 kW point needs a bunching factor b ≈ 0.146 never demonstrated), and the set-point line 13.500 nm, bandwidth 13.500 pm, average power 1000.0 W.](assets/images/gui/gui-source-badge-light.png#gh-light-mode-only)
![The Source tab header for the SSMB storage ring: the TOML type tag, the Theoretical badge and its one-line justification (the 1 kW point needs a bunching factor b ≈ 0.146 never demonstrated), and the set-point line 13.500 nm, bandwidth 13.500 pm, average power 1000.0 W.](assets/images/gui/gui-source-badge-dark.png#gh-dark-mode-only)

<figcaption><strong>Every source family shows its matrix grade inside the app.</strong> Here SSMB's Theoretical badge and its one-sentence reason, 1:1 from the Source tab. <em>Real capture, 1:1 crop; nothing is mocked.</em></figcaption>
</figure>

<!-- huv-table: stack -->

| Family (type tag) | Presets | Wavelength | Route |
|---|---|---|---|
| [VUV / DUV / UV](sources/vuv-excimer.md) (`vuv`) | F₂ 157.63, ArF 193.368, KrF 248.3, Hg i/h/g lines ([heritage](sources/duv-heritage.md)), Ar₂ 126 (🧪 hypothetical) | fixed line | projection |
| [LPA-FEL](sources/lpa-fel.md) (`lpa_fel`) | 25 nm / 500 MeV (projection), 420 nm / 100 MeV (BELLA, demonstrated) | **derived**: undulator resonance | projection |
| [LPP](sources/lpp.md) (`lpp`) | Sn CO₂ (NXE:3400B, 250 W at IF), Sn 1 µm, Sn 2 µm (projection), Sn 500 W at IF (NXE:3800E class; drive power assumed), Gd 6.7, Tb 6.5 (power projections) | fixed line | projection |
| [Synchrotron](sources/synchrotron.md) (`synchrotron`) | compact EUV undulator, LIGA bending magnet | **derived**: undulator resonance (bending magnet: white beam) | projection / LIGA |
| [HHG](sources/hhg.md) (`hhg`) | Ne q = 59 (13.56 nm), Ar q = 27 (29.6 nm) | **derived**: driver / q | projection |
| [XFEL / FEL](sources/xfel.md) (`xfel`) | FLASH-like SASE, FERMI-like seeded, CW-SC (🧪), ERL (🧪) | set-point (K gap-tuned) | projection |
| [Inverse Compton](sources/inverse-compton.md) (`ics`) | compact EUV design point | **derived**: Compton upshift | projection |
| [SSMB](sources/ssmb.md) (`ssmb`) | 1 kW EUV design point | **derived**: modulation λ / harmonic | projection |
| [Entangled photons](sources/entangled-photon.md) (`entangled`) | NOON N = 2 at 157.63 nm | set-point | projection (classical imaging) |
| [Hard X-ray tube](sources/xray-tube.md) (`xray_tube`) | W 60 kV, Mo 50 kV, Cu 40 kV, Rh 50 kV | **derived**: mean photon energy of the filtered spectrum | LIGA |
| [DPP / LDP](sources/dpp.md) (`dpp`) | Sn LDP (360 W into 2π, ≈ 34 W at IF), Xe DPP (metrology class) | fixed line | projection |
| [Soft-X-ray laser](sources/soft-xray-laser.md) (`sxrl`) | Ni-like Ag 13.9, Cd 13.2, Mo 18.9, Ne-like Ar 46.9 nm | fixed atomic line | projection |
| [Betatron](sources/betatron.md) (`betatron`) | 100 TW-class LWFA | **derived**: hc / mean photon energy | LIGA |
| [Smith–Purcell](sources/smith-purcell.md) (`smith_purcell`) | 30 keV, first order at 90° (13.5 nm) | **derived**: dispersion relation | projection |

For each family the panel shows:

- the **status badge** and a one-line justification mirroring the family's docs page, plus a preset-specific badge and provenance note where the preset differs (e.g. the hypothetical Ar₂ preset, the LPP Gd/Tb power projections, the XFEL CW-SC and ERL presets);
- the **wavelength** with how it arises — "fixed by the emitting line", a set-point, or "DERIVED from the machine" with the formula; for derived families the wavelength moves when the machine sliders move;
- the family's **main machine parameters** as sliders (e.g. LPP drive power, CE, 2π-to-IF efficiency and rep rate; undulator energy, period and K; HHG gas, intensity, harmonic with the live cutoff limit, and either the driver average power — the harmonic power is then derived as P_driver × η_q — or a stored pulse energy; X-ray tube anode, kV, mA and Be window);
- a collapsible **Derived quantities** table: every entry of the core's `derived_quantities()` with value, unit and note (gain lengths, flux, photon budgets, power ratios to a 250 W HVM source, exposure-time bounds, …);
- a collapsible **Pupil fill** section: the family default (a conventional disk of σ for incoherent sources, a coherence-derived Gaussian for beams) or an explicit conventional, annular, dipole (two poles) or quadrupole fill.

<!-- gui-source-derived -> gui.md -->
<figure markdown="span">

![The derived-quantities table of the Source tab for SSMB: photon energy 91.840 eV, harmonic number 78, electron gamma 783.8, bunching factor 0.1458, coherent power 1000.0 W, incoherent power 1.674 W, projected power 1000.0 W and photon rate 6.796e19 photons/s, each with its formula.](assets/images/gui/gui-source-derived-light.png#gh-light-mode-only)
![The derived-quantities table of the Source tab for SSMB: photon energy 91.840 eV, harmonic number 78, electron gamma 783.8, bunching factor 0.1458, coherent power 1000.0 W, incoherent power 1.674 W, projected power 1000.0 W and photon rate 6.796e19 photons/s, each with its formula.](assets/images/gui/gui-source-derived-dark.png#gh-dark-mode-only)

<figcaption><strong>Each derived number names its formula, and imaging never reads it.</strong> The informational block under every source, 1:1 from the SSMB Source tab. <em>Real capture, 1:1 crop; nothing is mocked.</em></figcaption>
</figure>

**X-ray tube, betatron and bending-magnet sources** are broadband and incoherent: the panel says so and routes them to the LIGA view (deep X-ray proximity printing) instead of projection imaging.

The **Source** tab repeats the badges and derived quantities at full width and plots the spectral samples and the sampled pupil fill (for X-ray sources: the photon spectrum) — see [Views](#views).

## Optics

- **Kind**: Auto (refractive above 110 nm, reflective EUV projection optics below — no transparent lens material exists below ~110 nm), dry refractive lens, refractive lens + water immersion (NA up to 0.95·n; n = 1.437 at 193 nm), EUV projection optics, Schwarzschild objective, Fresnel zone plate. Forcing a refractive lens below 110 nm is allowed but flagged as unphysical ([Optical systems](optics.md)).
- **Presets**: 193i (NA 1.35, water), EUV NXE (NA 0.33, unobscured), High-NA (NA 0.55 with a 0.2·NA central obscuration — an assumed value).
- **NA**, **central obscuration** (reflective optics), **flare fraction**.
- **Angle-dependent multilayer pupil** (EUV projection / Schwarzschild, opt-in, 🔶 Simplified): Mo/Si, La/B₄C or La/B coating, period, number of coated mirrors and an incidence-angle map (angle at the pupil centre, radial change at the rim, linear tilt and its azimuth) applied to every mirror. The panel shows the single-mirror reflectance at the source wavelength so a mistuned coating is visible. The angle map is a user assumption, not a ray trace of a real design; with the clear-field normalization it changes the image shape (apodization and phase), not the dose ([Materials](materials.md)).

**The EUV pupil is isotropic on the wafer side**: anamorphic 4×/8× magnification and mask-3D effects are not modelled.

## Imaging settings

- **Defocus model**: Exact (defocus inside the pupil at every source point, the default) or the legacy kernel-phase approximation, kept for comparison.
- **Imaging model**: scalar, or vector with illumination polarization X, Y, TE (azimuthal), TM (radial) or unpolarized ([Vector imaging](vector-imaging.md)).
- **Intensity scale**: relative (clear field = 1, the default) or absolute.
- **Spectrum**: monochromatic (centre wavelength), narrow-band (centre-wavelength kernels with a chromatic focus shift per spectral sample; valid for Δλ/λ ≪ 1) or per-wavelength (a TCC rebuilt at every spectral sample — the honest mode for an HHG comb or other broad spectra); the number of spectral samples can be overridden.
- **Max SOCS kernels**.

## Mask, grid, focus

- **Mask**: lines/spaces or a contact array; pitch and CD (or hole size); reverse field tone; 6 % / 180° attenuated PSM. Thin (Kirchhoff) mask with the exact Fourier-series spectrum; no mask-3D ([Masks](masks.md)).
- **Grid**: grid size (power of two) with an automatic commensurate grid — the field holds a whole number of pitches and the pixel is small enough to represent the full band (1+σ)·NA/λ that reaches the pupil. The chosen field, pixel and Nyquist-safe pixel are shown; a manual target pixel is available.
- **Focus & threshold**: focus slider scaled to the Rayleigh DOF nλ/(2NA²) (a ± half-range) and the constant-threshold print level used for printed CD and NILS.

## Views

**Aerial image** — heatmap (Inferno, Blues or grayscale colormap) with colour bar and value readout on hover; contrast, I_min/I_max, printed CD and NILS at the threshold, and k₁ with the pitch cutoff λ/(NA(1+σ)) ([Simulation pipeline](pipeline.md)).

<!-- gui-tab-aerial -> gui.md -->
<figure markdown="span">

![The GUI on its Aerial image tab: Sn LPP source and EUV NXE optics (NA 0.33) on the left, the 13.5 nm aerial image of 16 nm lines on a 32 nm pitch with its colour scale, the metrics rows (contrast 0.4544, printed CD 16.587 nm, NILS 1.442) and the status bar naming 21 kernels.](assets/images/gui/gui-tab-aerial-light.png#gh-light-mode-only)
![The GUI on its Aerial image tab: Sn LPP source and EUV NXE optics (NA 0.33) on the left, the 13.5 nm aerial image of 16 nm lines on a 32 nm pitch with its colour scale, the metrics rows (contrast 0.4544, printed CD 16.587 nm, NILS 1.442) and the status bar naming 21 kernels.](assets/images/gui/gui-tab-aerial-dark.png#gh-dark-mode-only)

<figcaption><strong>EUV 16 nm lines on a 32 nm pitch print at 16.587 nm, NILS 1.442.</strong> The Sn LPP preset through the NXE optics (NA 0.33): image, colour scale, metrics rows and, in the status bar, 21 kernels and the captured TCC fraction; made with <code>highuvlith-gui --preset lpp-sn --optics nxe --cd 16 --pitch 32 --tab aerial --offscreen</code>. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

**Cross-section** — intensity along the y = 0 row with the threshold line and marked printed edges; a data table. It is the row the aerial view's printed CD is measured on: where the curve crosses the threshold, the line edge prints.

<!-- gui-tab-cross-section -> gui.md -->
<figure markdown="span">

![The GUI on its Cross-section tab for ArF 193 nm with water immersion (NA 1.35), 60 nm lines on a 130 nm pitch: the y = 0 intensity row, the dashed 0.3 threshold, the marked printed edges and the readout printed CD 54.333 nm, NILS 1.914.](assets/images/gui/gui-tab-cross-section-light.png#gh-light-mode-only)
![The GUI on its Cross-section tab for ArF 193 nm with water immersion (NA 1.35), 60 nm lines on a 130 nm pitch: the y = 0 intensity row, the dashed 0.3 threshold, the marked printed edges and the readout printed CD 54.333 nm, NILS 1.914.](assets/images/gui/gui-tab-cross-section-dark.png#gh-dark-mode-only)

<figcaption><strong>Where the row crosses the threshold, the line prints: 54.333 nm for a 60 nm mask line.</strong> ArF 193 nm in water, NA 1.35, 130 nm pitch: the y = 0 intensity row with the 0.3 threshold and the printed edges marked, NILS 1.914; made with <code>highuvlith-gui --preset arf --optics 193i --cd 60 --pitch 130 --tab cross-section --offscreen</code>. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

**Process window** — a dose × focus sweep through the core's dose-aware `ProcessWindow::compute` with a constant-threshold resist (🔶 Simplified): Bossung curves (printed CD vs focus per dose) with the CD spec band, the exposure–defocus window (in-spec region, largest DOF×EL rectangle, DOF at 5 % EL), and EL vs DOF. Best focus, dose-to-size, DOF and EL are tabulated ([Metrics and process window](metrics-and-process-window.md)).

<!-- gui-tab-process-window -> gui.md -->
<figure markdown="span">

![The Process window tab for ArF 193 nm in water (NA 1.35), 60 nm lines on a 130 nm pitch: sweep controls, summary rows (DOF at dose-to-size 167.8 nm, exposure latitude 19.618 %, dose-to-size 27.241 mJ/cm²), Bossung curves per dose and the exposure–defocus window with its largest DOF × EL rectangle.](assets/images/gui/gui-tab-process-window-light.png#gh-light-mode-only)
![The Process window tab for ArF 193 nm in water (NA 1.35), 60 nm lines on a 130 nm pitch: sweep controls, summary rows (DOF at dose-to-size 167.8 nm, exposure latitude 19.618 %, dose-to-size 27.241 mJ/cm²), Bossung curves per dose and the exposure–defocus window with its largest DOF × EL rectangle.](assets/images/gui/gui-tab-process-window-dark.png#gh-dark-mode-only)

<figcaption><strong>At dose-to-size the 60 nm lines keep 167.8 nm of depth of focus.</strong> ArF 193i, 130 nm pitch: Bossung curves per dose, the exposure–defocus window with its largest DOF × EL rectangle (137.2 nm × 11.841 %) and exposure latitude against DOF; made with <code>highuvlith-gui --preset arf --optics 193i --cd 60 --pitch 130 --tab process-window --size 1500x1000 --offscreen</code>. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

**Volume viewer** — z-slice scrubber with an x–y slice and an x–z cross-section at a chosen y, colormap with global or per-view range, colour bar and value readout on hover, PNG export of either view. Datasets:

- resist latent image (PAC) of the volumetric exposure through focus, after an optional Gaussian or CAR reaction–diffusion bake ([Volumetric exposure](processes/volumetric-exposure.md));
- developed resist from fast-marching or level-set development (1 = dissolved). The GUI's defaults for this dataset (resist thickness, dose, bake, development time) are stated once, beside the CLI's and Python's, in [Reference → Defaults by front end](reference/index.md#defaults-by-front-end); the bake is on by default because on bare Si the ≈ 48 nm standing waves otherwise stall the dissolution front at the first node, and the core's default resist is illustrative and low contrast, so the window is narrow;
- LIGA absorbed dose (kJ/cm³) — X-ray sources only ([LIGA](processes/liga-deep-xray.md));
- Talbot carpet I(x, z) behind an amplitude or π-phase grating, an x–z plane ([Talbot](processes/talbot.md)). The grating's period and line width come from the Mask section, so choose a period of several wavelengths: a period below the wavelength (180 nm at 193 nm, say) leaves only the zeroth order propagating, and the carpet shows a field that decays instead of re-imaging.

<!-- gui-tab-volume -> gui.md -->
<figure markdown="span">

![The Volume viewer on the Talbot carpet at 13.5 nm: a 100 nm grating 25 % open with ±10 orders, its profile just behind the grating, the x–z section over two Talbot lengths with self-images near 1475 and 2950 nm and shifted copies between, and the rows Talbot length 1481.5 nm, exact 1474.7 nm.](assets/images/gui/gui-tab-volume-light.png#gh-light-mode-only)
![The Volume viewer on the Talbot carpet at 13.5 nm: a 100 nm grating 25 % open with ±10 orders, its profile just behind the grating, the x–z section over two Talbot lengths with self-images near 1475 and 2950 nm and shifted copies between, and the rows Talbot length 1481.5 nm, exact 1474.7 nm.](assets/images/gui/gui-tab-volume-dark.png#gh-dark-mode-only)

<figcaption><strong>A 100 nm grating at 13.5 nm re-images itself near 1475 nm.</strong> Sn LPP at 13.5 nm, a binary amplitude grating 25 % open, ±10 orders over two Talbot lengths: the x–z section shows the self-images and the half-period-shifted copies between them, with the paraxial (1481.5 nm) and exact (1474.7 nm) Talbot lengths below; made with <code>highuvlith-gui --preset lpp-sn --optics nxe --cd 75 --pitch 100 --tab volume --dataset talbot --size 1500x1000 --offscreen</code>. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

**LIGA depth dose** — for X-ray tube, betatron and bending-magnet sources: absorbed dose vs depth in PMMA with the bottom (clearing) dose and damage ceiling, exposure time from the absolute flux when enabled (tube and betatron as point sources at a given distance, bending magnet from ring current, acceptance and scan), Be/Al/Kapton filters, Au absorber and Ti membrane, Fresnel or legacy Gaussian proximity model, and a warning when the grid under-resolves the Fresnel scale √(λd). "Open the 3D dose in the volume viewer" hands the dose volume to the volume viewer. The same curves, computed by the same core function, are on the [LIGA page](processes/liga-deep-xray.md); below, a W tube at 100 mm with the default 500 µm stack.

<!-- gui-tab-liga -> gui.md -->
<figure markdown="span">

![The LIGA depth dose tab for the W-anode X-ray tube at 60 kV / 30 mA: absorbed dose against depth in 500 µm of PMMA with the clearing-dose and damage-ceiling lines, the summary (top / bottom dose 4.99 / 3.00 kJ/cm³, exposure time 393882.2 s, 109.41 h) and the grid under-resolution warning.](assets/images/gui/gui-tab-liga-light.png#gh-light-mode-only)
![The LIGA depth dose tab for the W-anode X-ray tube at 60 kV / 30 mA: absorbed dose against depth in 500 µm of PMMA with the clearing-dose and damage-ceiling lines, the summary (top / bottom dose 4.99 / 3.00 kJ/cm³, exposure time 393882.2 s, 109.41 h) and the grid under-resolution warning.](assets/images/gui/gui-tab-liga-dark.png#gh-dark-mode-only)

<figcaption><strong>In this model a W tube 100 mm away needs 109.41 h to clear 500 µm of PMMA.</strong> Dose in the open areas falls from 4.99 to 3.00 kJ/cm³ with depth (ratio 1.66), below the 20 kJ/cm³ damage ceiling; made with <code>highuvlith-gui --preset tube-w --tab liga --offscreen</code>. The tube's flux is simplified (🔶), so the time is likely optimistic. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

**Source** — the badges and derived quantities at full width, the spectral samples and the sampled pupil fill (for X-ray sources: the photon spectrum).

<!-- gui-tab-source -> gui.md -->
<figure markdown="span">

![The Source tab for the SSMB storage ring 1 kW design point: the Theoretical fidelity badge with its justification, the derived-quantities table (harmonic number 78, bunching factor 0.1458, coherent power 1000.0 W, photon rate 6.796e19 photons/s), the spectral samples and the sampled pupil fill.](assets/images/gui/gui-tab-source-light.png#gh-light-mode-only)
![The Source tab for the SSMB storage ring 1 kW design point: the Theoretical fidelity badge with its justification, the derived-quantities table (harmonic number 78, bunching factor 0.1458, coherent power 1000.0 W, photon rate 6.796e19 photons/s), the spectral samples and the sampled pupil fill.](assets/images/gui/gui-tab-source-dark.png#gh-dark-mode-only)

<figcaption><strong>SSMB's 1 kW point needs a bunching factor of 0.1458, never demonstrated.</strong> The Source tab through the NXE optics: the Theoretical badge and its reason, the derived quantities with their formulas, the spectral samples and the sampled pupil fill; made with <code>highuvlith-gui --preset ssmb --optics nxe --tab source --offscreen</code>. <em>Real capture; nothing is mocked.</em></figcaption>
</figure>

## Export

- **Save PNG** (aerial image and each volume view) writes the image at its native resolution with the colours shown.
- **Screenshot** (top right) saves the whole window; `--screenshot FILE.png` does the same from the command line and exits.
- **`--offscreen FILE.png`** renders the same frame without a window (for scripts, CI and documentation; see [Running](#running)).

Both are written to the working directory as compressed RGBA PNGs (adaptive row filters plus DEFLATE via the `png` crate). A full-window capture at 2× scale (3000 × 1670 px, 20 MB of raw pixels) is about 0.4 MB.

## What the GUI does not show

- Grayscale lithography, interference lithography, heralded ghost lithography, ILT/OPC/SRAF, double patterning, DSA, ptychography, MNSL, stochastic/shot-noise analysis and the quantum N-photon imaging module are not in the GUI; use the [Python API](./python-api.md) (and, where a mode exists, the [CLI](./cli.md)).
- Thin-film stack reflectivity (swing curves) and resist chemistry beyond the volumetric exposure / bake / development chain are not exposed as separate views.
- Entangled-photon sources are imaged classically, like the rest of the pipeline; the λ/N figure appears only as a derived quantity.

**Where next:** [Python API](python-api.md) · [CLI](cli.md) · [Sources](sources/index.md) · [Reference](reference/index.md)
