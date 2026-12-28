---
description: "The egui GUI: theme-matched captures of all six views beside the text that explains them, the source panel with its fidelity badges, optics and imaging settings, and what the GUI does not show."
---

# GUI

**Status:** ✅ Implemented — the [egui](https://github.com/emilk/egui) app in [`crates/highuvlith-gui`](../crates/highuvlith-gui/src) drives the same core models as the CLI and Python API on background threads and adds no physics of its own; every number it shows carries the grade of the core model behind it · [matrix](capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">The desktop app is an interactive front end for the whole pipeline: pick a light source, choose optics and imaging settings, and watch the image change. It is for exploring; batch runs belong to the CLI and arrays to Python. All fourteen source families and their presets are there, with the physics derived from the machine parameters. Six views show the aerial image, its cross-section, the dose-aware process window, the resist, LIGA and Talbot volumes, the LIGA depth dose and the source itself.</p>

**Same thing elsewhere:** Python [`simulate_line_space`](python-api.md#quick-start) · CLI [`simulate`](cli.md#simulate) · TOML [`examples/sim.toml`](../examples/sim.toml) · physics [Simulation pipeline](pipeline.md)

<!-- gui-layout-annotated -> gui.md -->
<figure markdown="span">

![The app's window with three numbered regions: 1 the source, optics and imaging controls, 2 the tab bar and the aerial image of the canonical run with its metrics, 3 the status bar with wavelength, NA, grid, kernels, the captured TCC fraction and the contrast 0.4540.](assets/images/gui/gui-layout-annotated-light.png#gh-light-mode-only)
![The app's window with three numbered regions: 1 the source, optics and imaging controls, 2 the tab bar and the aerial image of the canonical run with its metrics, 3 the status bar with wavelength, NA, grid, kernels, the captured TCC fraction and the contrast 0.4540.](assets/images/gui/gui-layout-annotated-dark.png#gh-dark-mode-only)

<figcaption><strong>Controls on the left, six views on the right, the run's numbers along the bottom.</strong> 1 controls, 2 the tab bar and the active view, 3 the status bar with kernels, captured TCC fraction and contrast; the capture's theme follows the page's. <em>Annotated real capture; nothing is mocked.</em></figcaption>
</figure>

Every image on this page is cut from the GUI's own frame, captured in the app's light and dark theme, so it follows the colour scheme of the page. The numbers quoted from a capture are recomputed through the Python API. [Running](#running) says how the captures are made.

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

| View (tab) | Shows | Core model | Grade |
|---|---|---|---|
| [Aerial image](#aerial-image) | heatmap, contrast, printed CD, NILS, k₁ | Hopkins/SOCS imaging | ✅ Implemented |
| [Cross-section](#cross-section) | the y = 0 intensity row with the threshold and printed edges | the same image | ✅ Implemented |
| [Process window](#process-window) | Bossung curves, ED window, EL against DOF | dose-aware process window, constant-threshold resist | 🔶 Simplified |
| [Volume viewer](#volume-viewer) | latent image and developed resist | volumetric chain | 🔶 Simplified |
| [Volume viewer](#volume-viewer) | LIGA absorbed dose | LIGA depth dose | ✅ Implemented |
| [Volume viewer](#volume-viewer) | Talbot carpet | Talbot self-imaging | 🔶 Simplified |
| [LIGA depth dose](#liga-depth-dose) | absorbed dose vs depth, exposure time | LIGA depth dose | ✅ Implemented |
| [Source](#source-view) | badge, derived quantities, spectrum, pupil fill | the source factories | grade per family |

## Running

```bash
cargo run -p highuvlith-gui --release
```

A debug build works but is noticeably slower on the process-window and volume views. Every option can be left out:

<!-- huv-table: fields -->

| Option | Meaning |
|---|---|
| `--preset NAME` | source preset, for example `arf`, `f2`, `lpp-sn`, `lpp-sn-500w`, `xfel-flash`, `hhg-ne`, `tube-w` or `betatron`; the full list is the `cli_name` table in [sources.rs](../crates/highuvlith-gui/src/sources.rs) |
| `--optics NAME` | optics preset: `193i` (NA 1.35 water immersion), `nxe` (EUV NA 0.33), `high-na` (EUV NA 0.55) |
| `--tab NAME` | `aerial`, `cross-section`, `process-window`, `volume`, `liga`, `source` |
| `--dataset NAME` | volume dataset: `latent`, `developed`, `liga`, `talbot` |
| `--cd NM`, `--pitch NM` | mask line CD and pitch |
| `--size WxH` | window size in points (default 1500x950; 1500x835 for `--offscreen`) |
| `--theme light\|dark` | egui's light or dark visuals (default: follow the system) |
| `--screenshot FILE.png` | open the window, save a PNG of it once the view has been computed, then exit |
| `--offscreen FILE.png` | render the UI to a PNG **without opening a window**, once the view has been computed, then exit |
| `--scale F` | pixels per point for `--offscreen` (default 2) |

The canonical run of the [CLI](cli.md#simulate) and the [Python quick start](python-api.md#quick-start), with the default refractive optics at NA 0.75:

```bash
cargo run -p highuvlith-gui --release -- --preset f2 --cd 65 --pitch 180
```

<details markdown="1">
<summary>Screenshots — how the captures on this page are made</summary>

`--offscreen` runs the same UI code as the window but opens none. It drives an `egui::Context` with synthetic frames and rasterizes egui's own triangle meshes on the CPU ([offscreen.rs](../crates/highuvlith-gui/src/offscreen.rs)), so no window, event loop or GPU surface is created. Pixels can differ slightly from the window's GPU rendering (no dithering); layout, text and numbers are the app's own. The status bar's millisecond timings vary from run to run.

The app lays itself out for the size of its window. Each capture is therefore taken at the size at which its part of the window can be read in this column, then cut to that part at two pixels per point: the views lose the left panel and the status bar, and the panel is set in two columns. The media script quantizes the result to 256 colours and pins its sha256.

```bash
cargo build -p highuvlith-gui --release
B=target/release/highuvlith-gui

capture() {  # name, then the options of the app
  name=$1; shift
  for t in light dark; do
    $B "$@" --theme $t --offscreen gui-$name-$t.png
  done
}

capture window             --preset f2 --cd 65 --pitch 180 --size 1122x720
capture panel              --preset ssmb --optics nxe --tab source --size 1122x1500
capture tab-aerial         --preset lpp-sn --optics nxe --cd 16 --pitch 32 \
                           --tab aerial --size 1210x835
capture tab-cross-section  --preset arf --optics 193i --cd 60 --pitch 130 \
                           --tab cross-section --size 1122x600
capture tab-process-window --preset arf --optics 193i --cd 60 --pitch 130 \
                           --tab process-window --size 1300x960
capture tab-volume         --preset lpp-sn --optics nxe --cd 75 --pitch 100 \
                           --tab volume --dataset talbot --size 1500x1000
capture tab-liga           --preset tube-w --tab liga --size 1134x700
capture tab-source         --preset ssmb --optics nxe --tab source --size 1122x850
```

`python docs/figures/gui/make_gui_media.py --capture [NAME …]` runs the same captures (all of them, or the named ones), cuts them and prints the new pins. `--check` verifies the pins and recomputes every quoted number through the Python API.

</details>

## Layout

1. **Left panel.** Collapsible sections for Source, Optics, Imaging settings, Mask, Grid, and Focus & threshold. LIGA exposure appears when an X-ray source is selected.
2. **Central panel.** Six tabs, one per view. Tabs that make no sense for the selected source are disabled: projection views for LIGA sources, and the reverse.
3. **Bottom bar.** Wavelength, NA, grid, number of SOCS kernels and the fraction of the TCC they capture, engine and image times, and the contrast. A spinner shows while a computation runs.

All physics runs on worker threads, and the latest input wins: dragging a slider never queues a backlog, and the UI never blocks. Engines are cached by everything that defines them (source, optics, imaging settings, grid), so moving focus, CD or threshold reuses the engine.

Errors from the core are shown in place of the result and clear when the inputs become valid: an HHG harmonic beyond the cutoff, an unreachable FEL set-point, an NA above the immersion limit.

## Source panel

A dropdown selects the family; buttons below it load the family's presets. Every preset is built from the corresponding core factory, so its numbers are the core's, and every family shows the grade of its [matrix row](capability-matrix.md#light-sources) in the app itself:

<!-- gui-panel -> gui.md -->
<figure markdown="span">

![The left panel in two columns: the SSMB storage ring with its Theoretical badge, the reason and the preset, λ = 13.500 nm derived from the machine, eight sliders and the EUV optics; then imaging settings, a mask of 65 nm lines on a 180 nm pitch, the 128² grid, focus and print threshold.](assets/images/gui/gui-panel-light.png#gh-light-mode-only)
![The left panel in two columns: the SSMB storage ring with its Theoretical badge, the reason and the preset, λ = 13.500 nm derived from the machine, eight sliders and the EUV optics; then imaging settings, a mask of 65 nm lines on a 180 nm pitch, the 128² grid, focus and print threshold.](assets/images/gui/gui-panel-dark.png#gh-dark-mode-only)

<figcaption><strong>Every source family shows its matrix grade inside the app.</strong> The left panel from top to bottom, in two columns: SSMB with its Theoretical badge and the one-sentence reason, the wavelength derived from the machine and the sliders that move it, then optics, imaging settings, mask, grid, focus and threshold. <em>Real capture, cropped to the panel; nothing is mocked.</em></figcaption>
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

- **The status badge** and a one-line justification mirroring the family's docs page. Where a preset differs, it has its own badge and provenance note: the hypothetical Ar₂ preset, the LPP Gd/Tb power projections, the XFEL CW-SC and ERL presets.
- **The wavelength** and how it arises: "fixed by the emitting line", a set-point, or "DERIVED from the machine" with the formula. For derived families the wavelength moves when the machine sliders move.
- **The main machine parameters** as sliders (below).
- **Derived quantities**, a collapsible table ([Source view](#source-view) shows it open): every entry of the core's `derived_quantities()` with value, unit and note, such as gain lengths, flux, photon budgets, power ratios to a 250 W HVM source and exposure-time bounds.
- **Pupil fill**, a collapsible section: the family default (a conventional disc of σ for incoherent sources, a coherence-derived Gaussian for beams) or an explicit conventional, annular, dipole (two poles) or quadrupole fill.

| Family | Sliders, for example |
|---|---|
| LPP | drive power, CE, 2π-to-IF efficiency, rep rate |
| Undulator | energy, period, K |
| HHG | gas, intensity, harmonic with the live cutoff limit; either the driver average power, from which the harmonic power is derived as P_driver × η_q, or a stored pulse energy |
| X-ray tube | anode, kV, mA, Be window |

X-ray tube, betatron and bending-magnet sources are broadband and incoherent. The panel says so and routes them to the LIGA view (deep X-ray proximity printing) instead of projection imaging.

## Optics

<!-- huv-table: key -->

| Control | Choices |
|---|---|
| Kind | Auto, dry refractive lens, refractive lens with water immersion (NA up to 0.95·n; n = 1.437 at 193 nm), EUV projection optics, Schwarzschild objective, Fresnel zone plate |
| Presets | 193i (NA 1.35, water), EUV NXE (NA 0.33, unobscured), High-NA (NA 0.55 with a central obscuration of 0.2·NA, an assumed value) |
| Numbers | NA, central obscuration (reflective optics), flare fraction |
| Multilayer pupil | opt-in, for the EUV projection optics and the Schwarzschild objective: a Mo/Si, La/B₄C or La/B coating, its period, the number of coated mirrors and an incidence-angle map |

**Auto** picks refractive optics above 110 nm and the reflective EUV projection optics below, because no transparent lens material exists below ~110 nm. Forcing a refractive lens there is allowed but flagged as unphysical ([Optical systems](optics.md)). The EUV pupil is isotropic on the wafer side: anamorphic 4×/8× magnification and mask-3D effects are not modelled.

**The multilayer pupil** is 🔶 Simplified. Its angle map (angle at the pupil centre, radial change at the rim, linear tilt and its azimuth) applies to every mirror. It is a user assumption, not a ray trace of a real design. With the clear-field normalization it changes the image shape (apodization and phase), not the dose. The panel shows the single-mirror reflectance at the source wavelength, so a mistuned coating is visible ([Materials](materials.md)).

## Imaging settings

<!-- huv-table: key -->

| Control | Choices |
|---|---|
| Defocus model | Exact (defocus inside the pupil at every source point, the default) or the legacy kernel-phase approximation, kept for comparison |
| Imaging model | scalar, or vector with illumination polarization X, Y, TE (azimuthal), TM (radial) or unpolarized ([Vector imaging](vector-imaging.md)) |
| Intensity scale | relative (clear field = 1, the default) or absolute |
| Spectrum | monochromatic, narrow-band or per-wavelength (below); the number of spectral samples can be overridden |
| Max SOCS kernels | where the kernel sum is cut |

The three spectra differ in what they recompute:

- **Monochromatic** uses the centre wavelength only.
- **Narrow-band** keeps the centre-wavelength kernels and adds a chromatic focus shift per spectral sample; it is valid for Δλ/λ ≪ 1.
- **Per-wavelength** rebuilds the TCC at every spectral sample, the honest mode for an HHG comb or other broad spectra.

## Mask, grid, focus

<!-- huv-table: key -->

| Control | Choices |
|---|---|
| Mask | lines and spaces or a contact array; pitch and CD (or hole size); reverse field tone; 6 % / 180° attenuated PSM |
| Grid | grid size (power of two); a manual target pixel is available |
| Focus | a slider scaled to the Rayleigh DOF nλ/(2NA²), a ± half-range |
| Threshold | the constant-threshold print level used for printed CD and NILS |

The mask is thin (Kirchhoff) with the exact Fourier-series spectrum; there is no mask-3D ([Masks](masks.md)). The grid is commensurate by itself: the field holds a whole number of pitches, and the pixel is small enough to represent the full band (1+σ)·NA/λ that reaches the pupil. The panel shows the chosen field, the pixel and the Nyquist-safe pixel.

## Views

### Aerial image

A heatmap (Inferno, Blues or grayscale) with a colour bar and a value readout on hover. Below it stand the contrast, I_min/I_max, the printed CD and NILS at the threshold, and k₁ with the pitch cutoff λ/(NA(1+σ)) ([Simulation pipeline](pipeline.md)).

<!-- gui-tab-aerial -> gui.md -->
<figure markdown="span">

![The Aerial image view: the 13.5 nm image of 16 nm lines on a 32 nm pitch with its colour scale from 0.1595 to 0.4252, and below it the metrics rows with contrast 0.4544, printed CD 16.587 nm and NILS 1.442.](assets/images/gui/gui-tab-aerial-light.png#gh-light-mode-only)
![The Aerial image view: the 13.5 nm image of 16 nm lines on a 32 nm pitch with its colour scale from 0.1595 to 0.4252, and below it the metrics rows with contrast 0.4544, printed CD 16.587 nm and NILS 1.442.](assets/images/gui/gui-tab-aerial-dark.png#gh-dark-mode-only)

<figcaption><strong>EUV 16 nm lines on a 32 nm pitch print at 16.587 nm, NILS 1.442.</strong> The Sn LPP preset through the NXE optics (NA 0.33): image, colour scale and metrics rows. To open this view: <code>highuvlith-gui --preset lpp-sn --optics nxe --cd 16 --pitch 32 --tab aerial</code>. <em>Real capture, cropped to the view; nothing is mocked.</em></figcaption>
</figure>

### Cross-section

The intensity along the y = 0 row, with the threshold line, the printed edges and a data table. It is the row the aerial view's printed CD is measured on: where the curve crosses the threshold, the line edge prints.

<!-- gui-tab-cross-section -> gui.md -->
<figure markdown="span">

![The Cross-section view for ArF 193 nm with water immersion (NA 1.35), 60 nm lines on a 130 nm pitch: the y = 0 intensity row, the dashed 0.3 threshold, the marked printed edges and the readout printed CD 54.333 nm, NILS 1.914.](assets/images/gui/gui-tab-cross-section-light.png#gh-light-mode-only)
![The Cross-section view for ArF 193 nm with water immersion (NA 1.35), 60 nm lines on a 130 nm pitch: the y = 0 intensity row, the dashed 0.3 threshold, the marked printed edges and the readout printed CD 54.333 nm, NILS 1.914.](assets/images/gui/gui-tab-cross-section-dark.png#gh-dark-mode-only)

<figcaption><strong>Where the row crosses the threshold, the line prints: 54.333 nm for a 60 nm mask line.</strong> ArF 193 nm in water, NA 1.35, 130 nm pitch: the y = 0 intensity row with the 0.3 threshold and the printed edges marked, NILS 1.914. To open this view: <code>highuvlith-gui --preset arf --optics 193i --cd 60 --pitch 130 --tab cross-section</code>. <em>Real capture, cropped to the view; nothing is mocked.</em></figcaption>
</figure>

### Process window

**🔶 Simplified** — a dose × focus sweep through the dose-aware `ProcessWindow::compute`, with a constant-threshold resist.

- **Bossung curves:** the printed CD against focus for each dose, with the CD spec band.
- **ED window:** the in-spec region of exposure and defocus, its largest DOF × EL rectangle and the DOF at 5 % EL.
- **EL against DOF:** the exposure latitude that is left at each depth of focus.

Best focus, dose-to-size, DOF and EL are tabulated ([Metrics and process window](metrics-and-process-window.md)).

<!-- gui-tab-process-window -> gui.md -->
<figure markdown="span">

![The Process window view for ArF 193 nm in water (NA 1.35), 60 nm lines on a 130 nm pitch: sweep controls, summary rows (DOF at dose-to-size 167.8 nm, exposure latitude 19.618 %, dose-to-size 27.241 mJ/cm²), Bossung curves per dose and the exposure–defocus window with its largest DOF × EL rectangle.](assets/images/gui/gui-tab-process-window-light.png#gh-light-mode-only)
![The Process window view for ArF 193 nm in water (NA 1.35), 60 nm lines on a 130 nm pitch: sweep controls, summary rows (DOF at dose-to-size 167.8 nm, exposure latitude 19.618 %, dose-to-size 27.241 mJ/cm²), Bossung curves per dose and the exposure–defocus window with its largest DOF × EL rectangle.](assets/images/gui/gui-tab-process-window-dark.png#gh-dark-mode-only)

<figcaption><strong>At dose-to-size the 60 nm lines keep 167.8 nm of depth of focus.</strong> ArF 193i, 130 nm pitch: Bossung curves per dose, the exposure–defocus window with its largest DOF × EL rectangle (137.2 nm × 11.841 %) and exposure latitude against DOF. To open this view: <code>highuvlith-gui --preset arf --optics 193i --cd 60 --pitch 130 --tab process-window</code>. <em>Real capture, cropped to the view; nothing is mocked.</em></figcaption>
</figure>

### Volume viewer

A z-slice scrubber with an x–y slice and an x–z cross-section at a chosen y. The colormap has a global or per-view range, a colour bar and a value readout on hover; either view exports as PNG. There are four datasets:

- **Latent image** (PAC) of the volumetric exposure through focus, after an optional Gaussian or CAR reaction–diffusion bake ([Volumetric exposure](processes/volumetric-exposure.md)).
- **Developed resist** from fast-marching or level-set development (1 is dissolved). The bake is on by default, because on bare Si the ≈ 48 nm standing waves otherwise stall the dissolution front at the first node. The core's default resist is illustrative and low contrast, so the window is narrow. [Defaults by front end](reference/index.md#defaults-by-front-end) states the resist thickness, dose, bake and development time once, beside the CLI's and Python's.
- **LIGA absorbed dose** (kJ/cm³), for X-ray sources only ([LIGA](processes/liga-deep-xray.md)).
- **Talbot carpet** I(x, z) behind an amplitude or π-phase grating, an x–z plane ([Talbot](processes/talbot.md)). The grating's period and line width come from the Mask section, so choose a period of several wavelengths. A period below the wavelength (180 nm at 193 nm, say) leaves only the zeroth order propagating, and the carpet shows a field that decays instead of re-imaging.

<!-- gui-tab-volume -> gui.md -->
<figure markdown="span">

![The Volume viewer on the Talbot carpet at 13.5 nm: a 100 nm grating 25 % open with ±10 orders, its profile just behind the grating, the x–z section over two Talbot lengths with self-images near 1475 and 2950 nm and shifted copies between, and the rows Talbot length 1481.5 nm, exact 1474.7 nm.](assets/images/gui/gui-tab-volume-light.png#gh-light-mode-only)
![The Volume viewer on the Talbot carpet at 13.5 nm: a 100 nm grating 25 % open with ±10 orders, its profile just behind the grating, the x–z section over two Talbot lengths with self-images near 1475 and 2950 nm and shifted copies between, and the rows Talbot length 1481.5 nm, exact 1474.7 nm.](assets/images/gui/gui-tab-volume-dark.png#gh-dark-mode-only)

<figcaption><strong>A 100 nm grating at 13.5 nm re-images itself near 1475 nm.</strong> A binary amplitude grating 25 % open, ±10 orders over two Talbot lengths: the x–z section shows the self-images and the half-period-shifted copies between them, with the paraxial (1481.5 nm) and exact (1474.7 nm) Talbot lengths below. To open this view: <code>highuvlith-gui --preset lpp-sn --optics nxe --cd 75 --pitch 100 --tab volume --dataset talbot</code>. <em>Real capture, cropped to the view; nothing is mocked.</em></figcaption>
</figure>

### LIGA depth dose

For X-ray tube, betatron and bending-magnet sources:

- **Dose:** absorbed dose vs depth in PMMA, with the bottom (clearing) dose and the damage ceiling.
- **Exposure time,** from the absolute flux when enabled. Tube and betatron are point sources at a given distance; the bending magnet follows from ring current, acceptance and scan.
- **Stack:** Be, Al or Kapton filters, Au absorber and Ti membrane.
- **Proximity model:** Fresnel or legacy Gaussian, with a warning when the grid under-resolves the Fresnel scale √(λd).

"Open the 3D dose in the volume viewer" hands the dose volume to the volume viewer. The same curves, computed by the same core function, are on the [LIGA page](processes/liga-deep-xray.md). The capture is a W tube at 100 mm with the default 500 µm stack.

<!-- gui-tab-liga -> gui.md -->
<figure markdown="span">

![The LIGA depth dose view for the W-anode X-ray tube at 60 kV / 30 mA: absorbed dose against depth in 500 µm of PMMA with the clearing-dose and damage-ceiling lines, the summary (top / bottom dose 4.99 / 3.00 kJ/cm³, exposure time 393882.2 s, 109.41 h) and the grid under-resolution warning.](assets/images/gui/gui-tab-liga-light.png#gh-light-mode-only)
![The LIGA depth dose view for the W-anode X-ray tube at 60 kV / 30 mA: absorbed dose against depth in 500 µm of PMMA with the clearing-dose and damage-ceiling lines, the summary (top / bottom dose 4.99 / 3.00 kJ/cm³, exposure time 393882.2 s, 109.41 h) and the grid under-resolution warning.](assets/images/gui/gui-tab-liga-dark.png#gh-dark-mode-only)

<figcaption><strong>In this model a W tube 100 mm away needs 109.41 h to clear 500 µm of PMMA.</strong> Dose in the open areas falls from 4.99 to 3.00 kJ/cm³ with depth (ratio 1.66), below the 20 kJ/cm³ damage ceiling. The tube's flux is simplified (🔶), so the time is likely optimistic. To open this view: <code>highuvlith-gui --preset tube-w --tab liga</code>. <em>Real capture, cropped to the view; nothing is mocked.</em></figcaption>
</figure>

### Source view

The badges and derived quantities at full width, with the spectral samples and the sampled pupil fill; for X-ray sources, the photon spectrum.

<!-- gui-tab-source -> gui.md -->
<figure markdown="span">

![The Source view for the SSMB storage ring 1 kW design point: the Theoretical fidelity badge with its justification, the derived-quantities table (harmonic number 78, bunching factor 0.1458, coherent power 1000.0 W, photon rate 6.796e19 photons/s), the spectral samples and the sampled pupil fill.](assets/images/gui/gui-tab-source-light.png#gh-light-mode-only)
![The Source view for the SSMB storage ring 1 kW design point: the Theoretical fidelity badge with its justification, the derived-quantities table (harmonic number 78, bunching factor 0.1458, coherent power 1000.0 W, photon rate 6.796e19 photons/s), the spectral samples and the sampled pupil fill.](assets/images/gui/gui-tab-source-dark.png#gh-dark-mode-only)

<figcaption><strong>SSMB's 1 kW point needs a bunching factor of 0.1458, never demonstrated.</strong> The Theoretical badge and its reason, every derived quantity with its formula or origin (imaging reads none of them), the spectral samples and the sampled pupil fill. To open this view: <code>highuvlith-gui --preset ssmb --optics nxe --tab source</code>. <em>Real capture, cropped to the view; nothing is mocked.</em></figcaption>
</figure>

## Export

- **Save PNG** (aerial image and each volume view) writes the image at its native resolution with the colours shown.
- **Screenshot** (top right) saves the whole window; `--screenshot FILE.png` does the same from the command line and exits.
- **`--offscreen FILE.png`** renders the same frame without a window, for scripts, CI and documentation ([Running](#running)).

Files are compressed RGBA PNGs in the working directory (adaptive row filters plus DEFLATE via the `png` crate). A full-window capture at 2× scale (3000 × 1670 px, 20 MB of raw pixels) is about 0.4 MB.

## What the GUI does not show

- **Processes:** grayscale, interference and heralded ghost lithography.
- **Optimization and research:** ILT, OPC, SRAF, double patterning, DSA, ptychography, MNSL, stochastic and shot-noise analysis, and the quantum N-photon imaging module.
- **Separate views** of thin-film stack reflectivity (swing curves) and of resist chemistry beyond the volumetric exposure, bake and development chain.

For these, use the [Python API](./python-api.md) or, where a mode exists, the [CLI](./cli.md). Entangled-photon sources are imaged classically, like the rest of the pipeline; the λ/N figure appears only as a derived quantity.

**Where next:** [Python API](python-api.md) · [CLI](cli.md) · [Sources](sources/index.md) · [Reference](reference/index.md)
