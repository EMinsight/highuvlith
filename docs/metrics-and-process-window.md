---
description: "Image metrics (CD, ILS, NILS, MEEF) with sub-pixel threshold crossings and feature tone, and the dose-aware process window and ED analysis of the aerial image."
---

# Metrics & process window

**Status:** 🔶 Simplified (✅ CD / ILS / NILS / MEEF metrics) — the metrics find threshold crossings to sub-pixel accuracy and match closed forms; the process window rests on a constant-threshold resist with no blur, diffusion or development · [matrix](capability-matrix.md#masks-metrics-and-process-window)

<p class="huv-lead">This page is the last pipeline stage: how CD, image log-slope, normalized image log-slope (NILS) and mask error enhancement factor (MEEF) are read off the aerial image. A process window is built from one image per focus and a constant-threshold resist. Trust the metrics to sub-pixel accuracy; read the window as an aerial-image window, not a resist one.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Three panels for 65 nm lines on a 180 nm pitch: Bossung curves of printed CD versus focus for five doses; the focus-dose window where the CD stays within ten percent, with the 5 percent exposure-latitude and maximum-area rectangles; and exposure latitude versus depth of focus.](assets/images/sim/masks-process-window-light.png#gh-light-mode-only)
![Three panels for 65 nm lines on a 180 nm pitch: Bossung curves of printed CD versus focus for five doses; the focus-dose window where the CD stays within ten percent, with the 5 percent exposure-latitude and maximum-area rectangles; and exposure latitude versus depth of focus.](assets/images/sim/masks-process-window-dark.png#gh-dark-mode-only)

<figcaption><strong>65 nm lines on a 180 nm pitch: Bossung curves, the process window they bound, and EL against DOF.</strong> F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, 2 % flare, from <code>BatchSimulator.process_window</code>: printed CD per (dose, focus) with a constant-threshold resist (shaded: ±10 %); the window shows the continuous dose limits, the deepest box at 5 % exposure latitude and the box of largest area, both marked again in (c). <em>Model: process window / ED analysis 🔶 (constant threshold; no resist blur, diffusion or development; CD on the y = 0 cut).</em></figcaption>
</figure>

**What to look at.** In (a) each Bossung curve (printed CD against focus) is one dose: while a curve stays inside the shaded ±10 % CD band that dose prints on size, and the focus range it stays there is its depth of focus. In (b) the shaded region holds every focus and dose that prints on size; a taller rectangle inside it buys exposure latitude, a wider one buys depth of focus. Panel (c) prices that trade: the exposure latitude you keep falls as the depth of focus you ask for grows, and the dots mark the two boxes of (b): the deepest one at 5 % exposure latitude, and the one of largest area.

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| CD / ILS / NILS / MEEF metrics | ✅ Implemented | threshold contour on the y = 0 cut; monotone-cubic crossings | [Sub-pixel crossings](#sub-pixel-threshold-crossings) |
| Process window / ED analysis | 🔶 Simplified | constant-threshold resist E<sub>th</sub>/d; inscribed rectangles only | [Process window](#process-window-and-ed-analysis) |
| Hopkins imaging (factorized TCC/SOCS) | ✅ Implemented | one scalar image per focus, thin mask | [Simulation pipeline](pipeline.md) |
| Exact thin-mask spectrum | ✅ Implemented | closed-form orders; sub-pixel mask bias is continuous | [Masks](masks.md#exact-spectrum) |

**Same thing elsewhere:** Python `api.process_window(65.0, 180.0, na=0.75)` · CLI `highuvlith sweep --config examples/sim.toml` · TOML `[process]` · GUI Process window tab · physics → [Simulation pipeline](pipeline.md#stage-7--metrics)

</div>

## Metrics

All metrics are image-plane quantities, computed in
[metrics.rs](../crates/highuvlith-core/src/metrics.rs). A CD here is the width of an
intensity threshold contour on the y = 0 cross-section of the aerial image (a
constant-threshold resist), not a developed resist profile.

## Sub-pixel threshold crossings

Every CD, ILS and NILS function shares one crossing finder. Between the two samples
that bracket the threshold, the profile is interpolated by a cubic Hermite polynomial
whose node slopes come from the five-point central difference

```math
\frac{-y_{k+2} + 8y_{k+1} - 8y_{k-1} + y_{k-2}}{12\,\Delta x},
```

Fritsch–Carlson limited so the cubic is monotone on the segment. The crossing is the
unique root of that cubic, and the edge slope $dI/dx$ is its derivative at the crossing.
(The previous code used a one-sided secant between the bracketing samples.)

For smooth (band-limited) images the crossing position is fourth-order and the slope
third-order accurate in the sample spacing. On the cosine image of the
[closed-form checks](#closed-form-checks), the worst case over 16 sub-pixel phases is:

| Samples per 180 nm period | CD error (nm) | NILS error |
|---:|---:|---:|
| 20 (9 nm pixel) | 1.3 × 10⁻³ | 3.7 × 10⁻⁴ |
| 40 | 7.1 × 10⁻⁵ | 1.5 × 10⁻⁵ |
| 80 | 3.4 × 10⁻⁶ | 6.0 × 10⁻⁶ |
| 160 | 2.2 × 10⁻⁷ | 6.9 × 10⁻⁷ |

*NILS ≈ 2.32 for this image, with a = 0.5, b = 0.4 and threshold t = 0.27.*

## Feature tone and periodic images

The imaging engine returns one period of a periodic image (the FFT's boundary
condition), so the recommended functions treat the profile as periodic: crossings wrap
around the field edge, and a feature straddling it is measured whole. They take an
explicit `FeatureTone`:

- **Dark**: the feature is where $I$ is below the threshold, as for an opaque line on a bright-field
  mask or a resist line in positive resist.
- **Bright**: the feature is where $I$ is at or above the threshold, as for a space, or a contact hole on
  a dark-field mask.

`FeatureTone::of_mask` picks Bright for dark-field masks and Dark otherwise. The first
four functions below take `(profile, x, t, tone)`, with `t` the threshold; `nils_periodic`
also takes a `width`.

<!-- huv-table: stack -->

| Function | Returns |
|---|---|
| `measure_cd_periodic` | width of the `tone` feature whose centre is nearest the field centre |
| `periodic_features` | every feature: edges, width, centre, edge slopes |
| `image_log_slope` | ILS = \|dI/dx\| / t (1/nm), mean of the two edges |
| `nils_periodic` | NILS = w · ILS, w = measured CD or a supplied nominal width |
| `meef(...)`, `meef_central(cd, δ, f)` | MEEF = ∂CD<sub>wafer</sub>/∂CD<sub>mask</sub> (both at wafer scale) |
| `centre_profile(image)` | y = 0 cross-section by the four-row cubic midpoint rule, weights (−1, 9, 9, −1)/16 |

The legacy open-profile functions `measure_cd`, `measure_cd_2d` and `nils` keep their
signatures and their meaning: the width between the two consecutive crossings whose
midpoint is nearest the profile centre, whatever its tone. They now use the same crossing
finder, and `measure_cd_2d` reads the y = 0 profile instead of the row at
$y = +\Delta y/2$. Because they measure whichever feature straddles x = 0, the tone they
report depends on where the pattern's phase puts the origin; prefer the tone-explicit
functions.

### Closed-form checks

For $I(x) = a - b\cos(2\pi x/p)$ the dark feature centred on $x = 0$ has

```math
\begin{aligned}
CD_\mathrm{dark}(t) &= \frac{p}{\pi}\arccos\frac{a - t}{b}, \\[.7em]
\left.\frac{dI}{dx}\right|_\mathrm{edge} &= b\,\frac{2\pi}{p}\,\sin\frac{\pi\,CD}{p}.
\end{aligned}
```

With $a = 0.5$, $b = 0.4$, $p = 180$ nm and $t = 0.3$, that is CD = 60 nm (bright:
120 nm) and NILS = 2.418399 (bright: 4.836798).

A two-beam image of an opaque line of width $w$,

```math
I = \Bigl(1 - \frac{w}{p}\Bigr) - \frac{2M}{\pi}\sin\frac{\pi w}{p}\cos\frac{2\pi x}{p},
```

with $M = 0.8$ and $t = 0.3$ gives CD(58 nm) = 28.9937 nm and CD(62 nm) = 37.7506 nm, so
the central-difference MEEF at 60 nm is 2.1892 (analytic derivative 2.1621). These
numbers are computed independently with numpy and asserted in the unit tests.

## Process window and ED analysis

The process window ([process.rs](../crates/highuvlith-core/src/process.rs)) takes its
dose axis from a constant-threshold resist, which is why this half of the page is graded
Simplified while the metrics above are Implemented. One aerial image per focus is
computed; every dose is read from the stored cross-sections, so dose is continuous and
focus is sampled.

<details markdown="1">
<summary>Flowchart — from engine images to the ED window</summary>

```mermaid
flowchart LR
    ENG["AerialImageEngine<br/>one image per focus<br/>(Rayon over focus)"] --> PROF["y = 0 cross-section<br/>per focus"]
    PROF --> CD["CD(d, z) at threshold<br/>E_th / d, feature tone"]
    PROF --> LIM["in-spec dose interval<br/>per focus (bisection)"]
    TAB["tabulated FEM<br/>(from_cd_matrix)"] --> LIM
    CD --> BOSS["Bossung curves,<br/>best focus, dose-to-size,<br/>iso-focal dose"]
    LIM --> ED["ED window: EL-vs-DOF,<br/>DOF@x%EL rectangles"]
```

</details>

**Explore it:** the playground's [process window explorer](playground/process-window.md?calc=window&scenario=tight)
is a browser teaching toy, not the engine: it reads the 1D aerial-image toy with a constant-threshold
resist and the same exposure-latitude and depth-of-focus definitions, and its *Tight k₁* scenario
shows the window shrink.

## Resist model and dose

The resist is one number, `ThresholdResist { dose_to_clear_mj_cm2 }`. With the aerial
image normalized to the clear field ($I = 1$ for an open frame), a point receives dose
$d \cdot I(x)$ and clears where $d \cdot I(x) \ge E_\mathrm{th}$. At dose $d$ the printed
edge is therefore the intensity contour

```math
I(x_\mathrm{edge}; z) = E_\mathrm{th} / d .
```

A dark (opaque-line) feature narrows as dose rises; a bright (hole or space) feature
widens. `ProcessWindow` has four constructors:

<!-- huv-table: stack -->

| `ProcessWindow::…` | Starts from |
|---|---|
| `compute` | an engine and a mask, with `cd_threshold` as the intensity threshold at the nominal dose, the median of `doses`: $E_\mathrm{th}$ = `cd_threshold` · $d_\mathrm{nom}$ |
| `compute_threshold_model` | an engine and a mask, with the resist given explicitly |
| `from_profiles` | precomputed cross-sections; no engine |
| `from_cd_matrix` | a tabulated or measured focus–exposure matrix; no engine |

The legacy `compute(engine, mask, doses, focuses, cd_threshold, target, tol)` keeps its
signature. Previously the dose was ignored and every row of the CD matrix was identical.

At each focus the measured feature is tracked through its extreme-intensity sample, and
its CD is monotone in the threshold. The in-spec dose interval
$[d_\mathrm{min}(z), d_\mathrm{max}(z)]$ for the spec $CD_t(1 \mp \mathrm{tol})$ is found
by bisection. That is exact model evaluation, so these limits are not clipped to the swept
dose range; the swept doses only set the rows of `cd_matrix` and the nominal dose.
`cd_matrix` holds NaN where the feature does not print or has merged with its neighbours
(it used to hold 0.0).

## Figures of merit

<!-- huv-table: stack -->

| Method | Definition |
|---|---|
| `nominal_dose()` | median of the swept doses |
| `best_focus()` | focus of dCD/dz = 0 on the Bossung curve at the dose-to-size (least-squares quadratic vertex through the 5 samples around the extremum); falls back to the centre of the in-spec focus interval |
| `dose_to_size()` | dose printing the target CD at best focus |
| `depth_of_focus()` | in-spec focus range around best focus at the dose-to-size (spec crossings interpolated between focus samples) |
| `exposure_latitude()` | EL at best focus, EL = (d<sub>max</sub> − d<sub>min</sub>) / ½(d<sub>max</sub> + d<sub>min</sub>) × 100 % |
| `iso_focal_dose()` | dose minimizing max<sub>z</sub> CD − min<sub>z</sub> CD over the focus samples that print at every swept dose |
| `el_vs_dof(n)` | exposure–defocus curve: for each DOF, the largest EL of any in-window rectangle of that focus extent |
| `dof_at_el(el)` | largest-DOF rectangle with EL ≥ `el` (DOF@5 %EL = `dof_at_el(5.0)`) |
| `el_at_dof(dof)` | largest-EL rectangle of a given DOF |
| `max_area_rectangle()` | rectangle maximizing DOF × EL |

An ED rectangle $[z_1, z_2] \times [d_1, d_2]$ lies inside the window when
$d_1 \ge \max_{[z_1,z_2]} d_\mathrm{min}(z)$ and $d_2 \le \min_{[z_1,z_2]} d_\mathrm{max}(z)$;
the in-spec dose limits are interpolated linearly between focus samples and the
search runs on a 16× refined focus grid. EL(DOF) never increases with DOF (a longer
focus range only adds constraints), which `dof_at_el` exploits by bisection.

The same crossing finder that builds the window also measures how a mask error
propagates to the wafer. That is the MEEF, which rises steeply as k₁ falls:

<figure markdown="span">

![Two charts for 1:1 lines at pitches 180, 240 and 360 nm: printed CD change versus mask bias against the MEEF = 1 diagonal, and the mask error enhancement factor, which is about 1 at the larger pitches and well above 1 at 180 nm.](assets/images/sim/masks-meef-light.png#gh-light-mode-only)
![Two charts for 1:1 lines at pitches 180, 240 and 360 nm: printed CD change versus mask bias against the MEEF = 1 diagonal, and the mask error enhancement factor, which is about 1 at the larger pitches and well above 1 at 180 nm.](assets/images/sim/masks-meef-dark.png#gh-dark-mode-only)

<figcaption><strong>Mask error enhancement grows as k<sub>1</sub> falls.</strong> At each pitch the threshold is set so the nominal line prints on size, then only the mask line is biased. At a MEEF (dCD<sub>wafer</sub>/dCD<sub>mask</sub>) of 1, dashed, the wafer follows the mask; at 180 nm pitch it rises well above. F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7, 2 % flare. <em>Model: exact thin-mask spectra ✅ · Hopkins imaging ✅ · MEEF metrics ✅ · process window / ED analysis 🔶 (constant-threshold resist).</em></figcaption>
</figure>

## Model coverage

<!-- huv-table: fields -->

| Field | Unit | Used by | Status |
|---|---|---|---|
| `cd_threshold` | fraction | the printed-edge contour E<sub>th</sub>/d, as an intensity at the nominal dose | live |
| `dose_to_clear_mj_cm2` | mJ/cm² | the same contour, as a dose | live |
| `doses` | mJ/cm² | rows of `cd_matrix` and the nominal dose; the window itself is continuous in dose | live |
| `focuses` | nm | focus samples | live |
| `cd_target_nm` | nm | the in-spec interval CD<sub>t</sub>(1 ∓ tol) | live |
| `cd_tolerance_pct` | % | the same interval | live |
| `FeatureTone` | — | every periodic metric | live |
| resist blur, diffusion, development, thickness | — | nothing; see [Resist models](processes/resist-models.md) | not modelled |

## Usage

### Python

<!-- verify-example -->
```python
import highuvlith as huv
from highuvlith import api

result = huv.simulate_line_space(65.0, 180.0, na=0.75)  # the canonical run
print(f"Contrast {result.contrast:.3f}, NILS {result.nils:.2f}, "
      f"CD {result.cd_nm:.2f} nm")

focuses = [-200.0, -100.0, 0.0, 100.0, 200.0]
pw = api.process_window(65.0, 180.0, na=0.75, focuses_nm=focuses)
print(f"best focus {pw.best_focus():.1f} nm, "
      f"dose-to-size {pw.dose_to_size():.2f} mJ/cm2")
print(f"DOF {pw.depth_of_focus():.0f} nm, EL {pw.exposure_latitude():.1f} %, "
      f"DOF at 5 % EL {pw.dof_at_el(5.0)['dof_nm']:.0f} nm")
print(pw.status, pw.notes[0])
```

???+ success "Output"

    ```text
    Contrast 0.454, NILS 0.65, CD 41.20 nm
    best focus 0.0 nm, dose-to-size 30.00 mJ/cm2
    DOF 200 nm, EL 11.5 %, DOF at 5 % EL 213 nm
    🔶 constant-threshold resist: a point clears where dose x intensity >= E_th; no blur, diffusion or development
    ```

The coarse five-plane sweep is for the recorded output. The default is 17 planes over
±200 nm, and the figure above uses 61 over ±300 nm. Other ways in, depending on what you
have:

<!-- huv-table: stack -->

| What you have | Python |
|---|---|
| one image | `AerialImageResult.cd`, `.nils_periodic`, `.image_log_slope`, `.features` |
| dose and focus lists | `BatchSimulator.process_window` (legacy signature, dose-aware) or `BatchSimulator.process_window_threshold` |
| cross-sections, or a focus–exposure matrix | `ProcessWindowResult.from_profiles`, `.from_cd_matrix` |

The [Python API](python-api.md#process-window-and-ed-analysis) lists the arguments. In the
[GUI](gui.md) the same analysis is the Process window tab.

### CLI and TOML

The `sweep` command reports dose-aware CDs and an ED summary (best focus, dose-to-size,
DOF, EL, DOF@5 %EL, iso-focal dose) with the config dose as nominal and 0.3 as its
intensity threshold:

```bash
# focus only
highuvlith sweep --config examples/sim.toml --output pw.json

# focus and dose
highuvlith sweep --config examples/sim_arf.toml \
    --focus-range -150,150,7 --dose-range 20,40,5 --output ed.json
```

The `[process]` keys (dose, focus, threshold, CD target) are listed in
[TOML configuration](configuration.md); the [CLI reference](cli.md) shows the
transcript and the JSON keys the command writes.

## Limits

- The resist is a constant threshold: no acid diffusion or image blur, no development
  kinetics, no resist thickness, standing waves or mask-3D effects. The only dose
  dependence is the threshold shift $E_\mathrm{th}/d$.
- CD is measured on the y = 0 cross-section (the x-width of a line, or of a contact
  through its centre); no 2D contour metrics.
- Focus is sampled at the sweep points; DOF resolution is set by the focus step (dose
  resolution is not). Tabulated matrices are linear in dose between rows.
- The ED window uses inscribed rectangles only (no ellipse); EL is relative to the
  rectangle's centre dose.

<details markdown="1">
<summary>Validation — the closed-form window</summary>

For the synthetic window $I(x; z) = a - b(z)\cos(2\pi x/p)$,
$b(z) = b_0 e^{-((z - z_0)/s)^2}$ with $a = 0.5$, $b_0 = 0.45$, $z_0 = 40$ nm,
$s = 150$ nm, $p = 180$ nm, $E_\mathrm{th} = 9$ mJ/cm² and a 60 nm ± 10 % spec,
the in-spec condition is

```math
\begin{aligned}
E_\mathrm{th}/d &\ge a - b(z)\cos\frac{\pi\,CD_\mathrm{lo}}{p}, \\[.6em]
E_\mathrm{th}/d &\le a - b(z)\cos\frac{\pi\,CD_\mathrm{hi}}{p},
\end{aligned}
```

which gives (numpy, asserted in the tests on a 10 nm focus grid):

| Quantity | Closed form | Tolerance in test |
|---|---:|---:|
| dose limits at z₀ | 28.3940 – 38.2171 mJ/cm² | 0.02 % |
| EL at best focus | 29.494 % | 0.2 % |
| best focus | 40 nm | 0.5 nm |
| dose-to-size | 32.7273 mJ/cm² (t* = a − b₀/2) | 0.01 % |
| DOF at dose-to-size | 120.656 nm | 0.5 % |
| EL of the 100 nm-DOF rectangle | 18.493 % | 0.3 % |
| DOF @ 5 % EL / 10 % EL | 160.745 / 139.277 nm | 0.3 % |
| iso-focal dose | 18 mJ/cm² (= E<sub>th</sub>/a: CD = p/2 at every focus) | 0.01 % |

The metrics' closed-form checks (CD = 60 nm, NILS 2.418399, MEEF 2.1892 on the cosine
and two-beam images above) are asserted in `metrics.rs`.

</details>

<details markdown="1">
<summary>Changes — the crossing finder, and the dose axis</summary>

- The crossing finder moved from a one-sided secant to a monotone cubic Hermite root;
  `measure_cd_2d` reads the y = 0 profile instead of the row at $y = +\Delta y/2$.
- The process window became dose-aware ("Dose-blind process window" in the
  [capability matrix](capability-matrix.md#audit-log) audit log): every dose row of the
  focus–exposure matrix used to be identical, and the row's grade was lowered from
  Implemented to Simplified because the dose axis is a constant-threshold resist. `cd_matrix` holds NaN, not 0.0,
  where the feature does not print.

</details>

**Read next:** [Materials](materials.md) · related: [Masks](masks.md) · [Simulation pipeline](pipeline.md) · [Resist models](processes/resist-models.md) · [Playground](playground/index.md) · [GUI](gui.md) · [Python API](python-api.md) · [matrix rows](capability-matrix.md#masks-metrics-and-process-window)
