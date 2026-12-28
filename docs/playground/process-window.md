---
hide:
  - toc
description: "A browser explorer for the process window: Bossung curves, the focus–exposure window of a line/space grating, exposure latitude and depth of focus, checked against the engine's own process-window analysis."
---

# Process window

**Status:** 🔶 Simplified — a 1D scalar Abbe image of a line/space grating read by a constant-threshold resist, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">A line prints on size only inside a region of focus and dose. Focus error blurs the image, dose error moves the level the resist reads it at, and both change the printed width.</p>

<figure markdown="span">

![The toy's opening state, ArF 193 nm, NA 0.93, σ 0.7, 93.4 nm lines on a 186.8 nm pitch: left, Bossung curves of line width against focus for doses 0.85 to 1.15, the dose-to-size curve flat; right, the focus–dose window, 24.7 % exposure latitude in focus, and the 5 % latitude rectangle, 376 nm wide.](../assets/images/playground/playground-window-light.svg#gh-light-mode-only)
![The toy's opening state, ArF 193 nm, NA 0.93, σ 0.7, 93.4 nm lines on a 186.8 nm pitch: left, Bossung curves of line width against focus for doses 0.85 to 1.15, the dose-to-size curve flat; right, the focus–dose window, 24.7 % exposure latitude in focus, and the 5 % latitude rectangle, 376 nm wide.](../assets/images/playground/playground-window-dark.svg#gh-dark-mode-only)

<figcaption><strong>The process-window toy's opening state.</strong> ArF 193 nm, NA 0.93, conventional σ 0.7, 93.4 nm lines on a 186.8 nm pitch (k₁ 0.45), a constant-threshold resist and a ±10 % CD tolerance: (a) Bossung curves at doses 0.85 to 1.15 of the dose-to-size; (b) the in-spec window, 24.7 % exposure latitude at best focus, and the widest rectangle with 5 % exposure latitude, 376 nm of focus. <em>Closed-form toy, same formulas as the explorer; not the engine.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="window">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

How much focus range you get at a given dose margin is what a process engineer buys. Move the k₁
slider and watch the window shrink. This is a teaching toy built on the
[aerial-image toy](aerial-image.md); the [engine's process window](../metrics-and-process-window.md)
uses the same definitions.

## What to try

The opening state is ArF 193 nm at NA 0.93 with a conventional σ 0.7 source, 93.4 nm lines on a
186.8 nm pitch (k₁ 0.45) and a ±10 % CD tolerance. Its window is 24.7 % of the dose tall in
focus, from 0.890 to 1.141 times the dose-to-size, and a rectangle with 5 % exposure latitude (EL)
fits 376 nm of focus. The scenarios along the top of the explorer start each of these.

1. **Read the two plots together.** In the Bossung plot each curve is one dose. Where a curve
   leaves the shaded band, that dose stops printing on size, and that focus is a corner of the
   window below. Over-dose curves (solid) sit under the dose-to-size curve because more light
   narrows a dark line; under-dose curves (dashed) sit above it.
2. **Tight k₁.** At k₁ 0.32 (a 133 nm pitch) the same source still images the grating, but
   weakly: the window is 7.2 % tall in focus and 5 % EL holds over 153 nm of focus. The EL against
   DOF plot shows the price. A longer focus range leaves less dose margin.
3. **Matched dipole.** Keep k₁ 0.32 and choose *Dipole matched to the pitch*. Each pole sends the
   zeroth and one first order through the pupil at equal distances from its centre. Defocus
   delays both orders by the same phase, so the image does not change with focus. The Bossung
   curves go flat and the window is 28.3 % tall at every focus shown. The toy has a point pole
   and no aberrations; a real pole has a size, so its depth of focus is long but finite.
4. **EUV at two NAs.** *EUV, NA 0.33* and *High-NA EUV* keep k₁ 0.40 and σ 0.7. In focus the two
   windows are the same, 20.1 % EL, because the in-focus image depends only on k₁, σ and the line
   width. The depth of focus at 5 % EL drops from 237 nm to 81 nm, 1.91 and 1.82 times λ/NA².
5. **Sparse lines.** At a line width of 40 % of the pitch the iso-focal dose, where the CD
   changes least through focus, moves down to 0.79. There the line prints at half the pitch,
   well over size. The window bends, and the 5 % EL rectangle sits against its lower edge.
6. **Defocus a long way.** In the opening state, look past ±250 nm of focus. The window narrows
   to a thin neck and then widens a little again. A constant threshold prints any image, however
   faint, at its mean level: 1:1 lines at the dose-to-size stay on size at every focus. A real
   resist needs some image contrast, so this tail is an artefact of the resist model.

## The model

The image I(x; z) is the [aerial-image toy's](aerial-image.md#the-model): opaque lines of width
w on a pitch p, a scalar Abbe sum over 41 source points on one diameter of the pupil, a thin
mask and the exact defocus phase at focus z. The resist is a constant threshold at relative
dose E. A point clears where E·I ≥ t<sub>s</sub>, so the printed edge is the intensity contour
I = t<sub>s</sub>/E. Here t<sub>s</sub> is chosen so the line prints at w in focus at E = 1, which
makes E the dose relative to the dose-to-size. This is the engine's `ThresholdResist` with
E<sub>th</sub>/d written as t<sub>s</sub>/E.

The line is the dark region around x = 0. The image is even in x, so its width at threshold T
is 2x₁(T), where x₁(T) is the first x ≥ 0 with I(x) ≥ T. As T rises, x₁ can only move out,
so the printed CD never rises with dose. The width lies in the spec band
[w(1 − tol), w(1 + tol)] exactly when the threshold lies between the running maxima M of the
image at the two band edges. That gives the window in closed form:

```math
\begin{aligned}
E_\mathrm{lo}(z) &= \frac{t_s}{M_z\bigl(w(1+\mathrm{tol})/2\bigr)}, \qquad
E_\mathrm{hi}(z) = \frac{t_s}{M_z\bigl(w(1-\mathrm{tol})/2\bigr)}, \\
M_z(c) &= \max_{0 \le x \le c} I(x; z), \qquad t_s = M_0(w/2).
\end{aligned}
```

For an image that rises steadily from the line centre, M is just I. The running maximum
matters when defocus raises a bump at the line centre. The exposure latitude of a dose interval
and the depth of focus at a required latitude are the engine's definitions:

```math
\begin{aligned}
\mathrm{EL} &= \frac{E_\mathrm{hi} - E_\mathrm{lo}}{\tfrac12\,(E_\mathrm{hi} + E_\mathrm{lo})}, \\
\mathrm{DOF}(\mathrm{EL}^\ast) &= \max\bigl\{\, z_2 - z_1 : \mathrm{EL}\bigl(\max_{[z_1, z_2]} E_\mathrm{lo},\ \min_{[z_1, z_2]} E_\mathrm{hi}\bigr) \ge \mathrm{EL}^\ast \bigr\}.
\end{aligned}
```

The DOF is the width of the widest rectangle that fits inside the window with at least the
required latitude. The iso-focal dose is the dose whose CD varies least over the focus samples
where every Bossung dose prints. The toy has no aberrations, so the window is even in focus and
best focus is z = 0. The explorer samples 121 focus planes over ±1.5 nλ/NA² and searches
rectangles between them with the limits interpolated, then refines the edges with fresh images.

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ, n, NA | Wavelength preset · NA | the photon, the image-space medium and the pupil radius NA/λ |
| σ<sub>out</sub>, σ<sub>in</sub> | Illumination · σ outer · σ inner | a disc, two poles from σ<sub>in</sub> to σ<sub>out</sub>, or two point poles at λ/(2p·NA) |
| p | k₁ of the half-pitch | the pitch 2k₁λ/NA |
| w | Line width | the mask line and the target CD |
| tol | CD tolerance | the spec band w(1 ± tol) |
| EL<sup>∗</sup> | Exposure latitude required | the rectangle whose focus width is the DOF readout |
| E | Dose step | seven Bossung doses, 1 + k·step for k = −3 … 3 |

## Verify

<!-- huv-table: stack -->
| Setting | What the explorer gives | By hand or independently |
|---|---|---|
| Opening state, in focus | EL 24.725 %, dose 0.890 to 1.141 | the engine's window analysis on the same images: the first block under [In the engine](#in-the-engine) |
| Matched dipole, 1:1 lines, ±10 % | EL 28.347 % at every focus | two beams give I = a − b·cos(2πx/p) with a = c₀² + c₁² and b = 2c₀\|c₁\|; the band edges sit at I = a ± b·sin(0.05π), so EL = 2b·sin(0.05π)/a = 28.347 % |
| 1:1 lines when no source point passes both first orders | iso-focal dose 1.000: the E = 1 curve is flat | at x = p/4 the cross terms of mirrored source points cancel, so I(p/4; z) does not depend on focus, and the line printing p/2 = w stays at p/2 |
| k₁ 0.40, σ 0.7 at NA 0.55 against 0.33 | DOF/(λ/NA²) 1.82 against 1.91, a ratio of 0.952 | paraxially the ratio would be 1. The exact defocus phase grows faster at high NA, and the [Resolution calculator's](resolution.md) exact/paraxial quarter-wave DOF ratios, (40.95/44.63)/(120.49/123.97), predict 0.944 |
| Any setting | Bossung curves even in focus; CD falls as dose rises | the explorer's tests check both at every focus sample |

The same physics is written a second time, from the equations, in the figure script
`docs/figures/playground/make_window_figure.py`. It finds the DOF by bisection in continuous
focus and asserts the numbers above, so the fallback figure and the explorer agree.

## In the engine

The engine computes the same window in
[`process.rs`](../metrics-and-process-window.md#process-window-and-ed-analysis), with the same
constant-threshold resist and the same EL, DOF and iso-focal definitions. Two checks follow.
First, the toy's images, rebuilt here in a few lines of numpy, handed to the engine's window
analysis; then the same images with the source points filling a disc of radius σ instead of
lying on one diameter, which is the one thing changed:

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

lam, na, sigma, k1 = 193.0, 0.93, 0.7, 0.45       # the explorer's opening state
p = 2 * k1 * lam / na
w = p / 2
m = np.arange(-6, 7)
c = np.where(m == 0, 1 - w / p, -np.sin(np.pi * m * w / p) / (np.pi * np.where(m == 0, 1, m)))
g = -sigma + (np.arange(41) + 0.5) * 2 * sigma / 41    # 41 source points on one pupil diameter
sx, sy = np.meshgrid(g, g)
disc = sx**2 + sy**2 <= sigma**2                       # the same grid filling the disc: 1313 points
sources = {"toy, 41 points on a diameter": (g, 0 * g), f"toy, {disc.sum()} points in a disc": (sx[disc], sy[disc])}


def image(z, x, s_x, s_y):                         # scalar Abbe sum, thin mask, exact defocus
    f2 = (m / p + s_x[:, None] * na / lam) ** 2 + (s_y[:, None] * na / lam) ** 2
    phase = 2 * np.pi * z * (1 / lam - np.sqrt(np.clip(1 / lam**2 - f2, 0, None)))
    field = ((f2 <= (na / lam) ** 2) * c * np.exp(1j * phase)) @ np.exp(2j * np.pi * np.outer(m, x) / p)
    return (np.abs(field) ** 2).mean(axis=0)


x = (np.arange(384) + 0.5) / 384 * p - p / 2         # one period, the line at the centre
focuses = np.linspace(-1.5, 1.5, 121) * lam / na**2
for name, (s_x, s_y) in sources.items():
    t_s = image(0.0, [w / 2], s_x, s_y)[0]             # prints w in focus at relative dose 1
    pw = huv.ProcessWindowResult.from_profiles(
        list(x), list(focuses), np.array([image(z, x, s_x, s_y) for z in focuses]),
        [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15], t_s, tone="dark", cd_target_nm=w,
    )
    print(f"{name}: EL at best focus {pw.exposure_latitude():.1f} %, "
          f"DOF at 5 % EL {pw.dof_at_el(5.0)['dof_nm']:.0f} nm, iso-focal dose {pw.iso_focal_dose():.3f}")
```

???+ success "Output"

    ```text
    toy, 41 points on a diameter: EL at best focus 24.7 %, DOF at 5 % EL 375 nm, iso-focal dose 1.000
    toy, 1313 points in a disc: EL at best focus 20.7 %, DOF at 5 % EL 331 nm, iso-focal dose 1.000
    ```

Second, the engine's own images for the same optics and mask, with its default 2 % flare and
without flare:

<!-- verify-example -->
```python
import numpy as np
import highuvlith as huv

p = 2 * 0.45 * 193.0 / 0.93
w = p / 2
focuses = list(np.linspace(-1.5, 1.5, 49) * 193.0 / 0.93**2)
for flare in (0.02, 0.0):
    mask = huv.MaskConfig.line_space(cd_nm=w, pitch_nm=p)
    batch = huv.BatchSimulator(
        huv.SourceConfig(wavelength_nm=193.0, sigma_outer=0.7),
        huv.OpticsConfig(numerical_aperture=0.93, flare_fraction=flare),
        mask, mask.commensurate_grid(size=128, target_pixel_nm=2.0),
    )
    pw = batch.process_window([25.5, 27.0, 28.5, 30.0, 31.5, 33.0, 34.5], focuses, cd_threshold=0.3, cd_target_nm=w)
    print(f"flare {100 * flare:.0f} %: EL at best focus {pw.exposure_latitude():.1f} %, "
          f"DOF at 5 % EL {pw.dof_at_el(5.0)['dof_nm']:.0f} nm, "
          f"iso-focal dose {pw.iso_focal_dose() / pw.dose_to_size():.3f} x dose-to-size")
```

???+ success "Output"

    ```text
    flare 2 %: EL at best focus 20.3 %, DOF at 5 % EL 332 nm, iso-focal dose 1.000 x dose-to-size
    flare 0 %: EL at best focus 20.7 %, DOF at 5 % EL 334 nm, iso-focal dose 1.000 x dose-to-size
    ```

<!-- huv-table: stack -->
| Opening state (193 nm, NA 0.93, σ 0.7, 1:1 at k₁ 0.45) | Toy (this page) | Engine analysis, toy's images | Engine analysis, toy's images with a disc source | Engine images, 2 % flare | Engine images, no flare |
|---|---|---|---|---|---|
| EL at best focus | 24.7 % | 24.7 % | 20.7 % | 20.3 % | 20.7 % |
| DOF at 5 % EL | 376 nm | 375 nm | 331 nm | 332 nm | 334 nm |
| Iso-focal dose | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

The engine's window analysis, given the toy's images, returns the toy's numbers. Its DOF rounds
1 nm lower because it interpolates the dose limits linearly between focus planes, where the toy
refines the rectangle's edges with fresh images. The engine's own images give a smaller
window, and flare explains only 0.4 points of its latitude. The rest is the source, and the first
block shows it: with nothing changed but the source points spread over a disc, the toy's
images give 20.7 % and 331 nm, the engine's no-flare window. A disc puts more of its points
near the axis, where only the zeroth order passes, and a point off the x axis shifts every
order sideways as well, so the first order leaves the pupil sooner; fewer source points image
the grating and the image is weaker. The toy's 41 points all sit on the diameter.

One definition differs. When defocus raises a bump at the line centre above the threshold, the
toy says the line does not print, while the engine measures the dark feature it tracks from the
nominal dose. The two then disagree on Bossung curves far from focus, not on the opening
state's window.

## What the toy leaves out

What the toy leaves out, all of which move a real process window: the source is a line through
the pupil rather than a disc or a freeform shape; there are no aberrations, so best focus never
moves and the curves never tilt; there is no flare; the light is scalar; the mask is infinitely
thin; and the resist is a bare threshold, with no blur, diffusion, development or minimum
contrast, and no stochastic edge roughness. Real windows are also often drawn as ellipses rather
than rectangles. The engine models most of these, graded as the matrix grades them, but its own
process window uses the same constant threshold.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| A 2D source | illumination pupil fills | ✅ Implemented |
| Aberrations, which move best focus and tilt the Bossung curves | Zernike aberrations | ✅ Implemented |
| Flare | a uniform zeroth-order fraction | 🔶 Simplified |
| Polarization at high NA | vector imaging | ✅ Implemented |
| Resist blur and acid diffusion | post-exposure bake (Gaussian); chemically amplified bake | ✅ Implemented; 🔶 Simplified |
| Development and resist contrast | 2D development (Mack or threshold) | 🔶 Simplified |
| Stochastic edge roughness | LER/LWR Monte Carlo | 🔶 Simplified |
| A resist model inside the window | the process window itself uses a constant threshold | 🔶 Simplified |

**Where next:** [Metrics and process window](../metrics-and-process-window.md) · [Partially coherent aerial image](aerial-image.md) · [Resolution and depth of focus](resolution.md) · [Resist models](../processes/resist-models.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#masks-metrics-and-process-window)

## References

- C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — Rayleigh
  scaling, depth of focus and image metrics such as NILS.
- M. Born and E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999)
  — Abbe and Hopkins theories of partially coherent imaging.
