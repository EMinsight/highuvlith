---
description: "Optimization and research: nine modules beyond the core pipeline — ILT, OPC, SRAF, multiple patterning, DSA, stochastic LER, ptychography, quantum lithography and MNSL — each with its own grade, code path and validation."
---

# Optimization & research

**Status:** 🔶 Simplified (✅ ILT and OPC) — nine modules beyond the core pipeline, each graded on its own matrix row; quantum lithography and MNSL are theoretical · [matrix](capability-matrix.md#optimization-and-patterning)

<p class="huv-lead">Nine modules go beyond the core pipeline. Six answer production questions: ILT and OPC correct a mask, SRAF adds assist features, and three more estimate pitch splitting, self-assembly and edge roughness. The other three are research models: ptychography, quantum lithography and MNSL. Use the six to compare options, not to sign off a mask; read the three as research.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Inverse lithography for two-by-two contacts: the target, the mask after 0, 10 and 20 iterations with a faint halo growing round each contact, the final binary contacts, larger than the target, the printed contour on the target, and cost histories: the adjoint keeps descending, the proxy stalls.](assets/images/sim/optim-ilt-contacts-light.png#gh-light-mode-only)
![Inverse lithography for two-by-two contacts: the target, the mask after 0, 10 and 20 iterations with a faint halo growing round each contact, the final binary contacts, larger than the target, the printed contour on the target, and cost histories: the adjoint keeps descending, the proxy stalls.](assets/images/sim/optim-ilt-contacts-dark.png#gh-dark-mode-only)

<figcaption><strong>ILT enlarges the contacts until they print.</strong> Openings of 60 nm at 120 nm pitch (193 nm, water NA 1.35, σ 0.7; 8 kernels, 64 × 5 nm grid) do not print; ILT grows them to 83 nm, and after iteration 20 a penalty makes the mask binary. (g) The exact adjoint cuts the cost to 1/15; the legacy proxy, which ignores neighbouring pixels, stalls. <em>Model: ILT mask optimization ✅ (constant-threshold sigmoid resist; pixel mask, no MRC or polygon extraction) · immersion lithography ✅ (scalar).</em></figcaption>
</figure>

<!-- huv-table: stack -->
| Module | Grade | Dominant approximation | Details |
|---|---|---|---|
| ILT mask optimization | ✅ Implemented | constant-threshold sigmoid resist; pixel mask, no MRC | [ILT](#ilt-inverse-lithography) |
| OPC (rule, uniform model, fragment model) | ✅ Implemented | aerial-image threshold; corners slaved | [OPC](#opc-optical-proximity-correction) |
| SRAF insertion | 🔶 Simplified | heuristic rule deck + model print check | [SRAF](#sraf-sub-resolution-assist-features) |
| Multiple patterning (LELE, SADP, SAQP) | 🔶 Simplified | per-exposure threshold; SADP/SAQP purely geometric | [Multiple patterning](#multiple-patterning-lele-sadp-saqp) |
| DSA block copolymer | 🔶 Simplified | analytic morphologies, not SCFT; heuristic defect index | [DSA](#dsa-directed-self-assembly) |
| Photon shot noise | ✅ Implemented | Poisson counts per pixel; incident density by default | [Stochastics](#stochastic-shot-noise-dose-jitter-lerlwr) |
| Shot-to-shot dose jitter | ✅ Implemented | Gamma-distributed dose factor from the source's rms | [Stochastics](#stochastic-shot-noise-dose-jitter-lerlwr) |
| LER/LWR Monte Carlo | 🔶 Simplified | one noisy image row; no resist chemistry in the loop | [Stochastics](#stochastic-shot-noise-dose-jitter-lerlwr) |
| Ptychography (ePIE) | 🔶 Simplified | far-field, coherent, noise-free; integer scan positions | [Ptychography](#ptychography-epie) |
| Quantum lithography (N-photon / N00N) | 🧪 Theoretical | ideal NOON limit; classical Iᴺ kept apart | [Quantum](#quantum-lithography-n-photon-and-noon-states) |
| MNSL (moiré nanosphere emission) | 🧪 Theoretical | static-polarizability heuristic, not Maxwell | [MNSL](#mnsl-moiré-nanosphere-emission) |

**Same thing elsewhere:** Python `api.optimize_ilt`, `api.fragment_opc`, `api.insert_srafs`, `api.sadp` · CLI `highuvlith optimize --config <file>` · TOML `[optimize] method = "ilt"` · GUI not exposed · physics → [Simulation pipeline](pipeline.md)

</div>

All but MNSL use the aerial-image engine, so an ILT-optimized mask can go straight into a stochastic LER analysis; MNSL runs its own emission engine. The sections follow the order of the [capability matrix](capability-matrix.md), which is authoritative for the grades.

> **Two limits matter for a correction flow.** OPC, ILT and the SRAF print check judge a mask by a constant threshold on the aerial image, with no acid diffusion, development or etch ([on the roadmap](roadmap.md#resist-models-inside-opc-ilt-and-the-process-window)). No module runs a mask-rule check beyond OPC's bias clamp, jog cleanup and grid snap, and ILT returns a continuous pixel mask with no polygon extraction ([on the roadmap](roadmap.md#mrc-aware-ilt-and-model-based-sraf)).

## Optimization

### ILT: inverse lithography

Use ILT to see what shape a mask needs for a hard target such as a contact array; it returns a pixel mask, not a manufacturable layout.

**✅ Implemented** — a constant-threshold sigmoid resist; a pixel mask with no mask-rule check.

**Same thing elsewhere:** Code [ilt.rs](../crates/highuvlith-core/src/ilt.rs) · Python `api.optimize_ilt` · CLI `highuvlith optimize --config examples/optimize_ilt.toml` · TOML `[optimize] method = "ilt"`

The mask is optimized pixel by pixel, with the **exact adjoint gradient** through the imaging engine's own SOCS kernels; the figure at the top of the page shows the contact array described here. The mask is a continuous transmission $m = \sigma(\beta G_s \ast \theta)$ of an unconstrained field $\theta$. $G_s$ is an optional Gaussian density filter, a soft minimum-feature control (`min_feature_nm`). The complex transmittance is $t = a + (1-a) m$, with $a = 0$ for a binary mask or $a = \sqrt{T}e^{i\phi}$ for an attenuated PSM.

The forward model is exactly the engine's, with kernels from `AerialImageEngine::kernels(z)` and uniform flare $\varphi$:

```math
A_k = \mathcal F^{-1}\!\big(K_k(z) \odot \mathcal F t\big), \qquad I = (1-\varphi)\sum_k \lambda_k |A_k|^2 + \varphi\,\Big\langle \sum_k \lambda_k |A_k|^2 \Big\rangle
```

The cost adds up three terms:

- **Image fidelity**, summed over one or more (focus, dose) conditions: the mean-squared image error, or a sigmoid-resist contour error $R = 1/(1+e^{-\alpha(dI - t_r)})$ against the binary target.
- **Smoothness:** a smoothed total variation.
- **Binarization:** the penalty $4m(1-m)$.

The gradient is back-propagated exactly,

```math
\begin{aligned}
\frac{\partial C}{\partial m} &= 2\,\mathrm{Re}\Big[(1-a)^* \sum_k \lambda_k\, \mathcal F^{-1}\big(K_k^* \odot \mathcal F(G_0 \odot A_k)\big)\Big],\\[.7em]
G_0 &= (1-\varphi)\,\frac{\partial C}{\partial I} + \frac{\varphi}{N}\sum_x \frac{\partial C}{\partial I},
\end{aligned}
```

and chained through the sigmoid and the self-adjoint filter. The adjoint of $\mathcal F^{-1}(K\odot\mathcal F \cdot)$ is $\mathcal F^{-1}(K^*\odot\mathcal F \cdot)$ because $\mathcal F^H = N\mathcal F^{-1}$ in the `Fft2D` convention.

`optimize_ilt` runs Polak–Ribière+ conjugate gradient (or steepest descent) with an Armijo backtracking line search, so the cost decreases monotonically within a stage. Two settings shape the run:

- **`binarization_after`** switches the binarization penalty on after a warm-up (continuation). Active from the first iteration, the penalty freezes the mask at the target shape.
- **`conditions`** makes it process-window ILT: the cost is summed over the conditions, and each focus uses the engine's kernels at that focus.

`ILTResult` returns the continuous and thresholded masks, both images, cost and gradient histories and pattern-error counts. With `snapshot_every` it also keeps mask snapshots for mask-evolution figures.

The legacy **local proxy** remains available as `IltGradient::LocalProxy`. It uses $\partial C/\partial I$ in place of $\partial C/\partial m$, that is $\partial I(x)/\partial m(x') \approx \delta(x - x')$, and is documented as that approximation. On a contact array whose target-shaped mask does not print, it saturates the holes at the target shape and stops on a failed line search. The adjoint enlarges and reshapes the openings until they print.

> **When ILT stops almost at once.** With the resist-contour cost, a start whose whole image lies far below the threshold (α·(t − I_max) ≳ 10) saturates the sigmoid and the gradients vanish. Lower `steepness`, start from a printing mask, or warm up with the image-fidelity cost.

**Limits:** the gradient is exact for the stated forward model, which inherits the engine's approximations. The resist is a constant-threshold sigmoid, with no acid diffusion, development or etch. The output is a continuous pixel mask (`binary_mask` thresholds it at 0.5) with no mask-rule check or polygon extraction; `min_feature_nm` is a soft density-filter length scale, not an MRC.

<details markdown="1">
<summary>Validation — 10 tests</summary>

- `test_adjoint_gradient_matches_finite_differences`: central differences, directional relative error < 1e-6 — about 1e-8 in practice — over both cost types, binary and attenuated-PSM absorbers, two focus/dose conditions, flare, TV, binarization and the density filter.
- `test_forward_model_matches_engine`: ILT forward model equals `compute_from_transmittance` to 1e-10, in focus and defocused.
- `test_adjoint_converges_where_proxy_stalls`: 2 × 2 array of 90 nm round contacts at 180 nm pitch, 157.63 nm, NA 0.75, σ 0.6, resist threshold 0.25: the proxy's line search fails within the budget — asserted — and the adjoint ends below 0.3× its cost and ¼ of its pattern error: 0.090 → 0.0046 with zero misprinted pixels vs 0.026 and 220 pixels.
- `test_process_window_ilt_improves_defocus_fidelity`: ±100 nm defocus cost reduced by > 30 % relative to nominal-only ILT.
- Also `test_cost_decreases_monotonically`, `test_binarization_continuation_gives_printable_binary_mask`, `test_regularizer_fixtures`, `test_contact_target_area`, `test_pattern_error_counts_mismatches` and `test_invalid_configs_rejected`.
- Python: `tests/python/test_optim.py`.

</details>

### OPC: optical proximity correction

Use OPC to pull line ends and edges of a rectilinear layout back onto target on the aerial image; it does not correct corner rounding, model the resist or check mask rules.

**✅ Implemented** — rule-based, uniform and fragment-based correction against an aerial-image threshold.

**Same thing elsewhere:** Code [opc.rs](../crates/highuvlith-core/src/opc.rs) · Python `api.fragment_opc` · CLI `highuvlith optimize --config examples/optimize_opc.toml` · TOML `[optimize] method = "opc"`

There are three correction paths:

- **Rule-based** (`OpcRuleTable`). A width lookup per feature applies an edge bias. Rectangles move both edges, convex polygons get a miter offset of each vertex along its edge-bisector normal, and `GrayRect` footprints follow the rectangle rule. Gratings and arrays go through `MaskFeature::with_edge_bias`.
- **Uniform, model-based** (`model_based_opc`, kept for compatibility). One scalar bias for all features (`with_edge_bias`), driven by the centre-row CD through the engine.
- **Fragment-based, model-based** (`fragment_opc`). Every rectangle or rectilinear polygon is cut into edge fragments: corner fragments, interior fragments and line ends (short edges between two convex corners). Each controlled fragment carries its own bias.

<figure markdown="span">

![A short line, lying on its side, after optical proximity correction: the drawn line, the corrected polygon extended at both ends and the printed contours before and after correction (left); maximum and rms edge-placement error falling from about 27 and 9 nm to below 1 nm in six iterations (right).](assets/images/sim/optim-opc-epe-light.png#gh-light-mode-only)
![A short line, lying on its side, after optical proximity correction: the drawn line, the corrected polygon extended at both ends and the printed contours before and after correction (left); maximum and rms edge-placement error falling from about 27 and 9 nm to below 1 nm in six iterations (right).](assets/images/sim/optim-opc-epe-dark.png#gh-dark-mode-only)

<figcaption><strong>Model-based OPC pulls the line ends back out.</strong> The 90 × 500 nm line is imaged at 157.63 nm (NA 0.75, σ 0.6) and printed at the dose-to-size of its centre. Each edge fragment moves by damped feedback on its edge-placement error, measured on the aerial image. Uncorrected, the line ends pull back by tens of nanometres. <em>Model: OPC (rule, uniform model, fragment model) ✅ (aerial-image threshold; corners slaved, no MRC beyond bias clamp, jog cleanup and grid snap).</em></figcaption>
</figure>

A fragment's bias $b_j$ is updated from its own edge-placement error (EPE). The error is measured at the fragment's midpoint, along the outward normal, where the aerial image crosses the print threshold (Keys-cubic interpolation, bisected crossing):

```math
\begin{aligned}
b_j &\leftarrow \mathrm{clamp}\big(b_j + \mathrm{clamp}(-g\,(S\,\overline{\mathrm{EPE}})_j,\ \pm\Delta_\text{max}),\ \pm b_\text{max}\big),\\[.6em]
S &= (1-s)\,\mathbf 1 + s\,[1,2,1]/4, \qquad \overline{\mathrm{EPE}} = \frac{\sum_c w_c\,\mathrm{EPE}_c}{\sum_c w_c} .
\end{aligned}
```

- **The filter along the edge**, `[1, 2, 1]/4`, matters. Bias patterns that alternate faster than the optics resolve are invisible in the image, and an unfiltered loop integrates any EPE component in that null space up to the bias clamp.
- **Corner fragments** are slaved to their interior neighbour by default: corner rounding is a low-pass effect that an edge bias cannot remove.
- **`conditions`**, optional sets of focus, dose and weight, make the correction process-window aware.
- **The loop stops** when both the rms and the max |EPE| of controlled fragments meet their tolerances. Jog cleanup (`min_jog_nm`) and mask-grid snapping (`bias_grid_nm`) are applied to the output, and the EPE is re-measured on it.
- **`FragmentOpcConfig::for_engine`** scales fragment lengths, search range, clamps and tolerances to λ/NA.

OPC and SRAF image geometry through `AerialImageEngine::compute`. Its mask spectrum (`Mask::spectrum`, see [Masks](masks.md#exact-spectrum)) comes from exact analytic Fourier coefficients with the painter's rule for overlaps, so sub-pixel edge moves change the image continuously. `socs_image` states the same image formula for an arbitrary spectrum; ILT uses its kernel fields for the adjoint.

**Limits:** the "resist" is a constant threshold on the aerial image (dose scales the image). Fragment OPC handles rectangles and rectilinear polygons only; gratings, arrays, gray rectangles and general polygons pass through uncorrected. Corner rounding is not corrected. There is no mask-rule check beyond the bias clamp, jog cleanup and grid snapping, and the clamp must stay below half the smallest width or space, or corrected polygons can self-intersect. The rule-based polygon offset is exact for convex polygons only.

<details markdown="1">
<summary>Validation — 18 tests</summary>

- `test_fragment_opc_line_end_converges`: 90 × 500 nm line, k₁ = 0.43, both tones exposed at dose-to-size, 157.63 nm / NA 0.75 / σ 0.6: the uncorrected line ends pull back 27 nm (bright field) / 36 nm (dark field); OPC extends them by 26 / 38 nm and the rms EPE falls from 9.6 / 12.8 nm to 0.36 / 0.40 nm in 7 / 9 iterations — the test asserts > 20 nm pull-back, > 15 nm extension, < 1.5 nm residual.
- `test_fragment_opc_t_junction_converges`: 100 nm arms at the stem's dose-to-size threshold, default settings: max EPE 20 / 31 nm → 1.5 / 1.1 nm, rms 7.2 / 10.9 → 0.74 / 0.67 nm in 5 / 7 iterations.
- `test_fragment_opc_process_window_balances_defocus`: EPE at 120 nm defocus < 0.6× the nominal-only correction's.
- `test_model_based_opc_converges_on_periodic_line_space`: uniform bias on a `Mask::line_space` grating via `with_edge_bias`: drawn 90 nm lines sized to print 80 nm, grating CD 84.5 nm, 13 iterations.
- `test_mask_spectrum_matches_numerical_integration`: independent 400² quadrature cross-check of the exact spectrum OPC relies on.
- Also `test_fragment_opc_passthrough_snapping_and_errors`, `test_fragmentation_counts_and_kinds`, `test_corrected_polygon_geometry`, `test_jog_cleanup_merges_small_jogs`, `test_normalize_rectilinear`, `test_measure_epe_on_synthetic_edge`, `test_socs_image_matches_engine`, `test_sample_image_reproduces_band_limited_field`, `test_rule_based_opc_applies_bias`, `test_rule_no_match_zero_bias`, `test_polygon_opc_applies_bias`, `test_polygon_no_bias_when_no_rule` and `test_bias_mask_positive`.

</details>

### SRAF: sub-resolution assist features

Use SRAF insertion to see how far assist bars widen the focus window of an isolated line; the rule deck is a heuristic starting point, not an optimized deck.

**🔶 Simplified** — a heuristic rule deck with a model-based print check.

**Same thing elsewhere:** Code [sraf.rs](../crates/highuvlith-core/src/sraf.rs) · Python `api.insert_srafs`, `api.isolated_line_sraf_study` · CLI `highuvlith optimize --config examples/optimize_sraf.toml` · TOML `[optimize] method = "sraf"`

`place_srafs` places the assists by rule:

- **Lines.** The space from each line edge to the nearest facing feature selects a `LineSrafRule`: bars per side, bar width, first gap, gap between bars. Periodic images count as features, because the imaging field is periodic. Bars fill the space inward from both edges; when the next pair would crowd, a single centred bar is placed instead.
- **Isolated contacts** get a ring of four bars or square assists.
- **Every assist** has the tone of the main features and is dropped if it is closer than `min_clearance_nm` to anything else.

`SrafRules::for_engine` gives a **heuristic** starting deck: bars of width 0.14 λ/NA centred at multiples of the equivalent dense pitch $p^* = (\lambda/\mathrm{NA})/(2\sigma_c)$, clamped to 0.7–1.0 λ/NA.

<figure markdown="span">

![Top: an 80 nm isolated line with sub-resolution assist bars on each side. Bottom: printed line width versus focus without and with the assists; with assists the width stays within ten percent over a wider focus range.](assets/images/sim/optim-sraf-dof-light.png#gh-light-mode-only)
![Top: an 80 nm isolated line with sub-resolution assist bars on each side. Bottom: printed line width versus focus without and with the assists; with assists the width stays within ten percent over a wider focus range.](assets/images/sim/optim-sraf-dof-dark.png#gh-dark-mode-only)

<figcaption><strong>Assist features widen the focus window of an isolated line.</strong> The 80 nm line is imaged at 157.63 nm (NA 0.75, annular σ 0.5–0.8). Rule-placed bars are shrunk or removed until none prints at ±150 nm focus and ±8 % dose, with at least 28 % of the threshold to spare. Each mask is printed at its own dose-to-size. <em>Model: SRAF insertion 🔶 (heuristic rule deck + model print check; constant-threshold resist).</em></figcaption>
</figure>

Two helpers judge the result:

- **Print check** (`insert_srafs`). The mask with its assists is imaged at every (focus, dose) corner. An opaque assist prints where $d I < t$, a clear one where $d I > t$, and each assist must keep a relative `margin` from printing. Printing assists are narrowed step by step and then removed, and the check repeats until none prints.
- **Depth of focus** (`line_dof`, `compare_sraf_dof`, `dose_to_size_threshold`). Each mask is anchored to its own dose-to-size threshold, where the in-focus CD equals the target. The DOF is the interpolated focus range around best focus where the CD stays within ±tolerance at every dose corner.

The gain depends on how the imaging model handles defocus under off-axis illumination. The tests therefore validate it on a textbook **Abbe reference model**, one kernel per source point with the optics' exact (non-paraxial) defocus phase inside the pupil. The table is a representative low-k₁ case: 157.63 nm, NA 0.75, an isolated opaque line (80 nm is k₁ = 0.38) in a 768 nm periodic field, the heuristic deck, a print check at ±150 nm focus × ±8 % dose with a 5 % margin, and DOF at ±10 % CD.

| Illumination | Line | DOF without | DOF with | Gain | Assists after the print check |
|---|---|---|---|---|---|
| Conventional σ 0.5 | 80 nm | 114 nm | 147 nm | ×1.28 | 3 bars (29 nm), none printing |
| Conventional σ 0.8 | 80 nm | 155 nm | 209 nm | ×1.35 | 3 bars |
| Annular σ 0.5–0.8 | 80 nm | 205 nm | 265 nm | ×1.29 | bars at ±162 nm and midway to the periodic neighbour |
| Dipole-x, σ_c 0.7, r = 0.15 | 80 nm | 206 nm | 209 nm | ×1.01 | the first bars printed: 2 removed, 2 narrowed to 17 nm (at ±300 nm) |
| Conventional σ 0.5 | 100 nm | 158 nm | 235 nm | ×1.49 | 3 bars |
| Annular σ 0.5–0.8 | 100 nm | 233 nm | 307 nm | ×1.32 | 3 bars |
| Dipole-x | 100 nm | 208 nm | 211 nm | ×1.02 | 2 removed, 2 narrowed to 17 nm |

*Reference model, 15 × 15 source samples, 21 focus steps over ±500 nm.*

- **Through the engine** the same workflow gives ≈ 210 → 275 nm (×1.31) for the annular case with identical assist placement and print margin, and ×1.32 for conventional σ 0.5 (13-point focus sweeps over ±300 nm). The v2 aerial engine applies the defocus inside the pupil at every source point.
- **With a true two-pole dipole-x** the heuristic deck gives no meaningful gain (engine 196 → 204 nm, ×1.05). Its first bars, at the equivalent dense pitch (≈ 150 nm), print at the focus/dose corners and are removed, and the surviving narrowed bars at ±300 nm barely change the image.

**Limits:** the rule deck is heuristic and user-editable, not an optimized or calibrated deck. Line assists are placed for parallel lines only; general 2D layouts, jogs and line ends get none. "Does not print" means staying on the non-printing side of a constant aerial-image threshold with the requested margin at the sampled corners, with no resist-blur, development or etch model. The DOF gain is only as good as the engine's defocus model.

<details markdown="1">
<summary>Validation — 8 tests</summary>

- `test_sraf_improves_isolated_line_dof_reference_model`: annular case above: ≥ 20 % DOF gain asserted, ×1.29 measured, with every surviving assist independently re-verified not to print.
- `test_sraf_improves_isolated_line_dof_engine`: same case through the engine: gain > 1.08, no printing.
- `test_print_check_shrinks_or_removes_printing_assists`: deliberately 70 nm bars print, are narrowed or removed, and the survivors are re-verified.
- `test_line_cd_and_dof_interpolation_fixtures`: analytic Gaussian line: CD 77.56 nm at t = 0.5.
- Also `test_bars_in_space_fixture`, `test_place_srafs_iso_dense_and_horizontal_lines`, `test_contact_ring_and_clearance_filter` and `test_invalid_inputs_rejected`.
- Python: `tests/python/test_optim.py` (`api.isolated_line_sraf_study`).

</details>

<details markdown="1">
<summary>History — withdrawn SRAF gains</summary>

- Dipole numbers published before the 2026-09-30 two-pole fix of `IlluminationShape::Dipole` — ×1.23, ×1.10 and ×1.11 — came from a single off-axis pole and are **withdrawn**; the table above carries the two-pole values (×1.01–1.05).
- The pre-v2 engine — defocus as a phase on the mask-frequency kernels (the legacy kernel-phase approximation) and a TCC truncated at |f| ≤ NA/λ — gave only ×1.20 for the annular case: the mechanism needs the defocus phase applied inside the pupil at every source point.
- Both are recorded in the [capability matrix](capability-matrix.md#audit-log) audit log ("Monopole dipole", "Dropped diffraction orders").

</details>

## Patterning

### Multiple patterning: LELE, SADP, SAQP

Use these models to see why splitting a pitch works and how overlay and mandrel errors become pitch walk; there is no etch or deposition physics.

**🔶 Simplified** — a threshold per exposure for LELE; SADP and SAQP are purely geometric.

**Same thing elsewhere:** Code [double_patterning.rs](../crates/highuvlith-core/src/double_patterning.rs) · Python `simulate_lele`, `api.sadp`, `api.saqp` · CLI `highuvlith optimize --config examples/optimize_sadp.toml` · TOML `[optimize] method = "sadp"` or `"saqp"`

**LELE** (litho-etch-litho-etch) prints every other line in one exposure and the rest in a second:

1. `split_mask_lele(cd, pitch)` builds the complementary bright-field masks as infinite gratings (`Mask::line_space_with`): opaque lines of width `cd` at twice the pitch, the second offset by one pitch. Image them on a field holding whole double pitches.
2. `simulate_double_patterning` images both, with independent foci and doses. It translates the second image by the overlay error with the Fourier shift theorem, an exact sub-pixel translation of the band-limited periodic image.
3. `lele_printed_pattern` develops each exposure on its own (a resist line remains where $d I < E_\text{th}$) and takes the union of the two. This is the **LELE printed pattern**.
4. `lele_cut` measures the printed line intervals along a row (cubic interpolation, bisected edges). An x-overlay error δ leaves the CDs unchanged and alternates the pitch as $p \pm \delta$, a pitch walk of 2δ.

The module also reports the **double-exposure aerial composite** $(d_1I_1 + d_2I_2')/(d_1+d_2)$. That is what a *single* resist exposed twice would see; it is **not** the LELE result.

<figure markdown="span">

![A 76 nm pitch grating gives a flat image in one dry ArF exposure, while each of two LELE exposures at 152 nm pitch is well modulated; thresholding each and taking the union prints all lines at 76 nm pitch.](assets/images/sim/site/site-lele-pitch-split-light.png#gh-light-mode-only)
![A 76 nm pitch grating gives a flat image in one dry ArF exposure, while each of two LELE exposures at 152 nm pitch is well modulated; thresholding each and taking the union prints all lines at 76 nm pitch.](assets/images/sim/site/site-lele-pitch-split-dark.png#gh-dark-mode-only)

<figcaption><strong>Why pitch splitting works.</strong> One dry ArF exposure of a 76 nm pitch (k<sub>1</sub> = 0.18) has no modulation, but each LELE exposure carries every other line at 152 nm pitch; each is thresholded at the dose that prints 38 nm lines (dashed) and the two printed patterns are united (bottom). Default 2 % flare; perfect overlay. <em>Model: Hopkins imaging ✅ · multiple patterning 🔶 (constant-threshold resist, no etch).</em></figcaption>
</figure>

The same split as a process sequence: each exposure is engine output printed by its own constant threshold, and a 3 nm overlay error on the second exposure walks the pitch by 6 nm while the widths stay fixed. The hard-mask etch, strips and final transfer are drawn as a schematic, since no etch is modelled.

<!-- lele-sequence -> research-modules.md -->
<figure markdown="span">

![Animation of litho-etch-litho-etch for 38 nm lines at 76 nm pitch, dry ArF: exposure 1 and its printed resist lines, a schematic hard-mask etch, exposure 2 one pitch over with a 3 nm overlay error, and a schematic etch of the union whose pitch alternates 73 and 79 nm.](assets/images/sim/anim/lele-sequence-anim-light.svg#gh-light-mode-only)
![Animation of litho-etch-litho-etch for 38 nm lines at 76 nm pitch, dry ArF: exposure 1 and its printed resist lines, a schematic hard-mask etch, exposure 2 one pitch over with a 3 nm overlay error, and a schematic etch of the union whose pitch alternates 73 and 79 nm.](assets/images/sim/anim/lele-sequence-anim-dark.svg#gh-dark-mode-only)

<figcaption><strong>Two exposures one pitch apart print the split lines; a 3 nm overlay error walks the pitch, not the widths.</strong> The 38 nm lines at 76 nm pitch (k<sub>1</sub> = 0.18, unprintable in one dry ArF exposure) are split into two 152 nm-pitch exposures (NA 0.93, σ 0.8), each printed by a constant threshold. All etches and strips are a schematic, not computed. <em>Model: Hopkins imaging ✅ · multiple patterning 🔶 (two engine exposures, constant-threshold resist) · Etch and pattern transfer 🗺️ (schematic only).</em></figcaption>
</figure>

**SADP and SAQP** (self-aligned double and quadruple patterning) are a **geometric** model on a periodic 1D `LinePattern`. `spacer_process` replaces every mandrel $[x_0, x_1]$ by the sidewall spacers $[x_0 - t, x_0]$ and $[x_1, x_1 + t]$ (conformal deposition, spacer etch, mandrel pull), and fails if spacers of neighbouring mandrels merge. `sadp` applies it once; `saqp` applies it twice, with the first spacers as the second mandrels. In the spacer-is-dielectric tone the final lines are the gaps between spacers. The outputs are line CDs, spaces, centre-to-centre pitches, pitch walk (max − min pitch) and CD range.

With mandrel pitch $P$, mandrel CD $W$ and spacer $t$, SADP gives the two pitches

```math
p_1 = W + t, \qquad p_2 = P - W - t, \qquad p_1 - p_2 = 2W + 2t - P,
```

so the pitch does not walk at $W = P/2 - t$. With two spacers $t_1$ and $t_2$, the four spaces of SAQP are

```math
t_1, \quad W - 2t_2, \quad t_1, \quad P - W - 2t_1 - 2t_2,
```

and the pitch is a uniform $P/4$ at $W = 3P/8$ and $t_1 = t_2 = P/8$.

<figure markdown="span">

![Self-aligned double and quadruple patterning geometry: SADP pitch walk grows linearly with mandrel-width error, SAQP spaces split into different values when the mandrel width departs from 48 nm, and cartoons of the resulting lines.](assets/images/sim/site/site-sadp-saqp-pitch-walk-light.png#gh-light-mode-only)
![Self-aligned double and quadruple patterning geometry: SADP pitch walk grows linearly with mandrel-width error, SAQP spaces split into different values when the mandrel width departs from 48 nm, and cartoons of the resulting lines.](assets/images/sim/site/site-sadp-saqp-pitch-walk-dark.png#gh-dark-mode-only)

<figcaption><strong>A mandrel off its width makes the pitch walk.</strong> <code>api.sadp(128, W, 32)</code> gives walk = |2W + 2t − P| (zero at W = 32 nm) and <code>api.saqp(128, W, 16, 16)</code> the SAQP spaces, uniform 16 nm at W = 48 nm; below each chart, the lines over one mandrel period at the two marked widths. <em>Model: multiple patterning 🔶 (SADP/SAQP purely geometric: ideal conformal spacers, no deposition or etch physics).</em></figcaption>
</figure>

**Explore it:** the playground's [multipatterning explorer](playground/multipatterning.md?calc=multipatterning&scenario=saqp-errors)
is a browser teaching toy on this geometric spacer model; its *SAQP errors* scenario reproduces
the pitch walk of the SAQP test.

**Limits:** LELE uses the engine's aerial images and a constant energy threshold per exposure, with no inter-exposure resist interaction, freeze step or etch bias. SADP and SAQP are purely geometric: ideal conformal deposition with vertical sidewalls, spacer width equal to the deposited thickness, perfect mandrel pull and transfer. Deposition and etch physics (sidewall angle, footing, faceting, loading, etch bias) are **not** modelled, and the mandrel CD is an input, for example a CD measured on a printed image.

<details markdown="1">
<summary>Validation — 10 tests</summary>

- `test_sadp_exact_pitch_halving`: P = 128, W = t = 32 → 32/32 nm lines/spaces at exactly 64 nm.
- `test_sadp_pitch_walk_formula`: W + 2 nm → spaces 34/30, pitches 66/62, walk 4 nm; spacer + 1.5 nm → walk 3 nm; closed form vs interval model over a sweep.
- `test_saqp_exact_pitch_quartering_and_walk`: W = 48, t₁ = t₂ = 16 → 16/16 at 32 nm; (50, 17, 15) → spaces 14/17/17/20, pitches 29/32/32/35, walk 6 nm.
- `test_lele_overlay_produces_pitch_walk_of_twice_the_overlay`: 6 nm overlay → 12 nm pitch walk to < 0.05 nm, CDs unchanged.
- Also `test_sadp_spacer_is_dielectric_tone`, `test_spacer_pinch_off_and_invalid_inputs`, `test_fourier_shift_is_exact_for_band_limited_images`, `test_double_patterning_basic`, `test_overlay_shifts_result` and `test_split_mask_creates_pair`.
- Python: `tests/python/test_optim.py`.

</details>

### DSA: directed self-assembly

Use DSA for the commensurability of lamellae in a trench; the morphologies are analytic and the defect index is an uncalibrated heuristic.

**🔶 Simplified** — analytic morphologies, not self-consistent field theory (SCFT).

**Same thing elsewhere:** Code [dsa.rs](../crates/highuvlith-core/src/dsa.rs) · Python `simulate_dsa`, `dsa_confined_lamellae` · CLI none

A lithographic template guides a block copolymer, which multiplies the pattern. The assembled A-block fraction is rendered in closed form, with a tanh interface profile $\phi_A = \tfrac12[1+\tanh(2d/w)]$, whose width $w$ is `interface_width_nm`:

- **Lamellae:** a smoothed square wave.
- **Cylinders:** smoothed discs on a hexagonal lattice, with centre spacing L₀ and radius $r = L_0\sqrt{\sqrt3 f/2\pi}$.
- **Spheres:** smoothed discs on a simple-cubic lattice.

In **graphoepitaxy** the template's open regions are trenches between guiding walls, and lamellae are registered to the walls. A trench of width $W$ holds the number of periods $n$ that minimizes the strong-segregation free energy $F(L) = aL^2 + b/L$ (chain stretching plus interfacial tension, minimum at $L_0$). The period is strained to $L = W/n$, and the per-trench penalty is reported:

```math
\frac{F(L)}{F(L_0)} = \frac{\lambda^2 + 2/\lambda}{3},\quad \lambda = \frac{L}{L_0}, \qquad n = \operatorname*{argmin}_{n\in\{\lfloor W/L_0\rfloor,\lceil W/L_0\rceil\},\,n\ge1} F(W/n)
```

- **`simulate_dsa_1d`** does this for a 1D template.
- **`simulate_dsa_2d`** does it row by row for lamellae, or clips the free-running cylinder or sphere lattice to the template's open region.
- **`DSAParams::validate`** rejects χN below the mean-field order–disorder transition of a symmetric diblock, $(\chi N)_\mathrm{ODT} = 10.495$ [4].
- **`DSAParams::ps_pmma_lamellar(l0_nm)`** sets PS-b-PMMA defaults (χN = 20, f = 0.5, w = L₀/10).

**Limits:** χN is **live** only in the order–disorder check, whose mean-field symmetric value is necessary but not sufficient for asymmetric blocks. The interface width is a user input, not derived from χN. Cylinders and spheres are not registered to the guiding pattern and get no commensurability evaluation.

> **The defect index is not calibrated.** `DSAResult::defect_density` is an illustrative heuristic index, $100\cdot\min(10 |W/L_0 - n|, 1)$ "per µm²" for the worst trench, never fitted to measured defectivity. It is `NaN` (with `is_defect_free = false`) when nothing was evaluated. Earlier versions ignored the 2D template and always reported zero defects; that overclaim is gone.

<details markdown="1">
<summary>Validation — 13 tests</summary>

- `test_free_energy_ratio_fixture`: F = 1.0093939 at λ = 1.1, 1.0107407 at λ = 0.9, minimum at λ = 1.
- `test_confined_lamellae_period_choice`: W = 90 nm, L₀ = 28 nm → n = 3, L = 30 nm, F = 1.00488.
- `test_dsa_2d_cylindrical`: A area fraction equals f = 0.3 within 0.02.
- Also `test_dsa_1d_registers_lamellae_to_trench_walls`, `test_dsa_1d_basic`, `test_mismatched_trench_flags_heuristic_defects`, `test_order_disorder_check`, `test_dsa_2d_template_clips_pattern`, `test_dsa_2d_lamellar`, `test_dsa_2d_spherical`, `test_commensurability_exact`, `test_commensurability_mismatch` and `test_invalid_l0_zero`.

</details>

## Stochastics

### Stochastic: shot noise, dose jitter, LER/LWR

Use it for the photon-noise floor of line-edge roughness at a given dose and pixel; resist chemistry and secondary electrons are not in the loop.

**🔶 Simplified** — the LER/LWR Monte Carlo. Its photon shot noise and its dose jitter are ✅ Implemented.

**Same thing elsewhere:** Code [stochastic.rs](../crates/highuvlith-core/src/stochastic.rs) · Python `compute_ler_lwr`, `StochasticParams` · CLI none

The photon statistics are exact; the LER/LWR read-out built on them is simplified. The `compute_ler_lwr` loop applies two live noise channels per realization:

1. **Photon shot noise** is per-pixel Poisson sampling of the photon count (Gaussian approximation above 1000 photons), normalized back to intensity. The density is the *incident* one by default. `StochasticParams::with_resist_absorption(thickness_nm, absorption_per_um)` or `with_absorbed_fraction` rescales it to the absorbed density with Beer–Lambert.
2. **Shot-to-shot dose jitter** is a dose factor per realization, drawn from a **Gamma distribution** with mean 1 and rms `dose_jitter_rms` (Gamma(k, 1/k), k = 1/rms²), the textbook SASE pulse-energy statistic. Because the print threshold is an absolute dose criterion, a hot or cold pulse shifts the printed edge; the jitter measurably raises LWR.

The jitter can come **directly from the source model**, through `LithographySource::shot_to_shot_rms()`; the BELLA-target LPA-FEL, for example, reports 3 %.

- **`StochasticParams::from_source`** applies the single-pulse rms to the whole exposure: exact for single-shot exposures, conservative otherwise.
- **`from_source_multi_pulse(source, N)`** divides it by √N for an exposure integrating N pulses, for example the `pulses_per_point` of the throughput model.

The photon density follows from the wavelength, through the source trait. At 157 nm, 1 mJ/cm² carries

```math
\frac{10\ \mathrm{J/m^2}}{hc/\lambda} \times 10^{-18}\ \mathrm{m^2/nm^2} = 7.90\ \mathrm{photons/nm^2},
```

or ~237 photons per 1 nm² pixel at a typical 30 mJ/cm² dose. Two tests pin the constant: `test_default_photon_density_matches_source_trait` against the trait derivation, and `test_photon_density_at_13nm5_matches_literature` against the EUV literature anchor (0.68 photons/nm² per mJ/cm² at 13.5 nm). Families that override the photon density keep the override when accessed through the type-erased `SourceKind`; the X-ray tube, for example, uses its mean photon energy (`test_source_kind_keeps_xray_tube_photon_density`).

**Limits:** the "LER" is the spread of threshold crossings on one row of the noisy aerial image across realizations, not roughness measured along an edge. There is no resist chemistry, secondary-electron or acid-diffusion blur inside the loop, so the result is the photon-noise floor at the chosen pixel size. Photon counting is one-photon: N-photon absorption of entangled sources is not modelled.

Two neighbours of this loop are kept apart from it:

- **Acid-diffusion noise** (`apply_acid_noise`, a Gaussian perturbation of the PAC field with an empirical scale) exists as a standalone tested function but is **not wired into the `compute_ler_lwr` loop**.
- **Electron counting** is not in this module. The sub-Poissonian dose of a heralded electron-beam writer, its Fano factor and the shot-noise edge roughness of a Poisson and a counted exposure belong to the separate [heralded ghost lithography](processes/ghost-lithography.md) process (`ghost.rs`, 🧪), with its own seeded Monte Carlo. Neither module calls the other.

<details markdown="1">
<summary>Validation — 11 tests</summary>

The two regression tests above, and:

- `test_shot_noise_preserves_mean`, `test_shot_noise_non_negative`, `test_acid_noise_bounded`, `test_ler_lwr_computation`, `test_ler_increases_with_noise`, `test_from_source_pulls_dose_jitter`, `test_multi_pulse_jitter_averages_down`, `test_resist_absorption_scales_photon_density` and `test_dose_jitter_increases_lwr`.

</details>

<details markdown="1">
<summary>History — the photon-density slip</summary>

- An earlier version of the 157 nm photon-density constant was 0.00789 photons/nm² per mJ/cm² — a m²→nm² conversion slip of 10³ that inflated shot-noise LER by ~√1000 ≈ 32×. The two regression tests named above pin the corrected 7.89 and the 13.5 nm literature anchor; the [capability matrix](capability-matrix.md#audit-log) audit log records the change.

</details>

## Research

### Ptychography: ePIE

Use it to try ePIE reconstruction on synthetic, noise-free data; no test yet shows that a known object is recovered.

**🔶 Simplified** — far-field, coherent and noise-free.

**Same thing elsewhere:** Code [ptychography.rs](../crates/highuvlith-core/src/ptychography.rs) · Python none (Rust only) · CLI none

The extended Ptychographic Iterative Engine alternates far-field propagation with a Fourier-magnitude constraint, which replaces the amplitude with √measured and keeps the phase. The standard ePIE update rules then refine a complex object **and** a complex probe together; the probe update uses the freshly updated object:

```math
O' = O + \alpha\, \frac{P^*}{|P|^2_\text{max}}\,(\psi' - \psi), \qquad P' = P + \beta\, \frac{O^*}{|O|^2_\text{max}}\,(\psi' - \psi)
```

`simulate_diffraction_patterns` generates ground-truth data from a known object and probe for closed-loop testing; `epie_reconstruct` recovers both from intensity-only patterns. The intended use is lensless mask metrology at EUV and X-ray wavelengths, where lenses are impractical.

**Limits:** propagation is a single far-field FFT (Fraunhofer) with a fully coherent probe and noise-free intensities. Scan positions are integer pixels and are not refined, and there is no partial-coherence (mixed-state) or noise model. The committed tests check that the error does not grow and that shapes are right. None asserts that a known object is recovered, which is what a ✅ would need.

<details markdown="1">
<summary>Validation — 3 tests</summary>

- `test_epie_convergence`: final Fourier-magnitude error at or below the initial error on synthetic data — the test pins first vs. last iteration, not per-iteration monotonicity.
- Also `test_simulate_diffraction` and `test_epie_reconstructs_shape`.

</details>

### Quantum lithography: N-photon and NOON states

Read it as a research projection: it keeps classical N-photon sharpening apart from the ideal NOON limit and prices the NOON limit in exposure time.

**🧪 Theoretical** — research projections, not engineering predictions.

**Same thing elsewhere:** Code [quantum.rs](../crates/highuvlith-core/src/quantum.rs) · Python `n_photon_absorption_image`, `quantum_flux_budget`, `SimulationEngine.compute_noon_ideal_image` · CLI none

The module keeps two physically different N-photon exposures apart:

- **Classical N-photon absorption** (`n_photon_absorption_image`). An absorber of order N records $E = I^N$ of the classical aerial image. This sharpens lines and raises contrast, but it keeps the classical period: it cannot print a pitch the optics does not transmit.
- **Entangled NOON absorption** (Boto et al. [1]). N photons in a path-entangled NOON state pick up the two-path phase N times. N-photon absorption of a two-beam interference therefore writes fringes N times finer.

`TwoBeamNPhoton` gives both patterns in closed form:

```math
\begin{aligned}
E_\mathrm{NOON}(x) &= 1 + \cos\big(N(Kx + \phi)\big), &\qquad K &= \frac{4\pi \sin\theta}{\lambda},\\[.7em]
E_\mathrm{cl}(x) &= \frac{\big(1 + \cos(Kx + \phi)\big)^N}{m_N}, &\qquad m_N &= \frac{1}{2^N}\binom{2N}{N} .
\end{aligned}
```

The NOON fringe has period $\lambda/(2N\sin\theta)$. The classical N-photon fringe keeps $\lambda/(2\sin\theta)$ and only adds harmonics.

<figure markdown="span">

![Classical and two-photon (I squared) exposure profiles of a 240 nm pitch grating: the I squared profile is sharper, but its Fourier spectrum still peaks at the 240 nm period; no finer period appears.](assets/images/sim/site/site-quantum-i2-period-light.png#gh-light-mode-only)
![Classical and two-photon (I squared) exposure profiles of a 240 nm pitch grating: the I squared profile is sharper, but its Fourier spectrum still peaks at the 240 nm period; no finer period appears.](assets/images/sim/site/site-quantum-i2-period-dark.png#gh-dark-mode-only)

<figcaption><strong>Sharpening without a finer period.</strong> The classical aerial image (F<sub>2</sub> 157.63 nm, NA 0.75, σ 0.7) and the N = 2 post-step I² at fidelity 1: contrast rises, but the dominant Fourier component of both images is the 240 nm mask period, so the I² model is a sharpening proxy, not λ/N resolution. <em>Model: quantum lithography 🧪 (classical N-photon absorption; the ideal NOON limit is a separate model).</em></figcaption>
</figure>

For general masks, `noon_ideal_image` implements Boto et al.'s ideal limit as a clearly labelled idealization: the same source, optics, mask and grid are imaged at $\lambda/N$ with the same NA and pupil fill. This presumes the required entangled states can be prepared for the pattern.

Decoherence is a fidelity F, the fraction of the exposure from the ideal NOON component. The remainder is classical N-photon absorption, not linear absorption:

```math
\begin{aligned}
E &= F\,E_\mathrm{NOON} + (1 - F)\,E_\mathrm{cl} & &\text{(two beams)},\\[.4em]
E &= F\,I_{\lambda/N} + (1 - F)\,I_\lambda^{\,N} & &\text{(general masks)} .
\end{aligned}
```

The flux budget (`FluxBudget`) comes from the entangled-photon source's documented constants, not a free efficiency.

- Entangled pairs stay isolated only below about one photon per spectral mode. That crossover flux scales with the down-converted bandwidth, and for broadband light it is of order $10^{13}$ photons/s (Dayan et al. [3], Eq. (1)).
- With the ETPA cross-section at its loosest independent bound ($10^{-23}$ cm²), clearing resist at that ceiling takes at least 4.5 × 10¹⁰ times longer than a 30 mJ/cm² exposure at HVM wafer power (N = 2).
- With the disputed $10^{-17}$ cm² claim it is 4.5 × 10⁴ times longer.

**Limits:** no entangled sub-Rayleigh pattern has been recorded in a material. The two-photon demonstration of D'Angelo, Chekhova and Shih [2] used coincidence detection.

> **The other entanglement route is not in this module.** Entangled electron–photon pairs, a fast electron and the photon it emits, were reported entangled in position and momentum in December 2026. They belong to the [heralded ghost lithography](processes/ghost-lithography.md) process (`ghost.rs`, 🧪), where a detected photon gates and counts the electrons of an assumed electron-beam writer. That process has no N-photon absorption, makes no λ/N claim, forms no projection image and does not use `quantum.rs`; the experiment and its sources are on that page.

<details markdown="1">
<summary>Validation — 9 tests</summary>

- `test_two_beam_noon_peaks_at_n_k_classical_keeps_k`: the NOON spectrum peaks at N·K; classical N-photon absorption keeps its fundamental at K, with amplitude 2N/(N+1).
- `test_two_beam_mixture_harmonics_fixture`: exact harmonic amplitudes 2·C(2N, N−j)/C(2N, N).
- `test_two_beam_limits`: F = 0 is exactly classical N-photon absorption; N = 1 is the classical fringe.
- `test_noon_ideal_image_n1_reproduces_classical_exactly`.
- `test_noon_limit_resolves_what_n_photon_absorption_cannot`: at 100 nm pitch, 157.63 nm, NA 0.75, σ 0.5, the classical and Iᴺ contrast is 0 and the λ/2 limit gives 0.73.
- `test_noon_limit_is_classical_imaging_at_lambda_over_n`: scale invariance to 1e-9.
- `test_flux_budget_tied_to_entangled_source_constants`.
- `test_alias_is_classical_n_photon_absorption_for_any_fidelity`, `test_exposure_time_very_long` (now asserts > 1e10), plus validation tests.

</details>

### MNSL: moiré nanosphere emission

Read it as a qualitative sketch: the moiré geometry is exact, while the emission map is a heuristic, not a solution of Maxwell's equations.

**🧪 Theoretical** — exact moiré geometry, heuristic emission.

**Same thing elsewhere:** Code [mnsl.rs](../crates/highuvlith-core/src/mnsl.rs) · Python `simulate_moire_emission`, `sweep_rotation_angle`, `sweep_separation` (`highuvlith.mnsl`) · CLI none

The module models stacked, mutually rotated nanosphere arrays: HCP, FCC and simple-cubic packings, with silica and polystyrene presets that carry VUV optical constants. `MnslEngine::compute_emission` produces the emission `Grid2D`. `calculate_moire_period` and `apply_rotation_transform` support the rotation and separation sweeps of the Python helpers.

**What is exact:** the lattice positions, and the moiré period of two gratings with pitches p₁, p₂ at relative rotation θ,

```math
L = \frac{p_1 p_2}{\sqrt{p_1^2 + p_2^2 - 2 p_1 p_2 \cos\theta}} \;\xrightarrow{\,p_1 = p_2 = a\,}\; \frac{a}{2\sin(\theta/2)},
```

the period of the difference of the two reciprocal vectors. `test_moire_period_fixtures` pins the closed form; its fixtures are cross-checked against the FFT beat of two rotated gratings.

**What is a heuristic:** the emission map.

- Each sphere contributes $\alpha e^{ikr}/r^2$ with the static Clausius–Mossotti polarizability $\alpha = V(n^2-1)/(n^2+2)$. That is neither the dipole near field (∝ 1/r³) nor its far field (∝ k²/r).
- The Rayleigh form assumes d ≪ λ, while the silica preset has d = 200 nm at λ = 157 nm.
- The two layers are summed in one plane with a uniform phase k·separation, with no multiple scattering.
- The "enhancement" is the local intensity over its field mean, clamped at 1.
- The substrate enters as one scalar, `FilmStack::standing_wave` at a depth equal to the separation (z counts down from the top of the stack), applied to the whole map. It is 1.346 for the default 157 nm resist stack: a stack-dependent coupling, not a validated enhancement.

<details markdown="1">
<summary>Validation — 7 tests</summary>

`test_moire_period_fixtures` (closed-form periods, small-angle limit L·θ → a), `test_nanosphere_array_volume_fraction`, `test_moire_period_calculation`, `test_rotation_transform_identity`, `test_rotation_transform_90deg`, `test_mnsl_simulation_runs`, `test_substrate_coupling_default`, plus 13 integration tests in [test_mnsl.rs](../crates/highuvlith-core/tests/test_mnsl.rs) and `tests/python/test_mnsl.py` — apart from the geometry fixtures these check shapes, ranges and positivity, not physics against a reference.

</details>

<details markdown="1">
<summary>History — the moiré-period fix and the regrade</summary>

- Until 2026-09-30 `calculate_moire_period` returned $p/(2\sin\theta)$ — about half the true period at small angles, ignoring the second pitch for rotated layers; the closed form above replaced it and the module was regraded to 🧪 ("MNSL moiré period" in the [capability matrix](capability-matrix.md#audit-log) audit log).
- The substrate coupling scalar changed from 0.745 to 1.346 with the 2026-09-30 thin-film reflectance fix — a stack-dependent coupling, not a validated enhancement.

</details>

## Limits

- Every module above inherits the engine's approximations: scalar or vector Hopkins imaging of a thin mask, no mask 3D; the "resist" of ILT, OPC, SRAF and LELE is a constant threshold on the aerial image.
- ILT returns a continuous pixel mask with no mask-rule check or polygon extraction; fragment OPC corrects rectangles and rectilinear polygons only; SRAF places assists for parallel lines and isolated contacts only.
- SADP/SAQP is geometry without deposition or etch physics; DSA is analytic, not SCFT, and its defect index is an uncalibrated heuristic.
- The stochastic LER is the photon-noise floor on one image row; acid-diffusion noise exists but is not in the loop. Electron counting statistics (a Poisson or a counted, sub-Poissonian electron dose) are not here: they belong to the theoretical [heralded ghost lithography](processes/ghost-lithography.md) process.
- Ptychography is fully coherent and noise-free with no position refinement; the quantum module's NOON limit presumes undemonstrated state preparation; MNSL's emission map is a heuristic, not a solution of Maxwell's equations.
- None of the nine modules is exposed in the desktop GUI; use the Python API and, where a `method` exists, the CLI `optimize` command.

## References

1. A. N. Boto et al., "Quantum interferometric optical lithography: exploiting entanglement to beat the diffraction limit," *Phys. Rev. Lett.* **85**, 2733 (2000).
2. M. D'Angelo, M. V. Chekhova & Y. Shih, "Two-photon diffraction and quantum lithography," *Phys. Rev. Lett.* **87**, 013602 (2001).
3. B. Dayan et al., "Two photon absorption and coherent control with broadband down-converted light," *Phys. Rev. Lett.* **94**, 043602 (2005).
4. L. Leibler, "Theory of microphase separation in block copolymers," *Macromolecules* **13**, 1602 (1980).

**Read next:** [Architecture](architecture.md) · related: [Capability matrix](capability-matrix.md) · [Processes](processes/index.md) · [Heralded ghost lithography](processes/ghost-lithography.md) · [Roadmap](roadmap.md) · [The stochastic frontier](future/stochastic-frontier.md) · [Alternatives to projection](future/alternative-patterning.md) · [Python API](python-api.md)
