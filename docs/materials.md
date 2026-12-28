---
description: "The materials database: CXRO/Henke optical constants, NIST X-ray attenuation, Sellmeier and VUV tables with their stated ranges, EUV/BEUV multilayer mirrors, and the diamond module."
---

# Materials

**Status:** 🔶 Simplified (✅ constants, attenuation, mirrors) — VUV tables are approximate transcriptions and EUV resist entries are stand-ins; every entry has a stated range and nothing extrapolates silently · [matrix](capability-matrix.md#materials-and-film-optics)

<p class="huv-lead">Optical constants set everything downstream of the aerial image: standing waves, resist coupling, mirror reflectance, LIGA depth dose. This page says where each number comes from and how far to trust it. Trust an entry inside its stated range, the VUV entries only roughly; outside it a lookup falls back to Henke data or fails, never extrapolating silently.</p>

<div class="huv-physics" markdown>

<figure markdown="span">

![Animated cross-section of eight Mo/Si bilayers with one reflected ray each, the eight reflections summed as rotating phasors that line up at the Bragg peak, and the computed reflectance against wavelength near 13.5 nm and against incidence angle for s and p polarization.](assets/images/sim/anim/materials-bragg-anim-light.svg#gh-light-mode-only)
![Animated cross-section of eight Mo/Si bilayers with one reflected ray each, the eight reflections summed as rotating phasors that line up at the Bragg peak, and the computed reflectance against wavelength near 13.5 nm and against incidence angle for s and p polarization.](assets/images/sim/anim/materials-bragg-anim-dark.svg#gh-dark-mode-only)

<figcaption><strong>A 13.5 nm mirror is a Bragg stack: the partial reflections add up only near the peak.</strong> The bilayers and the sum of their amplitudes are a schematic with equal amplitudes and no absorption; the reflectance is computed, for ideal interfaces. The sweep tunes the wavelength at normal incidence, then the angle, where the peak walks to shorter wavelengths and s and p separate. <em>Model: EUV/BEUV multilayer mirrors ✅ (Parratt recursion, CXRO/Henke constants; measured Mo/Si mirrors reach ~70 %).</em></figcaption>
</figure>

<figure markdown="span">

![Three reflectance charts: a Mo/Si multilayer peaking near 73 percent at 13.5 nm with a 0.6 nm bandwidth; La/B4C and La/B multilayers near 6.7 nm with much narrower peaks; and Mo/Si reflectance falling with angle of incidence, faster for p polarization.](assets/images/sim/materials-multilayer-light.png#gh-light-mode-only)
![Three reflectance charts: a Mo/Si multilayer peaking near 73 percent at 13.5 nm with a 0.6 nm bandwidth; La/B4C and La/B multilayers near 6.7 nm with much narrower peaks; and Mo/Si reflectance falling with angle of incidence, faster for p polarization.](assets/images/sim/materials-multilayer-dark.png#gh-dark-mode-only)

<figcaption><strong>Computed peaks sit above the measured records, because every interface here is ideal.</strong> The Parratt recursion uses CXRO/Henke constants and leaves out interdiffusion and roughness. The records are the best reported measured reflectances, for La/B from Opt. Lett. 40, 3778 (2015). <em>Model: EUV/BEUV multilayer mirrors ✅ (matches the CXRO calculator within 3·10⁻³; no interdiffusion layers by default).</em></figcaption>
</figure>

<!-- huv-table: stack -->

| What is modelled | Grade | Dominant approximation | Details |
|---|---|---|---|
| X-ray/EUV/BEUV optical constants (CXRO/Henke) | ✅ Implemented | independent atoms, bulk default densities | [Optical constants](#x-ray-euv-and-beuv-optical-constants) |
| X-ray attenuation (NIST) | ✅ Implemented | mixture rule for compounds; Henke photoabsorption below 1 keV | [Attenuation](#x-ray-attenuation) |
| Materials database | 🔶 Simplified | VUV tables approximate; resist entries are stand-ins; no lookup outside an entry's stated range | [Coverage](#refractive-index-coverage) |
| EUV/BEUV multilayer mirrors | ✅ Implemented | abrupt layers at bulk densities, one roughness per interface | [Multilayer mirrors](#multilayer-mirrors) |

**Same thing elsewhere:** Python `api.xray_optical_constants("Mo", [13.5])` · CLI `highuvlith materials --wavelength 13.5` · TOML `[optics.multilayer_pupil]`, `[deep] mode = "volumetric"` · GUI Optics panel (multilayer pupil) · physics → [Thin film](processes/thin-film.md)

</div>

## The five layers

<!-- huv-table: stack -->

| Layer | Code | What it holds | Used by |
|---|---|---|---|
| `MaterialsDatabase` | [database.rs](../crates/highuvlith-core/src/materials/database.rs) | complex index n + ik by name and wavelength: Sellmeier fits ([dispersion.rs](../crates/highuvlith-core/src/materials/dispersion.rs)) for transparent crystals, tabulated VUV points, Henke-computed EUV/BEUV entries; every entry has a data range | the CLI `materials` command, Python `refractive_index`, the CLI `deep` volumetric mode (`resist_on_silicon_stack`) |
| Henke/CXRO scattering factors | [henke.rs](../crates/highuvlith-core/src/materials/henke.rs) | `f1`, `f2` for 24 elements; δ, β for any formula and density | the database's EUV/BEUV entries, the multilayer module, the LIGA absorber phase |
| X-ray attenuation | [attenuation.rs](../crates/highuvlith-core/src/materials/attenuation.rs) | μ/ρ and μ_en/ρ, 30 eV – 20 MeV, with a mixture-rule `Compound` | the [LIGA](processes/liga-deep-xray.md) module |
| Multilayer mirrors | [multilayer.rs](../crates/highuvlith-core/src/materials/multilayer.rs) | periodic EUV/BEUV Bragg reflectors | the opt-in multilayer pupil of the optics |
| Diamond | [diamond.rs](../crates/highuvlith-core/src/materials/diamond.rs) | Sellmeier index, thermal properties, film-stack presets, X-ray window transmission | film stacks, X-ray windows |

`FilmStack::default()` still carries fixed 157 nm values (resist 1.65 + 0.015i on Si
0.88 + 2.10i) and should only be used near 157 nm.

<details markdown="1">
<summary>Flowchart — how the five layers connect</summary>

```mermaid
flowchart LR
    H["henke.rs<br/>CXRO f₁, f₂<br/>24 elements, 30 eV–30 keV"] --> N["n = 1 − δ + iβ<br/>any formula + density"]
    N --> DB["MaterialsDatabase<br/>*_euv / *_beuv entries,<br/>henke:&lt;formula&gt;"]
    N --> ML["multilayer.rs<br/>Mo/Si, La/B₄C mirrors"]
    N --> LIGA["deep_xray.rs<br/>Au absorber phase δ"]
    H --> A["attenuation.rs<br/>μ/ρ below 1 keV"]
    NIST["NIST Hubbell–Seltzer<br/>μ/ρ, μ_en/ρ, 1 keV–20 MeV"] --> A
    A --> LIGA
    S["Sellmeier + VUV tables"] --> DB
    DB --> TF["thinfilm / volumetric"]
```

</details>

## X-ray, EUV and BEUV optical constants

**✅ Implemented** — [henke.rs](../crates/highuvlith-core/src/materials/henke.rs), for any formula and density.

In the independent-atom model every material has, between ~30 eV and 30 keV,

```math
\begin{aligned}
n &= 1 - \delta + i\beta, &\qquad n_q &= \frac{\rho N_A x_q}{\sum_p x_p A_p},\\[.7em]
\delta &= \frac{r_e\lambda^2}{2\pi}\sum_q n_q f_{1,q}(E), &\qquad \beta &= \frac{r_e\lambda^2}{2\pi}\sum_q n_q f_{2,q}(E),
\end{aligned}
```

with $r_e = 2.8179403262 \times 10^{-15}$ m, formula counts $x_q$, standard atomic weights $A_p$ and density $\rho$. Photoabsorption is $\mu_a = 4\pi\beta/\lambda = 2r_e\lambda\sum_q n_q f_{2,q}$.

- **Convention.** `Material::new("B4C", 2.52)?.refractive_index(6.7)` returns `n + ik` with k ≥ 0, as the thin-film code expects.
- **Between tabulated energies.** f2 is interpolated log-log and f1 linearly in ln E, because it changes sign near some edges. Edges are duplicated rows; an energy exactly on an edge takes the above-edge value.
- **Range.** Energies outside 30 eV – 30 keV (0.0413–41.3 nm) are rejected, not extrapolated.

<figure markdown="span">

![Henke optical constants delta and beta of seven materials on log axes from 30 eV to 30 keV, with the Si, B and Mo edges and the 13.5 and 6.7 nm lines; below them the refractive index of five VUV crystals from 100 to 300 nm, each drawn only inside its range and dashed where extrapolated.](assets/images/sim/materials-optical-constants-light.png#gh-light-mode-only)
![Henke optical constants delta and beta of seven materials on log axes from 30 eV to 30 keV, with the Si, B and Mo edges and the 13.5 and 6.7 nm lines; below them the refractive index of five VUV crystals from 100 to 300 nm, each drawn only inside its range and dashed where extrapolated.](assets/images/sim/materials-optical-constants-dark.png#gh-dark-mode-only)

<figcaption><strong>The database spans the bands: CXRO/Henke constants from 30 eV to 30 keV, Sellmeier fits in the VUV.</strong> Above, δ and β of Si, Mo, Ru, Ta, La, B₄C and Au (triangles: the Si L, B K and Mo M edges); below, n(λ) of the VUV crystals inside each entry's accepted range, with dots for the tabulated VUV coatings and the resist stand-in (approximate transcriptions, never measured resist data). <em>Model: X-ray/EUV/BEUV optical constants (CXRO/Henke) ✅ · materials database 🔶 (Sellmeier fits extrapolated into the VUV; VUV tables approximate).</em></figcaption>
</figure>

### Provenance and validation

The per-element files in [`materials/henke_data/`](../crates/highuvlith-core/src/materials/henke_data) are the CXRO tables `https://henke.lbl.gov/optical_constants/sf/<el>.nff`, retrieved 2026-09-30 and stored byte for byte except CR-LF → LF line endings (`test_embedded_tables_unmodified` pins an FNV-1a hash of each stored file).

They are the Henke, Gullikson & Davis compilation as maintained by CXRO, including CXRO's updates. In the words of the file headers: "Cr from F. Delmotte et al, J. Appl. Phys. 124, 035107 (2018)", "Pt from R. Soufli et al, J. Appl. Phys. 125, 085106 (2019)", and for Ta "updated with ALS measurements from 2008".

<details markdown="1">
<summary>Provenance hashes — SHA-256 of every CXRO download</summary>

| Element | SHA-256, first 16 digits | Element | SHA-256, first 16 digits |
|---|---|---|---|
| H | `470dd8087b9893e7` | Cu | `fd6252d25ab3ee51` |
| Be | `3faa000d53c7e974` | Zr | `e0d500b40dfcae2b` |
| B | `d83807d0f87dfdab` | Mo | `fb8ccfa0bac4e49c` |
| C | `bcf593b59cee89ef` | Ru | `3c1e8cc8e6068914` |
| N | `06024c69974137e7` | Sn | `111495ca907dfb72` |
| O | `adb1540b11008383` | Te | `eb275632720494c0` |
| Al | `ed07171a6500b307` | La | `2c134f07074d1af4` |
| Si | `2bbd2aef0292aa39` | Hf | `3e41104e4001de94` |
| Ti | `f3e3c7c01ec8dfff` | Ta | `a4486da26b8ecf48` |
| Cr | `401c30b4f97740f7` | W | `dd11d29386952edd` |
| Co | `c2cd72cad01bb4d2` | Pt | `04126c0d32ecc24f` |
| Ni | `d8a5f70f81c14fbf` | Au | `684ff0d70ad266f5` |

</details>

Against the CXRO calculator (`henke.lbl.gov/cgi-bin/getdb.pl`, 2026-09-30, 30 materials at 13.5 and 6.7 nm plus wavelength scans), δ and β agree to ≤ 3 × 10⁻⁴ relative wherever δ is not near a zero crossing, and to ≤ 2 × 10⁻⁶ absolute otherwise. The residual comes from the atomic weights: CXRO uses slightly older values, for example Mo 95.94 against the IUPAC 95.95 used here.

`default_density(formula)` returns the density the CXRO calculator uses by default. These are bulk values, for example Mo 10.22, Ru 12.41, Ta 16.65, La 6.166, B₄C 2.52, Si₃N₄ 3.44 and SiO₂ 2.2 g/cm³; H, N and O have none. Thin films are often 5–10 % less dense, so pass a measured density when you have one.

## Refractive-index coverage

`MaterialsDatabase::refractive_index(name, λ_nm)` looks a name up in this order:

1. the Sellmeier fits (k = 0);
2. the VUV tables, with linear interpolation in n and k;
3. the named X-ray, EUV and BEUV entries, computed at λ;
4. `"henke:<formula>"` at the CXRO default density, or `"henke:<formula>@<density>"`.

An unknown name returns `MaterialNotFound`. `wavelength_ranges_nm(name)` returns the accepted ranges of an entry.

### Range policy (no silent extrapolation)

**Every entry has an accepted range.** A lookup outside it either falls back to Henke data
or fails with a typed error, never with a silently extrapolated number.

- **Fallback.** It applies when the name is itself a formula of embedded Henke elements
  with a CXRO default density (`"Si"` 2.33, `"Cr"` 7.19, `"SiO2"` 2.2 g/cm³) and λ is in
  0.0413–41.3 nm. The value is identical to `"henke:<name>"`, so `"Si"` at 13.5 nm equals
  `"Si_euv"`.
- **Error.** Otherwise the lookup fails with `LithographyError::WavelengthOutOfRange`,
  whose fields are `material`, `wavelength_nm`, `range_nm` and `hint`. The hint names the
  alternative key: `"henke:Si"` for `"Si"` at 41.3–125 nm, the `_euv` and `_beuv` entries
  and `henke:` for fluorides at EUV (no fluorine table), `'Si'` for `"Si_euv"` in the VUV.
- **Front ends.** Python raises `ValueError` with the same text. The CLI
  `materials --name` exits non-zero with it, and the listing prints the data range in
  place of a value.

<!-- huv-table: stack -->

| Entry | Source | Range (nm) | Outside the range |
|---|---|---|---|
| `CaF2` | Sellmeier fit | 125–2000 | error |
| `MgF2` | Sellmeier fit | 115–2000 | error |
| `LiF` | Sellmeier fit | 105–2000 | error |
| `BaF2` | Sellmeier fit | 135–2000 | error |
| `SiO2` | Sellmeier fit | 165–2000 | Henke (amorphous SiO₂, 2.2 g/cm³) at 0.0413–41.3 nm, else error |
| `Cr`, `Si` | VUV tables | 125–161 | Henke at 0.0413–41.3 nm, else error |
| `AlF3`, `Na3AlF6`, `LaF3`, `GdF3` | VUV tables | 125–158 | error |
| `VUV_resist`, `VUV_BARC` | VUV tables | 125–158 | error |
| `*_euv`, `*_beuv`, resist stand-ins, `henke:` | Henke | 0.0413–41.3 | error |
| Diamond | `diamond_index` | 226.7–2000 | error |

<figure markdown="span">

![One row per materials-database entry on a log wavelength axis from 0.03 to 3000 nm, in four groups by source, each with its grade: a band where a refractive-index lookup returns a value, nothing where it raises an error, a dashed outline where a fit is extrapolated, hatching for the Henke fallback.](assets/images/sim/materials-coverage-bands-light.svg#gh-light-mode-only)
![One row per materials-database entry on a log wavelength axis from 0.03 to 3000 nm, in four groups by source, each with its grade: a band where a refractive-index lookup returns a value, nothing where it raises an error, a dashed outline where a fit is extrapolated, hatching for the Henke fallback.](assets/images/sim/materials-coverage-bands-dark.svg#gh-dark-mode-only)

<figcaption><strong>Every entry has a stated range; outside it the lookup fails.</strong> One row per database entry on a log wavelength axis: a band where <code>refractive_index</code> returns a value, empty where it raises <code>WavelengthOutOfRange</code>, grouped by the source of the value. Probed from the compiled module and asserted against the page's range table, not transcribed from it. <em>Model: materials database 🔶 (no extrapolation; VUV tables approximate; resist entries are stand-ins) · X-ray/EUV/BEUV optical constants (CXRO/Henke) ✅.</em></figcaption>
</figure>

One hold remains, on purpose: the VUV tables return their end value up to 1 nm (`TABLE_EDGE_HOLD_NM`) beyond their first and last node, so that the F₂ line (157.63 nm) can use the 157 nm node of the two-point tables. Over 1 nm the tabulated dispersion (Si: about 0.011 per nm between 140 and 157 nm) moves n by less than the tables' transcription accuracy.

The Sellmeier lower limits are the approximate VUV transmission edges of the crystals (SiO₂: its ~165 nm absorption onset). The 2000 nm upper limit covers every lithography and drive-laser wavelength in the code and stays far below the infrared resonances.

### The default resist stack

`MaterialsDatabase::resist_on_silicon_stack(t, λ)` builds the default single-resist-on-Si stack from the database:

- in the VUV range, `VUV_resist` on `Si`;
- at 0.0413–41.3 nm, the `EUV_resist` stand-in on Si (Henke);
- elsewhere an error, for example at 193 or 248 nm, where the database has no resist entry.

The CLI `deep` volumetric mode uses it, so volumetric runs at EUV wavelengths do not reuse the 157 nm constants, and runs at other wavelengths stop with the error.

### Sellmeier models

A Sellmeier fit is dispersive and has no absorption (k = 0):

```math
n^2(\lambda) = 1 + \sum_i \frac{B_i\, \lambda^2}{\lambda^2 - C_i} \qquad (\lambda\ \text{in}\ \mu\mathrm{m})
```

`dispersion(name, λ)` also returns dn/dλ analytically; the CLI `materials` command prints it. It quantifies CaF₂'s steep VUV dispersion, the physical reason for the large axial chromatic defocus at 157 nm. The 15 nm/pm default in `ProjectionOptics` is an independent hardcoded constant, not derived from this function at runtime.

Resonance (λ² → C_i) and unphysical n² < 0 are rejected as `NumericalError` rather than returning NaN.

CaF₂, MgF₂, LiF and BaF₂ are fitted on UV–IR data and extrapolated into the VUV, where only CaF₂ is checked against a measurement; fused silica and diamond stop at their absorption edges.

<details markdown="1">
<summary>Sellmeier provenance — fit source, accepted range and grade per crystal</summary>

<!-- huv-table: stack -->

| Material | Accepted range | Provenance | Status |
|----------|----------|------------|--------|
| CaF₂ | 125 nm – 2 µm | Malitson's fit, *Appl. Opt.* 2, 1103 (1963), measured 0.23–9.7 µm (earlier docs credited Daimon & Masumura 2002; the coefficients are Malitson's) | ✅ above 230 nm; 🔶 VUV (extrapolated fit: 1.5570 at 157.63 nm vs ~1.559 measured) |
| MgF₂ (ordinary ray) | 115 nm – 2 µm | Dodge, *Appl. Opt.* 23, 1980 (1984) | ✅ UV–IR; 🔶 VUV (extrapolated, not checked) |
| LiF | 105 nm – 2 µm | Li, *J. Phys. Chem. Ref. Data* 5, 329 (1976) | ✅ UV–IR; 🔶 VUV (extrapolated, not checked) |
| BaF₂ | 135 nm – 2 µm | standard Sellmeier fit | ✅ UV–IR; 🔶 VUV (extrapolated, not checked) |
| SiO₂ (fused silica) | 165 nm – 2 µm — absorbs below; DUV reference | Malitson's fit, *J. Opt. Soc. Am.* 55, 1205 (1965) | ✅ |
| Diamond (type IIa) | 226.7 nm (bandgap) – 2 µm | Peter (1923); in `diamond.rs`, not the database map | ✅ |

</details>

### Tabulated n + ik in the VUV band

**🔶 Simplified** — two-to-four-point tables between 126 and 160 nm, approximate transcriptions.

These are the materials of the F₂ and Ar₂ thin-film stacks. The tables are interpolated linearly and accepted from 1 nm below the first node to 1 nm above the last (see the range policy).

| Material | Role | Nodes (nm) |
|----------|------|----------------|
| Cr | mask absorber | 126, 140, 157, 160 |
| Si | substrate | 126, 140, 157, 160 |
| AlF₃, Na₃AlF₆ (cryolite) | low-n anti-reflection coatings | 126, 157 |
| LaF₃, GdF₃ | high-n high-reflection coatings | 126, 157 |
| `VUV_resist` | generic fluoropolymer resist | 126, 157 |
| `VUV_BARC` | bottom anti-reflection coating | 126, 157 |

All VUV metal and coating values are approximate transcriptions, marked so in the source. They are physically ordered (Cr strongly absorbing, fluorides near-transparent) and adequate for standing-wave and reflectance studies.

### EUV and BEUV entries

**✅ Implemented** — computed from the CXRO tables; the resist entries are 🔶 Simplified.

Each entry is a formula and a density, evaluated with the Henke tables at the requested wavelength, so it is dispersive across the band. At these energies all condensed matter has n slightly below 1.

<!-- huv-table: stack -->

| Name | Formula | g/cm³ | n + ik | at λ (nm) | Status |
|---|---|---|---|---|---|
| `Si_euv` | Si | 2.33 | 0.99900 + 0.00183i | 13.5 | ✅ CXRO |
| `Mo_euv` | Mo | 10.22 | 0.92380 + 0.00644i | 13.5 | ✅ CXRO |
| `Ru_euv` | Ru | 12.41 | 0.88636 + 0.01707i | 13.5 | ✅ CXRO |
| `Ta_euv` | Ta | 16.65 | 0.95669 + 0.03433i | 13.5 | ✅ CXRO |
| `La_beuv` | La | 6.166 | 0.98390 + 0.00136i | 6.7 | ✅ CXRO |
| `B4C_beuv` | B₄C | 2.52 | 0.99897 + 0.00053i | 6.7 | ✅ CXRO |
| `EUV_resist` | C₅H₈O₂ | 1.19 | 0.97569 + 0.00563i | 13.5 | 🔶 representative |
| `MOx_resist` | Sn₁₂C₄₈H₁₁₆O₂₂ | 2.0 (assumed) | 0.97258 + 0.01551i | 13.5 | 🔶 representative |
| `BEUV_resist` | C₅H₈O₂ | 1.19 | 0.99410 + 0.00061i | 6.7 | 🔶 representative |

The resist entries are **stand-ins, not measured resist data**. For anything else use `"henke:<formula>@<density>"`.

- **Organic** (`EUV_resist`, `BEUV_resist`): PMMA stoichiometry for the organic backbone of EUV chemically amplified resists. Photo-acid generators and quenchers containing S, F or I raise the real absorption by roughly 10–40 %.
- **Metal oxide** (`MOx_resist`): the butyltin-oxo "Sn12" cage stoichiometry, with hydroxide counter-ions, at an assumed density.

They absorb α = 5.2 /µm (`EUV_resist`) and 14.4 /µm (`MOx_resist`) at 13.5 nm, but only 1.15 /µm (`BEUV_resist`) at 6.7 nm: below the carbon K edge organic resists are nearly transparent, which is the BEUV resist-absorption problem.

Two material pairs anchor the physics:

- **Mo/Si.** Mo has 3.5× the absorption and 76× the index decrement of Si, the contrast that makes Mo/Si multilayers reflect (`test_euv_mo_si_multilayer_pair`).
- **La/B₄C.** 6.7 nm sits just below the boron K edge (188 eV), where B₄C is nearly transparent (`test_beuv_boron_transparency`).

## X-ray attenuation

**✅ Implemented** — 15 elements and their compounds, 30 eV to 20 MeV; the data behind LIGA.

[attenuation.rs](../crates/highuvlith-core/src/materials/attenuation.rs) carries two coefficients per element. The total mass attenuation coefficient μ/ρ (photoabsorption, coherent and incoherent scattering) attenuates the beam. The mass energy-absorption coefficient μ_en/ρ counts the energy that stays local, and sets the dose.

- **1 keV – 20 MeV:** the NIST *X-Ray Mass Attenuation Coefficients* tables of J. H. Hubbell and S. M. Seltzer (element pages `ElemTab/zNN.html` [2], retrieved 2026-09-30), transcribed verbatim: every row, 4 significant figures, edges as duplicated rows. Interpolation is log-log within edge-free segments.
- **30 eV – 1 keV:** the NIST tables stop at 1 keV. Below it both μ/ρ and μ_en/ρ are the Henke photoabsorption $2r_e\lambda f_2N_A/A$; scattering is negligible there.
- **Elements:** H, Be, B, C, N, O, Al, Si, Ti, Cr, Ni, Cu, Mo, W, Au.

The two data sets do not join perfectly at 1 keV:

| Element | Henke / NIST at 1 keV |
|---|---|
| Be, B, C, N, O, Al, Ti, Cr, Cu | within 1.5 % of 1 |
| Si | 1.02 |
| Ni, Mo, W | 1.05–1.07 |
| Au | 1.16 |
| H | 0.94 (NIST includes Compton) |

Every path that takes a caller's energy checks it first with `check_energy_kev`:

- **LIGA `energy_range_kev`:** `shadow_image`, `expose_volumetric` and the 1D Fresnel tools reject a window outside the data; `expose_depth` truncates it to the data range with a warning.
- **`diamond::xray_transmission`:** returns a `Result`.
- **The infallible accessors** (`mu_over_rho`, `mu_per_um`, …) clamp to the end values, as an internal guard only.

### Compounds

Compounds follow the mixture rule by mass fraction; the fractions must sum to 1 within 1 %:

```math
\begin{aligned}
\left(\frac{\mu}{\rho}\right)_{\!\mathrm{comp}} &= \sum_i w_i \left(\frac{\mu}{\rho}\right)_{\!i}, \qquad \left(\frac{\mu_{en}}{\rho}\right)_{\!\mathrm{comp}} \approx \sum_i w_i \left(\frac{\mu_{en}}{\rho}\right)_{\!i}, \\[.7em]
\mu\,[1/\mu\mathrm{m}] &= \frac{(\mu/\rho)\,\rho}{10^4}
\end{aligned}
```

| Constructor | Composition | Density (g/cm³) |
|---|---|---|
| `pmma()` | C₅H₈O₂ | 1.19 |
| `su8()` | C₂₂H₂₂O₄, **approximate** | 1.19 |
| `kapton()` | C₂₂H₁₀N₂O₅ | 1.42 |
| `diamond()` | C | 3.515 |
| `gold(ρ)`, `beryllium(ρ)`, `titanium(ρ)`, `silicon(ρ)`, `aluminum(ρ)`, `nickel(ρ)`, `copper(ρ)`, `tungsten(ρ)` | the element | you pass it |
| `from_formula(name, "Si3N4", 3.44)` | any formula of the elements above | you pass it |

The front ends take a compound as text and parse it with `Compound::from_spec`: `"Be"`, `"Kapton"`, `"Au@17.5"` or `"C22H10N2O5@1.42"`.

The mixture rule reproduces NIST's own PMMA compound table to its printed precision (`test_pmma_matches_nist_compound_table`). The LIGA dose uses μ_en, not μ: for PMMA the ratio μ_en/μ is 0.94 at 8 keV, 0.76 at 15 keV and 0.58 at 20 keV.

## Multilayer mirrors

**✅ Implemented** — [multilayer.rs](../crates/highuvlith-core/src/materials/multilayer.rs), periodic Bragg reflectors at any wavelength and angle.

The Parratt recursion with Névot–Croce interface roughness [4, 5] runs for s and p separately, with the angle taken from the surface normal and wavelength-dependent Henke constants for every layer. The two figures at the top of this page animate the mechanism and draw the computed curves.

```math
\begin{aligned}
q_j &= \sqrt{n_j^2 - \sin^2\theta_0}, &\qquad \eta_j &= q_j\ (s)\ \text{or}\ n_j^2/q_j\ (p),\\[.7em]
\tilde r_{jk} &= \frac{\eta_j-\eta_k}{\eta_j+\eta_k}\,e^{-2k_0^2 q_j q_k\sigma^2}, &\qquad R_{j-1} &= \frac{\tilde r_{j-1,j} + R_j e^{2ik_0q_jd_j}}{1 + \tilde r_{j-1,j}R_je^{2ik_0q_jd_j}} .
\end{aligned}
```

Without roughness the recursion equals the independent characteristic-matrix solution of the [thin-film stack](processes/thin-film.md) to ~10⁻¹². Against the CXRO multilayer calculator (`multi2.html`, 2026-09-30) reflectance agrees to better than 3 × 10⁻³ across wavelength and angle scans, with and without roughness. The amplitude phase is the complex conjugate of CXRO's, which uses the opposite sign convention (`test_s_phase_is_conjugate_of_cxro`).

### Computed mirrors

Ideal interfaces, CXRO bulk densities, normal incidence; the first material fills 0.4 of the period in every row.

| Mirror | Peak | Where and how wide |
|---|---|---|
| Mo/Si, 40 periods of 6.9 nm on SiO₂ | **73.0 %** | at 13.48 nm, FWHM 0.63 nm (4.7 %); CXRO also gives 73.0 % |
| with a 2 nm Ru cap | 74.2 % | at 13.48 nm |
| with 0.3 nm roughness | 71.9 % | |
| La/B₄C, 100 periods of 3.372 nm | 57.5 % | tuned to 6.7 nm |
| La/B₄C, 200 periods of 3.370 nm | **68.9 %** | tuned to 6.7 nm, FWHM 0.061 nm (0.9 %) |
| with 0.3 nm roughness | 63.9 % | |
| La/B₄C, 300 periods | 69.6 % | tuned to 6.7 nm |
| La/B, 200 periods of 3.329 nm | **80.3 %** | tuned to 6.65 nm, FWHM 0.067 nm (1.0 %); 2 % at 6.5 nm, above the boron K edge in energy |
| La/B, 200 periods | 75.3 % | tuned to 6.7 nm |

*La/B is pure boron at 2.34 g/cm³.*

The Mo/Si mirror at 13.5 nm loses reflectance with the angle of incidence, measured from the normal, p faster than s. Its symmetric angular acceptance is ≈ 22° for s.

| Angle | 0° | 5° | 10° | 15° | 20° |
|---|---|---|---|---|---|
| s | 72.9 % | 72.2 % | 53.2 % | 15.8 % | 4.2 % |
| p | 72.9 % | 71.5 % | 44.0 % | 10.2 % | 1.5 % |

**Explore it:** in the playground's [EUV mirror explorer](playground/euv-mirrors.md?calc=multilayer&scenario=ten),
vary the number of bilayers, the roughness and the tilt, and see what a train of mirrors passes. It
is a browser teaching toy that uses this module's Mo/Si constants and is checked against it on its
page.

### Ideal versus measured

**These are ideal sharp-interface values at bulk densities; real mirrors fall below them, La/B₄C far more than Mo/Si.** Add `with_roughness(σ)` or explicit interlayers to approach real mirrors.

| Quantity | Mo/Si at 13.5 nm | La/B at 6.65 nm |
|---|---|---|
| This module, ideal | 73.0 % for 40 bilayers | 80.3 %; La/B₄C 68.9 % at 6.7 nm |
| Measured | ~70 % ("~70 percent reflective" with over 100 layers, ~50 bilayers [11]); records rose from 67.5 % (1998) to 70.15 % (2007) | 64.1 % at 6.65 nm [14]; La/B₄C/C and LaN/B variants 57–61 % |
| Bandwidth, ideal | 0.63 nm | 0.067 nm |
| Bandwidth, measured | ≈ 0.55 nm (~4 %) | ≈ 0.06 nm (~0.9 %) |
| Why they differ | interdiffusion and roughness at the interfaces, oxidized caps | interdiffusion and roughness at the ~0.3–0.5 nm scale matter far more for a 3.4 nm period |

*Published ideal estimates for La/B are ~70–80 %, depending on the optical constants. The first Mo/Si reduction imaging, at 14 nm, used ~40 % mirrors [10].*

- **Why 6.63–6.65 nm.** Model and measurements share this working point, just longward of the boron K edge (188 eV = 6.595 nm [12], [13]). There boron's δ turns negative (anomalous dispersion) and its absorption is ~25× lower than just above the edge.
- **Why La/B₄C is lower and far narrower than Mo/Si.** At 6.7 nm the index contrast per interface is ~5× smaller (|Δn| ≈ 0.015 vs 0.075), so hundreds of periods are needed. Absorption (La β = 0.0014) then caps the saturated reflectance, and the many periods make the bandwidth ~5× narrower in relative terms.

### The mirror in code

<!-- huv-table: stack -->

| Call | What it gives |
|---|---|
| `mo_si`, `la_b4c`, `la_b` `(periods, period_nm, gamma)` | the three ready-made pairs |
| `periodic(top, bottom, n, substrate)` | any two layers, repeated n times |
| `.with_capping(material, t)` | one more layer on top |
| `.with_roughness(σ)` | the RMS roughness of every interface |
| `.amplitude(λ, θ, pol)`, `.reflectance(λ, θ, pol)` | complex amplitude, reflectance |
| `.pupil_response(λ, θ)` | s and p amplitudes, unpolarized reflectance, phases |
| `.peak`, `.bandwidth_fwhm_nm` | the peak in a wavelength window, and its width |
| `.angular_acceptance_fwhm_deg` | the full width in angle |
| `.to_film_stack(λ)` | the equivalent film stack at one wavelength |
| `tune_period_nm(build, target, θ, pol, d0)` | the period that puts the peak at a target wavelength |

The opt-in [multilayer pupil](optics.md#multilayer-pupil) 🔶 of the Schwarzschild and EUV projection optics evaluates this response at each pupil ray's incidence angle on each mirror, from user-supplied angle maps. It multiplies the amplitudes (apodization) and adds the phases (wavefront) of the mirrors in sequence, with one coating and one s/p basis for all mirrors, polarization-averaged even in vector mode.

## Diamond substrate module

**✅ Implemented** — [diamond.rs](../crates/highuvlith-core/src/materials/diamond.rs); the film-stack presets are 🔶 Simplified.

Diamond can be a substrate, a membrane or an X-ray window:

- **Index:** `diamond_sellmeier()` (Peter 1923; n ≈ 2.417 at 589 nm). `diamond_index(λ)` accepts 226.7 nm (the 5.47 eV bandgap cutoff) to 2000 nm. Shorter wavelengths return `WavelengthOutOfRange`, because diamond absorbs strongly above its gap and no absorbing-regime n + ik is carried.
- **Thermal:** `DiamondProperties` (2200 W/m·K, α = 1e-6/K, ρ = 3.515 g/cm³) with a simple max-dose-before-distortion estimate (`max_dose_mj_cm2`).
- **Film stacks:** `resist_on_diamond(t, λ, resist_n)` and `diamond_on_silicon(t, λ, silicon_n)` return `Result<FilmStack>`. The resist and Si indices are explicit arguments.
- **X-ray window:** `xray_transmission(thickness, E)` uses the NIST carbon μ/ρ of the attenuation module; 100 µm at 10 keV transmits 0.920. Outside 0.03 keV – 20 MeV it returns an error.

## How to add a material

- **Transparent crystal (dispersive):** add a `SellmeierCoefficients` constructor in [dispersion.rs](../crates/highuvlith-core/src/materials/dispersion.rs) with a literature citation, register it in `MaterialsDatabase::new()` via `sellmeier.insert(...)`, and add a test pinning n at a published wavelength (see `test_caf2_at_157nm`).
- **EUV or X-ray material:** there is nothing to transcribe. Use `henke::Material::new(formula, density)` or the database name `"henke:<formula>@<density>"`.
- **New element in the Henke tables:** download `https://henke.lbl.gov/optical_constants/sf/<el>.nff` into `materials/henke_data/` with LF line endings. Add a `spec!` row (symbol, Z, IUPAC atomic weight, file, FNV-1a hash) in [henke.rs](../crates/highuvlith-core/src/materials/henke.rs), record the SHA-256 on this page, and add a CXRO fixture.
- **Named EUV/BEUV entry:** add `(name, formula, density)` to the X-ray list in `MaterialsDatabase::new()` with a comment on the density's origin, and a CXRO fixture test.
- **LIGA attenuation element:** transcribe every row of the NIST `ElemTab/zNN.html` table into a `[[E keV, μ/ρ, μ_en/ρ]; N]` array in [attenuation.rs](../crates/highuvlith-core/src/materials/attenuation.rs). Add an `element_static!` line and the `ELEMENTS` entry, and pin a NIST value in a test. The element also needs a Henke table for the sub-keV branch.

## Usage

### Python

<!-- verify-example -->
```python
import highuvlith as huv
from highuvlith import api

# optical constants at the CXRO default density
delta, beta = api.xray_optical_constants("Mo", [13.0, 13.5, 14.0])
print(f"Mo at 13.5 nm: delta {delta[1]:.5f}, beta {beta[1]:.5f}")

# a capped mirror, and the period that puts a La/B4C peak at 6.7 nm
mirror = api.MultilayerMirror.mo_si(40, 6.9, 0.4).with_capping("Ru", 2.0)
lam, r = mirror.peak(13.0, 14.0)
print(f"Mo/Si + 2 nm Ru cap: peak {r:.3f} at {lam:.2f} nm")
d = api.tune_multilayer_period("la_b4c", 6.7, 200)
print(f"La/B4C period for 6.7 nm: {d:.3f} nm")

# "Si" is a VUV entry; at 13.5 nm the lookup falls back to Henke data
n_si = huv.refractive_index("Si", 13.5)
print(f"Si at 13.5 nm: n = {n_si.real:.6f} + {n_si.imag:.6f}i")
```

???+ success "Output"

    ```text
    Mo at 13.5 nm: delta 0.07620, beta 0.00644
    Mo/Si + 2 nm Ru cap: peak 0.742 at 13.48 nm
    La/B4C period for 6.7 nm: 3.370 nm
    Si at 13.5 nm: n = 0.999001 + 0.001826i
    ```

### CLI

```bash
# the built-in entries at a wavelength (the EUV ones below 41.3 nm)
highuvlith materials --wavelength 157
highuvlith materials --wavelength 13.5

# one entry; the second falls back to Henke data: n = 0.999001, k = 0.001826
highuvlith materials --wavelength 6.7 --name "henke:B4C@2.52"
highuvlith materials --wavelength 13.5 --name Si

# an error (exit 1): no Si data between 41.3 and 125 nm
highuvlith materials --wavelength 80 --name Si
```

The [CLI reference](cli.md) lists the `materials` flags; the `[deep] mode = "volumetric"`
run of [TOML configuration](configuration.md) takes its film stack from this database.

<details markdown="1">
<summary>Rust</summary>

```rust
use highuvlith_core::materials::{
    attenuation::Compound, database::MaterialsDatabase, henke,
    multilayer::MultilayerMirror,
};
use highuvlith_core::types::Polarization;

let db = MaterialsDatabase::new();
let n_mo = db.refractive_index("Mo_euv", 13.5)?;    // 0.92380 + 0.00644i
let n_b4c = henke::Material::new("B4C", 2.52)?.refractive_index(6.7)?;
let mu_en = Compound::pmma().mu_en_per_um(8.0);     // deposited energy, 1/um

let mirror = MultilayerMirror::mo_si(40, 6.9, 0.4)?;
let r = mirror.reflectance(13.5, 0.0, Polarization::TE)?;
```

</details>

## Limits

- Henke constants are isolated-atom values: no chemical shifts or solid-state near-edge structure (XANES/EXAFS) except where CXRO replaced an element's table with measured data; results are only as good as the density supplied.
- The VUV tables are two-to-four-point approximate transcriptions; the resist entries at every wavelength are representative stand-ins, never measured resist data.
- The Sellmeier fits are extrapolated below ~230 nm (CaF₂: 1.5570 at 157.63 nm against ~1.559 measured); diamond carries no absorbing-regime n + ik below its 226.7 nm gap.
- Multilayers are abrupt layers at bulk densities with one roughness for every interface: no interdiffusion layers (add MoSi₂-like layers explicitly), no thickness errors, no oxidized cap, scalar plane waves per polarization.
- Attenuation data stop at 20 MeV and 30 eV; the Henke and NIST sets join imperfectly at 1 keV (up to 1.16 for Au).
- `FilmStack::default()` is a fixed 157 nm stack; the 15 nm/pm chromatic-defocus constant in `ProjectionOptics` is not derived from the Sellmeier dispersion at runtime.

<details markdown="1">
<summary>Validation — 75 named Rust tests plus the Python and CLI suites</summary>

- [henke.rs](../crates/highuvlith-core/src/materials/henke.rs): `test_matches_cxro_calculator` (24 CXRO δ/β fixtures at 13.5 and 6.7 nm), `test_matches_cxro_scan_between_nodes`, `test_au_hard_xray_fixture` (Au at 8 keV), `test_delta_beta_fixture_by_hand`, `test_number_density_fixture`, `test_embedded_tables_unmodified`, `test_tables_parse_sorted_and_cover_range`, `test_interpolation_exact_at_nodes_and_log_log_between`, `test_high_energy_f1_approaches_z`, `test_delta_scales_with_density_and_lambda_squared_far_from_edges`, `test_mass_fraction_route_matches_formula_route`, `test_attenuation_length_and_photoabsorption`, `test_formula_parsing`, `test_out_of_range_rejected` (typed `WavelengthOutOfRange`, exact range end points).
- [attenuation.rs](../crates/highuvlith-core/src/materials/attenuation.rs): `test_nist_nodes_reproduced_exactly`, `test_nist_fixture_values`, `test_pmma_matches_nist_compound_table`, `test_edges_resolved`, `test_log_log_between_nodes`, `test_mu_en_never_exceeds_mu`, `test_compton_dominates_hydrogen_but_not_gold`, `test_henke_branch_below_1kev`, `test_clamp_outside_range`, `test_element_anchors`, `test_pmma_anchor_8kev`, `test_pmma_anchor_3kev`, `test_mixture_rule_sum_validation`, `test_from_formula_matches_pmma_preset`, `test_from_spec_presets_and_formulas`, `test_mu_per_um_units`.
- [multilayer.rs](../crates/highuvlith-core/src/materials/multilayer.rs): `test_parratt_matches_characteristic_matrix`, `test_mo_si_matches_cxro_wavelength_scan`, `test_mo_si_roughness_matches_cxro`, `test_mo_si_matches_cxro_angle_scans`, `test_s_phase_is_conjugate_of_cxro`, `test_la_b4c_matches_cxro`, `test_bare_substrate_is_fresnel`, `test_peak_follows_refraction_corrected_bragg_law`, `test_reflectance_saturates_with_periods`, `test_polarization_and_angular_behaviour`, `test_bandwidth_and_angular_acceptance_are_sensible`, `test_ru_capping_and_period_tuning`, `test_invalid_inputs`.
- [database.rs](../crates/highuvlith-core/src/materials/database.rs): `test_vuv_names_fall_back_to_henke_in_euv` (Si/Cr/SiO₂ at 13.5 nm vs CXRO), `test_out_of_range_errors_name_the_alternative`, `test_table_edge_hold`, `test_sellmeier_ranges`, `test_resist_on_silicon_stack`, `test_euv_entries_match_cxro`, `test_euv_entries_are_dispersive_and_bounded`, `test_henke_prefix_lookup`, `test_caf2_lookup`, `test_cr_lookup`, `test_unknown_material`, `test_interpolation`, `test_euv_mo_si_multilayer_pair`, `test_euv_resist_absorption_ordering`, `test_beuv_boron_transparency`.
- [dispersion.rs](../crates/highuvlith-core/src/materials/dispersion.rs): `test_caf2_at_157nm`, `test_caf2_at_visible`, `test_dispersion_negative`, `test_caf2_dispersion_steeper_at_vuv`, `test_mgf2_reasonable_index`, `test_sellmeier_resonance_error`.
- [diamond.rs](../crates/highuvlith-core/src/materials/diamond.rs): `test_diamond_refractive_index`, `test_diamond_uv_cutoff`, `test_diamond_thermal_capacity`, `test_xray_transmission_nist_fixture`, `test_xray_transmission_high_energy`, `test_xray_transmission_low_energy`, `test_resist_on_diamond_stack`, `test_diamond_index_range`.
- Python: `tests/python/test_liga.py::test_xray_optical_constants_match_cxro`, `test_mo_si_multilayer_matches_cxro`, `test_la_b4c_period_tuning`; `tests/python/test_materials_range.py` (Henke fallback vs CXRO, `ValueError` messages naming the alternative key, unchanged in-range values).
- CLI: `commands::deep::example_tests::test_every_example_config_validates` (every `examples/*.toml` parses with strict keys and validates for its subcommand), `test_volumetric_default_stack_is_wavelength_checked`. LIGA: `deep_xray::tests::test_energy_window_outside_data_range`.

</details>

<details markdown="1">
<summary>Change history</summary>

- **2026-10-01 — range policy.** Before it the VUV tables clamped silently at their ends and the Sellmeier fits were evaluated at any wavelength: `refractive_index("Si", 13.5)` returned the 126 nm value 0.55 + 1.75i (the correct EUV value is 0.99900 + 0.00183i) and `"CaF2"` at 13.5 nm returned 0.973. Every entry now has an accepted range ("Silent material extrapolation" in the [capability matrix](capability-matrix.md#audit-log) audit log). The CLI `deep` volumetric mode used to reuse the 157 nm constants at EUV wavelengths; it now takes `resist_on_silicon_stack` at the run's wavelength or stops with the error.
- **2026-10-01 — diamond.** Until then the presets substituted a fixed n = 2.7, k = 0 below the gap, and `resist_on_diamond` / `diamond_on_silicon` hard-coded the 157 nm VUV resist (1.65 + 0.015i) and Si (0.88 + 2.10i) values, which do not apply anywhere in diamond's transparent range; `diamond::xray_transmission` now returns `Result`.
- **2026-09-30 — attenuation (behaviour change for every LIGA result).** The previous hand-transcribed 17-node table had **Au ~1.9× too transparent at 4–20 keV** (111 instead of 207 cm²/g at 8 keV) and approximate sub-keV values; the LIGA module also took μ_en ≈ μ, which overstates the dose from hard photons in low-Z resists. Both are replaced by the verbatim NIST tables and the Henke branch below 1 keV.
- **2026-09-30 — EUV/BEUV entries.** The single-point EUV values were replaced by Henke-computed, dispersive entries; the table below records what changed (Ta, La and B₄C were off). The VUV tables were left unchanged by that pass.
- The CaF₂ Sellmeier coefficients were credited to Daimon & Masumura 2002 in earlier docs; they are Malitson's (1963).

<!-- huv-table: stack -->

| Entry | Until 2026-09-30 | Computed since |
|---|---|---|
| `Si_euv` | 0.99901 + 0.00182i | 0.99900 + 0.00183i |
| `Mo_euv` | 0.92380 + 0.00644i | 0.92380 + 0.00644i |
| `Ru_euv` | 0.886 + 0.017i | 0.88636 + 0.01707i |
| `Ta_euv` | 0.943 + 0.041i (was off) | 0.95669 + 0.03433i |
| `La_beuv` | 0.988 + 0.0027i (was off) | 0.98390 + 0.00136i |
| `B4C_beuv` | 0.9947 + 0.0004i (δ 5× too large) | 0.99897 + 0.00053i |
| `EUV_resist` | 0.976 + 0.0054i | 0.97569 + 0.00563i |
| `MOx_resist` | 0.935 + 0.021i | 0.97258 + 0.01551i |
| `BEUV_resist` | 0.994 + 0.002i | 0.99410 + 0.00061i |

</details>

## References

1. B. L. Henke, E. M. Gullikson & J. C. Davis, "X-ray interactions: photoabsorption, scattering, transmission, and reflection at E = 50–30,000 eV, Z = 1–92," *At. Data Nucl. Data Tables* **54**, 181 (1993) — the CXRO tables, [henke.lbl.gov](https://henke.lbl.gov/optical_constants/).
2. J. H. Hubbell & S. M. Seltzer, *X-Ray Mass Attenuation Coefficients* (NIST), [physics.nist.gov/PhysRefData/XrayMassCoef](https://physics.nist.gov/PhysRefData/XrayMassCoef/).
3. CXRO on-line calculators ("Index of Refraction", "Multilayer Reflectivity"), henke.lbl.gov/optical_constants — used only to generate independent test fixtures.
4. L. G. Parratt, "Surface studies of solids by total reflection of X-rays," *Phys. Rev.* **95**, 359 (1954).
5. L. Névot & P. Croce, "Caractérisation des surfaces par réflexion rasante de rayons X," *Rev. Phys. Appl.* **15**, 761 (1980).
6. I. H. Malitson, "A redetermination of some optical properties of calcium fluoride," *Appl. Opt.* **2**, 1103 (1963) — the CaF₂ Sellmeier coefficients; I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," *J. Opt. Soc. Am.* **55**, 1205 (1965) — the SiO₂ coefficients.
7. M. J. Dodge, "Refractive properties of magnesium fluoride," *Appl. Opt.* **23**, 1980 (1984).
8. H. H. Li, "Refractive index of alkali halides…," *J. Phys. Chem. Ref. Data* **5**, 329 (1976).
9. F. Peter, "Über Brechungsindizes und Absorptionskonstanten des Diamanten," *Z. Phys.* **15**, 358 (1923).
10. J. E. Bjorkholm et al., "Reduction imaging at 14 nm using multilayer-coated optics," *J. Vac. Sci. Technol. B* **8**(6), 1509 (1990), doi:10.1116/1.585106. Early multilayer X-ray mirror work: E. Spiller, *Appl. Phys. Lett.* **20**, 365 (1972), doi:10.1063/1.1654189; J. H. Underwood & T. W. Barbee, *Appl. Opt.* **20**, 3027 (1981), doi:10.1364/AO.20.003027; T. W. Barbee, S. Mrowka & M. C. Hettrick, *Appl. Opt.* **24**, 883 (1985), doi:10.1364/AO.24.000883 (Mo/Si measured at 16–23 nm, not 13.5 nm).
11. ASML, "Lenses and mirrors" (lithography principles) — EUV mirrors with over 100 layers, [asml.com](https://www.asml.com/en/technology/lithography-principles/lenses-and-mirrors).
12. *X-Ray Data Booklet*, Lawrence Berkeley National Laboratory, Table 1-1 (electron binding energies; B K = 188 eV), [xdb.lbl.gov](https://xdb.lbl.gov/Section1/Table_1-1.pdf).
13. *J. Micro/Nanolithogr. MEMS MOEMS* **11**(4), 040501, doi:10.1117/1.JMM.11.4.040501 — La/B reflectance peak at 6.63–6.65 nm.
14. *Opt. Lett.* **40**, 3778 (2015), doi:10.1364/OL.40.003778 — La/B multilayer, 64.1 % at 6.65 nm.

**Read next:** [Architecture](architecture.md) · related: [Thin film](processes/thin-film.md) · [LIGA deep X-ray](processes/liga-deep-xray.md) · [Optical systems](optics.md) · [CLI](cli.md) · [Beyond EUV](future/beyond-euv.md) · [The 157 nm detour](history/157nm-detour.md) · [matrix rows](capability-matrix.md#materials-and-film-optics)
