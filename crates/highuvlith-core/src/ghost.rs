//! Heralded electron–photon ghost lithography — THEORETICAL research module.
//!
//! A fast electron that crosses a thin membrane, or skims a photonic
//! structure, occasionally emits one photon. Energy and transverse momentum
//! are conserved in the act, so the two particles leave correlated three
//! ways: in **number** (one photon, one electron that lost its energy), in
//! **position** (the photon is born where the electron crossed) and in
//! **transverse momentum** (`k_e + k_γ` stays what the beam brought in).
//! In 2026 the position and momentum correlations were measured together in
//! a transmission electron microscope and found to be tighter than any
//! separable state allows — the pair is entangled \[1, 2\] — and the
//! correlations were used for *ghost imaging*: the photon passed a mask in
//! front of a detector without spatial resolution, and the image of the mask
//! appeared among the coincident electrons, which never met it \[1, 9\].
//!
//! This module asks what those pairs would do in an electron-beam writer,
//! where the detected photon (the *herald*) opens a gate for its partner
//! electron:
//!
//! - **Counted dose.** Admitting a quota of heralded electrons per address
//!   pixel replaces the Poisson statistics of an electron beam by the
//!   statistics of the herald channel (Fano factor `F`, 0 for a lossless
//!   one). Heralded electron sources for lithography were analysed by
//!   Koppell et al. \[4\] for an ungated, multi-pass exposure and named as an
//!   outlook by Haindl et al. \[10\]; the gated quota of this module is a
//!   different control law with the same figure of merit.
//! - **Ghost writing.** With the mask in the photon arm and the gate on the
//!   electron arm, the electrons print a demagnified image of a mask they
//!   never touch ([`WriterArchitecture::MaskBucket`]); with a
//!   position-resolving herald detector no mask is needed and every electron
//!   is both located and counted ([`WriterArchitecture::Addressed`]). **These
//!   two are this project's extrapolation of the imaging experiment: no
//!   published proposal to write with them was found, and nothing has been
//!   written this way.** The closest idea is an outlook of \[1\]: keeping only
//!   electrons whose photons pass a tailored spatial filter "could further
//!   allow the selective heralding of shaped electron states" (not offered
//!   for writing).
//! - **A scanned probe** from a single-mode heralded source \[3\] needs no
//!   spatial correlation at all ([`WriterArchitecture::ScannedProbe`]).
//!
//! The process does not use the projection-imaging engine: the image is the
//! incoherent ghost image of the design (below), and the "resist" is a
//! threshold on the blurred density of counted electrons.
//!
//! # Key equations
//!
//! ```text
//!   kinematics     γ = 1 + T/(m_e c²),  β = sqrt(1 − 1/γ²),  λ_e = hc / sqrt(T (T + 2 m_e c²)),  k_e = 2π/λ_e
//!   recoil         θ_max = k_γ·NA / k_e                           (0.78 µrad: 200 keV, 550 nm, NA 0.17)
//!   correlations   Δx_− = Δ(x_e − x_γ),   Δk_+ = Δ(k_e + k_γ)       (rms per transverse axis, emitter plane)
//!   witness        separable  ⇒  Δx_−²·Δk_+² ≥ 1        [5, 7];   measured ≤ 0.321 ± 0.027   [1]
//!                  Reid's EPR criterion: Δ(x_e|x_γ)·Δ(k_e|k_γ) < 1/2                         [6]
//!   floors         Δx_− ≥ 1/(2k_max + Δk_+),  k_max = 2π·NA/λ   (→ λ/(4π·NA) for Δk_+ ≪ k_max)
//!                  Δk_+ ≥ 1/R          (pairs born in a uniform disc of radius R: ΔX = R/2)
//!   reference arms Δx_− = 0.2185·λ/NA  (scalar-Airy reference: Gaussian with the Airy FWHM),   Δk_+ = k_e·α  (rms divergence α)
//!   modes          pure double Gaussian:  K = ½(u + 1/u) per axis,  u = Δx_−·Δk_+            [8]
//!   ghost image    G(x) = [ (T ⊛ g_σw)(x) + β ] / (1 + β)
//!                  σ_w = sqrt((Δx_−/D)² + σ_col²),   β = a·(μ_a + ρ)/q,   a = open fraction of T
//!                  (a scanned probe has β = 0: its stray electrons land on the address)
//!   gates          R_h = R_e·P·η_c·η_d·a,   R_g = R_h + R_dark,   p_c = erf(τ / (2√2·σ_t))
//!                  q = (R_h/R_g)·p_c·η_e,   μ_a = R_e·τ·f,   ρ = R_e·ε·f·(1 − R_g τ)/R_g
//!   counted dose   F = [ q(1 − q) + μ_a + ρ(1 + ρ) ] / (q + μ_a + ρ)      (all electrons of a quota of gates; Poisson = 1)
//!   broad beam     F_a = 1 − q²/(q + a·(μ_a + ρ))                          (a clear address pixel: the strays are a thinned, Poisson background)
//!   fixed time     1 − q²/(q + μ_a + ρ)                                    (formally 1 − κ_e·κ_γ of [4]; = F_a at a = 1; F = 1 − (q² − ρ²)/(q + μ_a + ρ))
//!   partition      F_region = 1 − s·(1 − F_total)                          (share s of a counted total)
//!   resist blur    R = 1 − (1 − F_px)·4π σ_b²·[ p₀(a_px / √(2(σ_b² + σ_w²))) / a_px ]²
//!                    → 1 − (1 − F_px)·σ_b² / (σ_b² + σ_w²)                 (address pixel a_px → 0)
//!                  F_px = F for a scanned probe, F_a for a broad beam
//!                  p₀(r) = 2Φ(r) − 1 − (2/r)(φ(0) − φ(r))
//!   shot noise     σ_edge = sqrt(σ_w² + σ_b²) / (2 σ_b sqrt(n̄)),   n̄ = 0.0624 nm⁻² per µC/cm²
//!   deposition     R_E = (CV² + R) / (CV² + 1)                             (CV² of the energy one primary deposits)
//!   write time     t = n̄·A / (R_g·(q + a·(μ_a + ρ)))                      (a → 1 for a scanned probe)
//!                  addressed: × E[max of M Gamma(N)]/N  (N gates per clear pixel, M open pixels per field)
//! ```
//!
//! Under a broad beam (`mask_bucket`, `addressed`) a gate puts its partner
//! on the pattern and spreads its `μ_a + ρ` stray electrons over the whole
//! field, of which the open fraction `a` lands on the exposed resist: a
//! clear address pixel with a quota of `g` gates receives a binomial number
//! of partners (mean `g·q`, variance `g·q(1 − q)`) and a Poisson-thinned
//! share of the field's strays (mean and variance `g·a·(μ_a + ρ)`, up to a
//! relative correction of order one over the number of pixels), hence
//! `F_a`, the background `β` and the write time. A scanned probe keeps every
//! electron of a gate on its address: `F` and `q + μ_a + ρ`.
//!
//! `R_e = I/e` is the electron rate, `P` the pair probability, `η_c`, `η_d`
//! the photon collection and detection efficiencies, `τ` the gate window,
//! `σ_t` the timing jitter, `η_e` the partner transmission, `f` the share of
//! unheralded electrons that pass the energy filter and reach the resist
//! (so it carries no `η_e`), `ε` the blanker leakage, `D` the electron
//! demagnification, `σ_b` the resist blur.
//!
//! # Model status
//!
//! 🧪 Theoretical — a research projection, not an engineering prediction.
//!
//! What rests on measurements: the pair source of \[1\] is stored as
//! reported ([`PairSource::tu_wien_2026`]: 200 keV, about 10 pA, 50 nm
//! silicon membrane, 550 ± 20 nm, NA 0.17, `Δx_− ≤ 1.164 µm`,
//! `Δk_+ ≤ 0.487 µm⁻¹`), and with [`HeraldChannel::tu_wien_2026`] the budget
//! returns the reported rates (about 7 coincidences per second behind the
//! grating; 2.2 false coincidences per second against 2.5–3.5 observed). The
//! detected-photon probability, the partner efficiency and the filter
//! leakage of that preset are ratios derived here from the stated rates, not
//! numbers the article gives. The preprint of \[1\] reported
//! `Δx_−²·Δk_+² = 0.502 ± 0.047`; this module uses the journal values.
//!
//! What is exact for the stated model (fixture- and Monte-Carlo-tested):
//! the kinematics, the witness arithmetic, the counting statistics (Fano
//! factor, partition, the noise spectrum after blur) and the ghost image of
//! a design under a Gaussian correlation. The Monte Carlo
//! ([`simulate_counted_exposure`]) bins electrons per address pixel, so for
//! a counted dose it represents the closed forms only where the address
//! blur spans at least one pixel and every clear pixel receives at least
//! [`MIN_GATES_PER_PIXEL`] gates; it refuses other inputs.
//!
//! What the counted results are: the dose-noise ratio `R` of a counted
//! against a Poisson exposure counts PRIMARY electrons, so it is a best case,
//! an upper bound on the benefit. Each primary deposits a random energy
//! (squared coefficient of variation `CV²`), and the deposited-energy noise
//! ratio is `(CV² + R)/(CV² + 1)` ([`energy_deposition_noise_ratio`]): 0.95
//! instead of 0.72 for `CV²` = 5, which a 200 keV electron crossing a resist
//! much thinner than its inelastic mean free path reaches easily. The
//! Poisson roughness is a floor (the shot noise of the primaries alone); the
//! Monte Carlo models primary-counting noise only.
//!
//! What is assumed:
//!
//! - **The writer does not exist.** Every `design_point` constructor is an
//!   assumption set: a gate of 100 ps on a 200 keV column driven by a
//!   single-photon detector, an energy filter that passes the partners, a
//!   demagnifying column behind the membrane. None of this has been built as
//!   a writer; the reported experiment post-selected coincidences in
//!   software and imaged, it did not gate and did not expose a resist.
//! - **Entanglement is not what writes.** A near-field ghost image needs
//!   only the position correlation, which classically correlated sources
//!   also give \[7\]; the witness certifies that position and momentum are
//!   correlated together, and the writer modelled here uses `Δx_−` alone.
//!   Far-field (momentum-plane) patterning and the freedom to image in any
//!   plane, which do need both correlations, are not modelled.
//! - Gaussian correlation, uniform illumination of the emitter, an
//!   incoherent image, a periodic simulation field.
//! - The pair probability is an input. The single-interface
//!   transition-radiation yield in
//!   [`crate::source_models::physics::transition_radiation_yield`] is not an
//!   adequate estimate of the experiment: the collecting mirror of \[1, 9\]
//!   sits on the entrance side and does not collect a cone about the normal,
//!   and the detected 6.4e-7 photons per electron lie 6–12× above the
//!   single-face estimate for such a cone (a thin film's two faces radiate
//!   coherently). The design point's pair probability is scaled from the
//!   experiment, not from that formula.
//! - The scalar-Airy reference `0.2185·λ/NA` for `Δx_−` is a convention, not
//!   a limit: the Airy tails (about 16 % of the energy outside the first
//!   dark ring) and the radially polarized, on-axis-dark transition-radiation
//!   pattern are not modelled, and the membrane design point assumes
//!   aberration-free imaging at NA 0.58 over a 200 nm band, which the
//!   experiment avoided by stopping down to NA 0.17 and a 40 nm band. Its
//!   `Δx_−` = 207 nm is optimistic: at 1 µm the address blur is 5.1 nm and
//!   the dose-noise ratio 0.91 instead of 0.72.
//! - Each primary electron is one counted quantum whose energy lands in a
//!   Gaussian blur: no scattering in the resist or substrate (proximity
//!   effect), no secondary-electron or resist-chemistry statistics, no
//!   development. The Poisson edge statistics are the primary shot-noise
//!   floor; the counted ones are the best case (see above).
//! - Herald latency: the herald must be detected, located (addressed),
//!   checked against the quota and drive the blanker before its partner
//!   arrives; at β = 0.695 the electron covers 0.21 m per ns, so a 20–50 ns
//!   decision needs 4–10 m of flight path or an electron delay line. The
//!   addressed writer needs a position-resolving single-photon camera with
//!   about 20 ps timing at about 4e5 counts per second. Not modelled.
//! - Dark counts of a position-resolving camera that fall in closed pixels
//!   would be rejected too (`R_g = R_h + a·R_dark` for `addressed`); the
//!   budget counts every dark count, which at the design point (100 Hz
//!   against 2e5 heralds per second) changes nothing visible.
//! - Strict completion: an addressed field is done when its slowest open
//!   pixel has met its quota, each pixel's gates arriving as a Poisson
//!   process (Gamma waiting time, non-integer quotas interpolated), so its
//!   write time carries [`quota_fill_time_factor`]; a writer that tolerates a
//!   few unfilled gates would stop earlier.
//! - The edge-roughness closed form ([`shot_noise_edge_sigma_nm`]) assumes a
//!   full-contrast edge printed at its half-dose point, i.e. an image
//!   background `β ≪ 1` (below 5e-3 at the writer design points).
//! - Not modelled: scattering and energy loss in the emitter beyond
//!   `electron_transmission`, Coulomb interactions, blanker dynamics,
//!   detector dead time and afterpulsing, multi-photon events, the
//!   position resolution of a herald camera beyond the address blur, field
//!   stitching and stage motion, the leakage through the closed blanker
//!   during the extra wait for the slowest pixel (negligible at the design
//!   point, about 2e-4 of the exposed electrons), and the ungated multi-pass
//!   exposure of \[4\] beyond its figure of merit.
//!
//! # References
//!
//! 1. A. Preimesberger, S. Bogdanov, I. C. Bicket, P. Rembold, P. Haslinger,
//!    "Experimental demonstration of electron–photon entanglement," Nature
//!    Physics (2026), doi:10.1038/s41567-026-03506-x (published online
//!    9 December 2026; preprint "Experimental verification of electron-photon
//!    entanglement," arXiv:2504.13163 (2025)).
//! 2. J.-W. Henke, H. Jeng, M. Sivis, C. Ropers, "Observation of quantum
//!    entanglement between free electrons and photons," Nature Physics
//!    (2026), doi:10.1038/s41567-026-03508-9 (path–polarization entanglement
//!    at 80 keV; not modelled here).
//! 3. A. Feist et al., "Cavity-mediated electron-photon pairs," Science 377,
//!    777–780 (2022), doi:10.1126/science.abo5037.
//! 4. S. A. Koppell, J. W. Simonaitis, M. A. R. Krielaart, W. P. Putnam,
//!    K. K. Berggren, P. D. Keathley, "Analysis and applications of a
//!    heralded electron source," New J. Phys. 27, 023012 (2025),
//!    doi:10.1088/1367-2630/ada8d0.
//! 5. S. Mancini, V. Giovannetti, D. Vitali, P. Tombesi, "Entangling
//!    macroscopic oscillators exploiting radiation pressure," Phys. Rev.
//!    Lett. 88, 120401 (2002), doi:10.1103/PhysRevLett.88.120401.
//! 6. M. D. Reid et al., "Colloquium: The Einstein-Podolsky-Rosen paradox:
//!    From concepts to applications," Rev. Mod. Phys. 81, 1727–1751 (2009),
//!    doi:10.1103/RevModPhys.81.1727.
//! 7. R. S. Bennink, S. J. Bentley, R. W. Boyd, J. C. Howell, "Quantum and
//!    classical coincidence imaging," Phys. Rev. Lett. 92, 033601 (2004),
//!    doi:10.1103/PhysRevLett.92.033601.
//! 8. J. Schneeloch, J. C. Howell, "Introduction to the transverse spatial
//!    correlations in spontaneous parametric down-conversion through the
//!    biphoton birth zone," J. Opt. 18, 053501 (2016),
//!    doi:10.1088/2040-8978/18/5/053501.
//! 9. S. Bogdanov et al., "Ghost imaging with free electron-photon pairs,"
//!    Phys. Rev. Research 8, 033120 (2026), doi:10.1103/hqdr-795h.
//! 10. R. Haindl et al., "Coulomb-correlated electron number states in a
//!     transmission electron microscope beam," Nature Physics 19, 1410–1417
//!     (2023), doi:10.1038/s41567-023-02067-7.

use ndarray::Array2;
use rand::prelude::*;
use rand_distr::{Binomial, Gamma, Poisson, StandardNormal};
use serde::{Deserialize, Serialize};

use crate::error::{LithographyError, Result};
use crate::mask::Mask;
use crate::source::DerivedQuantity;
use crate::source_models::physics::{electron_wavelength_nm, ELECTRON_CHARGE_C, HC_EV_NM};
use crate::source_models::smith_purcell::electron_gamma_beta;
use crate::types::{Grid2D, GridConfig};

// ============================================================================
// Constants
// ============================================================================

/// Primary electrons per nm² in an areal dose of 1 µC/cm²:
/// `1e-6 C / e / 1e14 nm²` = 0.0624.
pub const ELECTRONS_PER_NM2_PER_UC_CM2: f64 = 1e-20 / ELECTRON_CHARGE_C;

/// Separability bound of the variance product `Δ²(x_e − x_γ)·Δ²(k_e + k_γ)`
/// (Mancini–Giovannetti–Vitali–Tombesi): every separable state has a
/// product of at least 1 (with `[x, k] = i`); a smaller value certifies
/// entanglement.
pub const SEPARABLE_VARIANCE_PRODUCT: f64 = 1.0;

/// Reid's EPR-steering bound on the product of the inferred uncertainties
/// `Δ(x_e | x_γ)·Δ(k_e | k_γ)`: local-hidden-state models give at least 1/2.
pub const STEERING_UNCERTAINTY_PRODUCT: f64 = 0.5;

/// Full width at half maximum of the Airy intensity pattern in units of
/// `λ/NA` (`2 J₁(v)/v = 1/√2` at `v = 1.61634`, FWHM = `v/π`).
pub const AIRY_FWHM_FACTOR: f64 = 0.514_496_984_981;

/// Area of a 300 mm wafer in cm² (`π·15²`), for the write-time comparison.
pub const WAFER_300MM_AREA_CM2: f64 = 706.858_347_057_703_5;

/// Largest number of electrons one Monte Carlo realization may place; a
/// larger request is an error (use a coarser grid or a lower dose).
pub const MAX_ELECTRONS_PER_REALIZATION: f64 = 5e7;

/// Largest number of gates one counted Monte Carlo realization may open (a
/// tiny delivery probability needs many gates per electron); a larger
/// request is an error. The partners of a pixel are drawn as one binomial
/// number, so the run time does not grow with the gates; the cap keeps the
/// error-diffused integer quotas exact in `f64`.
pub const MAX_GATES_PER_REALIZATION: f64 = 1e11;

/// Fewest gates per exposed address pixel (on average; the least open
/// exposed pixel of the design sets the limit) for which the counted Monte
/// Carlo is accepted. Far below it the integer quotas (error-diffused along
/// each row) add noise of their own. Measured on a clear field with lossless
/// gates and the address blur equal to the pixel (the worst case allowed):
/// the sampled noise ratio matches the exact pixel-binned value within the
/// sampling error from 0.5 to 8.5 gates per pixel, and exceeds it below
/// that, increasingly so below 0.2 gates per pixel (measured with this guard
/// disabled when the threshold was chosen; not a repository test). Against the closed form
/// that leaves the lattice gap of [`simulate_counted_exposure`]: measured
/// 4.2–7.1 % above it for a resist blur of three pixels (lattice 5.1 %) and
/// 3.5–4.3 % below it for one pixel (lattice 3.9 %)
/// (`test_counted_sampler_at_the_gate_threshold`).
pub const MIN_GATES_PER_PIXEL: f64 = 0.5;

/// Largest blur, in pixels, of an address or resist kernel (whose
/// half-width is capped at 6 × this + 1); a wider blur is an error (use a
/// coarser grid).
pub const MAX_BLUR_PIXELS: f64 = 1e4;

/// `2·√(2 ln 2)`: FWHM of a Gaussian in units of its standard deviation.
const GAUSSIAN_FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949;

// ============================================================================
// Small numerical helpers
// ============================================================================

fn invalid(name: &'static str, value: f64, reason: &'static str) -> LithographyError {
    LithographyError::InvalidParameter {
        name,
        value,
        reason,
    }
}

fn check_positive(name: &'static str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(name, value, "must be positive and finite"))
    }
}

fn check_non_negative(name: &'static str, value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(invalid(name, value, "must be non-negative and finite"))
    }
}

fn check_fraction(name: &'static str, value: f64) -> Result<()> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(invalid(name, value, "must be in [0, 1]"))
    }
}

fn check_probability(name: &'static str, value: f64) -> Result<()> {
    if value > 0.0 && value <= 1.0 {
        Ok(())
    } else {
        Err(invalid(name, value, "must be in (0, 1]"))
    }
}

/// Error function. Uses the all-positive series
/// `erf(x) = (2/√π) e^{−x²} Σ_n 2ⁿ x^{2n+1} / (1·3·…·(2n+1))`, which has no
/// cancellation; `|x| ≥ 6` returns ±1 (the difference is below 2e-17).
fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let a = x.abs();
    if a >= 6.0 {
        return x.signum();
    }
    let mut term = a;
    let mut sum = a;
    let mut n = 0.0_f64;
    while term > sum * 1e-17 {
        n += 1.0;
        term *= 2.0 * a * a / (2.0 * n + 1.0);
        sum += term;
    }
    let value = 2.0 / std::f64::consts::PI.sqrt() * (-a * a).exp() * sum;
    value.min(1.0) * x.signum()
}

/// Standard normal distribution function `Φ(z)`.
fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// Standard normal density `φ(z)`.
fn normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// `ψ(z) = zΦ(z) + φ(z)`, the antiderivative of `Φ`.
fn normal_cdf_integral(z: f64) -> f64 {
    z * normal_cdf(z) + normal_pdf(z)
}

// ============================================================================
// Entanglement witness
// ============================================================================

/// Position–momentum correlation widths of an electron–photon pair and what
/// they certify.
///
/// `x_e`, `x_γ` are transverse positions in the emitter plane and `k_e`,
/// `k_γ` transverse wavenumbers; `Δx_− = Δ(x_e − x_γ)` and
/// `Δk_+ = Δ(k_e + k_γ)` are rms widths per transverse axis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EprWitness {
    /// `Δx_−` in nm.
    pub position_correlation_nm: f64,
    /// `Δk_+` in rad/µm.
    pub momentum_correlation_per_um: f64,
    /// `Δx_−·Δk_+` (dimensionless).
    pub uncertainty_product: f64,
    /// `Δx_−²·Δk_+²`; below [`SEPARABLE_VARIANCE_PRODUCT`] the pair is
    /// entangled.
    pub variance_product: f64,
    /// `variance_product < 1`.
    pub entangled: bool,
    /// `uncertainty_product < 1/2`: the correlation widths alone would also
    /// meet Reid's EPR-steering criterion (the correlation widths bound the
    /// inferred uncertainties from above, so `false` is not a refutation).
    pub steering: bool,
    /// Schmidt number per transverse axis of the PURE double-Gaussian state
    /// with this product, `½(u + 1/u)` with `u = Δx_−·Δk_+` (1 for
    /// `u ≥ 1`); with the same widths along both transverse axes the
    /// two-axis number is its square. A measured product belongs to a mixed
    /// state, whose mode count this does not determine.
    pub schmidt_number: f64,
}

/// Evaluate the entanglement witness for the given correlation widths.
pub fn epr_witness(
    position_correlation_nm: f64,
    momentum_correlation_per_um: f64,
) -> Result<EprWitness> {
    check_positive("position_correlation_nm", position_correlation_nm)?;
    check_positive("momentum_correlation_per_um", momentum_correlation_per_um)?;
    let u = position_correlation_nm * 1e-3 * momentum_correlation_per_um;
    Ok(EprWitness {
        position_correlation_nm,
        momentum_correlation_per_um,
        uncertainty_product: u,
        variance_product: u * u,
        entangled: u * u < SEPARABLE_VARIANCE_PRODUCT,
        steering: u < STEERING_UNCERTAINTY_PRODUCT,
        schmidt_number: if u < 1.0 { 0.5 * (u + 1.0 / u) } else { 1.0 },
    })
}

// ============================================================================
// Pair source
// ============================================================================

/// Transverse correlations of the pairs from an extended emitter (a membrane
/// crossed by a broad electron beam), all referred to the emitter plane.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpatialCorrelation {
    /// `Δx_−`: rms width of `x_e − x_γ` per axis, in nm (live: ghost-image
    /// blur, witness).
    pub position_correlation_nm: f64,
    /// `Δk_+`: rms width of `k_e + k_γ` per axis, in rad/µm (live: witness).
    pub momentum_correlation_per_um: f64,
    /// Radius of the uniformly illuminated disc on the emitter, in µm (live:
    /// field size, areal dose rate, the floor on `Δk_+`).
    pub illuminated_radius_um: f64,
    /// Numerical aperture of the photon collection optics (live: the floor
    /// on `Δx_−`, the recoil angle).
    pub collection_na: f64,
}

/// A source of correlated electron–photon pairs: a free-electron beam and an
/// emitter that converts a fraction of the electrons into pairs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PairSource {
    /// Electron kinetic energy in keV (live: kinematics).
    pub electron_energy_kev: f64,
    /// Beam current at the emitter in pA (live: every rate).
    pub beam_current_pa: f64,
    /// Centre wavelength of the collected photons in nm (live: recoil,
    /// photon energy, the floor on `Δx_−`).
    pub photon_wavelength_nm: f64,
    /// Photons delivered into the collection optics per incident electron
    /// (live: pair rate). Detector and optics losses belong to
    /// [`HeraldChannel`].
    pub pair_probability: f64,
    /// Transverse correlations; `None` for a single-guided-mode emitter (a
    /// photonic-chip resonator), which heralds but carries no image.
    pub spatial: Option<SpatialCorrelation>,
}

impl PairSource {
    /// A membrane emitter with the scalar-Airy reference correlations.
    ///
    /// The position correlation is the Gaussian with the Airy pattern's
    /// FWHM, `Δx_− = 0.2185·λ/NA` ([`diffraction_limited_correlation_nm`]: a
    /// convention for aberration-free collection optics, not a limit; the
    /// Airy tails and the radially polarized transition-radiation pattern are
    /// not modelled), and the momentum correlation is
    /// the transverse-wavenumber spread of the incident beam,
    /// `Δk_+ = k_e·α` for an rms divergence `α` per axis
    /// (`divergence_urad`). Errors if the divergence is below the
    /// diffraction limit of the illuminated disc (`α < λ_e/(2π R)`).
    pub fn membrane(
        electron_energy_kev: f64,
        beam_current_pa: f64,
        photon_wavelength_nm: f64,
        collection_na: f64,
        divergence_urad: f64,
        illuminated_radius_um: f64,
        pair_probability: f64,
    ) -> Result<Self> {
        check_positive("electron_energy_kev", electron_energy_kev)?;
        check_positive("photon_wavelength_nm", photon_wavelength_nm)?;
        check_probability("collection_na", collection_na)?;
        check_positive("divergence_urad", divergence_urad)?;
        let wavenumber_per_um =
            2.0 * std::f64::consts::PI / electron_wavelength_nm(electron_energy_kev) * 1e3;
        let source = Self {
            electron_energy_kev,
            beam_current_pa,
            photon_wavelength_nm,
            pair_probability,
            spatial: Some(SpatialCorrelation {
                position_correlation_nm: diffraction_limited_correlation_nm(
                    photon_wavelength_nm,
                    collection_na,
                ),
                momentum_correlation_per_um: wavenumber_per_um * divergence_urad * 1e-6,
                illuminated_radius_um,
                collection_na,
            }),
        };
        source.validate()?;
        Ok(source)
    }

    /// A single-guided-mode emitter (an electron passing a photonic-chip
    /// resonator): number and time correlation only, no spatial correlation.
    pub fn guided_mode(
        electron_energy_kev: f64,
        beam_current_pa: f64,
        photon_wavelength_nm: f64,
        pair_probability: f64,
    ) -> Result<Self> {
        let source = Self {
            electron_energy_kev,
            beam_current_pa,
            photon_wavelength_nm,
            pair_probability,
            spatial: None,
        };
        source.validate()?;
        Ok(source)
    }

    /// The membrane source of the 2026 TU Wien experiment (Preimesberger et
    /// al., reference 1 of the module), as reported:
    /// 200 keV electrons, about 10 pA, in a parallel beam of about 23 µm
    /// diameter through a 50 nm silicon membrane; transition-radiation
    /// photons at 550 ± 20 nm collected within NA 0.17; measured correlation
    /// widths `Δx_− ≤ 1.164 µm` and `Δk_+ ≤ 0.487 µm⁻¹` (upper bounds from
    /// the fitted ghost-image point-spread widths), i.e.
    /// `Δx_−²·Δk_+² ≤ 0.321 ± 0.027`.
    ///
    /// `pair_probability` is here the probability of a DETECTED signal
    /// photon per incident electron without a mask, 6.4e-7. It is a ratio
    /// derived from the stated rates, not a number the article gives: the
    /// photon counter recorded about 20 counts/s above its dark counts
    /// "during the experiment", read here as behind the half-open grating,
    /// i.e. about 40 counts/s without it, at about 10 pA (6.2e7 electrons/s).
    /// Pair it with [`HeraldChannel::tu_wien_2026`], whose optical
    /// efficiencies are 1.
    pub fn tu_wien_2026() -> Self {
        Self {
            electron_energy_kev: 200.0,
            beam_current_pa: 10.0,
            photon_wavelength_nm: 550.0,
            pair_probability: 6.4e-7,
            spatial: Some(SpatialCorrelation {
                position_correlation_nm: 1164.0,
                momentum_correlation_per_um: 0.487,
                illuminated_radius_um: 11.5,
                collection_na: 0.17,
            }),
        }
    }

    /// An ASSUMED membrane source for a writer — a design point, not a
    /// machine: the same 200 keV column and 50 nm silicon membrane driven at
    /// 1 nA over a 200 µm disc with the experiment's 0.2 µrad divergence,
    /// its mirror used at its full NA 0.58 at the scalar-Airy reference
    /// (`Δx_−` = 207 nm, ASSUMING aberration-free imaging over a 200 nm band,
    /// which the experiment avoided by stopping down to NA 0.17 and filtering
    /// to 40 nm; its measured width is 1.65× its own scalar-Airy reference).
    /// This `Δx_−` is optimistic: at 1 µm the address blur would be 5.1 nm
    /// and the dose-noise ratio of the addressed writer 0.91 instead of 0.72.
    ///
    /// `pair_probability` = 7.1e-5 photons at the detector per electron
    /// scales the experiment's 6.4e-7 detected photons per electron
    /// ([`Self::tu_wien_2026`]): ÷ 0.45 for an ASSUMED detector quantum
    /// efficiency (a datasheet value for the photon counter it names; the
    /// article states none), × 10 for the full aperture (the stated flux loss
    /// of the NA 0.17 stop) and × 5 for the wider band (ASSUMING a flat
    /// spectrum) — ×111 in all; it is not derived from the transition-radiation
    /// formula.
    /// Optics losses are therefore inside this number; use a channel with
    /// `collection_efficiency = 1`.
    pub fn membrane_design_point() -> Self {
        Self::membrane(200.0, 1000.0, 550.0, 0.58, 0.2, 100.0, 7.1e-5)
            .expect("the design-point parameters are valid")
    }

    /// The photonic-chip pair source of Feist et al. (reference 3 of the
    /// module) as demonstrated: 120 keV electrons passing a Si₃N₄
    /// microresonator, 46 pA at the sample, photons near 1.55 µm in a single
    /// guided mode. `pair_probability` is the measured probability of a
    /// DETECTED photon per electron passing the structure, 4.6e-5 (the
    /// intrinsic generation probability was about 2.5 %); pair it with a
    /// channel whose optical efficiencies are 1. No spatial correlation:
    /// such a source heralds, it does not image.
    pub fn photonic_chip_2022() -> Self {
        Self {
            electron_energy_kev: 120.0,
            beam_current_pa: 46.0,
            photon_wavelength_nm: 1550.0,
            pair_probability: 4.6e-5,
            spatial: None,
        }
    }

    /// An ASSUMED photonic-chip source for a writer — a design point: the
    /// demonstrated intrinsic generation probability of about 2.5 % per
    /// electron (reference 3) at 1 nA. Fibre and detector losses belong to
    /// the channel ([`HeraldedWriter::chip_probe`] assumes 50 % collection
    /// against the about 0.2 % (4.6e-5 of 2.5 %) the experiment detected).
    pub fn photonic_chip_design_point() -> Self {
        Self {
            electron_energy_kev: 120.0,
            beam_current_pa: 1000.0,
            photon_wavelength_nm: 1550.0,
            pair_probability: 0.025,
            spatial: None,
        }
    }

    /// Validate the parameters, including the two uncertainty-relation
    /// floors on the correlation widths: `Δx_− ≥ 1/(2k_max + Δk_+)`
    /// ([`position_correlation_bound_nm`]) and `Δk_+ ≥ 1/R`.
    pub fn validate(&self) -> Result<()> {
        check_positive("electron_energy_kev", self.electron_energy_kev)?;
        check_positive("beam_current_pa", self.beam_current_pa)?;
        check_positive("photon_wavelength_nm", self.photon_wavelength_nm)?;
        check_probability("pair_probability", self.pair_probability)?;
        if let Some(s) = &self.spatial {
            check_positive("position_correlation_nm", s.position_correlation_nm)?;
            check_positive("momentum_correlation_per_um", s.momentum_correlation_per_um)?;
            check_positive("illuminated_radius_um", s.illuminated_radius_um)?;
            check_probability("collection_na", s.collection_na)?;
            // Relative coordinate: Δ(x_e − x_γ)·Δκ ≥ 1/2 with
            // Δκ ≤ k_max + Δk_+/2.
            let position_floor = position_correlation_bound_nm(
                self.photon_wavelength_nm,
                s.collection_na,
                s.momentum_correlation_per_um,
            );
            if s.position_correlation_nm < position_floor * (1.0 - 1e-12) {
                return Err(invalid(
                    "position_correlation_nm",
                    s.position_correlation_nm,
                    "tighter than the uncertainty relation allows for this collection NA and \
                     momentum correlation (floor 1/(4π·NA/λ + Δk_+))",
                ));
            }
            // Centre coordinate: ΔX·Δ(k_e + k_γ) ≥ 1/2 with ΔX = R/2.
            let momentum_floor = momentum_correlation_floor_per_um(s.illuminated_radius_um);
            if s.momentum_correlation_per_um < momentum_floor * (1.0 - 1e-12) {
                return Err(invalid(
                    "momentum_correlation_per_um",
                    s.momentum_correlation_per_um,
                    "tighter than the diffraction limit of the illuminated disc (floor 1/R)",
                ));
            }
        }
        Ok(())
    }

    /// Lorentz factor of the electrons.
    pub fn gamma(&self) -> f64 {
        electron_gamma_beta(self.electron_energy_kev).0
    }

    /// Electron speed in units of c.
    pub fn beta(&self) -> f64 {
        electron_gamma_beta(self.electron_energy_kev).1
    }

    /// Electron de Broglie wavelength in pm.
    pub fn electron_wavelength_pm(&self) -> f64 {
        electron_wavelength_nm(self.electron_energy_kev) * 1e3
    }

    /// Electron wavenumber `2π/λ_e` in rad/nm.
    pub fn electron_wavenumber_per_nm(&self) -> f64 {
        2.0 * std::f64::consts::PI / electron_wavelength_nm(self.electron_energy_kev)
    }

    /// Photon energy in eV.
    pub fn photon_energy_ev(&self) -> f64 {
        HC_EV_NM / self.photon_wavelength_nm
    }

    /// Electrons per second at the emitter, `I/e`.
    pub fn electron_rate_hz(&self) -> f64 {
        self.beam_current_pa * 1e-12 / ELECTRON_CHARGE_C
    }

    /// Pairs per second delivered into the collection optics.
    pub fn pair_rate_hz(&self) -> f64 {
        self.electron_rate_hz() * self.pair_probability
    }

    /// Largest deflection of an electron by the recoil of a collected photon,
    /// `k_γ·NA/k_e`, in µrad (`None` without collection optics data).
    pub fn recoil_angle_urad(&self) -> Option<f64> {
        self.spatial.as_ref().map(|s| {
            2.0 * std::f64::consts::PI / self.photon_wavelength_nm * s.collection_na
                / self.electron_wavenumber_per_nm()
                * 1e6
        })
    }

    /// rms beam divergence per axis that corresponds to the stored momentum
    /// correlation, `Δk_+/k_e`, in µrad.
    pub fn divergence_urad(&self) -> Option<f64> {
        self.spatial
            .as_ref()
            .map(|s| s.momentum_correlation_per_um * 1e-3 / self.electron_wavenumber_per_nm() * 1e6)
    }

    /// Entanglement witness of the stored correlation widths (`None` for a
    /// single-mode emitter).
    pub fn witness(&self) -> Option<EprWitness> {
        self.spatial.as_ref().and_then(|s| {
            epr_witness(s.position_correlation_nm, s.momentum_correlation_per_um).ok()
        })
    }
}

/// Scalar-Airy reference for the position correlation of a photon arm: the
/// standard deviation of the Gaussian with the Airy pattern's FWHM,
/// `0.5145·λ/NA / 2.3548 = 0.2185·λ/NA`, in nm. A convention, not a limit
/// (the name is historical): the Airy pattern has a divergent second moment
/// (about 16 % of its energy lies outside the first dark ring, a halo the
/// Gaussian omits), transition radiation is radially polarized and dark on
/// axis, and aberrations are ignored.
pub fn diffraction_limited_correlation_nm(photon_wavelength_nm: f64, collection_na: f64) -> f64 {
    AIRY_FWHM_FACTOR * photon_wavelength_nm / collection_na / GAUSSIAN_FWHM_PER_SIGMA
}

/// The `Δk_+ → 0` value of the uncertainty-relation floor on `Δx_−`,
/// `λ/(4π·NA)` in nm: [`position_correlation_bound_nm`] when the momentum
/// correlation is negligible against the collected wavenumber `2π·NA/λ`.
/// It is above the rigorous floor for any `Δk_+ > 0` (257 nm against 229 nm
/// for the TU Wien experiment), so [`PairSource::validate`] does not use it.
pub fn position_correlation_floor_nm(photon_wavelength_nm: f64, collection_na: f64) -> f64 {
    photon_wavelength_nm / (4.0 * std::f64::consts::PI * collection_na)
}

/// Rigorous uncertainty-relation floor on `Δx_−` (nm) for photons collected
/// within a numerical aperture: the relative momentum conjugate to
/// `x_e − x_γ` is `κ = (k_e − k_γ)/2 = K/2 − k_γ` with `K = k_e + k_γ`, so
/// `Δκ ≤ Δk_+/2 + k_max` with `k_max = 2π·NA/λ`, and `Δx_−·Δκ ≥ 1/2` gives
/// `Δx_− ≥ 1/(2·k_max + Δk_+)` (`momentum_correlation_per_um` in rad/µm).
/// 228.8 nm for the TU Wien experiment (550 nm, NA 0.17, Δk_+ = 0.487 µm⁻¹).
pub fn position_correlation_bound_nm(
    photon_wavelength_nm: f64,
    collection_na: f64,
    momentum_correlation_per_um: f64,
) -> f64 {
    1.0 / (4.0 * std::f64::consts::PI * collection_na / photon_wavelength_nm
        + momentum_correlation_per_um.max(0.0) * 1e-3)
}

/// Uncertainty-relation floor on `Δk_+` for pairs born in a uniformly
/// illuminated disc of radius `R`: the pair centre has `ΔX = R/2` per axis,
/// so `Δ(k_e + k_γ) ≥ 1/(2·ΔX) = 1/R` (rad/µm for `R` in µm).
pub fn momentum_correlation_floor_per_um(illuminated_radius_um: f64) -> f64 {
    1.0 / illuminated_radius_um
}

// ============================================================================
// Herald channel and its counting budget
// ============================================================================

/// The photon arm, the gate it drives and the electron path to the wafer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeraldChannel {
    /// Transmission of the photon optics from the emitter to the detector,
    /// the pattern mask excluded (live).
    pub collection_efficiency: f64,
    /// Detection efficiency of the herald detector (live).
    pub detector_efficiency: f64,
    /// Dark-count rate of the herald detector in Hz (live: false gates).
    pub dark_count_rate_hz: f64,
    /// Width of the gate that admits the partner electron, in ps (live:
    /// accidentals, capture probability).
    pub gate_window_ps: f64,
    /// rms jitter of the herald relative to its electron, in ps (live:
    /// capture probability).
    pub timing_jitter_ps: f64,
    /// Fraction of the beam that passes a closed gate (live: leakage).
    pub blanker_leakage: f64,
    /// Fraction of the electrons WITHOUT a detected herald that reach the
    /// resist while the gate is open: the tail of the unscattered beam that
    /// the energy filter passes, plus every electron that lost the photon
    /// energy without its photon being detected; 1 without a filter (live:
    /// accidentals, leakage).
    pub filter_leakage: f64,
    /// Probability that the partner electron of a detected photon, inside
    /// its gate, reaches the resist: scattering in the emitter, apertures
    /// and the energy filter (live).
    pub electron_transmission: f64,
}

impl HeraldChannel {
    /// The lossless limit: every pair is detected, gated and delivered, and
    /// nothing else reaches the wafer.
    pub fn ideal() -> Self {
        Self {
            collection_efficiency: 1.0,
            detector_efficiency: 1.0,
            dark_count_rate_hz: 0.0,
            gate_window_ps: 100.0,
            timing_jitter_ps: 0.0,
            blanker_leakage: 0.0,
            filter_leakage: 0.0,
            electron_transmission: 1.0,
        }
    }

    /// Validate the parameters.
    pub fn validate(&self) -> Result<()> {
        check_probability("collection_efficiency", self.collection_efficiency)?;
        check_probability("detector_efficiency", self.detector_efficiency)?;
        check_non_negative("dark_count_rate_hz", self.dark_count_rate_hz)?;
        check_positive("gate_window_ps", self.gate_window_ps)?;
        check_non_negative("timing_jitter_ps", self.timing_jitter_ps)?;
        check_fraction("blanker_leakage", self.blanker_leakage)?;
        check_fraction("filter_leakage", self.filter_leakage)?;
        check_probability("electron_transmission", self.electron_transmission)?;
        Ok(())
    }

    /// Probability that the partner electron arrives inside its gate: a
    /// gate of width `τ` centred on a Gaussian arrival-time error of rms
    /// `σ_t` captures `erf(τ / (2√2·σ_t))` (1 without jitter).
    pub fn capture_probability(&self) -> f64 {
        if self.timing_jitter_ps <= 0.0 {
            1.0
        } else {
            erf(self.gate_window_ps / (2.0 * std::f64::consts::SQRT_2 * self.timing_jitter_ps))
        }
    }

    /// Counting budget for a source and an acceptance (the share of the
    /// heralds that opens a gate: the pattern's open fraction).
    pub fn budget(&self, source: &PairSource, acceptance: f64) -> Result<HeraldingBudget> {
        source.validate()?;
        self.validate()?;
        check_probability("acceptance", acceptance)?;
        let electron_rate = source.electron_rate_hz();
        let pair_rate = source.pair_rate_hz();
        let herald_rate =
            pair_rate * self.collection_efficiency * self.detector_efficiency * acceptance;
        let gate_rate = herald_rate + self.dark_count_rate_hz;
        let gate_s = self.gate_window_ps * 1e-12;
        let gate_duty = gate_rate * gate_s;
        if gate_duty >= 1.0 {
            return Err(invalid(
                "gate_window_ps",
                self.gate_window_ps,
                "gates overlap (gate rate x window >= 1): lower the beam current or \
                 shorten the gate",
            ));
        }
        let capture = self.capture_probability();
        let gates = GateStatistics {
            delivery_probability: herald_rate / gate_rate * capture * self.electron_transmission,
            accidentals_per_gate: electron_rate * gate_s * self.filter_leakage,
            leakage_per_gate: electron_rate
                * self.blanker_leakage
                * self.filter_leakage
                * (1.0 - gate_duty)
                / gate_rate,
        };
        let signal_rate = gate_rate * gates.delivery_probability;
        let accidental_rate = gate_rate * gates.accidentals_per_gate;
        let leakage_rate = gate_rate * gates.leakage_per_gate;
        let delivered_rate = signal_rate + accidental_rate + leakage_rate;
        Ok(HeraldingBudget {
            acceptance,
            electron_rate_hz: electron_rate,
            pair_rate_hz: pair_rate,
            herald_rate_hz: herald_rate,
            gate_rate_hz: gate_rate,
            gate_duty,
            capture_probability: capture,
            gates,
            signal_rate_hz: signal_rate,
            accidental_rate_hz: accidental_rate,
            leakage_rate_hz: leakage_rate,
            delivered_rate_hz: delivered_rate,
            background_fraction: (accidental_rate + leakage_rate) / delivered_rate,
            coincidence_to_accidental: if accidental_rate + leakage_rate > 0.0 {
                signal_rate / (accidental_rate + leakage_rate)
            } else {
                f64::INFINITY
            },
            fano_factor: gates.fano_factor(),
            delivered_current_pa: delivered_rate * ELECTRON_CHARGE_C * 1e12,
        })
    }

    /// Beam current (pA) at which the accidentals inside the gates reach
    /// `1/target_ratio` of the delivered partners, `I = e·p_c·η_e /
    /// (ratio·τ·f)`; dark counts and blanker leakage are not included.
    /// Infinite with a perfect energy filter (`filter_leakage = 0`); NaN for
    /// a `target_ratio` that is not positive and finite.
    pub fn current_limit_pa(&self, target_ratio: f64) -> f64 {
        if !(target_ratio.is_finite() && target_ratio > 0.0) {
            return f64::NAN;
        }
        let denominator = target_ratio * self.gate_window_ps * 1e-12 * self.filter_leakage;
        if denominator.is_nan() || denominator <= 0.0 {
            return f64::INFINITY;
        }
        self.capture_probability() * self.electron_transmission / denominator
            * ELECTRON_CHARGE_C
            * 1e12
    }
}

impl HeraldChannel {
    /// The detection chain of the 2026 TU Wien experiment, with its
    /// coincidence post-selection read as a gate: a bucket detector with
    /// about 130 dark counts/s, a ±25 ns coincidence window, and no blanker
    /// (post-selection rejects every electron outside a window, so
    /// `blanker_leakage = 0`).
    ///
    /// `electron_transmission` = 0.35 is the number of coincidences per
    /// detected signal photon (about 7 s⁻¹ against about 20 s⁻¹ behind the
    /// grating), lumping the energy filter, the camera and the window. The
    /// article does not say whether the 7 s⁻¹ include the 2.5–3.5 s⁻¹ false
    /// coincidences; if they do, the ratio is about 0.2. The
    /// 1 eV energy slit was centred 0.55 eV above the photon energy, so it
    /// passed fewer than half of the partners. `filter_leakage` = 4.8e-3 is
    /// the share of the beam that reached the camera through that slit
    /// (about 3e5 of 6.2e7 electrons/s). Both are ratios derived here from
    /// the stated rates. The optical efficiencies are 1 because
    /// [`PairSource::tu_wien_2026`] already counts detected photons.
    pub fn tu_wien_2026() -> Self {
        Self {
            collection_efficiency: 1.0,
            detector_efficiency: 1.0,
            dark_count_rate_hz: 130.0,
            gate_window_ps: 50_000.0,
            timing_jitter_ps: 0.0,
            blanker_leakage: 0.0,
            filter_leakage: 4.8e-3,
            electron_transmission: 0.35,
        }
    }

    /// An ASSUMED herald chain for a writer — a design point, none of it
    /// demonstrated as a gated electron column: a 90 %-efficient
    /// single-photon detector with 100 Hz of dark counts, a 100 ps gate with
    /// 20 ps rms jitter, a blanker extinction of 1e-6, and the energy-filter
    /// leakage (4.8e-3) and partner efficiency (0.35) of the TU Wien
    /// experiment ([`Self::tu_wien_2026`]) — a filter centred on the photon
    /// energy would pass more partners, which is not assumed here.
    /// `collection_efficiency` is 1: pair it with a source whose
    /// `pair_probability` counts photons at the detector
    /// ([`PairSource::membrane_design_point`]).
    pub fn design_point() -> Self {
        Self {
            collection_efficiency: 1.0,
            detector_efficiency: 0.9,
            dark_count_rate_hz: 100.0,
            gate_window_ps: 100.0,
            timing_jitter_ps: 20.0,
            blanker_leakage: 1e-6,
            filter_leakage: 4.8e-3,
            electron_transmission: 0.35,
        }
    }
}

impl Default for HeraldChannel {
    /// [`HeraldChannel::design_point`].
    fn default() -> Self {
        Self::design_point()
    }
}

/// What one gate delivers to the wafer, on average.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateStatistics {
    /// Probability `q` that a gate delivers its heralded partner (a true
    /// herald, captured by the gate and transmitted to the resist).
    pub delivery_probability: f64,
    /// Mean number `μ_a` of unrelated electrons inside one gate (Poisson).
    pub accidentals_per_gate: f64,
    /// Mean number `ρ` of electrons leaking through the closed gate per
    /// gate interval.
    pub leakage_per_gate: f64,
}

impl GateStatistics {
    /// One partner per gate and nothing else.
    pub fn ideal() -> Self {
        Self {
            delivery_probability: 1.0,
            accidentals_per_gate: 0.0,
            leakage_per_gate: 0.0,
        }
    }

    /// Validate the parameters.
    pub fn validate(&self) -> Result<()> {
        check_probability("delivery_probability", self.delivery_probability)?;
        check_non_negative("accidentals_per_gate", self.accidentals_per_gate)?;
        check_non_negative("leakage_per_gate", self.leakage_per_gate)?;
        Ok(())
    }

    /// Mean number of electrons delivered per gate, `q + μ_a + ρ`.
    pub fn mean_per_gate(&self) -> f64 {
        self.delivery_probability + self.accidentals_per_gate + self.leakage_per_gate
    }

    /// Fano factor of the number of electrons delivered by a fixed number of
    /// gates ([`counted_fano`]).
    pub fn fano_factor(&self) -> f64 {
        counted_fano(
            self.delivery_probability,
            self.accidentals_per_gate,
            self.leakage_per_gate,
        )
    }

    /// Fractional reduction in variance that the herald counts give over a
    /// Poisson exposure of the same mean dose when the exposure runs for a
    /// fixed time and the delivered number is estimated from the counts:
    /// `q × q/(q + μ_a + ρ)` — the share of counted heralds whose partner
    /// arrives times the share of delivered electrons that are such
    /// partners. It maps formally onto the figure of merit `κ_e·κ_γ` of
    /// Koppell et al. (reference 4 of the module; `κ_e = q`,
    /// `κ_γ = q/(q + μ_a + ρ)`), which is defined for an ungated, multi-pass
    /// exposure whose `κ_γ` counts every unheralded electron that passes the
    /// filter, not only those inside gates: the same formula, not the same
    /// number for the same hardware. For a gated quota
    /// `1 − F = (q² − ρ²)/(q + μ_a + ρ)` ([`counted_fano`]), so the two are
    /// equal for `ρ = 0`; it is `1 −` [`Self::broad_beam_fano`] at an open
    /// fraction of 1.
    pub fn variance_reduction(&self) -> f64 {
        let mean = self.mean_per_gate();
        if mean.is_nan() || mean <= 0.0 {
            return 0.0;
        }
        self.delivery_probability * self.delivery_probability / mean
    }

    /// Mean number of electrons per gate that land on the exposed pattern
    /// under a broad beam, `q + acceptance·(μ_a + ρ)`: the partner, plus the
    /// share `acceptance` (the open fraction) of the stray electrons, which
    /// spread over the whole field. [`Self::mean_per_gate`] at
    /// `acceptance = 1`, which is also what a scanned probe puts on its
    /// address.
    pub fn exposed_per_gate(&self, acceptance: f64) -> f64 {
        self.delivery_probability + acceptance * (self.accidentals_per_gate + self.leakage_per_gate)
    }

    /// Fano factor of the electrons in a clear address pixel of a counted
    /// exposure under a broad beam, for a pattern of open fraction
    /// `acceptance`:
    ///
    /// ```text
    ///   F_a = [ q(1 − q) + a(μ_a + ρ) ] / (q + a(μ_a + ρ)) = 1 − q²/(q + a(μ_a + ρ))
    /// ```
    ///
    /// A quota of `g` gates gives the pixel a binomial number of partners
    /// (mean `g·q`, variance `g·q(1 − q)`); the stray electrons of all the
    /// field's gates spread uniformly, so the pixel receives a Poisson-thinned
    /// share of mean and variance `g·a·(μ_a + ρ)` (the extra waiting-time
    /// variance of the leakage belongs to the field total and reaches one
    /// pixel only at relative order one over the number of pixels). This is
    /// the `1 − F` that orders the dose of an addressed ghost writer; a
    /// scanned probe, whose strays land on the address, has
    /// [`Self::fano_factor`] instead. 1 when nothing is delivered; NaN for a
    /// NaN acceptance (neither method validates `acceptance`).
    pub fn broad_beam_fano(&self, acceptance: f64) -> f64 {
        if acceptance.is_nan() {
            return f64::NAN;
        }
        let mean = self.exposed_per_gate(acceptance);
        if mean.is_nan() || mean <= 0.0 {
            return 1.0;
        }
        1.0 - self.delivery_probability * self.delivery_probability / mean
    }

    /// Uniform background relative to the clear-field signal for a pattern
    /// of open fraction `acceptance`: `β = acceptance·(μ_a + ρ)/q`.
    pub fn background_ratio(&self, acceptance: f64) -> f64 {
        acceptance * (self.accidentals_per_gate + self.leakage_per_gate) / self.delivery_probability
    }
}

/// Rates and statistics of a heralded exposure ([`HeraldChannel::budget`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeraldingBudget {
    /// Share of the heralds that opens a gate (the pattern's open fraction).
    pub acceptance: f64,
    /// Electrons per second at the emitter.
    pub electron_rate_hz: f64,
    /// Pairs per second into the collection optics.
    pub pair_rate_hz: f64,
    /// Detected and accepted heralds per second.
    pub herald_rate_hz: f64,
    /// Gates per second (heralds plus dark counts).
    pub gate_rate_hz: f64,
    /// Fraction of the time a gate is open.
    pub gate_duty: f64,
    /// Probability that a partner arrives inside its gate.
    pub capture_probability: f64,
    /// Per-gate delivery statistics.
    pub gates: GateStatistics,
    /// Heralded partners delivered per second.
    pub signal_rate_hz: f64,
    /// Unrelated electrons delivered inside gates per second.
    pub accidental_rate_hz: f64,
    /// Electrons leaking through the closed gate per second.
    pub leakage_rate_hz: f64,
    /// All electrons delivered per second.
    pub delivered_rate_hz: f64,
    /// Share of the delivered electrons that are not heralded partners.
    /// Under a broad beam they land with the unconditional beam profile, not
    /// with the pattern; a scanned probe puts them on its address.
    pub background_fraction: f64,
    /// Delivered partners per background electron.
    pub coincidence_to_accidental: f64,
    /// Fano factor of the delivered electron number for a fixed number of
    /// gates.
    pub fano_factor: f64,
    /// Delivered current in pA.
    pub delivered_current_pa: f64,
}

// ============================================================================
// Counting statistics (closed forms)
// ============================================================================

/// Fano factor (variance / mean) of the number of electrons delivered when
/// the exposure stops after a fixed number of gates.
///
/// Each gate delivers its partner with probability `q` (Bernoulli), plus a
/// Poisson number of accidentals of mean `μ_a`; between gates the closed
/// blanker leaks at a constant rate, and because the waiting time for the
/// gates is itself random (a Gamma variable) the leakage per gate has mean
/// `ρ` and variance `ρ(1 + ρ)`:
///
/// ```text
///   F = [ q(1 − q) + μ_a + ρ(1 + ρ) ] / (q + μ_a + ρ)
/// ```
///
/// `F = 0` for `q = 1`, `μ_a = ρ = 0` (every electron counted), `F = 1 − q`
/// for a lossy but clean channel, and `F → 1` when the gates deliver mostly
/// accidentals. Returns 1 when nothing is delivered.
pub fn counted_fano(
    delivery_probability: f64,
    accidentals_per_gate: f64,
    leakage_per_gate: f64,
) -> f64 {
    let (q, mu, rho) = (delivery_probability, accidentals_per_gate, leakage_per_gate);
    let mean = q + mu + rho;
    if mean.is_nan() || mean <= 0.0 {
        return 1.0;
    }
    (q * (1.0 - q) + mu + rho * (1.0 + rho)) / mean
}

/// Fano factor of the count in one region that receives a random share
/// `share` of a total whose Fano factor is `total_fano`:
/// `F = 1 − share·(1 − F_total)`.
///
/// Random partition restores Poisson statistics: a field total fixed
/// exactly (`F_total = 0`) still leaves a pixel that holds 1e-4 of the field
/// with `F = 0.9999`. This is why a bucket-detector ghost writer, which only
/// knows that a photon passed the mask somewhere, cannot reduce local shot
/// noise.
pub fn partitioned_fano(total_fano: f64, share: f64) -> f64 {
    1.0 - share.clamp(0.0, 1.0) * (1.0 - total_fano)
}

/// Probability that an electron lands in the address pixel that admitted
/// it, along one axis: herald position uniform in a pixel of width `a`,
/// displacement Gaussian of rms `σ`, `r = a/σ`:
/// `p₀ = 2Φ(r) − 1 − (2/r)(φ(0) − φ(r))`. 1 for `σ = 0`.
pub fn address_stay_probability(pixel_over_sigma: f64) -> f64 {
    let r = pixel_over_sigma;
    if r.is_nan() || r <= 0.0 {
        return 0.0;
    }
    if r.is_infinite() {
        return 1.0;
    }
    if r < 1e-4 {
        // p₀ = r/√(2π)·(1 − r²/12 + …)
        return r / (2.0 * std::f64::consts::PI).sqrt() * (1.0 - r * r / 12.0);
    }
    2.0 * normal_cdf(r) - 1.0 - 2.0 / r * (normal_pdf(0.0) - normal_pdf(r))
}

/// Ratio of the dose-noise variance of a counted (quota-controlled)
/// exposure to that of a Poisson exposure of the same mean dose, after the
/// deposited energy is blurred by a Gaussian of rms `resist_blur_nm`.
///
/// A counted exposure places a fixed number of gates in every address pixel
/// of side `a`; each delivered electron sits at a uniformly random point of
/// its pixel, displaced by a Gaussian of rms `σ_w` (`address_blur_nm`). Its
/// noise power spectrum is `S(k)/n̄ = 1 − (1 − F)·|φ(k)|²` with
/// `|φ(k)|² = sinc²(k_x a/2)·sinc²(k_y a/2)·exp(−σ_w² k²)`, so with
/// `s² = σ_b² + σ_w²`
///
/// ```text
///   R = 1 − (1 − F) · 4π σ_b² · [ p₀(a / (√2 s)) / a ]²
///     → 1 − (1 − F) · σ_b² / (σ_b² + σ_w²)        (a → 0)
/// ```
///
/// (`p₀` = [`address_stay_probability`]). Counting suppresses the noise
/// only on length scales longer than the address blur: a resist that
/// averages over less than `σ_w` sees Poisson noise again. `R = 1` without
/// resist blur.
pub fn noise_variance_ratio(
    fano_factor: f64,
    address_pixel_nm: f64,
    address_blur_nm: f64,
    resist_blur_nm: f64,
) -> f64 {
    if resist_blur_nm.is_nan() || resist_blur_nm <= 0.0 {
        return 1.0;
    }
    let sb2 = resist_blur_nm * resist_blur_nm;
    let s = (sb2 + address_blur_nm.max(0.0).powi(2)).sqrt();
    let overlap = if address_pixel_nm > 0.0 {
        let sigma = std::f64::consts::SQRT_2 * s;
        let j1 = address_stay_probability(address_pixel_nm / sigma) / address_pixel_nm;
        4.0 * std::f64::consts::PI * sb2 * j1 * j1
    } else {
        sb2 / (s * s)
    };
    1.0 - (1.0 - fano_factor) * overlap
}

/// rms position noise (nm) of an isolated edge printed at half the clear
/// dose by Poisson-distributed electrons:
///
/// ```text
///   σ_edge = sqrt(σ_w² + σ_b²) / (2 σ_b sqrt(n̄))
/// ```
///
/// `n̄` is the clear-field electron density (nm⁻²), `σ_w` the blur of the
/// mean image and `σ_b` the resist blur. (Dose noise `1/(8π σ_b² n̄)` at
/// the edge, where the mean dose is half the clear dose, divided by the
/// squared edge slope `1/(2π(σ_w² + σ_b²))`; linearized, so valid while the
/// noise is small against the dose step.) Infinite without resist blur or
/// dose.
///
/// The form assumes a full-contrast edge printed at its half-dose point,
/// i.e. a uniform image background `β ≪ 1`. With a background the print
/// threshold crosses the step at `(½ − b)/(1 − b)` of its height,
/// `b = β/(1 + β)`, away from the midpoint, and the slope falls by
/// `1/(1 + β)`: the sampled roughness is then far larger (6.0 nm against
/// 0.72 nm at `β` = 0.875; no edge at all once the background exceeds the
/// threshold). `β` is below 5e-3 at the writer design points.
pub fn shot_noise_edge_sigma_nm(
    electrons_per_nm2: f64,
    image_blur_nm: f64,
    resist_blur_nm: f64,
) -> f64 {
    if !(electrons_per_nm2 > 0.0 && resist_blur_nm > 0.0) {
        return f64::INFINITY;
    }
    (image_blur_nm.max(0.0).powi(2) + resist_blur_nm * resist_blur_nm).sqrt()
        / (2.0 * resist_blur_nm * electrons_per_nm2.sqrt())
}

/// Deposited-energy noise ratio of a counted against a Poisson exposure when
/// each primary electron deposits a random energy.
///
/// The counting results of this module ([`noise_variance_ratio`],
/// [`predicted_noise_ratio`], the Monte Carlo) count PRIMARY electrons, as if
/// every primary deposited the same energy. If primary `i` deposits `ε_i`,
/// independent and identically distributed with squared coefficient of
/// variation `CV² = Var ε/⟨ε⟩²` (`deposit_cv2`), the deposited energy of a
/// region with `N` primaries has
///
/// ```text
///   Var Σε = N̄·Var ε + ⟨ε⟩²·Var N
/// ```
///
/// so a count variance `R` times the Poisson one (`counting_ratio`, the
/// primary-counting ratio) becomes
///
/// ```text
///   R_E = (CV² + R) / (CV² + 1)
/// ```
///
/// `R_E = R` for identical deposits (`CV² = 0`: an electron that stops in
/// the resist and deposits all its energy) and `R_E → 1` for `CV² → ∞`. A
/// 200 keV electron crossing a resist much thinner than its inelastic mean
/// free path makes `ν < 1` collisions on average, so `CV² ≥ 1/ν` is large
/// (0.95 instead of 0.72 for `CV²` = 5). The counted-versus-Poisson ratio is
/// therefore a best case, an upper bound on the benefit. The same `CV²`
/// applies to both exposures, so the Poisson reference itself is unchanged
/// in ratio. Errors for a ratio that is not non-negative and finite, or a
/// `CV²` that is negative or NaN (`+∞` returns 1).
pub fn energy_deposition_noise_ratio(counting_ratio: f64, deposit_cv2: f64) -> Result<f64> {
    check_non_negative("counting_ratio", counting_ratio)?;
    if deposit_cv2.is_nan() || deposit_cv2 < 0.0 {
        return Err(invalid("deposit_cv2", deposit_cv2, "must be non-negative"));
    }
    if deposit_cv2.is_infinite() {
        return Ok(1.0);
    }
    Ok((deposit_cv2 + counting_ratio) / (deposit_cv2 + 1.0))
}

/// `ln Γ(x)` for `x > 0` (Lanczos, g = 7, nine coefficients; relative error
/// below 1e-14).
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection: Γ(x)Γ(1 − x) = π / sin(πx).
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Regularised incomplete gamma functions `(P(a, x), Q(a, x))`, `a > 0`,
/// `x ≥ 0`: the series for `x < a + 1`, the Legendre continued fraction for
/// `Q` otherwise, so the smaller of the two is always accurate.
fn regularized_gamma(a: f64, x: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    let prefactor = (-x + a * x.ln() - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut n = a;
        for _ in 0..100_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term < sum * 1e-17 {
                break;
            }
        }
        let p = (sum * prefactor).min(1.0);
        (p, 1.0 - p)
    } else {
        // Modified Lentz.
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let q = (prefactor * h).clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

/// Factor by which an addressed writer's field takes longer than its mean
/// pixel: `E[max of M iid Gamma(N, 1)] / N`, with `N` the mean number of gates
/// per clear address pixel (`gates_per_pixel`) and `M` the number of open
/// pixels in the field (`open_pixels`).
///
/// A broad beam spreads the heralds over the field, so the gates of each
/// open pixel arrive as a Poisson process of the same rate `r`; the pixel
/// meets its quota of `N` gates after a Gamma(N)/r time (`N` non-integer is
/// read as the continuous interpolation). With strict completion the field
/// is done when its slowest pixel is, after `E[max]/r`; the mean time per
/// pixel, which the charge-over-current write time assumes, is `N/r`:
///
/// ```text
///   factor = (1/N) ∫₀^∞ [1 − P(N, t)^M] dt
/// ```
///
/// (`P` the regularised lower incomplete gamma function; evaluated on the
/// interval where `1 − P^M` is neither 1 nor 0 to double precision, by
/// composite Simpson; adaptive Simpson for `N < 1`, where `P` has a `t^N`
/// cusp at 0). Exactly 1 for `M = 1`; 2.509 for `N = 18`, `M = 3.93e5`, the
/// addressed membrane design point. A writer that tolerates a few unfilled
/// gates stops earlier; a mask with a bucket detector (one quota for the
/// field) and a scanned probe (one pixel at a time) have no such factor.
/// Errors for `N` not positive and finite or `M` below 1 or not finite.
pub fn quota_fill_time_factor(gates_per_pixel: f64, open_pixels: f64) -> Result<f64> {
    check_positive("gates_per_pixel", gates_per_pixel)?;
    if !(open_pixels.is_finite() && open_pixels >= 1.0) {
        return Err(invalid(
            "open_pixels",
            open_pixels,
            "must be at least 1 and finite",
        ));
    }
    let (n, m) = (gates_per_pixel, open_pixels);
    if m == 1.0 {
        // E[Gamma(N)] = N.
        return Ok(1.0);
    }
    // 1 − P(N, t)^M, computed from ln P (via ln(1 − Q) where P is near 1).
    let integrand = |t: f64| {
        let (p, q) = regularized_gamma(n, t);
        let ln_p = if q < 0.5 { (-q).ln_1p() } else { p.ln() };
        -(m * ln_p).exp_m1()
    };
    // Below t_lo the integrand is 1 (P^M < e^-50), above t_hi it is below
    // 1e-17 (M·Q < 1e-17); both are found by bisection (it is monotone).
    let bisect = |mut lo: f64, mut hi: f64, inside: &dyn Fn(f64) -> bool| {
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if inside(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let mut t_hi = n + 10.0 * n.sqrt() + 10.0;
    while m * regularized_gamma(n, t_hi).1 > 1e-17 {
        t_hi *= 2.0;
    }
    let t_hi = bisect(0.0, t_hi, &|t| m * regularized_gamma(n, t).1 > 1e-17);
    let t_lo = bisect(0.0, t_hi, &|t| {
        let (p, q) = regularized_gamma(n, t);
        let ln_p = if q < 0.5 { (-q).ln_1p() } else { p.ln() };
        m * ln_p < -50.0
    });
    let panels = 4000;
    let simpson = |f: &dyn Fn(f64) -> f64, lo: f64, hi: f64| {
        let h = (hi - lo) / panels as f64;
        let mut sum = f(lo) + f(hi);
        for i in 1..panels {
            let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
            sum += weight * f(lo + i as f64 * h);
        }
        sum * h / 3.0
    };
    let integral = if n >= 1.0 {
        simpson(&integrand, t_lo, t_hi)
    } else {
        // P(N, t) ≈ t^N/Γ(N + 1) has a cusp at t → 0 for N < 1, so 1 − P^M
        // ~ t^(N·M) is not smooth there: adaptive Simpson refines it.
        fn adaptive(
            f: &dyn Fn(f64) -> f64,
            (a, fa): (f64, f64),
            (b, fb): (f64, f64),
            (m, fm): (f64, f64),
            whole: f64,
            tolerance: f64,
            depth: u32,
        ) -> f64 {
            let (lm, rm) = (0.5 * (a + m), 0.5 * (m + b));
            let (flm, frm) = (f(lm), f(rm));
            let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
            let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
            let delta = left + right - whole;
            if depth == 0 || delta.abs() <= 15.0 * tolerance {
                return left + right + delta / 15.0;
            }
            adaptive(
                f,
                (a, fa),
                (m, fm),
                (lm, flm),
                left,
                0.5 * tolerance,
                depth - 1,
            ) + adaptive(
                f,
                (m, fm),
                (b, fb),
                (rm, frm),
                right,
                0.5 * tolerance,
                depth - 1,
            )
        }
        let (a, b) = (t_lo, t_hi);
        let m_mid = 0.5 * (a + b);
        let (fa, fb, fm) = (integrand(a), integrand(b), integrand(m_mid));
        let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
        adaptive(
            &integrand,
            (a, fa),
            (b, fb),
            (m_mid, fm),
            whole,
            1e-13 * (b - a + 1.0),
            60,
        )
    };
    Ok((t_lo + integral) / n)
}

// ============================================================================
// Ghost optics and the ghost image
// ============================================================================

/// The two imaging arms of a ghost writer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GhostOptics {
    /// Demagnification of the electron arm from the emitter plane to the
    /// wafer (wafer length = emitter length / this) (live: address blur,
    /// field size).
    pub electron_demagnification: f64,
    /// Magnification of the photon arm from the emitter plane to the mask
    /// (live: the mask feature scale only).
    pub photon_magnification: f64,
    /// rms blur of the electron column at the wafer in nm (aberrations,
    /// Coulomb interaction, the probe size of a scanned beam), added in
    /// quadrature (live).
    pub column_blur_nm: f64,
}

impl GhostOptics {
    /// Validate the parameters.
    pub fn validate(&self) -> Result<()> {
        check_positive("electron_demagnification", self.electron_demagnification)?;
        check_positive("photon_magnification", self.photon_magnification)?;
        check_non_negative("column_blur_nm", self.column_blur_nm)?;
        Ok(())
    }

    /// rms distance at the wafer between where a herald says its electron
    /// lands and where it lands: `sqrt((Δx_−/D)² + σ_col²)`.
    pub fn address_blur_nm(&self, correlation: &SpatialCorrelation) -> f64 {
        ((correlation.position_correlation_nm / self.electron_demagnification).powi(2)
            + self.column_blur_nm * self.column_blur_nm)
            .sqrt()
    }

    /// Radius of the exposure field at the wafer in nm, `R/D`.
    pub fn field_radius_nm(&self, correlation: &SpatialCorrelation) -> f64 {
        correlation.illuminated_radius_um * 1e3 / self.electron_demagnification
    }

    /// Number of resolvable spots in the field: the field area over the
    /// effective area `4πσ²` of a Gaussian spot of rms `σ` (the address
    /// blur), `R_w²/(4σ²)`.
    pub fn resolvable_spots(&self, correlation: &SpatialCorrelation) -> f64 {
        let blur = self.address_blur_nm(correlation);
        if blur <= 0.0 {
            return f64::INFINITY;
        }
        (self.field_radius_nm(correlation) / (2.0 * blur)).powi(2)
    }

    /// Size of a mask feature per unit wafer feature,
    /// `photon magnification × electron demagnification`.
    pub fn mask_scale(&self) -> f64 {
        self.photon_magnification * self.electron_demagnification
    }
}

impl GhostOptics {
    /// The 2026 TU Wien experiment referred to its sample plane: no
    /// demagnification, the 9.5× photon magnification onto the mask, no
    /// column blur (the measured correlation width already contains every
    /// blur of the experiment).
    pub fn tu_wien_2026() -> Self {
        Self {
            electron_demagnification: 1.0,
            photon_magnification: 9.5,
            column_blur_nm: 0.0,
        }
    }
}

impl Default for GhostOptics {
    /// ASSUMED column: 200× electron demagnification, 10× photon
    /// magnification onto the mask, 1 nm rms column blur.
    fn default() -> Self {
        Self {
            electron_demagnification: 200.0,
            photon_magnification: 10.0,
            column_blur_nm: 1.0,
        }
    }
}

/// Transfer probabilities of the address blur along one axis: `kernel[J + j]`
/// is the probability that an electron admitted at a uniformly random point
/// of pixel 0 lands in pixel `j` after a Gaussian displacement of rms
/// `sigma_nm`,
/// `p_j = (σ/a)[ψ((j+1)r) − 2ψ(jr) + ψ((j−1)r)]`, `ψ(z) = zΦ(z) + φ(z)`,
/// `r = a/σ`. The kernel is symmetric, has odd length `2J + 1` with
/// `J = ⌈6σ/a⌉ + 1` (at most `max_half_width` and at most 60 001, which
/// truncate the tails)
/// and sums to 1. `[1.0]` for `σ = 0` and for a non-finite pixel or blur
/// (the public entry points reject those before they get here).
pub fn address_kernel(pixel_nm: f64, sigma_nm: f64, max_half_width: usize) -> Vec<f64> {
    if !(pixel_nm > 0.0 && sigma_nm > 0.0 && pixel_nm.is_finite() && sigma_nm.is_finite()) {
        return vec![1.0];
    }
    let r = pixel_nm / sigma_nm;
    // At most MAX_KERNEL_HALF_WIDTH whatever the caller asks for, so that
    // neither the arithmetic nor the allocation can overflow.
    let cap = max_half_width.clamp(1, MAX_KERNEL_HALF_WIDTH);
    // Clamp in f64 before the cast: 6/r can exceed usize::MAX.
    let half = ((6.0 / r).ceil().min(cap as f64 - 1.0).max(0.0) as usize)
        .saturating_add(1)
        .min(cap);
    let psi: Vec<f64> = (0..=half as i64 + 1)
        .map(|j| normal_cdf_integral(j as f64 * r))
        .collect();
    // p_j for j ≥ 0 (ψ is even about 0 up to the term z, which cancels in
    // the second difference: ψ(−z) = ψ(z) − z), mirrored so that the
    // kernel is symmetric bit for bit.
    let side: Vec<f64> = (0..=half)
        .map(|j| {
            let below = if j == 0 { psi[1] - r } else { psi[j - 1] };
            ((psi[j + 1] - 2.0 * psi[j] + below) / r).max(0.0)
        })
        .collect();
    let mut kernel: Vec<f64> = (0..2 * half + 1)
        .map(|i| side[(i as i64 - half as i64).unsigned_abs() as usize])
        .collect();
    let total: f64 = kernel.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        // A blur so wide against the pixel that the second differences
        // vanish in f64: over the truncated window the kernel is flat.
        return vec![1.0 / kernel.len() as f64; kernel.len()];
    }
    for value in &mut kernel {
        *value /= total;
    }
    kernel
}

/// A kernel longer than the lane, wrapped onto the lane's period, so that a
/// periodic convolution never costs more than `n²`. The result is symmetric
/// with half-width `n/2`; for even `n` the offset `n/2`, which is its own
/// mirror image on the period, is split between the two ends.
fn fold_kernel(kernel: &[f64], n: usize) -> Vec<f64> {
    let half = kernel.len() / 2;
    let folded_half = n / 2;
    let mut folded = vec![0.0; 2 * folded_half + 1];
    for (t, weight) in kernel.iter().enumerate() {
        let offset = (t as i64 - half as i64).rem_euclid(n as i64) as usize;
        if n & 1 == 0 && offset == folded_half {
            folded[0] += 0.5 * weight;
            folded[2 * folded_half] += 0.5 * weight;
        } else if offset <= folded_half {
            folded[folded_half + offset] += weight;
        } else {
            folded[folded_half - (n - offset)] += weight;
        }
    }
    folded
}

/// The kernel to convolve a lane of length `n` with: folded onto the period
/// when it is longer than the lane ([`fold_kernel`]), as it is otherwise.
fn lane_kernel(kernel: &[f64], n: usize) -> Vec<f64> {
    if kernel.len() > n + 1 {
        fold_kernel(kernel, n)
    } else {
        kernel.to_vec()
    }
}

/// Periodic convolution of one lane with a symmetric odd-length kernel no
/// longer than `lane.len() + 1` ([`lane_kernel`]). `padded` is scratch
/// space.
fn convolve_lane(lane: &[f64], kernel: &[f64], padded: &mut Vec<f64>, out: &mut [f64]) {
    let n = lane.len();
    let half = kernel.len() / 2;
    padded.clear();
    padded.extend((0..n + 2 * half).map(|i| lane[(i + n - half % n) % n]));
    for (col, value) in out.iter_mut().enumerate() {
        *value = kernel
            .iter()
            .zip(&padded[col..col + kernel.len()])
            .map(|(w, v)| w * v)
            .sum();
    }
}

/// Separable periodic convolution of `image` (rows = y, columns = x) with a
/// symmetric odd-length kernel along both axes.
fn convolve_periodic(image: &Array2<f64>, kernel: &[f64]) -> Array2<f64> {
    if kernel.len() == 1 {
        return image.clone();
    }
    let (ny, nx) = image.dim();
    // Fold once per axis, not once per lane.
    let (kernel_x, kernel_y) = (lane_kernel(kernel, nx), lane_kernel(kernel, ny));
    let mut padded = Vec::new();
    let mut lane = vec![0.0; nx.max(ny)];
    let mut result = vec![0.0; nx.max(ny)];
    let mut along_x = Array2::<f64>::zeros((ny, nx));
    for row in 0..ny {
        for (slot, value) in lane[..nx].iter_mut().zip(image.row(row)) {
            *slot = *value;
        }
        convolve_lane(&lane[..nx], &kernel_x, &mut padded, &mut result[..nx]);
        for (slot, value) in along_x.row_mut(row).iter_mut().zip(&result[..nx]) {
            *slot = *value;
        }
    }
    let mut out = Array2::<f64>::zeros((ny, nx));
    for col in 0..nx {
        for (slot, value) in lane[..ny].iter_mut().zip(along_x.column(col)) {
            *slot = *value;
        }
        convolve_lane(&lane[..ny], &kernel_y, &mut padded, &mut result[..ny]);
        for (slot, value) in out.column_mut(col).iter_mut().zip(&result[..ny]) {
            *slot = *value;
        }
    }
    out
}

/// Largest half-width of a blur kernel in pixels (a blur of 10⁴ pixels).
const MAX_KERNEL_HALF_WIDTH: usize = 60_001;

/// Blur a pixel map with the address kernel of rms `sigma_nm` on the
/// periodic field (a kernel wider than the field wraps around it).
fn blur_pixels(image: &Array2<f64>, pixel_nm: f64, sigma_nm: f64) -> Array2<f64> {
    convolve_periodic(
        image,
        &address_kernel(pixel_nm, sigma_nm, MAX_KERNEL_HALF_WIDTH),
    )
}

/// Ghost image of a design: the probability density of where the heralded
/// electrons land, relative to a clear design.
///
/// `design[[row, col]]` is the open fraction of each address pixel in
/// `[0, 1]` (the mask transmittance referred to the wafer). The image is
/// the design convolved with the address blur (exactly, for electrons
/// admitted uniformly over each pixel: [`address_kernel`]) on the periodic
/// simulation field, plus a uniform background of `background_ratio`
/// relative to the clear-field signal:
///
/// ```text
///   G(x) = [ (T ⊛ g_σw)(x) + β ] / (1 + β)
/// ```
///
/// An incoherent image: the heralded electrons carry no phase relation
/// between different points of the mask, whatever the coherence of the
/// electron beam or of the light.
///
/// Errors for a pixel that is not positive and finite, a blur or
/// background that is not non-negative and finite, a blur wider than
/// [`MAX_BLUR_PIXELS`] pixels, and a design outside `[0, 1]`.
pub fn ghost_image(
    design: &Array2<f64>,
    pixel_nm: f64,
    address_blur_nm: f64,
    background_ratio: f64,
) -> Result<Array2<f64>> {
    check_positive("pixel_nm", pixel_nm)?;
    check_blur("address_blur_nm", address_blur_nm, pixel_nm)?;
    check_non_negative("background_ratio", background_ratio)?;
    check_design(design)?;
    let blurred = blur_pixels(design, pixel_nm, address_blur_nm);
    Ok(blurred.mapv(|v| (v + background_ratio) / (1.0 + background_ratio)))
}

/// A blur (nm) that is non-negative, finite and at most
/// [`MAX_BLUR_PIXELS`] pixels of `pixel_nm` (which must already be valid).
fn check_blur(name: &'static str, blur_nm: f64, pixel_nm: f64) -> Result<()> {
    check_non_negative(name, blur_nm)?;
    if blur_nm > MAX_BLUR_PIXELS * pixel_nm {
        return Err(invalid(
            name,
            blur_nm,
            "spans more than 1e4 pixels: the blur kernel would be truncated (use a coarser grid)",
        ));
    }
    Ok(())
}

fn check_design(design: &Array2<f64>) -> Result<()> {
    if design.is_empty() {
        return Err(invalid("design", 0.0, "must not be empty"));
    }
    if let Some(&bad) = design.iter().find(|v| !(0.0..=1.0).contains(*v)) {
        return Err(invalid(
            "design",
            bad,
            "every address pixel must be an open fraction in [0, 1]",
        ));
    }
    Ok(())
}

/// Open fraction of every address pixel for a mask on a simulation grid:
/// the area-weighted intensity transmittance `⟨|t|²⟩` of the thin mask.
pub fn design_from_mask(mask: &Mask, grid: &GridConfig) -> Array2<f64> {
    mask.rasterize_intensity(grid).mapv(|v| v.clamp(0.0, 1.0))
}

// ============================================================================
// Counted exposure: Monte Carlo
// ============================================================================

/// How the electrons of an exposure are counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DoseControl {
    /// No per-pixel control: independent Poisson counts (a conventional
    /// writer, or a ghost writer with a bucket detector).
    Poisson,
    /// A quota of gates per address pixel under a broad beam (heralds
    /// located by a position-resolving detector): the electrons that are not
    /// heralded partners land anywhere in the field, a uniform background.
    Counted,
    /// A quota of gates per pixel of a scanned probe: every electron that
    /// passes a gate, heralded or not, lands at the probe, so the background
    /// follows the pattern.
    CountedProbe,
}

impl DoseControl {
    /// Whether the electrons are counted per address pixel.
    pub fn is_counted(self) -> bool {
        !matches!(self, Self::Poisson)
    }
}

/// Exposure and read-out settings of the Monte Carlo.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CountedExposure {
    /// Clear-field dose of primary electrons in µC/cm².
    pub dose_uc_cm2: f64,
    /// rms blur of the deposited energy in nm (forward scattering,
    /// secondary electrons, resist), a Gaussian.
    pub resist_blur_nm: f64,
    /// Print threshold as a fraction of the clear-field dose.
    pub threshold: f64,
    /// Number of independent fields.
    pub realizations: usize,
    /// Seed of the random number generator (the run is reproducible).
    pub seed: u64,
}

impl CountedExposure {
    /// Validate the parameters.
    pub fn validate(&self) -> Result<()> {
        check_positive("dose_uc_cm2", self.dose_uc_cm2)?;
        check_non_negative("resist_blur_nm", self.resist_blur_nm)?;
        if !(self.threshold > 0.0 && self.threshold < 1.0) {
            return Err(invalid("threshold", self.threshold, "must be in (0, 1)"));
        }
        if self.realizations == 0 {
            return Err(invalid("realizations", 0.0, "must be at least 1"));
        }
        Ok(())
    }

    /// Clear-field electron density in nm⁻².
    pub fn electrons_per_nm2(&self) -> f64 {
        self.dose_uc_cm2 * ELECTRONS_PER_NM2_PER_UC_CM2
    }
}

impl Default for CountedExposure {
    /// 100 µC/cm², 3 nm resist blur, threshold at half the clear dose,
    /// 8 fields.
    fn default() -> Self {
        Self {
            dose_uc_cm2: 100.0,
            resist_blur_nm: 3.0,
            threshold: 0.5,
            realizations: 8,
            seed: 2026,
        }
    }
}

/// Edge statistics of printed features across rows and realizations,
/// measured against the noise-free edges of the same row (roughness is the
/// spread about the mean displacement; a common shift shows in the mean
/// width instead).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EdgeStatistics {
    /// Line-edge roughness: 3× the standard deviation (sample, `n − 1`) of
    /// the edge displacement in nm (mean of the two edges' variances).
    pub ler_3sigma_nm: f64,
    /// Line-width roughness: 3× the standard deviation of the width in nm.
    pub lwr_3sigma_nm: f64,
    /// Mean printed width in nm between the two consecutive noise-free
    /// threshold crossings whose midpoint is nearest the field centre: the
    /// width of whichever feature, exposed or unexposed, the centre lies in
    /// (the opaque line of [`Mask::line_space`], whose line is centred
    /// there).
    pub cd_mean_nm: f64,
    /// Rows in which both edges were found.
    pub rows_measured: usize,
    /// Rows in which an edge was lost (no crossing near the noise-free
    /// edge).
    pub rows_lost: usize,
}

/// Result of [`simulate_counted_exposure`]. Doses are deposited energies
/// relative to the clear field.
#[derive(Debug, Clone)]
pub struct CountedExposureResult {
    /// Noise-free deposited dose (the ghost image after the resist blur).
    pub expected_dose: Array2<f64>,
    /// One realization of the Poisson reference exposure.
    pub poisson_dose: Array2<f64>,
    /// One realization of the exposure under the requested dose control.
    pub writer_dose: Array2<f64>,
    /// Edge statistics of the Poisson reference.
    pub poisson: EdgeStatistics,
    /// Edge statistics under the requested dose control.
    pub writer: EdgeStatistics,
    /// Clear-field electron density in nm⁻².
    pub electrons_per_nm2: f64,
    /// Mean electrons per address pixel at the clear field.
    pub electrons_per_pixel: f64,
    /// Variance of the deposited dose on the clear-field plateau, Poisson
    /// reference (NaN when the design has no plateau).
    pub poisson_noise_variance: f64,
    /// Same under the requested dose control.
    pub writer_noise_variance: f64,
    /// Closed-form prediction of `writer_noise_variance /
    /// poisson_noise_variance` ([`noise_variance_ratio`]; 1 for Poisson
    /// control).
    pub predicted_noise_ratio: f64,
    /// Closed-form rms edge noise of the Poisson reference in nm
    /// ([`shot_noise_edge_sigma_nm`]; isolated edge at half dose).
    pub predicted_poisson_edge_sigma_nm: f64,
}

/// Linear-interpolation threshold crossings of a row sampled at pixel
/// centres `x0 + (j + ½)·pixel`.
fn row_crossings(profile: &[f64], x0: f64, pixel_nm: f64, threshold: f64) -> Vec<f64> {
    let mut crossings = Vec::new();
    for j in 0..profile.len().saturating_sub(1) {
        let (a, b) = (profile[j] - threshold, profile[j + 1] - threshold);
        if a * b < 0.0 {
            crossings.push(x0 + (j as f64 + 0.5 + a / (a - b)) * pixel_nm);
        }
    }
    crossings
}

/// The two consecutive crossings whose midpoint is nearest the field centre.
fn central_pair(crossings: &[f64], centre: f64) -> Option<(f64, f64)> {
    crossings
        .windows(2)
        .min_by(|a, b| {
            ((a[0] + a[1]) / 2.0 - centre)
                .abs()
                .total_cmp(&((b[0] + b[1]) / 2.0 - centre).abs())
        })
        .map(|pair| (pair[0], pair[1]))
}

/// Accumulates edge displacements against noise-free reference edges.
#[derive(Default)]
struct EdgeAccumulator {
    left_sum: f64,
    left_sq: f64,
    right_sum: f64,
    right_sq: f64,
    width_dev_sum: f64,
    width_dev_sq: f64,
    width_sum: f64,
    measured: usize,
    lost: usize,
}

impl EdgeAccumulator {
    fn add_field(
        &mut self,
        dose: &Array2<f64>,
        references: &[Option<(f64, f64)>],
        x0: f64,
        pixel_nm: f64,
        threshold: f64,
    ) {
        for (row, reference) in references.iter().enumerate() {
            let Some((left_ref, right_ref)) = *reference else {
                continue;
            };
            let profile: Vec<f64> = dose.row(row).to_vec();
            let crossings = row_crossings(&profile, x0, pixel_nm, threshold);
            let window = 0.5 * (right_ref - left_ref);
            let nearest = |target: f64| {
                crossings
                    .iter()
                    .copied()
                    .min_by(|a, b| (a - target).abs().total_cmp(&(b - target).abs()))
                    .filter(|x| (x - target).abs() < window)
            };
            match (nearest(left_ref), nearest(right_ref)) {
                (Some(left), Some(right)) if right > left => {
                    let (dl, dr) = (left - left_ref, right - right_ref);
                    self.left_sum += dl;
                    self.left_sq += dl * dl;
                    self.right_sum += dr;
                    self.right_sq += dr * dr;
                    self.width_dev_sum += dr - dl;
                    self.width_dev_sq += (dr - dl) * (dr - dl);
                    self.width_sum += right - left;
                    self.measured += 1;
                }
                _ => self.lost += 1,
            }
        }
    }

    fn finish(&self) -> EdgeStatistics {
        if self.measured == 0 {
            return EdgeStatistics {
                ler_3sigma_nm: f64::NAN,
                lwr_3sigma_nm: f64::NAN,
                cd_mean_nm: f64::NAN,
                rows_measured: 0,
                rows_lost: self.lost,
            };
        }
        let n = self.measured as f64;
        // Sample variances (n − 1) about the mean displacement: a common shift
        // of an edge is a placement bias (visible in the mean width), not
        // roughness.
        let dof = (n - 1.0).max(1.0);
        let variance = |sum: f64, sq: f64| ((sq - sum * sum / n) / dof).max(0.0);
        let edge_variance =
            0.5 * (variance(self.left_sum, self.left_sq) + variance(self.right_sum, self.right_sq));
        EdgeStatistics {
            ler_3sigma_nm: 3.0 * edge_variance.sqrt(),
            lwr_3sigma_nm: 3.0 * variance(self.width_dev_sum, self.width_dev_sq).sqrt(),
            cd_mean_nm: self.width_sum / n,
            rows_measured: self.measured,
            rows_lost: self.lost,
        }
    }
}

/// Poisson counts with the given per-pixel means.
fn sample_poisson(means: &Array2<f64>, rng: &mut StdRng) -> Array2<f64> {
    means.mapv(|mean| {
        if mean > 0.0 {
            Poisson::new(mean).map_or(mean, |d| rng.sample(d))
        } else {
            0.0
        }
    })
}

/// Number of electrons other than heralded partners that `gate_count` gates
/// let through: Poisson accidentals inside the gates, plus leakage over the
/// random time the gates took to arrive (Gamma-distributed for a fixed
/// number, which gives the leakage its variance `ρ(1 + ρ)` per gate).
fn sample_background(gate_count: f64, gates: &GateStatistics, rng: &mut StdRng) -> u64 {
    let mut background = 0.0;
    if gate_count > 0.0 && gates.accidentals_per_gate > 0.0 {
        if let Ok(d) = Poisson::new(gate_count * gates.accidentals_per_gate) {
            background += rng.sample(d);
        }
    }
    if gate_count > 0.0 && gates.leakage_per_gate > 0.0 {
        let waiting = Gamma::new(gate_count, 1.0).map_or(gate_count, |d| rng.sample(d));
        if waiting > 0.0 {
            if let Ok(d) = Poisson::new(waiting * gates.leakage_per_gate) {
                background += rng.sample(d);
            }
        }
    }
    background as u64
}

/// Counts of a quota-controlled exposure.
///
/// `gates_per_pixel[[row, col]]` is the mean number of gates of each address
/// pixel; the integer quotas are error-diffused along each row from a
/// random phase, so every row total is within one gate of its target and
/// the expectation is exact. Every gate delivers its partner with
/// probability `q` (one binomial draw per pixel) at a uniformly random
/// point of the pixel displaced by a Gaussian of rms `sigma_px` pixels
/// (periodic field), and the electron is counted in the pixel it lands in.
/// Accidentals and leakage land at the address too with
/// `background_at_address` (a scanned probe), and uniformly over the field
/// without it (a broad beam).
fn sample_counted(
    gates_per_pixel: &Array2<f64>,
    sigma_px: f64,
    gates: &GateStatistics,
    background_at_address: bool,
    rng: &mut StdRng,
) -> Array2<f64> {
    let (ny, nx) = gates_per_pixel.dim();
    let mut counts = Array2::<f64>::zeros((ny, nx));
    let mut total_gates = 0.0_f64;
    for row in 0..ny {
        let mut carry: f64 = rng.random();
        for col in 0..nx {
            carry += gates_per_pixel[[row, col]];
            let quota = carry.floor();
            carry -= quota;
            total_gates += quota;
            let gate_count = quota as u64;
            let mut delivered = if gate_count == 0 {
                0
            } else if gates.delivery_probability >= 1.0 {
                gate_count
            } else {
                Binomial::new(gate_count, gates.delivery_probability).map_or(0, |d| rng.sample(d))
            };
            if background_at_address {
                delivered += sample_background(quota, gates, rng);
            }
            for _ in 0..delivered {
                let dx: f64 = rng.sample(StandardNormal);
                let dy: f64 = rng.sample(StandardNormal);
                let x = col as f64 + rng.random::<f64>() + sigma_px * dx;
                let y = row as f64 + rng.random::<f64>() + sigma_px * dy;
                let c = (x.floor() as i64).rem_euclid(nx as i64) as usize;
                let r = (y.floor() as i64).rem_euclid(ny as i64) as usize;
                counts[[r, c]] += 1.0;
            }
        }
    }
    if !background_at_address {
        for _ in 0..sample_background(total_gates, gates, rng) {
            let c = (rng.random::<f64>() * nx as f64) as usize;
            let r = (rng.random::<f64>() * ny as f64) as usize;
            counts[[r.min(ny - 1), c.min(nx - 1)]] += 1.0;
        }
    }
    counts
}

/// Sum of `(dose − expected)²` over the pixels of the clear-field plateau
/// (expected dose at or above `level`), and their number.
fn plateau_sums(dose: &Array2<f64>, expected: &Array2<f64>, level: f64) -> (f64, usize) {
    let mut sum = 0.0;
    let mut n = 0;
    for (d, e) in dose.iter().zip(expected.iter()) {
        if *e >= level {
            sum += (d - e) * (d - e);
            n += 1;
        }
    }
    (sum, n)
}

/// Closed-form dose-noise variance of a dose control relative to a Poisson
/// exposure of the same mean dose, after the resist blur
/// ([`noise_variance_ratio`]): 1 for [`DoseControl::Poisson`]; for
/// [`DoseControl::CountedProbe`] the Fano factor of the gates enters, because
/// every electron of a gate lands at its address; for
/// [`DoseControl::Counted`] the unheralded electrons are a uniform Poisson
/// background of which a clear pixel receives the share `open_fraction`, so
/// only the partners are ordered and `1 − F` is replaced by
/// `q²/(q + a·(μ_a + ρ))` ([`GateStatistics::broad_beam_fano`], `a` =
/// `open_fraction`, clamped to `[0, 1]`; NaN gives NaN). `open_fraction` is
/// ignored by the other two controls.
pub fn predicted_noise_ratio(
    control: DoseControl,
    gates: &GateStatistics,
    open_fraction: f64,
    address_pixel_nm: f64,
    address_blur_nm: f64,
    resist_blur_nm: f64,
) -> f64 {
    let fano = match control {
        DoseControl::Poisson => return 1.0,
        DoseControl::Counted if open_fraction.is_nan() => return f64::NAN,
        DoseControl::Counted => gates.broad_beam_fano(open_fraction.clamp(0.0, 1.0)),
        DoseControl::CountedProbe => gates.fano_factor(),
    };
    noise_variance_ratio(fano, address_pixel_nm, address_blur_nm, resist_blur_nm)
}

/// Monte Carlo of an electron exposure with and without counting, for the
/// same design and the same mean dose.
///
/// `design` holds the open fraction of every address pixel (rows = y);
/// `address_blur_nm` is the rms distance between an electron's address and
/// its landing point ([`GhostOptics::address_blur_nm`], or the probe size of
/// a scanned beam). Two exposures are sampled per realization and deposited
/// with the resist blur:
///
/// - the **Poisson reference**: independent Poisson counts whose mean is
///   the ghost image at the clear-field dose;
/// - the **writer**: the same Poisson statistics for
///   [`DoseControl::Poisson`], or a quota of gates per address pixel with
///   the per-gate statistics `gates` — with the unheralded electrons spread
///   over the field ([`DoseControl::Counted`]) or landing at the address
///   ([`DoseControl::CountedProbe`], whose image has no uniform background).
///
/// Both have exactly the same expected dose. Edges are the threshold
/// crossings of every row nearest the noise-free edges of the central
/// feature of that row, so the statistics measure roughness along the
/// edge, pooled over realizations. Meaningful for designs with a feature
/// through the field centre (lines along y); rows without one are skipped.
///
/// The address pixel is the simulation pixel, and the resist blur must be at
/// least one pixel: the electrons are binned per pixel and deposited as
/// pixel-averaged dose, so the sampled noise variance of a Poisson exposure is `σ_b²/(σ_b² + a²/6)`
/// of the continuum closed forms (0.98 for 1 nm pixels and a 3 nm blur, 0.86
/// when the blur equals the pixel) and a coarser pixel would not resolve the
/// blur at all. Electrons are counted quanta that each deposit one unit of
/// energy within the resist blur: no scattering, secondary-electron or
/// resist-chemistry statistics.
///
/// For a counted dose ([`DoseControl::Counted`],
/// [`DoseControl::CountedProbe`]) two more limits apply, because binning
/// also erases where inside its pixel an electron lands and the quotas are
/// integers:
///
/// - the address blur must be at least one pixel. Below it most electrons
///   stay in their own pixel, the binned count is the quota itself, and the
///   sampled noise falls far below the closed form (without address blur
///   and with lossless gates the binned lattice has no counting noise at
///   all). At the boundary (`σ_w = a`) the binned lattice gives
///   `1 − (1 − F_px)·S` with a transfer sum `S` slightly different from the
///   continuum one: for lossless gates it sits 5 % above the closed form
///   with a resist blur of three pixels (0.1129 against 0.1074) and 4 %
///   below it with a resist blur of one pixel (0.4996 against 0.5201); the
///   gap scales with `1 − F_px` (about 1 % at `q` = 0.35) and is 0.1 % at
///   `σ_w = 2a`;
/// - every exposed pixel must receive at least [`MIN_GATES_PER_PIXEL`]
///   gates on average — the least open one sets the limit (its open
///   fraction times the gates of a clear pixel; open fractions below 1e-9
///   count as closed): far fewer, and the error-diffused integer quotas add
///   noise of their own (a uniform 0.2-open design at 0.12 gates per pixel
///   samples 21 % above the closed form).
///
/// Refine the grid, raise the dose, or use the closed form
/// ([`predicted_noise_ratio`], [`noise_variance_ratio`]) outside these
/// limits. A Poisson exposure has neither limit. Errors also above
/// [`MAX_ELECTRONS_PER_REALIZATION`] electrons or
/// [`MAX_GATES_PER_REALIZATION`] gates per realization and for a blur wider
/// than [`MAX_BLUR_PIXELS`] pixels.
pub fn simulate_counted_exposure(
    design: &Array2<f64>,
    pixel_nm: f64,
    address_blur_nm: f64,
    gates: &GateStatistics,
    control: DoseControl,
    exposure: &CountedExposure,
) -> Result<CountedExposureResult> {
    check_positive("pixel_nm", pixel_nm)?;
    check_blur("address_blur_nm", address_blur_nm, pixel_nm)?;
    check_design(design)?;
    gates.validate()?;
    exposure.validate()?;
    check_blur("resist_blur_nm", exposure.resist_blur_nm, pixel_nm)?;
    if exposure.resist_blur_nm < pixel_nm {
        return Err(invalid(
            "resist_blur_nm",
            exposure.resist_blur_nm,
            "must be at least one address pixel: the electrons are binned per pixel, so dose \
             noise below the pixel is not resolved (use a finer grid or a larger blur)",
        ));
    }
    if control.is_counted() && address_blur_nm < pixel_nm {
        return Err(invalid(
            "address_blur_nm",
            address_blur_nm,
            "must be at least one address pixel for a counted exposure: the electrons are \
             binned per pixel, so where an electron lands inside its pixel is not sampled (use a \
             finer grid, or the closed form noise_variance_ratio)",
        ));
    }
    let (ny, nx) = design.dim();
    let acceptance = design.iter().sum::<f64>() / design.len() as f64;
    if acceptance <= 0.0 {
        return Err(invalid("design", 0.0, "the design is fully opaque"));
    }
    let density = exposure.electrons_per_nm2();
    let per_pixel = density * pixel_nm * pixel_nm;
    // A probe puts every electron of a gate on the address: no uniform
    // background. A broad beam spreads the unheralded ones over the field.
    let at_address = control == DoseControl::CountedProbe;
    let background = if at_address {
        0.0
    } else {
        gates.background_ratio(acceptance)
    };
    let image = ghost_image(design, pixel_nm, address_blur_nm, background)?;
    let total_electrons = per_pixel * image.iter().sum::<f64>();
    if total_electrons > MAX_ELECTRONS_PER_REALIZATION {
        return Err(invalid(
            "dose_uc_cm2",
            exposure.dose_uc_cm2,
            "too many electrons per realization (limit 5e7): use a coarser grid, a smaller \
             field or a lower dose",
        ));
    }
    let means = image.mapv(|v| v * per_pixel);
    let expected = blur_pixels(&image, pixel_nm, exposure.resist_blur_nm);
    // Gates per clear pixel such that signal + background = per_pixel.
    let stray = gates.accidentals_per_gate + gates.leakage_per_gate;
    let gates_clear = per_pixel
        / (gates.delivery_probability
            + if at_address {
                stray
            } else {
                acceptance * stray
            });
    if control.is_counted() {
        // The smallest quota of an exposed pixel: a grey design gets
        // fractions of the clear quota everywhere. Open fractions below 1e-9
        // (rasterization round-off) count as closed.
        let least_open = design
            .iter()
            .copied()
            .filter(|&t| t > 1e-9)
            .fold(f64::INFINITY, f64::min);
        if least_open * gates_clear < MIN_GATES_PER_PIXEL {
            return Err(invalid(
                "dose_uc_cm2",
                exposure.dose_uc_cm2,
                "gives fewer than 0.5 gates to the least open exposed address pixel (its open \
                 fraction times the gates of a clear pixel): the integer quotas of a counted \
                 exposure then add noise of their own (raise the dose or coarsen the grid, keeping \
                 the address and resist blur at least one pixel, or use the closed form \
                 noise_variance_ratio)",
            ));
        }
        if gates_clear * design.sum() > MAX_GATES_PER_REALIZATION {
            return Err(invalid(
                "delivery_probability",
                gates.delivery_probability,
                "too many gates per realization (limit 1e11): use a coarser grid, a smaller \
                 field or a lower dose",
            ));
        }
    }
    let quotas = design.mapv(|t| t * gates_clear);
    let sigma_px = address_blur_nm / pixel_nm;

    let x0 = -0.5 * nx as f64 * pixel_nm;
    let references: Vec<Option<(f64, f64)>> = (0..ny)
        .map(|row| {
            let profile: Vec<f64> = expected.row(row).to_vec();
            central_pair(
                &row_crossings(&profile, x0, pixel_nm, exposure.threshold),
                0.0,
            )
        })
        .collect();
    let plateau = 0.98 * expected.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let mut rng = StdRng::seed_from_u64(exposure.seed);
    let mut poisson_edges = EdgeAccumulator::default();
    let mut writer_edges = EdgeAccumulator::default();
    let (mut poisson_var, mut writer_var, mut plateau_n) = (0.0, 0.0, 0usize);
    let mut last = None;
    for _ in 0..exposure.realizations {
        let deposit = |counts: Array2<f64>| {
            blur_pixels(&counts, pixel_nm, exposure.resist_blur_nm).mapv(|v| v / per_pixel)
        };
        let poisson_dose = deposit(sample_poisson(&means, &mut rng));
        let writer_dose = deposit(match control {
            DoseControl::Poisson => sample_poisson(&means, &mut rng),
            DoseControl::Counted | DoseControl::CountedProbe => {
                sample_counted(&quotas, sigma_px, gates, at_address, &mut rng)
            }
        });
        poisson_edges.add_field(&poisson_dose, &references, x0, pixel_nm, exposure.threshold);
        writer_edges.add_field(&writer_dose, &references, x0, pixel_nm, exposure.threshold);
        let (sum_p, n) = plateau_sums(&poisson_dose, &expected, plateau);
        let (sum_w, _) = plateau_sums(&writer_dose, &expected, plateau);
        poisson_var += sum_p;
        writer_var += sum_w;
        plateau_n += n;
        last = Some((poisson_dose, writer_dose));
    }
    let (poisson_dose, writer_dose) = last.expect("at least one realization");
    let variance = |sum: f64| {
        if plateau_n > 0 {
            sum / plateau_n as f64
        } else {
            f64::NAN
        }
    };
    Ok(CountedExposureResult {
        expected_dose: expected,
        poisson_dose,
        writer_dose,
        poisson: poisson_edges.finish(),
        writer: writer_edges.finish(),
        electrons_per_nm2: density,
        electrons_per_pixel: per_pixel,
        poisson_noise_variance: variance(poisson_var),
        writer_noise_variance: variance(writer_var),
        predicted_noise_ratio: predicted_noise_ratio(
            control,
            gates,
            acceptance,
            pixel_nm,
            address_blur_nm,
            exposure.resist_blur_nm,
        ),
        predicted_poisson_edge_sigma_nm: shot_noise_edge_sigma_nm(
            density,
            address_blur_nm,
            exposure.resist_blur_nm,
        ),
    })
}

// ============================================================================
// The writer
// ============================================================================

/// How the pattern reaches the electrons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriterArchitecture {
    /// Ghost projection: an optical mask and a bucket detector in the photon
    /// arm; a click gates the partner electron. The pattern is the mask;
    /// the counting is Poissonian at the pixel level
    /// ([`partitioned_fano`]).
    MaskBucket,
    /// Addressed ghost writing: a position-resolving herald detector tells
    /// where each partner lands, and a gate admits it only while its address
    /// pixel is below quota. No mask; counted dose.
    Addressed,
    /// A scanned probe from a heralded source (no spatial correlation
    /// needed): the probe dwells on a pixel until its quota of heralded
    /// electrons has passed. Counted dose.
    ScannedProbe,
}

impl WriterArchitecture {
    /// The dose control this architecture gives.
    pub fn dose_control(self) -> DoseControl {
        match self {
            Self::MaskBucket => DoseControl::Poisson,
            Self::Addressed => DoseControl::Counted,
            Self::ScannedProbe => DoseControl::CountedProbe,
        }
    }

    /// The `snake_case` tag used in configuration files.
    pub fn tag(self) -> &'static str {
        match self {
            Self::MaskBucket => "mask_bucket",
            Self::Addressed => "addressed",
            Self::ScannedProbe => "scanned_probe",
        }
    }

    /// Parse a configuration tag.
    pub fn parse(tag: &str) -> Option<Self> {
        match tag {
            "mask_bucket" => Some(Self::MaskBucket),
            "addressed" => Some(Self::Addressed),
            "scanned_probe" => Some(Self::ScannedProbe),
            _ => None,
        }
    }
}

/// A heralded electron writer: pair source, herald channel, optics and
/// architecture. The [`Default`] is the addressed membrane writer
/// ([`HeraldedWriter::membrane_writer`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeraldedWriter {
    /// The pair source.
    pub source: PairSource,
    /// The herald channel.
    pub channel: HeraldChannel,
    /// The imaging arms.
    pub optics: GhostOptics,
    /// How the pattern reaches the electrons.
    pub architecture: WriterArchitecture,
}

/// Ghost image of a mask with the budget that produced it
/// ([`HeraldedWriter::image`]).
#[derive(Debug, Clone)]
pub struct GhostImage {
    /// Delivered dose relative to the clear field, background included.
    pub image: Grid2D<f64>,
    /// The same without background (the design convolved with the address
    /// blur).
    pub ideal: Grid2D<f64>,
    /// Open fraction of the design (the acceptance of the heralds).
    pub open_fraction: f64,
    /// Uniform background relative to the clear-field signal.
    pub background_ratio: f64,
    /// rms address blur at the wafer in nm.
    pub address_blur_nm: f64,
    /// Michelson contrast of `image`.
    pub contrast: f64,
    /// Michelson contrast of `ideal`.
    pub ideal_contrast: f64,
    /// The counting budget at this open fraction.
    pub budget: HeraldingBudget,
}

impl Default for HeraldedWriter {
    fn default() -> Self {
        Self::membrane_writer(WriterArchitecture::Addressed)
    }
}

fn michelson(image: &Array2<f64>) -> f64 {
    let max = image.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = image.iter().cloned().fold(f64::INFINITY, f64::min);
    if max + min > 0.0 {
        (max - min) / (max + min)
    } else {
        0.0
    }
}

impl HeraldedWriter {
    /// The 2026 TU Wien experiment as a ghost imager: its source, its
    /// detection chain and its optics referred to the sample plane, with
    /// the mask in the photon arm and a bucket detector. The reported
    /// experiment imaged the mask with electrons that never met it; nothing
    /// was written.
    pub fn tu_wien_2026() -> Self {
        Self {
            source: PairSource::tu_wien_2026(),
            channel: HeraldChannel::tu_wien_2026(),
            optics: GhostOptics::tu_wien_2026(),
            architecture: WriterArchitecture::MaskBucket,
        }
    }

    /// An ASSUMED membrane writer of the given architecture: the design
    /// points of the source, the herald chain and the optics
    /// ([`PairSource::membrane_design_point`],
    /// [`HeraldChannel::design_point`], [`GhostOptics::default`]). No such
    /// machine exists; it extrapolates the demonstrated pair physics to a
    /// gated, demagnifying column.
    pub fn membrane_writer(architecture: WriterArchitecture) -> Self {
        Self {
            source: PairSource::membrane_design_point(),
            channel: HeraldChannel::design_point(),
            optics: GhostOptics::default(),
            architecture,
        }
    }

    /// An ASSUMED scanned probe fed by a photonic-chip source — a design
    /// point: [`PairSource::photonic_chip_design_point`], the design-point
    /// herald chain with 50 % photon collection and the partner efficiency
    /// of 0.57 measured for that source (reference 3 of the module), and a
    /// probe of 2 nm rms radius.
    ///
    /// The energy-filter leakage (0.01745) is derived from the same
    /// measurement, not borrowed from the membrane experiment (whose 2.25 eV
    /// loss sits further from a wider zero-loss peak than the chip's 0.8 eV):
    /// with 4.6e-5 detected photons per electron and the Klyshko efficiencies
    /// `R_pe/R_p` = 57 % and `R_pe/R_e` = 0.11 % of reference 3, the
    /// loss window passed `4.6e-5·0.57/0.0011` = 2.38 % of the electrons. Of
    /// these, `0.025·0.57·(1 − 4.6e-5/0.025)` = 1.42 % were partners of
    /// generated but undetected photons (taken to pass like the detected
    /// ones), leaving 0.96 % of zero-loss tail. The writer keeps that tail
    /// and adds the partners its own chain fails to herald,
    /// `0.025·(1 − 0.5·0.9)·0.57` = 0.78 %. Both Klyshko efficiencies are
    /// approximate ("∼") in the article. Two simplifications, both below the
    /// precision of those efficiencies: the "tail" still contains the
    /// partners of the detected photons (2.6e-5 of the beam; removing them
    /// would give 0.017424 instead of 0.017450, 0.15 %), and the measured
    /// intrinsic generation probability (2.5 %) is read from the design
    /// point's `pair_probability`, which equals it by construction.
    pub fn chip_probe() -> Self {
        let design = HeraldChannel::design_point();
        let source = PairSource::photonic_chip_design_point();
        let collection_efficiency = 0.5;
        let electron_transmission = 0.57;
        // Feist et al. (reference 3): detected photons per electron and the
        // photon-side Klyshko efficiency R_pe/R_e.
        let (detected_per_electron, photon_klyshko) = (4.6e-5, 0.0011);
        let window_share = detected_per_electron * electron_transmission / photon_klyshko;
        let zero_loss_tail = window_share
            - source.pair_probability
                * (1.0 - detected_per_electron / source.pair_probability)
                * electron_transmission;
        Self {
            source,
            channel: HeraldChannel {
                collection_efficiency,
                electron_transmission,
                filter_leakage: zero_loss_tail
                    + source.pair_probability
                        * (1.0 - collection_efficiency * design.detector_efficiency)
                        * electron_transmission,
                ..design
            },
            optics: GhostOptics {
                electron_demagnification: 1.0,
                photon_magnification: 1.0,
                column_blur_nm: 2.0,
            },
            architecture: WriterArchitecture::ScannedProbe,
        }
    }

    /// Validate every part and the architecture's needs.
    pub fn validate(&self) -> Result<()> {
        self.source.validate()?;
        self.channel.validate()?;
        self.optics.validate()?;
        if self.architecture != WriterArchitecture::ScannedProbe && self.source.spatial.is_none() {
            return Err(invalid(
                "architecture",
                0.0,
                "a ghost writer (mask_bucket or addressed) needs a source with spatial \
                 correlation; a single-mode source can only drive a scanned probe",
            ));
        }
        Ok(())
    }

    /// rms distance at the wafer between an electron's address and its
    /// landing point: the demagnified position correlation and the column
    /// blur in quadrature for the ghost architectures, the column blur (the
    /// probe size) for a scanned probe.
    pub fn address_blur_nm(&self) -> Result<f64> {
        self.validate()?;
        Ok(match (self.architecture, &self.source.spatial) {
            (WriterArchitecture::ScannedProbe, _) | (_, None) => self.optics.column_blur_nm,
            (_, Some(correlation)) => self.optics.address_blur_nm(correlation),
        })
    }

    /// The counting budget for a pattern of the given open fraction, in
    /// `(0, 1]` for every architecture. A scanned probe accepts every herald
    /// (it only dwells on open pixels), so its budget is that of
    /// acceptance 1.
    pub fn budget(&self, open_fraction: f64) -> Result<HeraldingBudget> {
        self.validate()?;
        check_probability("open_fraction", open_fraction)?;
        let acceptance = match self.architecture {
            WriterArchitecture::ScannedProbe => 1.0,
            _ => open_fraction,
        };
        self.channel.budget(&self.source, acceptance)
    }

    /// Ghost image of a mask on a simulation grid (mask coordinates are
    /// wafer-scale, as everywhere in the crate).
    pub fn image(&self, mask: &Mask, grid: &GridConfig) -> Result<GhostImage> {
        let design = design_from_mask(mask, grid);
        let open_fraction = design.iter().sum::<f64>() / design.len() as f64;
        if open_fraction <= 0.0 {
            return Err(invalid("mask", 0.0, "the mask is fully opaque"));
        }
        let budget = self.budget(open_fraction)?;
        let blur = self.address_blur_nm()?;
        // Under a broad beam the unheralded electrons of the opened gates
        // spread over the field; a probe puts them on the address, where they
        // follow the pattern.
        let background = match self.architecture {
            WriterArchitecture::ScannedProbe => 0.0,
            _ => budget.gates.background_ratio(budget.acceptance),
        };
        let ideal = ghost_image(&design, grid.pixel_nm, blur, 0.0)?;
        check_non_negative("background_ratio", background)?;
        let image = ideal.mapv(|v| (v + background) / (1.0 + background));
        let half = 0.5 * grid.size as f64 * grid.pixel_nm;
        let wrap = |data: Array2<f64>| Grid2D {
            data,
            x_min_nm: -half,
            x_max_nm: half,
            y_min_nm: -half,
            y_max_nm: half,
        };
        Ok(GhostImage {
            contrast: michelson(&image),
            ideal_contrast: michelson(&ideal),
            image: wrap(image),
            ideal: wrap(ideal),
            open_fraction,
            background_ratio: background,
            address_blur_nm: blur,
            budget,
        })
    }

    /// Monte Carlo exposure of a mask with this writer's dose control and
    /// with the Poisson reference ([`simulate_counted_exposure`]).
    pub fn expose(
        &self,
        mask: &Mask,
        grid: &GridConfig,
        exposure: &CountedExposure,
    ) -> Result<CountedExposureResult> {
        let design = design_from_mask(mask, grid);
        let open_fraction = design.iter().sum::<f64>() / design.len() as f64;
        if open_fraction <= 0.0 {
            return Err(invalid("mask", 0.0, "the mask is fully opaque"));
        }
        let budget = self.budget(open_fraction)?;
        simulate_counted_exposure(
            &design,
            grid.pixel_nm,
            self.address_blur_nm()?,
            &budget.gates,
            self.architecture.dose_control(),
            exposure,
        )
    }

    /// Electrons per second that land on the exposed resist:
    /// `R_g·(q + a·(μ_a + ρ))` ([`GateStatistics::exposed_per_gate`]) at the
    /// budget's acceptance `a`. Under a broad beam the rest of the stray
    /// electrons falls on the unexposed part of the field; a scanned probe
    /// has acceptance 1 and puts every electron on its address.
    fn exposed_rate_hz(budget: &HeraldingBudget) -> f64 {
        budget.gate_rate_hz * budget.gates.exposed_per_gate(budget.acceptance)
    }

    /// Strict-completion factor of this writer at a budget's acceptance:
    /// [`quota_fill_time_factor`] for [`WriterArchitecture::Addressed`] (its
    /// field is done when the slowest of its open pixels has met its quota),
    /// 1 for the other architectures. `N` = gates per clear address pixel at
    /// this dose, `M` = acceptance × field area / pixel area (at least 1).
    fn fill_time_factor(
        &self,
        budget: &HeraldingBudget,
        dose_uc_cm2: f64,
        address_pixel_nm: f64,
    ) -> Result<f64> {
        match (self.architecture, &self.source.spatial) {
            (WriterArchitecture::Addressed, Some(correlation)) => {
                let pixel_area = address_pixel_nm * address_pixel_nm;
                let gates = dose_uc_cm2 * ELECTRONS_PER_NM2_PER_UC_CM2 * pixel_area
                    / budget.gates.exposed_per_gate(budget.acceptance);
                let field_area =
                    std::f64::consts::PI * self.optics.field_radius_nm(correlation).powi(2);
                quota_fill_time_factor(
                    gates,
                    (budget.acceptance * field_area / pixel_area).max(1.0),
                )
            }
            _ => Ok(1.0),
        }
    }

    /// Seconds to deliver `dose_uc_cm2` (positive) to `area_um2`
    /// (non-negative) of exposed resist for a pattern of the given open
    /// fraction on address pixels of `address_pixel_nm` (positive): the
    /// clear-field charge over the rate at which electrons land on the
    /// exposed resist, `t = n̄·A / (R_g·(q + a·(μ_a + ρ)))`, times the
    /// strict-completion factor of an addressed writer. Under a broad beam
    /// (`mask_bucket`, `addressed`) only the share `a` of the stray
    /// electrons lands on the pattern, so the mean time is longer than
    /// charge over the delivered current by
    /// `(q + μ_a + ρ)/(q + a·(μ_a + ρ))`; a scanned probe (`a` → 1) has no
    /// such factor. An addressed field waits for its slowest open pixel
    /// ([`quota_fill_time_factor`]: at the design point and 100 µC/cm², × 2.58
    /// for a fully open field and × 2.51 for a half-open pattern); the mask
    /// and bucket detector and the scanned probe do not (the pixel only
    /// enters through that factor).
    pub fn write_time_s(
        &self,
        dose_uc_cm2: f64,
        area_um2: f64,
        open_fraction: f64,
        address_pixel_nm: f64,
    ) -> Result<f64> {
        check_positive("dose_uc_cm2", dose_uc_cm2)?;
        check_non_negative("area_um2", area_um2)?;
        check_positive("address_pixel_nm", address_pixel_nm)?;
        let budget = self.budget(open_fraction)?;
        let factor = self.fill_time_factor(&budget, dose_uc_cm2, address_pixel_nm)?;
        Ok(dose_uc_cm2 * ELECTRONS_PER_NM2_PER_UC_CM2 * area_um2 * 1e6
            / Self::exposed_rate_hz(&budget)
            * factor)
    }

    /// The writer's physics as named quantities (kinematics, correlations,
    /// counting budget, shot noise and write time) for a pattern of the
    /// given open fraction, exposed with `exposure` on address pixels of
    /// `address_pixel_nm`. Informational, like a source's derived
    /// quantities. Entries that do not apply are absent: the witness and
    /// field entries without spatial correlation, the field entries for a
    /// scanned probe, `mask_scale` except for `mask_bucket`, and
    /// `wafer_time` / `wafer_time_years` when the budget at full acceptance
    /// does not exist (its gates would overlap).
    pub fn derived_quantities(
        &self,
        open_fraction: f64,
        address_pixel_nm: f64,
        exposure: &CountedExposure,
    ) -> Result<Vec<DerivedQuantity>> {
        exposure.validate()?;
        check_positive("address_pixel_nm", address_pixel_nm)?;
        let budget = self.budget(open_fraction)?;
        let blur = self.address_blur_nm()?;
        let source = &self.source;
        let mut q = vec![
            DerivedQuantity::new(
                "electron_beta",
                source.beta(),
                "-",
                "v/c of the beam electrons",
            ),
            DerivedQuantity::new(
                "electron_wavelength",
                source.electron_wavelength_pm(),
                "pm",
                "relativistic de Broglie wavelength hc / sqrt(T (T + 2 m c^2))",
            ),
            DerivedQuantity::new(
                "photon_energy",
                source.photon_energy_ev(),
                "eV",
                "hc / lambda: the energy the heralded electron lost",
            ),
            DerivedQuantity::new(
                "electron_rate",
                budget.electron_rate_hz,
                "1/s",
                "beam current / e at the emitter",
            ),
            DerivedQuantity::new(
                "pair_rate",
                budget.pair_rate_hz,
                "1/s",
                "electron rate x pair probability (photons into the collection optics)",
            ),
        ];
        if let (Some(correlation), Some(witness)) = (&source.spatial, source.witness()) {
            q.push(DerivedQuantity::new(
                "recoil_angle",
                source.recoil_angle_urad().unwrap_or(f64::NAN),
                "urad",
                "largest electron deflection by a collected photon, k_photon NA / k_e",
            ));
            q.push(DerivedQuantity::new(
                "position_correlation",
                witness.position_correlation_nm,
                "nm",
                "rms width of x_e - x_photon at the emitter",
            ));
            q.push(DerivedQuantity::new(
                "momentum_correlation",
                witness.momentum_correlation_per_um,
                "rad/um",
                "rms width of k_e + k_photon",
            ));
            q.push(DerivedQuantity::new(
                "epr_variance_product",
                witness.variance_product,
                "-",
                "(position x momentum correlation)^2; separable states >= 1 \
                 (Mancini-Giovannetti-Vitali-Tombesi)",
            ));
            q.push(DerivedQuantity::new(
                "schmidt_number",
                witness.schmidt_number,
                "-",
                "per transverse axis, of the PURE double-Gaussian state with this product, \
                 (u + 1/u)/2; a measured (mixed) state does not fix its mode count",
            ));
            if self.architecture != WriterArchitecture::ScannedProbe {
                q.push(DerivedQuantity::new(
                    "field_diameter",
                    2.0 * self.optics.field_radius_nm(correlation),
                    "nm",
                    "illuminated emitter disc / electron demagnification",
                ));
                q.push(DerivedQuantity::new(
                    "resolvable_spots",
                    self.optics.resolvable_spots(correlation),
                    "-",
                    "field area / (4 pi address_blur^2)",
                ));
            }
            if self.architecture == WriterArchitecture::MaskBucket {
                q.push(DerivedQuantity::new(
                    "mask_scale",
                    self.optics.mask_scale(),
                    "-",
                    "mask feature size per wafer feature size (photon magnification x \
                     electron demagnification)",
                ));
            }
        }
        let density = exposure.electrons_per_nm2();
        let control = self.architecture.dose_control();
        let noise_ratio = predicted_noise_ratio(
            control,
            &budget.gates,
            budget.acceptance,
            address_pixel_nm,
            blur,
            exposure.resist_blur_nm,
        );
        let (pixel_fano, pixel_fano_note) = match control {
            DoseControl::Poisson => (
                1.0,
                "Fano factor of the electrons in one address pixel: 1, a bucket detector does \
                 not count electrons per pixel",
            ),
            DoseControl::Counted => (
                budget.gates.broad_beam_fano(budget.acceptance),
                "Fano factor of the electrons in a clear address pixel, 1 - q^2/(q + a (mu_a + \
                 rho)): the stray electrons spread over the field and reach a pixel as a thinned \
                 Poisson background",
            ),
            DoseControl::CountedProbe => (
                budget.fano_factor,
                "Fano factor of the electrons in a clear address pixel: every electron of a gate \
                 lands on the probe's address, so it is the Fano factor of the gates",
            ),
        };
        let poisson_edge = shot_noise_edge_sigma_nm(density, blur, exposure.resist_blur_nm);
        // Image background of this writer (none for a probe): the roughness
        // closed form assumes it small.
        let background = match self.architecture {
            WriterArchitecture::ScannedProbe => 0.0,
            _ => budget.gates.background_ratio(budget.acceptance),
        };
        // The charge of a fully exposed wafer at the writer's full current:
        // every herald accepted, whatever the open fraction of this pattern
        // (a fully exposed wafer receives every delivered electron). Absent
        // when that budget does not exist (gates overlap at full acceptance).
        // Times the strict-completion factor of a fully open field.
        let fill_factor = self.fill_time_factor(&budget, exposure.dose_uc_cm2, address_pixel_nm)?;
        let wafer_time = match self.budget(1.0) {
            Ok(full) => Some(
                exposure.dose_uc_cm2 * 1e-6 * WAFER_300MM_AREA_CM2
                    / (full.delivered_current_pa * 1e-12)
                    * self.fill_time_factor(&full, exposure.dose_uc_cm2, address_pixel_nm)?,
            ),
            Err(_) => None,
        };
        q.extend([
            DerivedQuantity::new(
                "address_blur",
                blur,
                "nm",
                "rms distance between an electron's address and where it lands, at the wafer",
            ),
            DerivedQuantity::new(
                "herald_rate",
                budget.herald_rate_hz,
                "1/s",
                "pairs x collection x detector efficiency x pattern acceptance",
            ),
            DerivedQuantity::new(
                "gate_duty",
                budget.gate_duty,
                "-",
                "gate rate x gate window (fraction of the time the gate is open)",
            ),
            DerivedQuantity::new(
                "delivery_probability",
                budget.gates.delivery_probability,
                "-",
                "partner electrons delivered per gate (true herald, captured, transmitted)",
            ),
            DerivedQuantity::new(
                "accidentals_per_gate",
                budget.gates.accidentals_per_gate,
                "-",
                "unrelated electrons inside one gate window",
            ),
            DerivedQuantity::new(
                "background_fraction",
                budget.background_fraction,
                "-",
                if control == DoseControl::CountedProbe {
                    "delivered electrons that are not heralded partners (a probe puts them on its \
                     address, so they follow the pattern)"
                } else {
                    "delivered electrons that are not heralded partners (under a broad beam they \
                     carry no pattern)"
                },
            ),
            DerivedQuantity::new(
                "fano_factor",
                budget.fano_factor,
                "-",
                "variance / mean of all the electrons delivered by a fixed number of gates, \
                 wherever they land (1 = Poisson)",
            ),
            DerivedQuantity::new("pixel_fano_factor", pixel_fano, "-", pixel_fano_note),
            DerivedQuantity::new(
                "delivered_current",
                budget.delivered_current_pa,
                "pA",
                "current that reaches the resist",
            ),
            DerivedQuantity::new(
                "electrons_per_nm2",
                density,
                "1/nm^2",
                "clear-field primary electrons at the requested dose",
            ),
            DerivedQuantity::new(
                "noise_variance_ratio",
                noise_ratio,
                "-",
                if control.is_counted() {
                    "dose-noise variance / Poisson after the resist blur (closed form)"
                } else {
                    "dose-noise variance / Poisson: 1, a bucket detector does not count \
                     electrons per pixel"
                },
            ),
            DerivedQuantity::new(
                "ler_poisson_3sigma",
                3.0 * poisson_edge,
                "nm",
                &format!(
                    "shot-noise edge roughness of a Poisson exposure (isolated full-contrast edge \
                     at half dose, linearized; assumes an image background beta << 1, here \
                     beta = {background:.3e})"
                ),
            ),
            DerivedQuantity::new(
                "ler_writer_3sigma",
                3.0 * poisson_edge * noise_ratio.max(0.0).sqrt(),
                "nm",
                &format!(
                    "the same for this writer's dose control (sqrt of the noise-variance ratio; \
                     beta << 1 assumed, here beta = {background:.3e})"
                ),
            ),
            DerivedQuantity::new(
                "equivalent_poisson_dose",
                if noise_ratio > 0.0 {
                    exposure.dose_uc_cm2 / noise_ratio
                } else {
                    f64::INFINITY
                },
                "uC/cm^2",
                "dose at which a Poisson exposure has the same dose noise after the resist blur \
                 (requested dose / noise-variance ratio)",
            ),
            DerivedQuantity::new(
                "time_per_um2",
                density * 1e6 / Self::exposed_rate_hz(&budget) * fill_factor,
                "s",
                if self.architecture == WriterArchitecture::Addressed {
                    "time to deliver the dose to 1 um^2 of exposed resist at this open fraction: \
                     electrons per um^2 / (gate rate x (q + a (mu_a + rho))), the electrons that \
                     land on the exposed resist, x quota_fill_time_factor (the field waits for \
                     its slowest pixel)"
                } else {
                    "time to deliver the dose to 1 um^2 of exposed resist at this open fraction: \
                     electrons per um^2 / (gate rate x (q + a (mu_a + rho))), the electrons that \
                     land on the exposed resist"
                },
            ),
        ]);
        if self.architecture == WriterArchitecture::Addressed {
            q.push(DerivedQuantity::new(
                "quota_fill_time_factor",
                fill_factor,
                "-",
                "E[max of M Gamma(N)]/N: how much longer a field takes than its mean pixel when \
                 it waits for the slowest of its M open pixels to meet a quota of N gates \
                 (strict completion)",
            ));
        }
        if let Some(wafer_time) = wafer_time {
            q.extend([
                DerivedQuantity::new(
                    "wafer_time",
                    wafer_time,
                    "s",
                    if self.architecture == WriterArchitecture::Addressed {
                        "dose x 300 mm wafer area / the current delivered with every herald \
                         accepted, x the quota fill-time factor of a fully open field (no \
                         other overheads)"
                    } else {
                        "dose x 300 mm wafer area / the current delivered with every herald \
                         accepted (charge over current; no overheads)"
                    },
                ),
                DerivedQuantity::new(
                    "wafer_time_years",
                    wafer_time / 3.155_76e7,
                    "yr",
                    "the same in Julian years",
                ),
            ]);
        }
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    //! Fixture numbers were computed independently of this module with
    //! NumPy and the Python standard library (closed forms re-derived,
    //! Gauss–Legendre and brute-force quadrature, a separate Monte Carlo);
    //! the comments name what each fixture is.

    use super::*;
    use approx::assert_relative_eq;

    fn dq(list: &[DerivedQuantity], name: &str) -> f64 {
        list.iter()
            .find(|q| q.name == name)
            .unwrap_or_else(|| panic!("missing derived quantity {name}"))
            .value
    }

    /// A design with one opaque line of `line_px` columns through the field
    /// centre (open elsewhere), uniform along y.
    fn line_design(ny: usize, nx: usize, line_px: usize) -> Array2<f64> {
        let lo = (nx - line_px) / 2;
        Array2::from_shape_fn((ny, nx), |(_, col)| {
            if (lo..lo + line_px).contains(&col) {
                0.0
            } else {
                1.0
            }
        })
    }

    fn lossy(q: f64) -> GateStatistics {
        GateStatistics {
            delivery_probability: q,
            accidentals_per_gate: 0.0,
            leakage_per_gate: 0.0,
        }
    }

    #[test]
    fn test_error_function_fixtures() {
        // math.erf (C library) values.
        for (x, expected) in [
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_8),
            (2.0, 0.995_322_265_018_952_7),
            (-1.5, -0.966_105_146_475_310_8),
            (3.5, 0.999_999_256_901_627_6),
            (5.0, 0.999_999_999_998_462_6),
        ] {
            assert_relative_eq!(erf(x), expected, epsilon = 2e-15);
        }
        assert_eq!(erf(0.0), 0.0);
        assert_eq!(erf(7.0), 1.0);
        assert_eq!(erf(-9.0), -1.0);
        assert!(erf(f64::NAN).is_nan());
        assert_relative_eq!(normal_cdf(1.96), 0.975_002_104_851_779_6, epsilon = 1e-15);
        assert_relative_eq!(normal_cdf(0.0), 0.5, epsilon = 1e-15);
    }

    #[test]
    fn test_dose_conversion_constant() {
        // 1e-6 C / 1.602176634e-19 C / 1e14 nm^2.
        assert_relative_eq!(
            ELECTRONS_PER_NM2_PER_UC_CM2,
            0.062_415_090_744_608,
            max_relative = 1e-13
        );
        assert_relative_eq!(
            WAFER_300MM_AREA_CM2,
            std::f64::consts::PI * 225.0,
            max_relative = 1e-15
        );
        assert_relative_eq!(
            CountedExposure::default().electrons_per_nm2(),
            6.241_509_074_460_8,
            max_relative = 1e-13
        );
    }

    /// The witness evaluated at the published correlation widths reproduces
    /// the published product: 1.164 µm × 0.487 µm⁻¹ → 0.321 (journal
    /// version, reported as ≤ 0.321 ± 0.027); 1.448 µm × 0.489 µm⁻¹ → 0.501
    /// (preprint, reported as 0.502 ± 0.047).
    #[test]
    fn test_witness_reproduces_published_products() {
        let w = epr_witness(1164.0, 0.487).unwrap();
        assert_relative_eq!(w.uncertainty_product, 0.566_868, max_relative = 1e-12);
        assert_relative_eq!(w.variance_product, 0.321_339_329_424, max_relative = 1e-12);
        assert!((w.variance_product - 0.321).abs() < 0.027);
        assert!(w.entangled);
        // Entangled by the separability criterion, but the correlation widths
        // alone do not reach Reid's stricter bound (product < 1/2).
        assert!(!w.steering);
        // Pure double-Gaussian state with this product: K = (u + 1/u)/2 per
        // axis (checked against the eigenvalues of the reduced density
        // matrix on a grid: 1.165474), 1.3583 for both axes.
        assert_relative_eq!(w.schmidt_number, 1.165_473_557_710, max_relative = 1e-11);
        assert_relative_eq!(
            w.schmidt_number.powi(2),
            1.358_328_613_721,
            max_relative = 1e-11
        );
        assert_eq!(PairSource::tu_wien_2026().witness(), Some(w));

        let preprint = epr_witness(1448.0, 0.489).unwrap();
        assert_relative_eq!(
            preprint.variance_product,
            0.501_365_957_184,
            max_relative = 1e-12
        );
        assert!((preprint.variance_product - 0.502).abs() < 0.047);
    }

    #[test]
    fn test_witness_limits_and_validation() {
        // u = 1: a product of two minimum-uncertainty packets saturates the bound.
        let product_state = epr_witness(1000.0, 1.0).unwrap();
        assert_relative_eq!(product_state.variance_product, 1.0, max_relative = 1e-14);
        assert!(!product_state.entangled);
        assert_eq!(product_state.schmidt_number, 1.0);
        let weak = epr_witness(2000.0, 1.0).unwrap();
        assert!(!weak.entangled && !weak.steering);
        assert_eq!(weak.schmidt_number, 1.0);
        // u = 0.1: steering as well; K = (0.1 + 10)/2 = 5.05 per axis.
        let strong = epr_witness(100.0, 1.0).unwrap();
        assert!(strong.entangled && strong.steering);
        assert_relative_eq!(strong.schmidt_number, 5.05, max_relative = 1e-12);
        // Exactly at the steering bound the flag is off (strict inequality).
        assert!(!epr_witness(500.0, 1.0).unwrap().steering);
        assert!(epr_witness(0.0, 1.0).is_err());
        assert!(epr_witness(100.0, -1.0).is_err());
        assert!(epr_witness(f64::NAN, 1.0).is_err());
        assert!(PairSource::photonic_chip_2022().witness().is_none());
    }

    #[test]
    fn test_diffraction_limit_and_uncertainty_floors() {
        // Airy FWHM 0.514497 λ/NA → Gaussian σ = 0.218487 λ/NA.
        assert_relative_eq!(
            diffraction_limited_correlation_nm(550.0, 0.17),
            706.868_905_999,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            diffraction_limited_correlation_nm(550.0, 0.58),
            207.185_713_827,
            max_relative = 1e-10
        );
        // λ/(4π·NA) (the Δk₊ → 0 value), the rigorous 1/(4π·NA/λ + Δk₊)
        // and 1/R.
        assert_relative_eq!(
            position_correlation_floor_nm(550.0, 0.17),
            257.456_525_590,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            position_correlation_bound_nm(550.0, 0.17, 0.487),
            228.772_700_589,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            position_correlation_bound_nm(550.0, 0.58, 0.501_064_658_772),
            72.712_076_325,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            position_correlation_bound_nm(550.0, 0.17, 0.0),
            position_correlation_floor_nm(550.0, 0.17),
            max_relative = 1e-14
        );
        assert_relative_eq!(
            momentum_correlation_floor_per_um(11.5),
            0.086_956_521_739,
            max_relative = 1e-10
        );
        // The measured widths of the experiment sit above both floors, and
        // 1.65x above its own scalar-Airy reference.
        let s = PairSource::tu_wien_2026().spatial.unwrap();
        assert!(s.position_correlation_nm > position_correlation_floor_nm(550.0, 0.17));
        assert!(
            s.momentum_correlation_per_um
                > momentum_correlation_floor_per_um(s.illuminated_radius_um)
        );
        assert_relative_eq!(
            s.position_correlation_nm / diffraction_limited_correlation_nm(550.0, 0.17),
            1.6467,
            max_relative = 1e-4
        );
    }

    #[test]
    fn test_membrane_constructor_derives_the_correlations() {
        // k_e = 2π/λ_e = 2.505323e6 rad/µm at 200 keV, so an rms divergence
        // of 0.194386 µrad is Δk₊ = 0.487 rad/µm (the measured width: the
        // experiment quotes ~500 nrad FWHM = 0.21 µrad rms).
        let source =
            PairSource::membrane(200.0, 10.0, 550.0, 0.17, 0.194_386_090, 11.5, 1e-6).unwrap();
        let s = source.spatial.unwrap();
        assert_relative_eq!(s.momentum_correlation_per_um, 0.487, max_relative = 1e-8);
        assert_relative_eq!(
            s.position_correlation_nm,
            706.868_905_999,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            source.divergence_urad().unwrap(),
            0.194_386_090,
            max_relative = 1e-8
        );
        // Kinematics (NumPy): λ_e = 2.507934 pm, recoil k_γ·NA/k_e = 0.775 µrad,
        // photon 2.2543 eV, 10 pA = 6.2415e7 electrons/s.
        assert_relative_eq!(
            source.electron_wavelength_pm(),
            2.507_933_935_144_956,
            max_relative = 1e-12
        );
        assert_relative_eq!(source.beta(), 0.695_314_471_262_745, max_relative = 1e-12);
        assert_relative_eq!(source.gamma(), 1.391_390_236_712, max_relative = 1e-11);
        assert_relative_eq!(
            source.recoil_angle_urad().unwrap(),
            0.775_179_580,
            max_relative = 1e-8
        );
        assert_relative_eq!(
            source.photon_energy_ev(),
            2.254_258_055,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            source.electron_rate_hz(),
            6.241_509_074e7,
            max_relative = 1e-9
        );
        assert_relative_eq!(source.pair_rate_hz(), 62.415_090_74, max_relative = 1e-9);
        // The scalar-Airy reference photon arm at NA 0.17 would give
        // (0.706869 × 0.487)² = 0.1185.
        assert_relative_eq!(
            source.witness().unwrap().variance_product,
            (0.706_868_905_999_f64 * 0.487).powi(2),
            max_relative = 1e-8
        );
        // Halving the divergence halves Δk₊; doubling the NA halves Δx₋.
        let tighter =
            PairSource::membrane(200.0, 10.0, 550.0, 0.34, 0.097_193_045, 11.5, 1e-6).unwrap();
        let t = tighter.spatial.unwrap();
        assert_relative_eq!(t.momentum_correlation_per_um, 0.2435, max_relative = 1e-8);
        assert_relative_eq!(
            t.position_correlation_nm,
            353.434_452_999_5,
            max_relative = 1e-10
        );
    }

    #[test]
    fn test_source_validation_enforces_the_floors() {
        let ok = PairSource::tu_wien_2026();
        assert!(ok.validate().is_ok());
        let spatial = ok.spatial.unwrap();
        // Position correlation below the rigorous floor 1/(4π·NA/λ + Δk₊) =
        // 228.8 nm; between it and the Δk₊ → 0 value λ/(4π·NA) = 257 nm the
        // state is allowed.
        let with_position = |position_correlation_nm: f64| PairSource {
            spatial: Some(SpatialCorrelation {
                position_correlation_nm,
                ..spatial
            }),
            ..ok
        };
        assert!(with_position(200.0).validate().is_err());
        assert!(with_position(228.7).validate().is_err());
        assert!(with_position(228.8).validate().is_ok());
        assert!(with_position(240.0).validate().is_ok());
        // Momentum correlation below 1/R = 0.087 rad/µm.
        let too_parallel = PairSource {
            spatial: Some(SpatialCorrelation {
                momentum_correlation_per_um: 0.05,
                ..spatial
            }),
            ..ok
        };
        assert!(too_parallel.validate().is_err());
        // The constructor rejects a divergence below the diffraction limit of
        // the illuminated disc (0.0347 µrad for R = 11.5 µm at 200 keV).
        assert!(PairSource::membrane(200.0, 10.0, 550.0, 0.17, 0.03, 11.5, 1e-6).is_err());
        assert!(PairSource::membrane(200.0, 10.0, 550.0, 0.17, 0.04, 11.5, 1e-6).is_ok());
        for bad in [
            PairSource {
                electron_energy_kev: 0.0,
                ..ok
            },
            PairSource {
                beam_current_pa: -1.0,
                ..ok
            },
            PairSource {
                photon_wavelength_nm: f64::NAN,
                ..ok
            },
            PairSource {
                pair_probability: 0.0,
                ..ok
            },
            PairSource {
                pair_probability: 1.5,
                ..ok
            },
            PairSource {
                spatial: Some(SpatialCorrelation {
                    collection_na: 1.2,
                    ..spatial
                }),
                ..ok
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(PairSource::membrane(200.0, 10.0, 550.0, 0.0, 0.2, 11.5, 1e-6).is_err());
        assert!(PairSource::guided_mode(120.0, 46.0, 1550.0, 2.0).is_err());
        assert!(PairSource::photonic_chip_2022().validate().is_ok());
        assert!(PairSource::photonic_chip_design_point().validate().is_ok());
        assert!(PairSource::membrane_design_point().validate().is_ok());
        assert!(PairSource::photonic_chip_2022()
            .recoil_angle_urad()
            .is_none());
    }

    #[test]
    fn test_capture_probability_fixtures() {
        // erf(τ / (2√2 σ_t)) from math.erf.
        let channel = |gate: f64, jitter: f64| HeraldChannel {
            gate_window_ps: gate,
            timing_jitter_ps: jitter,
            ..HeraldChannel::ideal()
        };
        assert_relative_eq!(
            channel(100.0, 20.0).capture_probability(),
            0.987_580_669_348,
            max_relative = 1e-11
        );
        assert_relative_eq!(
            channel(100.0, 100.0).capture_probability(),
            0.382_924_922_548,
            max_relative = 1e-11
        );
        assert_eq!(channel(100.0, 0.0).capture_probability(), 1.0);
    }

    /// Every rate of the budget against an independent re-derivation.
    #[test]
    fn test_budget_fixtures() {
        let source = PairSource::membrane(200.0, 1000.0, 550.0, 0.58, 0.2, 100.0, 3.6e-5).unwrap();
        let channel = HeraldChannel {
            collection_efficiency: 0.3,
            detector_efficiency: 0.9,
            dark_count_rate_hz: 100.0,
            gate_window_ps: 100.0,
            timing_jitter_ps: 20.0,
            blanker_leakage: 1e-6,
            filter_leakage: 1.0,
            electron_transmission: 0.5,
        };
        let b = channel.budget(&source, 0.5).unwrap();
        let tol = 1e-9;
        assert_relative_eq!(b.electron_rate_hz, 6.241_509_074e9, max_relative = tol);
        assert_relative_eq!(b.pair_rate_hz, 2.246_943_267e5, max_relative = tol);
        assert_relative_eq!(b.herald_rate_hz, 3.033_373_410e4, max_relative = tol);
        assert_relative_eq!(b.gate_rate_hz, 3.043_373_410e4, max_relative = tol);
        assert_relative_eq!(b.gate_duty, 3.043_373_410e-6, max_relative = tol);
        assert_relative_eq!(b.capture_probability, 0.987_580_669_3, max_relative = tol);
        assert_relative_eq!(
            b.gates.delivery_probability,
            0.492_167_824_8,
            max_relative = tol
        );
        assert_relative_eq!(
            b.gates.accidentals_per_gate,
            0.624_150_907_4,
            max_relative = tol
        );
        assert_relative_eq!(
            b.gates.leakage_per_gate,
            0.205_084_596_5,
            max_relative = tol
        );
        assert_relative_eq!(b.fano_factor, 0.848_517_502_8, max_relative = tol);
        assert_relative_eq!(b.signal_rate_hz, 1.497_850_471e4, max_relative = tol);
        assert_relative_eq!(b.accidental_rate_hz, 1.899_524_276e4, max_relative = tol);
        assert_relative_eq!(b.leakage_rate_hz, 6.241_490_079e3, max_relative = tol);
        assert_relative_eq!(b.delivered_rate_hz, 4.021_523_755e4, max_relative = tol);
        assert_relative_eq!(b.background_fraction, 0.627_541_558_2, max_relative = tol);
        assert_relative_eq!(
            b.coincidence_to_accidental,
            0.593_519_962_0,
            max_relative = tol
        );
        assert_relative_eq!(b.delivered_current_pa, 6.443_191_393e-3, max_relative = tol);
        // Without an energy filter a 100 ps gate at 1 nA holds 0.62 unrelated
        // electrons: the background is 63 % of the dose.
        assert!(b.background_fraction > 0.6);

        // The lossless channel counts every electron: F = 0, no background,
        // and the delivered current is the pair current (1e-3 × 10 pA).
        let pairs = PairSource {
            beam_current_pa: 10.0,
            pair_probability: 1e-3,
            ..source
        };
        let ideal = HeraldChannel::ideal().budget(&pairs, 1.0).unwrap();
        assert_relative_eq!(ideal.gates.delivery_probability, 1.0, max_relative = 1e-15);
        assert_eq!(ideal.fano_factor, 0.0);
        assert_eq!(ideal.background_fraction, 0.0);
        assert!(ideal.coincidence_to_accidental.is_infinite());
        assert_relative_eq!(ideal.delivered_current_pa, 0.01, max_relative = 1e-12);
    }

    #[test]
    fn test_budget_scaling_and_validation() {
        let source = PairSource::membrane_design_point();
        let channel = HeraldChannel::design_point();
        let half = channel.budget(&source, 0.5).unwrap();
        let full = channel.budget(&source, 1.0).unwrap();
        // The herald rate is linear in the acceptance; accidentals per gate
        // do not depend on it.
        assert_relative_eq!(
            full.herald_rate_hz,
            2.0 * half.herald_rate_hz,
            max_relative = 1e-12
        );
        assert_eq!(
            full.gates.accidentals_per_gate,
            half.gates.accidentals_per_gate
        );
        // Accidentals per gate are linear in the beam current and in the gate.
        let brighter = PairSource {
            beam_current_pa: 2.0 * source.beam_current_pa,
            ..source
        };
        assert_relative_eq!(
            channel
                .budget(&brighter, 0.5)
                .unwrap()
                .gates
                .accidentals_per_gate,
            2.0 * half.gates.accidentals_per_gate,
            max_relative = 1e-12
        );
        // A gate that never closes is rejected: 1e5 gates/s × 20 µs > 1.
        let slow = HeraldChannel {
            gate_window_ps: 2e7,
            ..channel
        };
        assert!(slow.budget(&source, 0.5).is_err());
        assert!(channel.budget(&source, 0.0).is_err());
        assert!(channel.budget(&source, 1.5).is_err());
        for bad in [
            HeraldChannel {
                detector_efficiency: 0.0,
                ..channel
            },
            HeraldChannel {
                collection_efficiency: 1.1,
                ..channel
            },
            HeraldChannel {
                dark_count_rate_hz: -1.0,
                ..channel
            },
            HeraldChannel {
                gate_window_ps: 0.0,
                ..channel
            },
            HeraldChannel {
                timing_jitter_ps: -1.0,
                ..channel
            },
            HeraldChannel {
                blanker_leakage: 2.0,
                ..channel
            },
            HeraldChannel {
                filter_leakage: -0.1,
                ..channel
            },
            HeraldChannel {
                electron_transmission: 0.0,
                ..channel
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        // Current at which accidentals are 1 % of the partners:
        // e·p_c·η_e / (100 · 100 ps · 4.8e-3) = 1154 pA.
        assert_relative_eq!(
            channel.current_limit_pa(100.0),
            1_153.744_865_452,
            max_relative = 1e-9
        );
        assert!(HeraldChannel::ideal().current_limit_pa(100.0).is_infinite());
    }

    /// The experiment preset returns the rates the article reports: about
    /// 150 photon counts per second of which about 20 are signal, about 7
    /// coincidences per second behind the grating and about 14 without it, a
    /// 1.5e-2 chance of an unrelated electron inside a window, and false
    /// coincidences of a few per second (2.2 here; about 3 expected, 2.5–3.5
    /// observed).
    #[test]
    fn test_tu_wien_preset_returns_the_reported_rates() {
        let writer = HeraldedWriter::tu_wien_2026();
        let grating = writer.budget(0.5).unwrap();
        assert_relative_eq!(grating.herald_rate_hz, 19.972_829_04, max_relative = 1e-9);
        assert_relative_eq!(grating.gate_rate_hz, 149.972_829_0, max_relative = 1e-9);
        assert_relative_eq!(grating.signal_rate_hz, 6.990_490_163, max_relative = 1e-9);
        assert_relative_eq!(
            grating.gates.accidentals_per_gate,
            0.014_979_621_78,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            grating.accidental_rate_hz,
            2.246_536_256,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            grating.background_fraction,
            0.243_209_898_3,
            max_relative = 1e-9
        );
        assert_eq!(grating.leakage_rate_hz, 0.0);
        assert!((6.5..7.5).contains(&grating.signal_rate_hz));
        assert!((1.5..4.0).contains(&grating.accidental_rate_hz));
        let open = writer.budget(1.0).unwrap();
        assert_relative_eq!(open.signal_rate_hz, 13.980_980_33, max_relative = 1e-9);
        // Post-selected coincidences behind a bucket detector are not a
        // counted dose: with 130 dark counts per 20 heralds F stays near 1.
        assert_relative_eq!(grating.fano_factor, 0.964_724_718_5, max_relative = 1e-9);
        // Sample-plane ghost image: the correlation width is the blur.
        assert_relative_eq!(
            writer.address_blur_nm().unwrap(),
            1164.0,
            max_relative = 1e-15
        );
        let optics = GhostOptics::tu_wien_2026();
        let spatial = writer.source.spatial.unwrap();
        // (11.5 µm / (2 × 1.164 µm))² = 24.4 resolvable spots in the beam.
        assert_relative_eq!(
            optics.resolvable_spots(&spatial),
            24.402_241_943,
            max_relative = 1e-9
        );
        assert_relative_eq!(optics.field_radius_nm(&spatial), 11_500.0);
    }

    /// The experiment's near-field mask: a 38.5 µm grating imaged 9.5× onto
    /// the sample is a 4.0526 µm period there; a Gaussian correlation of
    /// 1.164 µm leaves a first-harmonic visibility (4/π)·exp(−2π²σ²/p²) =
    /// 0.2499 (the article states no visibility; this is the model's value).
    #[test]
    fn test_ghost_image_of_the_experiment_grating() {
        let period_nm = 38_500.0 / 9.5;
        let pixel_nm = period_nm / 64.0;
        let design =
            Array2::from_shape_fn((4, 256), |(_, col)| if col % 64 < 32 { 1.0 } else { 0.0 });
        let image = ghost_image(&design, pixel_nm, 1164.0, 0.0).unwrap();
        // Pixel averaging and the half-pixel offset of the sample points cost
        // 0.15 % of the first harmonic.
        assert_relative_eq!(michelson(&image), 0.249_864, max_relative = 3e-3);
        assert_relative_eq!(
            image.iter().sum::<f64>() / image.len() as f64,
            0.5,
            max_relative = 1e-12
        );
        // A correlation as wide as the period erases the image.
        let washed = ghost_image(&design, pixel_nm, period_nm, 0.0).unwrap();
        assert!(michelson(&washed) < 1e-6);
    }

    #[test]
    fn test_counted_fano_fixtures_and_limits() {
        // Closed form, cross-checked against a separate NumPy Monte Carlo
        // (200 000 trials: 0.1100, 0.5629, 0.0100, 0.6657).
        assert_relative_eq!(
            counted_fano(0.9, 0.01, 0.0),
            0.109_890_109_890,
            max_relative = 1e-11
        );
        assert_relative_eq!(
            counted_fano(0.5, 0.05, 0.02),
            0.562_105_263_158,
            max_relative = 1e-11
        );
        assert_relative_eq!(counted_fano(0.99, 0.0, 0.0), 0.01, max_relative = 1e-12);
        assert_relative_eq!(counted_fano(0.7, 0.2, 0.3), 2.0 / 3.0, max_relative = 1e-12);
        assert_eq!(counted_fano(1.0, 0.0, 0.0), 0.0);
        // A clean lossy channel: F = 1 − q.
        assert_relative_eq!(counted_fano(0.3, 0.0, 0.0), 0.7, max_relative = 1e-12);
        // Mostly accidentals: Poisson again.
        assert_relative_eq!(counted_fano(0.5, 500.0, 0.0), 1.0, max_relative = 1e-3);
        // Leakage counted over a random waiting time is super-Poissonian.
        assert!(counted_fano(0.5, 0.0, 5.0) > 1.0);
        assert_eq!(counted_fano(0.0, 0.0, 0.0), 1.0);
        assert_eq!(GateStatistics::ideal().fano_factor(), 0.0);
        assert_relative_eq!(lossy(0.6).fano_factor(), 0.4, max_relative = 1e-12);
        assert!(lossy(0.0).validate().is_err());
        assert!(GateStatistics {
            accidentals_per_gate: -0.1,
            ..GateStatistics::ideal()
        }
        .validate()
        .is_err());
    }

    /// The fixed-time figure of merit maps formally onto Koppell et al.'s
    /// κ_e·κ_γ (their κ_γ counts every unheralded electron passing the
    /// filter; here only those in gates), and 1 − F = (q² − ρ²)/m. With
    /// generation probability g, photon detection η, filter pass fractions
    /// f₁ (emitters) and f₀ (others) and no background counts, the heralds
    /// are g·η per electron, the delivered partners g·η·f₁ and the other
    /// delivered electrons g(1 − η)f₁ + (1 − g)f₀ (their f₀ multiplies the
    /// whole beam; the difference is of order g·f₀).
    #[test]
    fn test_variance_reduction_maps_onto_the_published_figure_of_merit() {
        let (g, eta, f1): (f64, f64, f64) = (0.01, 0.9, 0.9);
        for f0 in [0.0, 1e-3] {
            let heralds = g * eta;
            let gates = GateStatistics {
                delivery_probability: f1,
                accidentals_per_gate: 0.0,
                leakage_per_gate: (g * (1.0 - eta) * f1 + f0) / heralds,
            };
            let kappa_e = g * eta * f1 / (g * eta);
            let kappa_gamma = g * eta * f1 / (g * f1 + f0);
            assert_relative_eq!(
                gates.variance_reduction(),
                kappa_e * kappa_gamma,
                max_relative = 1e-12
            );
        }
        // Their example values (η = f₁ = 0.9, f₀ = 0): 81 % of the variance removed.
        let gates = GateStatistics {
            delivery_probability: 0.9,
            accidentals_per_gate: 0.0,
            leakage_per_gate: 0.1 * 0.9 / 0.9,
        };
        assert_relative_eq!(gates.variance_reduction(), 0.81, max_relative = 1e-12);
        // For a gated quota without leakage it is exactly 1 − F.
        let gated = GateStatistics {
            delivery_probability: 0.7,
            accidentals_per_gate: 0.05,
            leakage_per_gate: 0.0,
        };
        assert_relative_eq!(
            gated.variance_reduction(),
            1.0 - gated.fano_factor(),
            max_relative = 1e-12
        );
    }

    /// A clear pixel under a broad beam: the partners of its quota plus the
    /// share `a` of the field's stray electrons (NumPy: q = 0.8, μ_a = 0.2,
    /// ρ = 0.1, a = 0.75 → 1 − 0.64/1.025).
    #[test]
    fn test_broad_beam_fano_and_exposed_electrons_per_gate() {
        let gates = GateStatistics {
            delivery_probability: 0.8,
            accidentals_per_gate: 0.2,
            leakage_per_gate: 0.1,
        };
        assert_relative_eq!(gates.exposed_per_gate(0.75), 1.025, max_relative = 1e-15);
        assert_relative_eq!(
            gates.broad_beam_fano(0.75),
            0.375_609_756_098,
            max_relative = 1e-11
        );
        // At a = 1 it is the fixed-time figure of merit; a clean channel
        // ignores the open fraction; nothing delivered is Poisson.
        assert_relative_eq!(
            gates.broad_beam_fano(1.0),
            1.0 - gates.variance_reduction(),
            max_relative = 1e-15
        );
        assert_eq!(gates.exposed_per_gate(1.0), gates.mean_per_gate());
        assert_relative_eq!(lossy(0.6).broad_beam_fano(0.3), 0.4, max_relative = 1e-15);
        assert_eq!(lossy(0.0).broad_beam_fano(0.5), 1.0);
        // Fewer strays reach a pixel of a sparser pattern: more ordered.
        assert!(gates.broad_beam_fano(0.25) < gates.broad_beam_fano(0.75));
        assert!(gates.broad_beam_fano(0.75) < gates.broad_beam_fano(1.0));
    }

    #[test]
    fn test_partitioned_fano() {
        assert_relative_eq!(partitioned_fano(0.0, 0.01), 0.99, max_relative = 1e-15);
        assert_relative_eq!(partitioned_fano(0.3, 0.5), 0.65, max_relative = 1e-15);
        assert_eq!(partitioned_fano(0.0, 1.0), 0.0);
        assert_eq!(partitioned_fano(0.2, 0.0), 1.0);
        assert_eq!(partitioned_fano(1.0, 0.37), 1.0);
        // One pixel of a 128 × 128 field with an exactly counted total.
        assert!(partitioned_fano(0.0, 1.0 / 16384.0) > 0.9999);
    }

    #[test]
    fn test_address_kernel_matches_quadrature() {
        // p_j by midpoint quadrature over the herald position (NumPy).
        for (r, expected) in [
            (
                0.5,
                [0.195_417_108, 0.173_329_272, 0.120_944_820, 0.066_385_171],
            ),
            (
                1.0,
                [0.368_746_380, 0.240_802_042, 0.066_716_220, 0.007_733_539],
            ),
            (
                2.0,
                [0.609_548_422, 0.190_984_010, 0.004_238_206, 0.000_003_572],
            ),
        ] {
            let kernel = address_kernel(r, 1.0, 1000);
            let half = kernel.len() / 2;
            assert_eq!(kernel.len() % 2, 1);
            assert_relative_eq!(kernel.iter().sum::<f64>(), 1.0, max_relative = 1e-14);
            for (j, value) in expected.iter().enumerate() {
                assert_relative_eq!(kernel[half + j], *value, epsilon = 2e-9);
                assert_relative_eq!(kernel[half - j], kernel[half + j], max_relative = 1e-12);
            }
            assert_relative_eq!(address_stay_probability(r), expected[0], epsilon = 2e-9);
        }
        // More stay fixtures (closed form checked against the same quadrature).
        assert_relative_eq!(address_stay_probability(0.25), 0.099_219, epsilon = 1e-6);
        assert_relative_eq!(address_stay_probability(4.0), 0.800_532, epsilon = 1e-6);
        assert_relative_eq!(address_stay_probability(20.0), 0.960_106, epsilon = 1e-6);
        // Series branch joins the closed form; limits.
        assert_relative_eq!(
            address_stay_probability(0.999_9e-4),
            address_stay_probability(1.000_1e-4),
            max_relative = 3e-4
        );
        assert_eq!(address_stay_probability(0.0), 0.0);
        assert_eq!(address_stay_probability(f64::INFINITY), 1.0);
        assert_eq!(address_kernel(1.0, 0.0, 10), vec![1.0]);
        // The half-width cap keeps the kernel finite and normalized.
        let capped = address_kernel(1.0, 50.0, 8);
        assert_eq!(capped.len(), 17);
        assert_relative_eq!(capped.iter().sum::<f64>(), 1.0, max_relative = 1e-14);
        // A blur that would need more than usize::MAX taps is clamped before
        // the cast (it overflowed before); non-finite input is the identity.
        for (pixel, sigma) in [(1.0, 1e300), (1e-20, 1.0)] {
            let huge = address_kernel(pixel, sigma, 8);
            assert_eq!(huge.len(), 17);
            assert!(huge.iter().all(|v| v.is_finite()));
            assert_relative_eq!(huge.iter().sum::<f64>(), 1.0, max_relative = 1e-12);
        }
        assert_eq!(address_kernel(1.0, f64::INFINITY, 8), vec![1.0]);
        // Whatever cap the caller passes: no overflow, at most 60 001 per side.
        let wide_cap = address_kernel(1e-20, 1.0, usize::MAX);
        assert_eq!(wide_cap.len(), 2 * MAX_KERNEL_HALF_WIDTH + 1);
        assert_relative_eq!(wide_cap.iter().sum::<f64>(), 1.0, max_relative = 1e-9);
        assert_eq!(address_kernel(f64::NAN, 1.0, 8), vec![1.0]);
        // Symmetric bit for bit, also for a wide kernel.
        let wide = address_kernel(1.0, 3000.0, MAX_KERNEL_HALF_WIDTH);
        assert!(wide.iter().zip(wide.iter().rev()).all(|(a, b)| a == b));
    }

    /// A blur wider than the field wraps around it: the folded kernel gives
    /// the same result as brute-force summation over the periodic images, for
    /// even and odd lane lengths, and conserves the total.
    #[test]
    fn test_wide_blur_wraps_around_the_field() {
        for (ny, nx) in [(6usize, 16usize), (5, 9), (1, 4), (2, 2)] {
            let image = Array2::from_shape_fn((ny, nx), |(r, c)| ((3 * r + 7 * c) % 5) as f64);
            let (pixel, sigma) = (1.0, 7.5);
            let kernel = address_kernel(pixel, sigma, MAX_KERNEL_HALF_WIDTH);
            assert!(kernel.len() > nx + 1);
            let half = kernel.len() as i64 / 2;
            let mut along_x = Array2::<f64>::zeros((ny, nx));
            let mut brute = Array2::<f64>::zeros((ny, nx));
            for r in 0..ny {
                for c in 0..nx {
                    for (t, w) in kernel.iter().enumerate() {
                        let src = (c as i64 + t as i64 - half).rem_euclid(nx as i64) as usize;
                        along_x[[r, c]] += w * image[[r, src]];
                    }
                }
            }
            for r in 0..ny {
                for c in 0..nx {
                    for (t, w) in kernel.iter().enumerate() {
                        let src = (r as i64 + t as i64 - half).rem_euclid(ny as i64) as usize;
                        brute[[r, c]] += w * along_x[[src, c]];
                    }
                }
            }
            let fast = blur_pixels(&image, pixel, sigma);
            for (a, b) in fast.iter().zip(brute.iter()) {
                assert_relative_eq!(*a, *b, epsilon = 1e-12);
            }
            assert_relative_eq!(fast.sum(), image.sum(), max_relative = 1e-12);
        }
    }

    #[test]
    fn test_noise_variance_ratio_fixtures_and_limits() {
        // Closed form against brute-force 2D quadrature of the noise spectrum
        // (NumPy, 1201² points; the two agree to 9 digits).
        for (fano, pixel, address, resist, expected) in [
            (0.0, 1.0, 1.0, 3.0, 0.107_447_197),
            (0.4, 1.0, 1.0, 3.0, 0.464_468_318),
            (0.0, 2.0, 0.0, 3.0, 0.035_901_890),
            (0.2, 4.0, 2.0, 2.0, 0.658_260_333),
            (0.0, 1.0, 3.0, 3.0, 0.502_305_736),
            (0.3111, 1.0, 1.4385, 3.0, 0.444_072_304),
        ] {
            assert_relative_eq!(
                noise_variance_ratio(fano, pixel, address, resist),
                expected,
                epsilon = 2e-9
            );
        }
        // Vanishing address pixel: 1 − (1 − F)·σ_b²/(σ_b² + σ_w²).
        assert_relative_eq!(
            noise_variance_ratio(0.0, 0.0, 3.0, 3.0),
            0.5,
            max_relative = 1e-14
        );
        assert_relative_eq!(
            noise_variance_ratio(0.25, 0.0, 1.0, 2.0),
            0.4,
            max_relative = 1e-14
        );
        assert_relative_eq!(
            noise_variance_ratio(0.0, 1e-6, 3.0, 3.0),
            0.5,
            max_relative = 1e-9
        );
        // Poisson counting, or no resist averaging, leaves the noise as it is.
        assert_eq!(noise_variance_ratio(1.0, 1.0, 1.0, 3.0), 1.0);
        assert_eq!(noise_variance_ratio(0.0, 1.0, 1.0, 0.0), 1.0);
        // Counting helps less as the address blur grows past the resist blur.
        let near = noise_variance_ratio(0.0, 1.0, 0.5, 3.0);
        let far = noise_variance_ratio(0.0, 1.0, 6.0, 3.0);
        assert!(near < 0.1 && far > 0.75, "{near} {far}");
    }

    #[test]
    fn test_shot_noise_edge_sigma_fixtures() {
        // σ_t / (2 σ_b √n̄) at 100 and 1000 µC/cm².
        let n100 = 100.0 * ELECTRONS_PER_NM2_PER_UC_CM2;
        assert_relative_eq!(
            shot_noise_edge_sigma_nm(n100, 0.0, 3.0),
            0.200_135_993_389_495,
            max_relative = 1e-12
        );
        assert_relative_eq!(
            shot_noise_edge_sigma_nm(n100, 1.0, 3.0),
            0.210_961_860_297_069,
            max_relative = 1e-12
        );
        assert_relative_eq!(
            shot_noise_edge_sigma_nm(10.0 * n100, 2.0, 4.0),
            0.070_758_759_042_609,
            max_relative = 1e-12
        );
        // Four times the dose halves the roughness.
        assert_relative_eq!(
            shot_noise_edge_sigma_nm(4.0 * n100, 1.0, 3.0),
            0.5 * shot_noise_edge_sigma_nm(n100, 1.0, 3.0),
            max_relative = 1e-12
        );
        assert!(shot_noise_edge_sigma_nm(0.0, 1.0, 3.0).is_infinite());
        assert!(shot_noise_edge_sigma_nm(n100, 1.0, 0.0).is_infinite());
    }

    /// The ghost image of a pixel-aligned line/space mask equals the pixel
    /// average of the continuous design convolved with the Gaussian (sums of
    /// error functions over the periods, NumPy).
    #[test]
    fn test_ghost_image_of_line_space_matches_closed_form() {
        let mask = Mask::line_space(16.0, 32.0).unwrap();
        let grid = GridConfig::new(64, 1.0).unwrap();
        let design = design_from_mask(&mask, &grid);
        assert_relative_eq!(
            design.iter().sum::<f64>() / design.len() as f64,
            0.5,
            max_relative = 1e-12
        );
        let image = ghost_image(&design, 1.0, 1.5, 0.0).unwrap();
        // Pixel centres x = −32 + (j + ½): x = 0.5, 7.5, 8.5, 15.5.
        for (col, expected) in [
            (32, 0.000_000_454_447),
            (39, 0.371_733_949_860),
            (40, 0.628_266_050_140),
            (47, 0.999_999_545_553),
        ] {
            assert_relative_eq!(image[[5, col]], expected, epsilon = 1e-10);
        }
        assert_relative_eq!(michelson(&image), 0.999_999_091_106, epsilon = 1e-10);
        // Blur conserves the dose.
        assert_relative_eq!(
            image.iter().sum::<f64>(),
            design.iter().sum::<f64>(),
            max_relative = 1e-12
        );
        // A uniform background β = 0.05 lowers the contrast to 0.90909.
        let with_background = ghost_image(&design, 1.0, 1.5, 0.05).unwrap();
        assert_relative_eq!(
            michelson(&with_background),
            0.909_090_082_823,
            epsilon = 1e-10
        );
        assert_relative_eq!(with_background[[5, 47]], 0.999_999_567_193, epsilon = 1e-10);
        assert_relative_eq!(with_background[[5, 32]], 0.047_619_480_426, epsilon = 1e-10);
        // No blur returns the design.
        assert_eq!(ghost_image(&design, 1.0, 0.0, 0.0).unwrap(), design);
        // Bad input.
        assert!(ghost_image(&design, 0.0, 1.0, 0.0).is_err());
        assert!(ghost_image(&design, 1.0, -1.0, 0.0).is_err());
        // Non-finite or absurd lengths are errors, not a panic or a
        // truncated kernel: a blur of more than 1e4 pixels.
        assert!(ghost_image(&design, f64::NAN, 1.0, 0.0).is_err());
        assert!(ghost_image(&design, f64::INFINITY, 1.0, 0.0).is_err());
        assert!(ghost_image(&design, 1.0, f64::INFINITY, 0.0).is_err());
        assert!(ghost_image(&design, 1.0, 1e300, 0.0).is_err());
        assert!(ghost_image(&design, 1e-20, 1.0, 0.0).is_err());
        assert!(ghost_image(&design, 1.0, 1e4, 0.0).is_ok());
        assert!(ghost_image(&design, 1.0, 1.0001e4, 0.0).is_err());
        assert!(ghost_image(&design, 1.0, 1.0, f64::INFINITY).is_err());
        assert!(ghost_image(&design, 1.0, 1.0, -0.1).is_err());
        assert!(ghost_image(&design.mapv(|v| 2.0 * v), 1.0, 1.0, 0.0).is_err());
        assert!(ghost_image(&Array2::zeros((0, 0)), 1.0, 1.0, 0.0).is_err());
    }

    /// With every gate delivering its electron in place, the counted sampler
    /// is deterministic: integer quotas are met exactly, fractional quotas
    /// are error-diffused so that every row total is within one of its
    /// target.
    #[test]
    fn test_counted_sampler_meets_its_quotas() {
        let mut rng = StdRng::seed_from_u64(7);
        let integer = Array2::from_elem((6, 9), 3.0);
        let counts = sample_counted(&integer, 0.0, &GateStatistics::ideal(), false, &mut rng);
        assert!(counts.iter().all(|&c| c == 3.0));
        let fractional = Array2::from_elem((40, 50), 0.3);
        let counts = sample_counted(&fractional, 0.0, &GateStatistics::ideal(), false, &mut rng);
        for row in counts.rows() {
            let total: f64 = row.sum();
            assert!((total - 15.0).abs() < 1.0, "row total {total}");
            assert!(row.iter().all(|&c| c == 0.0 || c == 1.0));
        }
        // The random phase makes the expectation exact: mean 0.3 per pixel.
        let mean = counts.sum() / counts.len() as f64;
        assert!((mean - 0.3).abs() < 0.01, "mean {mean}");
        // A displacement moves electrons but conserves their number.
        let moved = sample_counted(&integer, 2.5, &GateStatistics::ideal(), false, &mut rng);
        assert_eq!(moved.sum(), 162.0);
        assert!(moved.iter().any(|&c| c != 3.0));
        // Thinning: q = 0.5 delivers about half.
        let big = Array2::from_elem((64, 64), 4.0);
        let thinned = sample_counted(&big, 0.0, &lossy(0.5), false, &mut rng);
        let fraction = thinned.sum() / big.sum();
        assert!(
            (fraction - 0.5).abs() < 0.02,
            "delivered fraction {fraction}"
        );
        // Accidentals add a uniform background of μ_a per gate.
        let noisy = GateStatistics {
            delivery_probability: 1.0,
            accidentals_per_gate: 0.25,
            leakage_per_gate: 0.25,
        };
        let with_background = sample_counted(&big, 0.0, &noisy, false, &mut rng);
        let ratio = with_background.sum() / big.sum();
        assert!((ratio - 1.5).abs() < 0.03, "ratio {ratio}");
        // A probe keeps its stray electrons on the address: a half-open design
        // stays empty where it is closed; a broad beam fills it.
        let half = Array2::from_shape_fn((32, 32), |(_, c)| if c < 16 { 4.0 } else { 0.0 });
        let probe = sample_counted(&half, 0.0, &noisy, true, &mut rng);
        let broad = sample_counted(&half, 0.0, &noisy, false, &mut rng);
        let closed = |counts: &Array2<f64>| counts.slice(ndarray::s![.., 16..]).sum();
        assert_eq!(closed(&probe), 0.0);
        assert!(closed(&broad) > 300.0, "{}", closed(&broad));
        for counts in [&probe, &broad] {
            let ratio = counts.sum() / half.sum();
            assert!((ratio - 1.5).abs() < 0.06, "ratio {ratio}");
        }
    }

    /// Poisson exposure of an isolated line: the plateau noise is
    /// 1/(4π σ_b² n̄) and the edge roughness σ_t/(2 σ_b √n̄) (σ_b and σ_t
    /// with the pixel's a²/6 from the box average of the kernel).
    #[test]
    fn test_poisson_exposure_matches_the_shot_noise_closed_forms() {
        let design = line_design(64, 128, 32);
        let exposure = CountedExposure {
            realizations: 8,
            seed: 11,
            ..CountedExposure::default()
        };
        let r = simulate_counted_exposure(
            &design,
            1.0,
            1.0,
            &GateStatistics::ideal(),
            DoseControl::Poisson,
            &exposure,
        )
        .unwrap();
        assert_relative_eq!(r.electrons_per_nm2, 6.241_509_074, max_relative = 1e-9);
        assert_relative_eq!(r.electrons_per_pixel, 6.241_509_074, max_relative = 1e-9);
        assert_eq!(r.predicted_noise_ratio, 1.0);
        // 1 / (4π · (9 + 1/6) · 6.2415) = 1.3908e-3.
        let plateau = 1.0 / (4.0 * std::f64::consts::PI * (9.0 + 1.0 / 6.0) * r.electrons_per_nm2);
        assert_relative_eq!(r.poisson_noise_variance, plateau, max_relative = 0.15);
        assert_relative_eq!(r.writer_noise_variance, plateau, max_relative = 0.15);
        // 3 × 0.21096 nm = 0.633 nm for both independent samples.
        assert_relative_eq!(
            3.0 * r.predicted_poisson_edge_sigma_nm,
            0.632_885_580_891,
            max_relative = 1e-9
        );
        for stats in [r.poisson, r.writer] {
            assert_eq!(stats.rows_measured, 512);
            assert_eq!(stats.rows_lost, 0);
            assert_relative_eq!(stats.ler_3sigma_nm, 0.633, max_relative = 0.25);
            // Independent edges: LWR = √2 LER.
            assert_relative_eq!(
                stats.lwr_3sigma_nm,
                std::f64::consts::SQRT_2 * stats.ler_3sigma_nm,
                max_relative = 0.25
            );
            assert_relative_eq!(stats.cd_mean_nm, 32.0, epsilon = 0.2);
        }
        assert_eq!(r.expected_dose.dim(), (64, 128));
    }

    /// Counting the electrons removes the dose noise the closed form says it
    /// removes: to 10.7 % of the Poisson variance for a lossless channel
    /// (a = σ_w = 1 nm, σ_b = 3 nm), to 46 % when 40 % of the partners are
    /// lost, and the edge roughness falls as the square root.
    #[test]
    fn test_counted_exposure_suppresses_noise_as_predicted() {
        let design = line_design(64, 128, 32);
        let exposure = CountedExposure {
            realizations: 8,
            seed: 12,
            ..CountedExposure::default()
        };
        for (gates, predicted) in [
            (GateStatistics::ideal(), 0.107_447_197),
            (lossy(0.6), 0.464_468_318),
        ] {
            let r = simulate_counted_exposure(
                &design,
                1.0,
                1.0,
                &gates,
                DoseControl::Counted,
                &exposure,
            )
            .unwrap();
            assert_relative_eq!(r.predicted_noise_ratio, predicted, epsilon = 2e-9);
            let measured = r.writer_noise_variance / r.poisson_noise_variance;
            assert_relative_eq!(measured, predicted, max_relative = 0.2);
            let ler_ratio = r.writer.ler_3sigma_nm / r.poisson.ler_3sigma_nm;
            assert_relative_eq!(ler_ratio, predicted.sqrt(), max_relative = 0.25);
            assert_eq!(r.writer.rows_lost, 0);
            // Same mean dose, same mean width.
            assert_relative_eq!(r.writer.cd_mean_nm, r.poisson.cd_mean_nm, epsilon = 0.2);
        }
    }

    /// An address blur as wide as the resist blur gives back half of the
    /// noise (closed form 0.502 for a = 1 nm, σ_w = σ_b = 3 nm): counting
    /// helps only on scales the heralds can resolve.
    #[test]
    fn test_address_blur_restores_the_noise() {
        let design = line_design(64, 128, 48);
        let exposure = CountedExposure {
            realizations: 8,
            seed: 13,
            ..CountedExposure::default()
        };
        let r = simulate_counted_exposure(
            &design,
            1.0,
            3.0,
            &GateStatistics::ideal(),
            DoseControl::Counted,
            &exposure,
        )
        .unwrap();
        assert_relative_eq!(r.predicted_noise_ratio, 0.502_305_736, epsilon = 2e-9);
        assert_relative_eq!(
            r.writer_noise_variance / r.poisson_noise_variance,
            0.502_305_736,
            max_relative = 0.2
        );
        assert!(r.writer.ler_3sigma_nm < r.poisson.ler_3sigma_nm);
        assert!(r.writer.ler_3sigma_nm > 0.5 * r.poisson.ler_3sigma_nm);
    }

    /// With stray electrons in the gates (q = 0.8, μ_a = 0.2, ρ = 0.1) the two
    /// counted controls differ as the closed forms say: a probe keeps full
    /// contrast and the Fano factor 0.4273 (noise ratio 0.4888), a broad beam
    /// spreads the strays into a background of β = ¾·0.3/0.8, of which a
    /// clear pixel of this a = ¾ design receives the share ¾, and orders only
    /// the partners (F_a = 1 − q²/(q + ¾(μ_a + ρ)) = 0.3756, noise ratio
    /// 0.4427; NumPy quadrature of the spectrum). The open fraction matters:
    /// without it the broad beam would be predicted at 0.4807.
    #[test]
    fn test_probe_and_broad_beam_place_their_stray_electrons_differently() {
        let design = line_design(64, 128, 32);
        let gates = GateStatistics {
            delivery_probability: 0.8,
            accidentals_per_gate: 0.2,
            leakage_per_gate: 0.1,
        };
        assert_relative_eq!(gates.fano_factor(), 0.427_272_727_273, max_relative = 1e-11);
        assert_relative_eq!(
            1.0 - gates.variance_reduction(),
            0.418_181_818_182,
            max_relative = 1e-11
        );
        let exposure = CountedExposure {
            realizations: 8,
            seed: 14,
            ..CountedExposure::default()
        };
        let minimum = |image: &Array2<f64>| image.iter().cloned().fold(f64::INFINITY, f64::min);
        for (control, predicted, floor) in [
            (DoseControl::CountedProbe, 0.488_810_667_3, 0.0),
            (DoseControl::Counted, 0.442_698_737_6, 0.28125 / 1.28125),
        ] {
            let r =
                simulate_counted_exposure(&design, 1.0, 1.0, &gates, control, &exposure).unwrap();
            assert_relative_eq!(r.predicted_noise_ratio, predicted, max_relative = 1e-9);
            assert_relative_eq!(
                predicted_noise_ratio(control, &gates, 0.75, 1.0, 1.0, 3.0),
                predicted,
                max_relative = 1e-9
            );
            assert_relative_eq!(
                r.writer_noise_variance / r.poisson_noise_variance,
                predicted,
                max_relative = 0.08
            );
            // Dose at the centre of the 32 nm opaque line: the background alone.
            assert_relative_eq!(minimum(&r.expected_dose), floor, epsilon = 1e-6);
            assert!(r.writer.ler_3sigma_nm < r.poisson.ler_3sigma_nm);
        }
        assert_eq!(
            predicted_noise_ratio(DoseControl::Poisson, &gates, 0.75, 1.0, 1.0, 3.0),
            1.0
        );
        // A NaN open fraction propagates instead of reading as Poisson.
        assert!(
            predicted_noise_ratio(DoseControl::Counted, &gates, f64::NAN, 1.0, 1.0, 3.0).is_nan()
        );
        assert!(gates.broad_beam_fano(f64::NAN).is_nan());
        // Only the broad beam reads the open fraction.
        assert_eq!(
            predicted_noise_ratio(DoseControl::CountedProbe, &gates, 0.25, 1.0, 1.0, 3.0),
            predicted_noise_ratio(DoseControl::CountedProbe, &gates, 1.0, 1.0, 1.0, 3.0)
        );
        assert_relative_eq!(
            predicted_noise_ratio(DoseControl::Counted, &gates, 1.0, 1.0, 1.0, 3.0),
            0.480_696_550_9,
            max_relative = 1e-9
        );
    }

    #[test]
    fn test_exposure_is_reproducible_and_conserves_the_dose() {
        let design = line_design(32, 64, 16);
        let gates = GateStatistics {
            delivery_probability: 0.7,
            accidentals_per_gate: 0.05,
            leakage_per_gate: 0.02,
        };
        let exposure = CountedExposure {
            realizations: 2,
            seed: 5,
            ..CountedExposure::default()
        };
        let run = |exposure: &CountedExposure| {
            simulate_counted_exposure(&design, 1.0, 1.0, &gates, DoseControl::Counted, exposure)
                .unwrap()
        };
        let a = run(&exposure);
        let b = run(&exposure);
        assert_eq!(a.writer_dose, b.writer_dose);
        assert_eq!(a.poisson_dose, b.poisson_dose);
        assert_eq!(a.writer, b.writer);
        let c = run(&CountedExposure {
            seed: 6,
            ..exposure
        });
        assert_ne!(a.writer_dose, c.writer_dose);
        // Expected dose: the ghost image with β = ¾·(0.05 + 0.02)/0.7 = 0.075,
        // blurred; its mean is (0.75 + β)/(1 + β) = 0.76744.
        let mean = |image: &Array2<f64>| image.iter().sum::<f64>() / image.len() as f64;
        assert_relative_eq!(mean(&a.expected_dose), 0.825 / 1.075, max_relative = 1e-12);
        // Both exposures deliver that dose within their counting error
        // (about 9 800 electrons per field).
        assert_relative_eq!(mean(&a.writer_dose), 0.825 / 1.075, max_relative = 0.03);
        assert_relative_eq!(mean(&a.poisson_dose), 0.825 / 1.075, max_relative = 0.04);
    }

    #[test]
    fn test_exposure_validation() {
        let design = line_design(16, 32, 8);
        let gates = GateStatistics::ideal();
        let ok = CountedExposure {
            realizations: 1,
            ..CountedExposure::default()
        };
        let run = |design: &Array2<f64>, pixel: f64, blur: f64, exposure: &CountedExposure| {
            simulate_counted_exposure(design, pixel, blur, &gates, DoseControl::Counted, exposure)
        };
        assert!(run(&design, 1.0, 1.0, &ok).is_ok());
        assert!(run(&design, 0.0, 1.0, &ok).is_err());
        assert!(run(&design, 1.0, -1.0, &ok).is_err());
        assert!(run(&Array2::zeros((16, 32)), 1.0, 1.0, &ok).is_err());
        for bad in [
            CountedExposure {
                dose_uc_cm2: 0.0,
                ..ok
            },
            CountedExposure {
                resist_blur_nm: -1.0,
                ..ok
            },
            CountedExposure {
                threshold: 1.0,
                ..ok
            },
            CountedExposure {
                threshold: 0.0,
                ..ok
            },
            CountedExposure {
                realizations: 0,
                ..ok
            },
        ] {
            assert!(run(&design, 1.0, 1.0, &bad).is_err(), "{bad:?}");
        }
        // 512 pixels × 100 nm² × 6.2e4 electrons/nm² is far past the cap.
        let heavy = CountedExposure {
            dose_uc_cm2: 1e6,
            resist_blur_nm: 30.0,
            ..ok
        };
        assert_eq!(error_name(run(&design, 10.0, 10.0, &heavy)), "dose_uc_cm2");
        // The resist blur must span at least one address pixel (3 nm here).
        assert!(run(&design, 3.0, 3.0, &ok).is_ok());
        assert_eq!(error_name(run(&design, 3.5, 3.5, &ok)), "resist_blur_nm");
        // Non-finite lengths and blurs wider than 1e4 pixels are errors.
        assert!(run(&design, f64::NAN, 1.0, &ok).is_err());
        assert!(run(&design, 1.0, f64::INFINITY, &ok).is_err());
        let wide = CountedExposure {
            resist_blur_nm: 2e4,
            ..ok
        };
        assert_eq!(error_name(run(&design, 1.0, 1.0, &wide)), "resist_blur_nm");
        let sharp = CountedExposure {
            resist_blur_nm: 0.0,
            ..ok
        };
        assert!(run(&design, 1.0, 1.0, &sharp).is_err());
        // A design without a feature through the centre measures no edges.
        let clear = Array2::from_elem((16, 32), 1.0);
        let r = run(&clear, 1.0, 1.0, &ok).unwrap();
        assert_eq!(r.writer.rows_measured, 0);
        assert!(r.writer.ler_3sigma_nm.is_nan());
        assert!(r.writer_noise_variance.is_finite());
    }

    fn error_name<T>(result: Result<T>) -> &'static str {
        match result {
            Err(LithographyError::InvalidParameter { name, .. }) => name,
            Err(other) => panic!("unexpected error {other}"),
            Ok(_) => panic!("expected an error"),
        }
    }

    /// The counted Monte Carlo refuses the inputs it does not represent: an
    /// address blur below the pixel (binning would erase the position
    /// noise), fewer than `MIN_GATES_PER_PIXEL` gates per clear pixel, and
    /// more than `MAX_GATES_PER_REALIZATION` gates. A Poisson exposure has
    /// none of these limits.
    #[test]
    fn test_counted_exposure_guards() {
        let design = line_design(16, 32, 8);
        let ok = CountedExposure {
            realizations: 1,
            ..CountedExposure::default()
        };
        let run = |pixel: f64, blur: f64, gates: &GateStatistics, control, e: &CountedExposure| {
            simulate_counted_exposure(&design, pixel, blur, gates, control, e)
        };
        let ideal = GateStatistics::ideal();
        for control in [DoseControl::Counted, DoseControl::CountedProbe] {
            assert!(run(1.0, 1.0, &ideal, control, &ok).is_ok());
            assert_eq!(
                error_name(run(1.0, 0.999, &ideal, control, &ok)),
                "address_blur_nm"
            );
            assert_eq!(
                error_name(run(1.0, 0.0, &ideal, control, &ok)),
                "address_blur_nm"
            );
            // The chip probe's 2 nm on 4 nm pixels (with a resist blur that
            // covers them).
            let coarse = CountedExposure {
                resist_blur_nm: 4.0,
                ..ok
            };
            assert_eq!(
                error_name(run(4.0, 2.0, &ideal, control, &coarse)),
                "address_blur_nm"
            );
        }
        assert!(run(1.0, 0.0, &ideal, DoseControl::Poisson, &ok).is_ok());
        assert!(run(1.0, 0.5, &ideal, DoseControl::Poisson, &ok).is_ok());

        // Gates per clear pixel = dose × 0.0624 nm⁻² × 1 nm² / q.
        let at = |gates_per_pixel: f64| CountedExposure {
            dose_uc_cm2: gates_per_pixel / ELECTRONS_PER_NM2_PER_UC_CM2,
            ..ok
        };
        assert!(run(
            1.0,
            1.0,
            &ideal,
            DoseControl::Counted,
            &at(1.0001 * MIN_GATES_PER_PIXEL)
        )
        .is_ok());
        assert_eq!(
            error_name(run(
                1.0,
                1.0,
                &ideal,
                DoseControl::Counted,
                &at(0.99 * MIN_GATES_PER_PIXEL)
            )),
            "dose_uc_cm2"
        );
        assert!(run(1.0, 1.0, &ideal, DoseControl::Poisson, &at(0.01)).is_ok());
        // Strays under a broad beam count as electrons, not gates: q = 0.5
        // with 0.5 strays per gate on this a = ¾ design needs
        // 0.5 × (0.5 + ¾·0.5) = 0.4375 electrons per pixel.
        let noisy = GateStatistics {
            delivery_probability: 0.5,
            accidentals_per_gate: 0.5,
            leakage_per_gate: 0.0,
        };
        assert!(run(1.0, 1.0, &noisy, DoseControl::Counted, &at(0.4376)).is_ok());
        assert!(run(1.0, 1.0, &noisy, DoseControl::Counted, &at(0.4374)).is_err());

        // The least open exposed pixel sets the limit: a uniform 0.2-open
        // design at 0.6 gates per clear pixel gets 0.12 gates per pixel
        // (sampled 21 % above the closed form) and is refused; at 3 gates per
        // clear pixel it gets 0.6 and is accepted. Closed pixels are exempt,
        // and so is rasterization round-off below 1e-9.
        let grey = Array2::from_elem((16, 32), 0.2);
        let grey_run = |design: &Array2<f64>, gates_per_clear: f64| {
            simulate_counted_exposure(
                design,
                1.0,
                1.0,
                &ideal,
                DoseControl::Counted,
                &at(gates_per_clear),
            )
        };
        assert_eq!(error_name(grey_run(&grey, 0.6)), "dose_uc_cm2");
        assert!(grey_run(&grey, 3.0).is_ok());
        let mut sliver = design.clone();
        sliver[[0, 0]] = 1e-12;
        assert!(grey_run(&sliver, 0.6).is_ok());
        sliver[[0, 0]] = 0.1;
        assert_eq!(error_name(grey_run(&sliver, 0.6)), "dose_uc_cm2");
        // A tiny delivery probability needs a gate count past the cap
        // (6.24 / 1e-9 gates per pixel × 384 pixels).
        let rare = GateStatistics {
            delivery_probability: 1e-9,
            ..ideal
        };
        assert_eq!(
            error_name(run(1.0, 1.0, &rare, DoseControl::CountedProbe, &ok)),
            "delivery_probability"
        );

        // The messages quote the limits they enforce.
        fn reason<T>(result: Result<T>) -> &'static str {
            match result {
                Err(LithographyError::InvalidParameter { reason, .. }) => reason,
                _ => panic!("expected an error"),
            }
        }
        assert!(reason(run(1.0, 1.0, &rare, DoseControl::CountedProbe, &ok))
            .contains(&format!("{MAX_GATES_PER_REALIZATION:e}")));
        assert!(
            reason(run(1.0, 1.0, &ideal, DoseControl::Counted, &at(0.1)))
                .contains(&format!(" {MIN_GATES_PER_PIXEL} gates"))
        );
        let heavy = CountedExposure {
            dose_uc_cm2: 1e6,
            resist_blur_nm: 30.0,
            ..ok
        };
        assert!(
            reason(run(10.0, 10.0, &ideal, DoseControl::Poisson, &heavy))
                .contains(&format!("{MAX_ELECTRONS_PER_REALIZATION:e}"))
        );
        assert!(
            reason(ghost_image(&design, 1.0, 2e4, 0.0)).contains(&format!("{MAX_BLUR_PIXELS:e}"))
        );
    }

    /// One binomial draw per pixel: a delivery probability of 1e-6 needs
    /// 6.2e6 gates per pixel (6e9 per field), which one Bernoulli per gate
    /// took hours to sample; now it costs what q = 1 costs.
    #[test]
    fn test_rare_delivery_is_sampled_per_pixel() {
        let design = line_design(16, 32, 8);
        let rare = GateStatistics {
            delivery_probability: 1e-6,
            accidentals_per_gate: 0.0,
            leakage_per_gate: 0.0,
        };
        let exposure = CountedExposure {
            realizations: 2,
            ..CountedExposure::default()
        };
        let start = std::time::Instant::now();
        let r = simulate_counted_exposure(
            &design,
            1.0,
            1.0,
            &rare,
            DoseControl::CountedProbe,
            &exposure,
        )
        .unwrap();
        assert!(start.elapsed().as_secs_f64() < 5.0);
        // A clean channel with q → 0 is Poisson again, and so is the sample.
        assert_relative_eq!(r.predicted_noise_ratio, 1.0, epsilon = 1e-5);
        let mean = r.writer_dose.sum() / r.expected_dose.sum();
        assert_relative_eq!(mean, 1.0, max_relative = 0.05);
    }

    /// Design-point numbers of the assumed membrane writer against an
    /// independent re-derivation: 1 nA in, 11 fA of counted electrons out.
    #[test]
    fn test_membrane_writer_design_point() {
        let writer = HeraldedWriter::default();
        assert_eq!(writer.architecture, WriterArchitecture::Addressed);
        assert!(writer.validate().is_ok());
        let witness = writer.source.witness().unwrap();
        assert_relative_eq!(
            witness.position_correlation_nm,
            207.185_713_827,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            witness.momentum_correlation_per_um,
            0.501_064_658_772,
            max_relative = 1e-10
        );
        assert_relative_eq!(
            witness.variance_product,
            0.010_777_230_117,
            max_relative = 1e-9
        );
        assert!(witness.entangled && witness.steering);
        assert_relative_eq!(witness.schmidt_number, 4.868_238_832, max_relative = 1e-9);
        assert_relative_eq!(
            writer.address_blur_nm().unwrap(),
            1.439_843_047_125,
            max_relative = 1e-10
        );
        let spatial = writer.source.spatial.unwrap();
        assert_relative_eq!(writer.optics.field_radius_nm(&spatial), 500.0);
        assert_relative_eq!(
            writer.optics.resolvable_spots(&spatial),
            30_147.389_375_64,
            max_relative = 1e-9
        );
        assert_relative_eq!(writer.optics.mask_scale(), 2000.0);

        let b = writer.budget(0.5).unwrap();
        let tol = 1e-9;
        assert_relative_eq!(b.herald_rate_hz, 199_416.214_929_0, max_relative = tol);
        assert_relative_eq!(b.gate_duty, 1.995_162_149e-5, max_relative = tol);
        assert_relative_eq!(
            b.gates.delivery_probability,
            0.345_479_988_6,
            max_relative = tol
        );
        assert_relative_eq!(
            b.gates.accidentals_per_gate,
            2.995_924_356e-3,
            max_relative = tol
        );
        assert_relative_eq!(
            b.gates.leakage_per_gate,
            1.501_564_463e-4,
            max_relative = tol
        );
        assert_relative_eq!(b.fano_factor, 0.657_637_765_9, max_relative = tol);
        assert_relative_eq!(b.delivered_rate_hz, 69_556.553_789_98, max_relative = tol);
        assert_relative_eq!(b.background_fraction, 9.024_227_040e-3, max_relative = tol);
        assert_relative_eq!(b.delivered_current_pa, 0.011_144_188_52, max_relative = tol);

        let exposure = CountedExposure::default();
        let q = writer.derived_quantities(0.5, 1.0, &exposure).unwrap();
        assert_relative_eq!(
            dq(&q, "epr_variance_product"),
            0.010_777_230_117,
            max_relative = tol
        );
        assert_relative_eq!(dq(&q, "field_diameter"), 1000.0, max_relative = tol);
        assert_relative_eq!(dq(&q, "fano_factor"), 0.657_637_765_9, max_relative = tol);
        // Broad beam: the stray electrons are a uniform Poisson background of
        // which a clear pixel of this half-open pattern receives half, so the
        // ordered share is q²/(q + ½(μ_a + ρ)) = 0.343914078 (fixed-time
        // figure of merit q²/(q + μ_a + ρ) = 0.342362299; 1 − F = 0.342362234).
        assert_relative_eq!(
            b.gates.variance_reduction(),
            0.342_362_298_732,
            max_relative = tol
        );
        assert_relative_eq!(
            dq(&q, "pixel_fano_factor"),
            0.656_085_921_907,
            max_relative = tol
        );
        assert_relative_eq!(
            dq(&q, "noise_variance_ratio"),
            0.722_564_793_121,
            max_relative = tol
        );
        assert_relative_eq!(
            dq(&q, "ler_poisson_3sigma"),
            0.665_979_335_1,
            max_relative = tol
        );
        assert_relative_eq!(
            dq(&q, "ler_writer_3sigma"),
            0.566_107_817_133,
            max_relative = tol
        );
        // 100 µC/cm² counted has the dose noise of 138.4 µC/cm² Poisson.
        assert_relative_eq!(
            dq(&q, "equivalent_poisson_dose"),
            138.395_893_284_7,
            max_relative = tol
        );
        // n̄·A / (R_g (q + ½(μ_a + ρ))) = 90.14 s: the half of the strays that
        // falls on the unexposed half of the field does not count (89.73 s if
        // it did); and the field waits for the slowest of its 3.93e5 open
        // pixels to meet its quota of 17.98 gates: × 2.5101 (NumPy quadrature
        // of E[max of M Gamma(N)]/N), 226.26 s.
        assert_relative_eq!(
            dq(&q, "quota_fill_time_factor"),
            2.510_144_199_8,
            max_relative = 1e-8
        );
        assert_relative_eq!(
            dq(&q, "time_per_um2"),
            90.139_588_266_1 * 2.510_144_199_8,
            max_relative = 1e-8
        );
        // Full-wafer charge at the full current (22.3 fA with every herald
        // accepted): 3.17e12 s, about 100 500 years, × 2.5751 for a fully open
        // field of 7.85e5 pixels with 17.90 gates each: about 259 000 years.
        assert_relative_eq!(
            dq(&q, "wafer_time"),
            3.172_111_319e12 * 2.575_070_037_0,
            max_relative = 1e-8
        );
        assert_relative_eq!(
            dq(&q, "wafer_time_years"),
            258_841.255_702,
            max_relative = 1e-8
        );
        assert_relative_eq!(
            writer.write_time_s(100.0, 1.0, 0.5, 1.0).unwrap(),
            dq(&q, "time_per_um2"),
            max_relative = 1e-12
        );
        // Names are unique and every value is a number.
        let mut names: Vec<&str> = q.iter().map(|d| d.name.as_str()).collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n);
        assert!(q.iter().all(|d| d.value.is_finite()), "{q:?}");
    }

    #[test]
    fn test_architectures_and_their_requirements() {
        for (tag, architecture) in [
            ("mask_bucket", WriterArchitecture::MaskBucket),
            ("addressed", WriterArchitecture::Addressed),
            ("scanned_probe", WriterArchitecture::ScannedProbe),
        ] {
            assert_eq!(architecture.tag(), tag);
            assert_eq!(WriterArchitecture::parse(tag), Some(architecture));
        }
        assert_eq!(WriterArchitecture::parse("ghost"), None);
        assert_eq!(
            WriterArchitecture::MaskBucket.dose_control(),
            DoseControl::Poisson
        );
        assert_eq!(
            WriterArchitecture::Addressed.dose_control(),
            DoseControl::Counted
        );
        assert_eq!(
            WriterArchitecture::ScannedProbe.dose_control(),
            DoseControl::CountedProbe
        );
        assert!(!DoseControl::Poisson.is_counted());
        assert!(DoseControl::Counted.is_counted() && DoseControl::CountedProbe.is_counted());

        // A single-mode source cannot drive a ghost writer.
        let chip = HeraldedWriter::chip_probe();
        assert!(chip.validate().is_ok());
        for architecture in [
            WriterArchitecture::MaskBucket,
            WriterArchitecture::Addressed,
        ] {
            let bad = HeraldedWriter {
                architecture,
                ..chip
            };
            assert!(bad.validate().is_err());
            assert!(bad.budget(0.5).is_err());
        }
        // A scanned probe: blur = probe size, every herald accepted.
        assert_eq!(chip.address_blur_nm().unwrap(), 2.0);
        let b = chip.budget(0.3).unwrap();
        assert_eq!(b.acceptance, 1.0);
        // Chip design point (re-derived): 1 nA in, 6.5 pA of counted
        // electrons out, F = 0.448.
        assert_relative_eq!(b.pair_rate_hz, 1.560_377_269e8, max_relative = 1e-9);
        assert_relative_eq!(b.herald_rate_hz, 7.021_697_708e7, max_relative = 1e-9);
        // Filter leakage from the chip's own measurement (Feist et al.:
        // 2.38 % of the electrons in the loss window, 1.42 % of them partners
        // of undetected photons) plus this chain's unheralded partners.
        assert_relative_eq!(
            chip.channel.filter_leakage,
            0.017_450_083_636_36,
            max_relative = 1e-9
        );
        assert_relative_eq!(b.gate_duty, 7.021_707_709e-3, max_relative = 1e-9);
        assert_relative_eq!(
            b.gates.delivery_probability,
            0.562_920_179_8,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            b.gates.accidentals_per_gate,
            1.089_148_553_7e-2,
            max_relative = 1e-9
        );
        assert_relative_eq!(b.fano_factor, 0.447_766_057_4, max_relative = 1e-9);
        assert_relative_eq!(b.delivered_current_pa, 6.455_407_756_5, max_relative = 1e-9);
        // A probe's stray electrons land on the address: its image has no
        // uniform background, and its noise ratio carries the full Fano
        // factor: 1 − (1 − 0.447766)·0.687894 = 0.620122 for 1 nm pixels.
        let mask = Mask::line_space(16.0, 32.0).unwrap();
        let grid = GridConfig::new(64, 1.0).unwrap();
        let image = chip.image(&mask, &grid).unwrap();
        assert_eq!(image.background_ratio, 0.0);
        assert_eq!(image.contrast, image.ideal_contrast);
        let q1 = chip
            .derived_quantities(0.5, 1.0, &CountedExposure::default())
            .unwrap();
        assert_relative_eq!(
            dq(&q1, "noise_variance_ratio"),
            0.620_121_644_8,
            max_relative = 1e-9
        );
        // The membrane probe uses the column blur too, and keeps its spatial data.
        let probe = HeraldedWriter::membrane_writer(WriterArchitecture::ScannedProbe);
        assert_eq!(probe.address_blur_nm().unwrap(), 1.0);
        let qp = probe
            .derived_quantities(0.5, 1.0, &CountedExposure::default())
            .unwrap();
        assert_relative_eq!(
            dq(&qp, "noise_variance_ratio"),
            0.694_280_488_7,
            max_relative = 1e-9
        );
        let q = chip
            .derived_quantities(0.3, 2.0, &CountedExposure::default())
            .unwrap();
        assert!(q.iter().all(|d| d.name != "epr_variance_product"));
        assert!(q.iter().all(|d| d.name != "field_diameter"));
        let q = probe
            .derived_quantities(0.3, 2.0, &CountedExposure::default())
            .unwrap();
        assert!(q.iter().any(|d| d.name == "epr_variance_product"));
        assert!(q.iter().all(|d| d.name != "field_diameter"));
        assert!(chip
            .derived_quantities(0.3, 0.0, &CountedExposure::default())
            .is_err());
        // A probe ignores the open fraction, but it must still be one.
        for bad in [f64::NAN, 0.0, 7.0, -0.5] {
            assert!(chip.budget(bad).is_err(), "{bad}");
            assert!(chip.write_time_s(100.0, 1.0, bad, 1.0).is_err(), "{bad}");
            assert!(chip
                .derived_quantities(bad, 1.0, &CountedExposure::default())
                .is_err());
        }
        // A probe's pixel Fano factor is that of its gates.
        assert_eq!(dq(&q1, "pixel_fano_factor"), dq(&q1, "fano_factor"));
    }

    /// A quantity that cannot be computed does not fail the whole call: at
    /// 35 µA the gates of a half-open pattern still close (duty 0.70) but
    /// those of a fully open one would overlap, so the full-acceptance wafer
    /// time is absent and everything else is reported.
    #[test]
    fn test_derived_quantities_omit_what_does_not_exist() {
        let mut writer = HeraldedWriter::default();
        writer.source.beam_current_pa = 3.5e7;
        let budget = writer.budget(0.5).unwrap();
        assert_relative_eq!(budget.gate_duty, 0.697_956_762, max_relative = 1e-8);
        assert!(writer.budget(1.0).is_err());
        let q = writer
            .derived_quantities(0.5, 1.0, &CountedExposure::default())
            .unwrap();
        assert!(q.iter().all(|d| !d.name.starts_with("wafer_time")));
        assert!(q.iter().any(|d| d.name == "time_per_um2"));
        assert!(q.iter().all(|d| d.value.is_finite()), "{q:?}");
        // At the design current both are there.
        let q = HeraldedWriter::default()
            .derived_quantities(0.5, 1.0, &CountedExposure::default())
            .unwrap();
        assert!(q.iter().any(|d| d.name == "wafer_time"));
        assert!(q.iter().any(|d| d.name == "wafer_time_years"));
        // The current limit of an invalid ratio is not a number.
        let channel = HeraldChannel::design_point();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(channel.current_limit_pa(bad).is_nan(), "{bad}");
        }
    }

    /// An odd, non-square field and a fractional design: the sampler keeps
    /// the expected dose, conserves the electrons and measures the central
    /// feature (edges on pixel boundaries and inside pixels).
    #[test]
    fn test_exposure_of_an_odd_non_square_field() {
        let (ny, nx) = (37, 81);
        let design = Array2::from_shape_fn((ny, nx), |(_, col)| match col {
            30..=50 => 0.0,
            29 | 51 => 0.5,
            _ => 1.0,
        });
        let exposure = CountedExposure {
            realizations: 4,
            seed: 21,
            ..CountedExposure::default()
        };
        for control in [
            DoseControl::Poisson,
            DoseControl::Counted,
            DoseControl::CountedProbe,
        ] {
            let r = simulate_counted_exposure(&design, 1.0, 1.5, &lossy(0.7), control, &exposure)
                .unwrap();
            assert_eq!(r.expected_dose.dim(), (ny, nx));
            assert_eq!(r.writer_dose.dim(), (ny, nx));
            assert_relative_eq!(r.expected_dose.sum(), design.sum(), max_relative = 1e-12);
            assert_relative_eq!(r.writer_dose.sum() / design.sum(), 1.0, max_relative = 0.03);
            // 21 opaque columns plus two half-open ones: 22 nm at threshold ½.
            assert_eq!(r.writer.rows_measured + r.writer.rows_lost, 4 * ny);
            assert_relative_eq!(r.writer.cd_mean_nm, 22.0, epsilon = 0.3);
        }
    }

    /// Mask-level entry points: the ghost image of a line/space mask and the
    /// exposure statistics of the three architectures.
    #[test]
    fn test_writer_image_and_exposure_of_a_mask() {
        let mask = Mask::line_space(16.0, 32.0).unwrap();
        let grid = GridConfig::new(64, 1.0).unwrap();
        let writer = HeraldedWriter::default();
        let image = writer.image(&mask, &grid).unwrap();
        assert_relative_eq!(image.open_fraction, 0.5, max_relative = 1e-12);
        assert_relative_eq!(image.address_blur_nm, 1.439_843_047, max_relative = 1e-9);
        // β = 0.5·(μ_a + ρ)/q = 4.553e-3.
        assert_relative_eq!(
            image.background_ratio,
            4.553_202_654e-3,
            max_relative = 1e-6
        );
        assert!(image.ideal_contrast > 0.999_99);
        assert_relative_eq!(
            image.contrast,
            1.0 / (1.0 + 2.0 * image.background_ratio),
            max_relative = 1e-5
        );
        assert_eq!(image.image.data.dim(), (64, 64));
        assert_relative_eq!(image.image.x_min_nm, -32.0);
        assert_relative_eq!(image.image.x_max_nm, 32.0);
        assert_relative_eq!(
            image.budget.fano_factor,
            0.657_637_765_9,
            max_relative = 1e-9
        );

        let exposure = CountedExposure {
            realizations: 4,
            seed: 3,
            ..CountedExposure::default()
        };
        let counted = writer.expose(&mask, &grid, &exposure).unwrap();
        assert_relative_eq!(
            counted.predicted_noise_ratio,
            0.722_564_793_121,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            counted.writer_noise_variance / counted.poisson_noise_variance,
            0.722_564_793_121,
            max_relative = 0.25
        );
        assert!(counted.writer.ler_3sigma_nm < 1.05 * counted.poisson.ler_3sigma_nm);
        assert_eq!(counted.writer.rows_measured, 256);
        // A bucket detector locates no electron: Poisson statistics.
        let bucket = HeraldedWriter::membrane_writer(WriterArchitecture::MaskBucket);
        let poisson = bucket.expose(&mask, &grid, &exposure).unwrap();
        assert_eq!(poisson.predicted_noise_ratio, 1.0);
        assert_relative_eq!(
            poisson.writer.ler_3sigma_nm,
            poisson.poisson.ler_3sigma_nm,
            max_relative = 0.35
        );
        let q = bucket.derived_quantities(0.5, 1.0, &exposure).unwrap();
        // 10x photon magnification x 200x electron demagnification: a 16 nm
        // line is a 32 um mask feature. Only a mask architecture reports it.
        assert_eq!(dq(&q, "mask_scale"), 2000.0);
        assert!(writer
            .derived_quantities(0.5, 1.0, &exposure)
            .unwrap()
            .iter()
            .all(|d| d.name != "mask_scale"));
        assert_eq!(dq(&q, "noise_variance_ratio"), 1.0);
        assert_eq!(dq(&q, "pixel_fano_factor"), 1.0);
        assert_eq!(dq(&q, "ler_writer_3sigma"), dq(&q, "ler_poisson_3sigma"));
        // An opaque mask (dark field, no opening) cannot be imaged or exposed.
        let opaque = Mask {
            mask_type: crate::mask::MaskType::Binary,
            features: Vec::new(),
            dark_field: true,
        };
        assert!(design_from_mask(&opaque, &grid).iter().all(|&v| v == 0.0));
        for w in [writer, bucket, HeraldedWriter::chip_probe()] {
            assert!(w.image(&opaque, &grid).is_err());
            assert!(w.expose(&opaque, &grid, &exposure).is_err());
        }
    }

    #[test]
    fn test_write_time_scaling() {
        // Mask and bucket detector: no quota per pixel, so the time is the
        // mean one, n̄·A / (R_g (q + a(μ_a + ρ))) = 90.14 s per µm² (NumPy),
        // linear in dose and area and independent of the pixel.
        let bucket = HeraldedWriter::membrane_writer(WriterArchitecture::MaskBucket);
        let mean = bucket.write_time_s(100.0, 1.0, 0.5, 1.0).unwrap();
        assert_relative_eq!(mean, 90.139_588_266_1, max_relative = 1e-9);
        assert_relative_eq!(
            bucket.write_time_s(200.0, 3.0, 0.5, 4.0).unwrap(),
            6.0 * mean,
            max_relative = 1e-12
        );
        // Charge over the whole delivered current would be
        // 6.2415e6 / 69 556.55 s⁻¹ = 89.73 s.
        assert_relative_eq!(
            mean / (6.241_509_074e6 / 69_556.553_789_98),
            1.004_532_56,
            max_relative = 1e-8
        );
        // The addressed writer waits for its slowest pixel: × 2.5101 at
        // 17.98 gates per pixel, × 1.9809 at twice the dose (35.97 gates).
        let writer = HeraldedWriter::default();
        let base = writer.write_time_s(100.0, 1.0, 0.5, 1.0).unwrap();
        assert_relative_eq!(base, mean * 2.510_144_199_8, max_relative = 1e-8);
        assert_relative_eq!(
            writer.write_time_s(200.0, 3.0, 0.5, 1.0).unwrap(),
            6.0 * mean * 1.980_855_110_2,
            max_relative = 1e-8
        );
        // A denser pattern accepts more heralds and writes each µm² faster.
        assert!(writer.write_time_s(100.0, 1.0, 1.0, 1.0).unwrap() < base);
        // At full acceptance every delivered electron lands on the pattern.
        let full = bucket.budget(1.0).unwrap();
        assert_relative_eq!(
            bucket.write_time_s(100.0, 1.0, 1.0, 1.0).unwrap(),
            6.241_509_074e6 / full.delivered_rate_hz,
            max_relative = 1e-9
        );
        // The TU Wien imager at a = 0.5 (q = 0.0466, 0.0150 strays per gate):
        // (q + μ_a)/(q + ½μ_a) = 1.1384 longer than charge over current.
        let tu = HeraldedWriter::tu_wien_2026();
        let half = tu.budget(0.5).unwrap();
        assert_relative_eq!(
            tu.write_time_s(100.0, 1.0, 0.5, 1.0).unwrap() * half.delivered_rate_hz
                / 6.241_509_074e6,
            1.138_44,
            max_relative = 1e-5
        );
        // Validation: dose, area, open fraction and pixel.
        assert!(writer.write_time_s(-100.0, 1.0, 0.5, 1.0).is_err());
        assert!(writer.write_time_s(100.0, f64::NAN, 0.5, 1.0).is_err());
        assert!(writer.write_time_s(100.0, -1.0, 0.5, 1.0).is_err());
        assert_eq!(writer.write_time_s(100.0, 0.0, 0.5, 1.0).unwrap(), 0.0);
        assert!(writer.write_time_s(100.0, 1.0, 0.0, 1.0).is_err());
        assert!(writer.write_time_s(100.0, 1.0, 0.5, 0.0).is_err());
        // The chip-fed probe (no quota wait) is about 1460 times faster per
        // exposed area than the addressed membrane writer.
        let chip = HeraldedWriter::chip_probe()
            .write_time_s(100.0, 1.0, 0.5, 1.0)
            .unwrap();
        assert_relative_eq!(chip, 0.154_908_882_2, max_relative = 1e-8);
        assert!(
            base / chip > 1400.0 && base / chip < 1500.0,
            "{}",
            base / chip
        );
    }

    /// Deposited-energy dilution of the counting benefit against its closed
    /// form and an independent compound Monte Carlo: binomial against
    /// Poisson counts of the same mean, each primary depositing a
    /// Gamma-distributed energy of squared coefficient of variation CV².
    #[test]
    fn test_energy_deposition_dilutes_the_counting_benefit() {
        // (CV² + R)/(CV² + 1); the design point at CV² = 5: 0.95376.
        assert_relative_eq!(
            energy_deposition_noise_ratio(0.722_564_793_121, 5.0).unwrap(),
            0.953_760_798_854,
            max_relative = 1e-11
        );
        assert_eq!(energy_deposition_noise_ratio(0.4, 0.0).unwrap(), 0.4);
        assert_eq!(
            energy_deposition_noise_ratio(0.4, f64::INFINITY).unwrap(),
            1.0
        );
        assert_eq!(energy_deposition_noise_ratio(1.0, 3.0).unwrap(), 1.0);
        assert!(energy_deposition_noise_ratio(-0.1, 1.0).is_err());
        assert!(energy_deposition_noise_ratio(f64::NAN, 1.0).is_err());
        assert!(energy_deposition_noise_ratio(0.5, -1.0).is_err());
        assert!(energy_deposition_noise_ratio(0.5, f64::NAN).is_err());
        let mut rng = StdRng::seed_from_u64(31);
        let gates = 40u64;
        for (q, cv2) in [(0.5, 1.0), (0.8, 0.25), (0.35, 2.0)] {
            let trials = 200_000;
            let shape = 1.0 / cv2;
            let deposit = |n: u64, rng: &mut StdRng| -> f64 {
                if n == 0 {
                    0.0
                } else {
                    rng.sample(Gamma::new(n as f64 * shape, 1.0 / shape).unwrap())
                }
            };
            let variance = |samples: &[f64]| {
                let mean = samples.iter().sum::<f64>() / samples.len() as f64;
                samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64
            };
            let counted: Vec<f64> = (0..trials)
                .map(|_| {
                    let n = rng.sample(Binomial::new(gates, q).unwrap());
                    deposit(n, &mut rng)
                })
                .collect();
            let poisson: Vec<f64> = (0..trials)
                .map(|_| {
                    let n: f64 = rng.sample(Poisson::new(gates as f64 * q).unwrap());
                    deposit(n as u64, &mut rng)
                })
                .collect();
            let sampled = variance(&counted) / variance(&poisson);
            let closed = energy_deposition_noise_ratio(1.0 - q, cv2).unwrap();
            assert_relative_eq!(sampled, closed, max_relative = 0.02);
        }
    }

    #[test]
    fn test_ln_gamma_and_incomplete_gamma() {
        // math.lgamma (C library).
        for (x, expected) in [
            (0.1, 2.252_712_651_734_205_5),
            (0.5, 0.572_364_942_924_700_4),
            (2.5, 0.284_682_870_472_919_6),
            (10.0, 12.801_827_480_081_467),
            (100.5, 361.435_540_467_777_6),
            (1e6, 12_815_504.569_147_613),
        ] {
            assert_relative_eq!(ln_gamma(x), expected, max_relative = 1e-13);
        }
        assert!(ln_gamma(1.0).abs() < 1e-14 && ln_gamma(2.0).abs() < 1e-14);
        // Integer shape: Q(n, x) = e^-x Σ_{k<n} x^k/k! exactly.
        for (n, x) in [
            (1.0, 0.7),
            (3.0, 2.0),
            (18.0, 12.0),
            (18.0, 30.0),
            (5.0, 60.0),
        ] {
            let mut term = 1.0;
            let mut sum = 1.0;
            for k in 1..n as u32 {
                term *= x / k as f64;
                sum += term;
            }
            let q_exact = (-x).exp() * sum;
            let (p, q) = regularized_gamma(n, x);
            assert_relative_eq!(q, q_exact, max_relative = 1e-12);
            assert_relative_eq!(p + q, 1.0, max_relative = 1e-15);
        }
        assert_eq!(regularized_gamma(2.0, 0.0), (0.0, 1.0));
    }

    /// E[max of M iid Gamma(N)]/N against independent values: 1 for M = 1;
    /// exactly 163/128 for N = 4, M = 2 (E|X − Y| = 2N·C(2N, N)/4^N); NumPy
    /// quadrature with an exact finite-sum Q for N = 18 and a lgamma-series Q
    /// otherwise, cross-checked by a Monte Carlo of 200 fields (2.5215 ±
    /// 0.0078 for the design point's 18 gates and 3.93e5 pixels).
    #[test]
    fn test_quota_fill_time_factor() {
        assert_relative_eq!(
            quota_fill_time_factor(5.0, 1.0).unwrap(),
            1.0,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            quota_fill_time_factor(4.0, 2.0).unwrap(),
            163.0 / 128.0,
            max_relative = 1e-9
        );
        for (n, m, expected) in [
            (
                18.0,
                std::f64::consts::PI * 500.0 * 500.0 / 2.0,
                2.509_301_211_1,
            ),
            (2.5, 10.0, 2.157_608_324_9),
            (100.0, 1e4, 1.432_364_775_9),
        ] {
            assert_relative_eq!(
                quota_fill_time_factor(n, m).unwrap(),
                expected,
                max_relative = 1e-8
            );
        }
        // Small quotas: M = 1 is exactly 1, and the t^N cusp of P at t → 0 is
        // integrated in u = t^N. Exact M = 2 values 1 + Γ(N + ½)/(√π Γ(N + 1))
        // (math.lgamma); others by NumPy quadrature in u, checked
        // by Monte Carlo (3.340 ± 0.005, 38.64 ± 0.03, 8.591 ± 0.006).
        for n in [0.01, 0.1, 0.5, 0.999] {
            assert_eq!(quota_fill_time_factor(n, 1.0).unwrap(), 1.0);
        }
        for (n, expected) in [
            (0.01, 1.986_392_612_0),
            (0.1, 1.883_151_389_9),
            (0.3, 1.731_886_043_8),
            (0.5, 1.636_619_772_4),
            (2.0, 1.375),
        ] {
            assert_relative_eq!(
                quota_fill_time_factor(n, 2.0).unwrap(),
                expected,
                max_relative = 1e-8
            );
        }
        for (n, m, expected, tolerance) in [
            (0.7, 10.0, 3.342_958_828_9, 1e-8),
            (0.1, 1000.0, 38.615_733_08, 1e-6),
            (0.3, 50.0, 8.604_662_77, 1e-6),
        ] {
            assert_relative_eq!(
                quota_fill_time_factor(n, m).unwrap(),
                expected,
                max_relative = tolerance
            );
        }
        // More pixels wait longer; more gates per pixel average out.
        assert!(
            quota_fill_time_factor(18.0, 1e6).unwrap() > quota_fill_time_factor(18.0, 1e3).unwrap()
        );
        assert!(
            quota_fill_time_factor(180.0, 1e5).unwrap()
                < quota_fill_time_factor(18.0, 1e5).unwrap()
        );
        // Robust far out: a million gates, a trillion pixels.
        let far = quota_fill_time_factor(1e6, 1e12).unwrap();
        assert!(far > 1.0 && far < 1.01, "{far}");
        assert!(quota_fill_time_factor(0.0, 10.0).is_err());
        assert!(quota_fill_time_factor(f64::NAN, 10.0).is_err());
        assert!(quota_fill_time_factor(10.0, 0.5).is_err());
        assert!(quota_fill_time_factor(10.0, f64::INFINITY).is_err());
    }

    #[test]
    fn test_serde_round_trip() {
        for writer in [
            HeraldedWriter::default(),
            HeraldedWriter::tu_wien_2026(),
            HeraldedWriter::chip_probe(),
        ] {
            let text = toml::to_string(&writer).unwrap();
            let back: HeraldedWriter = toml::from_str(&text).unwrap();
            assert_eq!(back, writer);
        }
        let text = toml::to_string(&HeraldedWriter::chip_probe()).unwrap();
        assert!(text.contains("architecture = \"scanned_probe\""), "{text}");
    }

    /// Mean and standard error of the sampled noise ratio over `seeds`
    /// independent runs of `realizations` fields each.
    fn sampled_ratio(
        design: &Array2<f64>,
        address_blur_nm: f64,
        gates: &GateStatistics,
        control: DoseControl,
        exposure: CountedExposure,
        seeds: u64,
    ) -> (f64, f64, f64) {
        let mut ratios = Vec::new();
        let mut predicted = f64::NAN;
        for seed in 0..seeds {
            let r = simulate_counted_exposure(
                design,
                1.0,
                address_blur_nm,
                gates,
                control,
                &CountedExposure {
                    seed: exposure.seed + seed,
                    ..exposure
                },
            )
            .unwrap();
            ratios.push(r.writer_noise_variance / r.poisson_noise_variance);
            predicted = r.predicted_noise_ratio;
        }
        let n = ratios.len() as f64;
        let mean = ratios.iter().sum::<f64>() / n;
        let sem =
            (ratios.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt();
        (mean, sem, predicted)
    }

    /// High-statistics check of the open-fraction dependence of a broad
    /// beam (run with `--release -- --ignored`, about 20 s). Fixtures: the
    /// exact noise ratio of the pixel-binned lattice, `1 − (1 − F_px)·S²`
    /// with `S = Σ_d (K⋆K)(d)(B⋆B)(d) / (B⋆B)(0)` from the transfer kernels
    /// K (address blur) and B (resist blur), computed with NumPy by
    /// midpoint quadrature,
    /// for F_px = 1 − q²/(q + a·(μ_a + ρ)). Without the open fraction all
    /// three rows of a channel would be predicted alike.
    #[test]
    #[ignore = "high-statistics Monte Carlo; run in release"]
    fn test_broad_beam_noise_follows_the_open_fraction() {
        let exposure = CountedExposure {
            realizations: 40,
            seed: 300,
            ..CountedExposure::default()
        };
        for (q, stray, rows) in [
            (
                0.8,
                0.3,
                [(0, 0.483_878), (128, 0.402_385), (192, 0.351_161)],
            ),
            (
                0.5,
                0.5,
                [(0, 0.778_229), (128, 0.704_305), (192, 0.645_166)],
            ),
        ] {
            let gates = GateStatistics {
                delivery_probability: q,
                accidentals_per_gate: stray,
                leakage_per_gate: 0.0,
            };
            for (line, lattice) in rows {
                let design = line_design(128, 256, line);
                let a = design.sum() / design.len() as f64;
                let (mean, sem, predicted) =
                    sampled_ratio(&design, 1.0, &gates, DoseControl::Counted, exposure, 6);
                println!("q {q} stray {stray} a {a}: {mean:.4} ± {sem:.4}, lattice {lattice}, closed {predicted:.4}");
                assert_relative_eq!(
                    predicted,
                    noise_variance_ratio(gates.broad_beam_fano(a), 1.0, 1.0, 3.0),
                    max_relative = 1e-12
                );
                assert_relative_eq!(mean, lattice, max_relative = 0.025);
                assert_relative_eq!(mean, predicted, max_relative = 0.03);
            }
        }
        // A probe keeps its strays on the address: the open fraction does
        // not enter (lattice value of F = 0.41818 for q = 0.8, μ_a = 0.3).
        let gates = GateStatistics {
            delivery_probability: 0.8,
            accidentals_per_gate: 0.3,
            leakage_per_gate: 0.0,
        };
        let design = line_design(128, 256, 128);
        let (mean, _, _) =
            sampled_ratio(&design, 1.0, &gates, DoseControl::CountedProbe, exposure, 6);
        assert_relative_eq!(mean, 0.483_878, max_relative = 0.025);
    }

    /// High-statistics check of the address blur at and above the pixel,
    /// where the counted Monte Carlo is accepted (lossless gates, open
    /// field; lattice fixtures as above). At σ_w = a the lattice sits 5 %
    /// above (σ_b = 3a) or 4 % below (σ_b = a) the continuum closed form.
    #[test]
    #[ignore = "high-statistics Monte Carlo; run in release"]
    fn test_counted_noise_against_the_address_blur() {
        let open = Array2::from_elem((128, 256), 1.0);
        for (address, resist, lattice, gap) in [
            (1.0, 3.0, 0.112_916, 1.0509),
            (1.0, 1.0, 0.499_615, 0.9606),
            (1.439_843_047_125, 3.0, 0.196_369, 1.0159),
            (2.0, 3.0, 0.312_499, 1.0013),
            (3.0, 3.0, 0.499_994, 0.9954),
        ] {
            let exposure = CountedExposure {
                resist_blur_nm: resist,
                realizations: 40,
                seed: 400,
                ..CountedExposure::default()
            };
            let (mean, sem, predicted) = sampled_ratio(
                &open,
                address,
                &GateStatistics::ideal(),
                DoseControl::Counted,
                exposure,
                5,
            );
            println!("sigma_w {address} sigma_b {resist}: {mean:.4} ± {sem:.4}, lattice {lattice}, closed {predicted:.4}");
            assert_relative_eq!(lattice / predicted, gap, max_relative = 1e-3);
            assert_relative_eq!(mean, lattice, max_relative = 0.02);
        }
    }

    /// At the gate threshold the sampler still meets the closed form within
    /// the lattice gap (lossless gates, σ_w = a, the worst case measured):
    /// the quota discreteness only shows far below it (measured with the
    /// guard disabled when the threshold was chosen).
    #[test]
    #[ignore = "high-statistics Monte Carlo; run in release"]
    fn test_counted_sampler_at_the_gate_threshold() {
        let open = Array2::from_elem((128, 256), 1.0);
        for (resist, lattice) in [(3.0, 0.112_916), (1.0, 0.499_615)] {
            let exposure = CountedExposure {
                dose_uc_cm2: 1.0001 * MIN_GATES_PER_PIXEL / ELECTRONS_PER_NM2_PER_UC_CM2,
                resist_blur_nm: resist,
                realizations: 30,
                seed: 500,
                ..CountedExposure::default()
            };
            let (mean, sem, predicted) = sampled_ratio(
                &open,
                1.0,
                &GateStatistics::ideal(),
                DoseControl::Counted,
                exposure,
                4,
            );
            println!(
                "sigma_b {resist}: {mean:.4} ± {sem:.4}, lattice {lattice}, closed {predicted:.4}"
            );
            assert_relative_eq!(mean, lattice, max_relative = 0.03);
            assert_relative_eq!(mean, predicted, max_relative = 0.1);
        }
    }
}
