"""Bindings of the heralded electron–photon ghost lithography module (🧪).

Fixture numbers are those of the core's unit tests
(``crates/highuvlith-core/src/ghost.rs`` and ``source_models/physics.rs``),
which were computed independently of the Rust code with NumPy and the Python
standard library. Closed forms that fit in a few lines are recomputed here as
well (CODATA constants, ``math.erf``, 1D quadrature), so these tests check the
bindings against the physics and not only against themselves.
"""

import math
import sys
import threading
import time
import warnings

import numpy as np
import pytest

import highuvlith as huv

HC_EV_NM = 1239.84193
E_CHARGE = 1.602176634e-19
ELECTRON_REST_KEV = 510.99895
FINE_STRUCTURE = 7.2973525693e-3
BETA_200_KEV = 0.695314471262745

BUDGET_KEYS = {
    "acceptance", "electron_rate_hz", "pair_rate_hz", "herald_rate_hz", "gate_rate_hz",
    "gate_duty", "capture_probability", "delivery_probability", "accidentals_per_gate",
    "leakage_per_gate", "signal_rate_hz", "accidental_rate_hz", "leakage_rate_hz",
    "delivered_rate_hz", "background_fraction", "coincidence_to_accidental", "fano_factor",
    "variance_reduction", "delivered_current_pa",
}  # fmt: skip


def _line_space():
    """16 nm opaque lines on a 32 nm pitch, pixel-aligned on 64 × 1 nm."""
    return huv.MaskConfig.line_space(16.0, 32.0), huv.GridConfig(64, 1.0)


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _psi(z):
    """Antiderivative of the normal distribution function."""
    return z * _phi(z) + math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# --- entanglement witness ----------------------------------------------------


def test_witness_reproduces_the_published_product():
    # 1.164 µm × 0.487 µm⁻¹ → 0.321 (journal: ≤ 0.321 ± 0.027).
    w = huv.epr_witness(1164.0, 0.487)
    u = 1164.0e-3 * 0.487
    assert w["uncertainty_product"] == pytest.approx(u, rel=1e-13)
    assert w["variance_product"] == pytest.approx(0.321339329424, rel=1e-12)
    assert abs(w["variance_product"] - 0.321) < 0.027
    assert w["entangled"] is True
    # Entangled by the separability criterion; the widths alone do not reach
    # Reid's stricter bound (product < 1/2).
    assert w["steering"] is False
    assert w["schmidt_number"] == pytest.approx(1.165473557710, rel=1e-11)
    assert w["schmidt_number"] == pytest.approx(0.5 * (u + 1.0 / u), rel=1e-13)
    assert w["position_correlation_nm"] == 1164.0 and w["momentum_correlation_per_um"] == 0.487
    assert huv.PairSource.tu_wien_2026().witness() == w
    # The preprint values (1.448 µm, 0.489 µm⁻¹) give its 0.502 ± 0.047.
    assert huv.epr_witness(1448.0, 0.489)["variance_product"] == pytest.approx(
        0.501365957184, rel=1e-12
    )


def test_witness_limits_and_validation():
    product_state = huv.epr_witness(1000.0, 1.0)  # u = 1 saturates the bound
    assert product_state["variance_product"] == pytest.approx(1.0, rel=1e-14)
    assert not product_state["entangled"] and product_state["schmidt_number"] == 1.0
    strong = huv.epr_witness(100.0, 1.0)  # u = 0.1: K = (0.1 + 10)/2
    assert strong["entangled"] and strong["steering"]
    assert strong["schmidt_number"] == pytest.approx(5.05, rel=1e-12)
    assert not huv.epr_witness(500.0, 1.0)["steering"]  # strict inequality at 1/2
    assert huv.PairSource.photonic_chip_2022().witness() is None
    for bad in ((0.0, 1.0), (100.0, -1.0), (float("nan"), 1.0)):
        with pytest.raises(ValueError, match="invalid parameter"):
            huv.epr_witness(*bad)


# --- pair source -------------------------------------------------------------


def test_membrane_source_derives_correlations_and_kinematics():
    # An rms divergence of 0.194386 µrad at 200 keV is Δk₊ = 0.487 rad/µm.
    source = huv.PairSource.membrane(200.0, 10.0, 550.0, 0.17, 0.194386090, 11.5, 1e-6)
    assert source.has_spatial_correlation
    assert source.momentum_correlation_per_um == pytest.approx(0.487, rel=1e-8)
    # Gaussian with the Airy FWHM: 0.514497 λ/NA / 2.35482 = 0.218487 λ/NA.
    assert source.position_correlation_nm == pytest.approx(706.868905999, rel=1e-10)
    assert source.position_correlation_nm == pytest.approx(
        0.514496984981 / (2.0 * math.sqrt(2.0 * math.log(2.0))) * 550.0 / 0.17, rel=1e-11
    )
    assert source.divergence_urad() == pytest.approx(0.194386090, rel=1e-8)
    assert (source.illuminated_radius_um, source.collection_na) == (11.5, 0.17)
    # Kinematics from CODATA constants.
    gamma = 1.0 + 200.0 / ELECTRON_REST_KEV
    beta = math.sqrt(1.0 - 1.0 / gamma**2)
    wavelength_pm = HC_EV_NM / math.sqrt(200e3 * (200e3 + 2e3 * ELECTRON_REST_KEV)) * 1e3
    assert source.gamma() == pytest.approx(gamma, rel=1e-13)
    assert source.gamma() == pytest.approx(1.391390236712, rel=1e-11)
    assert source.beta() == pytest.approx(beta, rel=1e-13)
    assert source.beta() == pytest.approx(BETA_200_KEV, rel=1e-12)
    assert source.electron_wavelength_pm() == pytest.approx(wavelength_pm, rel=1e-13)
    assert source.electron_wavelength_pm() == pytest.approx(2.507933935144956, rel=1e-12)
    assert source.electron_wavenumber_per_nm() == pytest.approx(
        2e3 * math.pi / wavelength_pm, rel=1e-13
    )
    # Recoil k_γ·NA/k_e = λ_e·NA/λ.
    assert source.recoil_angle_urad() == pytest.approx(0.775179580, rel=1e-8)
    assert source.recoil_angle_urad() == pytest.approx(
        wavelength_pm * 1e-3 * 0.17 / 550.0 * 1e6, rel=1e-12
    )
    assert source.photon_energy_ev() == pytest.approx(HC_EV_NM / 550.0, rel=1e-13)
    assert source.electron_rate_hz() == pytest.approx(10e-12 / E_CHARGE, rel=1e-13)
    assert source.pair_rate_hz() == pytest.approx(62.41509074, rel=1e-9)
    # The scalar-Airy reference photon arm at NA 0.17 would give (0.706869 × 0.487)².
    assert source.witness()["variance_product"] == pytest.approx(
        (0.706868905999 * 0.487) ** 2, rel=1e-8
    )
    # Halving the divergence halves Δk₊; doubling the NA halves Δx₋.
    tighter = huv.PairSource.membrane(200.0, 10.0, 550.0, 0.34, 0.097193045, 11.5, 1e-6)
    assert tighter.momentum_correlation_per_um == pytest.approx(0.2435, rel=1e-8)
    assert tighter.position_correlation_nm == pytest.approx(353.4344529995, rel=1e-10)


def test_source_presets_and_properties():
    wien = huv.PairSource.tu_wien_2026()
    assert (wien.electron_energy_kev, wien.beam_current_pa) == (200.0, 10.0)
    assert (wien.photon_wavelength_nm, wien.pair_probability) == (550.0, 6.4e-7)
    assert wien.position_correlation_nm == 1164.0
    assert wien.momentum_correlation_per_um == 0.487
    assert (wien.illuminated_radius_um, wien.collection_na) == (11.5, 0.17)
    # The measured width is 1.65× the scalar-Airy reference of its own NA.
    limit = huv.PairSource.membrane(200.0, 10.0, 550.0, 0.17).position_correlation_nm
    assert wien.position_correlation_nm / limit == pytest.approx(1.6467, rel=1e-4)

    design = huv.PairSource.membrane_design_point()
    assert design == huv.PairSource.membrane()
    assert design.position_correlation_nm == pytest.approx(207.185713827, rel=1e-10)
    assert design.momentum_correlation_per_um == pytest.approx(0.501064658772, rel=1e-10)
    w = design.witness()
    assert w["variance_product"] == pytest.approx(0.010777230117, rel=1e-9)
    assert w["entangled"] and w["steering"]
    assert w["schmidt_number"] == pytest.approx(4.868238832, rel=1e-9)

    for chip in (huv.PairSource.photonic_chip_2022(), huv.PairSource.photonic_chip_design_point()):
        assert not chip.has_spatial_correlation
        assert chip.position_correlation_nm is None
        assert chip.momentum_correlation_per_um is None
        assert chip.illuminated_radius_um is None and chip.collection_na is None
        assert chip.recoil_angle_urad() is None and chip.divergence_urad() is None
        assert chip.witness() is None
        assert "single mode" in repr(chip)
    assert huv.PairSource.guided_mode() == huv.PairSource.photonic_chip_design_point()
    assert huv.PairSource.photonic_chip_2022().pair_probability == 4.6e-5
    explicit = huv.PairSource(200.0, 10.0, 550.0, 6.4e-7, 1164.0, 0.487, 11.5, 0.17)
    assert explicit == wien


def test_source_validation():
    # Position correlation below 1/(4π·NA/λ + Δk₊) = 229 nm; momentum below 1/R = 0.087.
    with pytest.raises(ValueError, match="uncertainty relation"):
        huv.PairSource(200.0, 10.0, 550.0, 1e-6, 200.0, 0.487, 11.5, 0.17)
    with pytest.raises(ValueError, match="diffraction limit of the illuminated disc"):
        huv.PairSource(200.0, 10.0, 550.0, 1e-6, 1164.0, 0.05, 11.5, 0.17)
    # A divergence below the diffraction limit of the disc (0.0347 µrad).
    with pytest.raises(ValueError):
        huv.PairSource.membrane(200.0, 10.0, 550.0, 0.17, 0.03, 11.5, 1e-6)
    huv.PairSource.membrane(200.0, 10.0, 550.0, 0.17, 0.04, 11.5, 1e-6)
    # The four spatial arguments go together or not at all.
    for partial in (
        {"position_correlation_nm": 1164.0},
        {"position_correlation_nm": 1164.0, "momentum_correlation_per_um": 0.487},
        {"illuminated_radius_um": 11.5, "collection_na": 0.17},
    ):
        with pytest.raises(ValueError, match="given together"):
            huv.PairSource(200.0, 10.0, 550.0, 1e-6, **partial)
    for bad in (
        {"electron_energy_kev": 0.0},
        {"beam_current_pa": -1.0},
        {"photon_wavelength_nm": float("nan")},
        {"pair_probability": 0.0},
        {"pair_probability": 1.5},
    ):
        args = {
            "electron_energy_kev": 200.0, "beam_current_pa": 10.0,
            "photon_wavelength_nm": 550.0, "pair_probability": 1e-6,
        }  # fmt: skip
        args.update(bad)
        with pytest.raises(ValueError, match="invalid parameter"):
            huv.PairSource(**args)
    with pytest.raises(ValueError):
        huv.PairSource.membrane(collection_na=0.0)
    with pytest.raises(ValueError):
        huv.PairSource.guided_mode(pair_probability=2.0)


# --- herald channel and budget -----------------------------------------------


def test_channel_defaults_presets_and_capture_probability():
    design = huv.HeraldChannel()
    assert design == huv.HeraldChannel.design_point()
    assert design.filter_leakage == 4.8e-3
    assert (design.collection_efficiency, design.detector_efficiency) == (1.0, 0.9)
    assert (design.dark_count_rate_hz, design.gate_window_ps) == (100.0, 100.0)
    assert (design.timing_jitter_ps, design.blanker_leakage) == (20.0, 1e-6)
    assert design.electron_transmission == 0.35
    wien = huv.HeraldChannel.tu_wien_2026()
    assert (wien.dark_count_rate_hz, wien.gate_window_ps, wien.blanker_leakage) == (130.0, 5e4, 0.0)
    # erf(τ / (2√2 σ_t)).
    assert design.capture_probability() == pytest.approx(0.987580669348, rel=1e-11)
    assert design.capture_probability() == pytest.approx(
        math.erf(100.0 / (2.0 * math.sqrt(2.0) * 20.0)), rel=1e-13
    )
    assert huv.HeraldChannel(timing_jitter_ps=100.0).capture_probability() == pytest.approx(
        0.382924922548, rel=1e-11
    )
    ideal = huv.HeraldChannel.ideal()
    assert ideal.capture_probability() == 1.0
    # Current at which accidentals are 1 % of the partners: e·p_c·η_e/(100·100 ps·4.8e-3).
    assert design.current_limit_pa(100.0) == pytest.approx(1153.744865452, rel=1e-9)
    assert math.isinf(ideal.current_limit_pa(100.0))
    with pytest.raises(ValueError):
        design.current_limit_pa(0.0)
    for bad in (
        {"detector_efficiency": 0.0},
        {"collection_efficiency": 1.1},
        {"dark_count_rate_hz": -1.0},
        {"gate_window_ps": 0.0},
        {"timing_jitter_ps": -1.0},
        {"blanker_leakage": 2.0},
        {"filter_leakage": -0.1},
        {"electron_transmission": 0.0},
    ):
        with pytest.raises(ValueError, match="invalid parameter"):
            huv.HeraldChannel(**bad)


def test_channel_budget_fixture_without_an_energy_filter():
    # Every rate against the independent re-derivation of the core test
    # (whose source has 3.6e-5 photons per electron, not the design point's 7.1e-5).
    source = huv.PairSource.membrane(pair_probability=3.6e-5)
    channel = huv.HeraldChannel(
        collection_efficiency=0.3, filter_leakage=1.0, electron_transmission=0.5
    )
    b = channel.budget(source, 0.5)
    assert set(b) == BUDGET_KEYS
    expected = {
        "acceptance": 0.5,
        "electron_rate_hz": 6.241509074e9,
        "pair_rate_hz": 2.246943267e5,
        "herald_rate_hz": 3.033373410e4,
        "gate_rate_hz": 3.043373410e4,
        "gate_duty": 3.043373410e-6,
        "capture_probability": 0.9875806693,
        "delivery_probability": 0.4921678248,
        "accidentals_per_gate": 0.6241509074,
        "leakage_per_gate": 0.2050845965,
        "fano_factor": 0.8485175028,
        "signal_rate_hz": 1.497850471e4,
        "accidental_rate_hz": 1.899524276e4,
        "leakage_rate_hz": 6.241490079e3,
        "delivered_rate_hz": 4.021523755e4,
        "background_fraction": 0.6275415582,
        "coincidence_to_accidental": 0.5935199620,
        "delivered_current_pa": 6.443191393e-3,
    }
    for key, value in expected.items():
        assert b[key] == pytest.approx(value, rel=1e-9), key
    # The flattened gate statistics reproduce the closed forms.
    q, mu, rho = b["delivery_probability"], b["accidentals_per_gate"], b["leakage_per_gate"]
    assert b["fano_factor"] == pytest.approx(huv.counted_fano(q, mu, rho), rel=1e-14)
    assert b["variance_reduction"] == pytest.approx(q * q / (q + mu + rho), rel=1e-13)
    # The lossless channel counts every electron.
    pairs = huv.PairSource.membrane(beam_current_pa=10.0, pair_probability=1e-3)
    lossless = huv.HeraldChannel.ideal().budget(pairs)
    assert lossless["acceptance"] == 1.0 and lossless["fano_factor"] == 0.0
    assert lossless["background_fraction"] == 0.0
    assert math.isinf(lossless["coincidence_to_accidental"])
    assert lossless["variance_reduction"] == pytest.approx(1.0, rel=1e-14)
    assert lossless["delivered_current_pa"] == pytest.approx(0.01, rel=1e-12)
    # Gates that overlap (1e5 gates/s × 20 µs > 1) and a bad acceptance are rejected.
    with pytest.raises(ValueError, match="gates overlap"):
        huv.HeraldChannel(gate_window_ps=2e7).budget(source, 0.5)
    for acceptance in (0.0, 1.5):
        with pytest.raises(ValueError, match="acceptance"):
            huv.HeraldChannel().budget(source, acceptance)


def test_membrane_writer_design_point_budget():
    writer = huv.HeraldedWriter.membrane_writer()
    assert writer == huv.HeraldedWriter(huv.PairSource.membrane_design_point())
    assert writer.architecture == "addressed"
    assert writer.source == huv.PairSource.membrane_design_point()
    assert writer.channel == huv.HeraldChannel.design_point()
    assert writer.optics == huv.GhostOptics()
    assert writer.optics.mask_scale() == 2000.0
    # sqrt((207.19/200)² + 1²).
    assert writer.address_blur_nm() == pytest.approx(1.439843047125, rel=1e-10)
    assert writer.address_blur_nm() == pytest.approx(
        math.hypot(writer.source.position_correlation_nm / 200.0, 1.0), rel=1e-13
    )
    b = writer.budget(0.5)
    assert set(b) == BUDGET_KEYS
    for key, value in {
        "herald_rate_hz": 199416.2149290,
        "gate_duty": 1.995162149e-5,
        "delivery_probability": 0.3454799886,
        "accidentals_per_gate": 2.995924356e-3,
        "leakage_per_gate": 1.501564463e-4,
        "fano_factor": 0.6576377659,
        "delivered_rate_hz": 69556.55378998,
        "background_fraction": 9.024227040e-3,
        "delivered_current_pa": 0.01114418852,
        "variance_reduction": 0.342362298732,
    }.items():
        assert b[key] == pytest.approx(value, rel=1e-9), key
    assert b == writer.channel.budget(writer.source, 0.5)
    # The herald rate is linear in the open fraction; accidentals per gate are not.
    full = writer.budget()
    assert full["acceptance"] == 1.0
    assert full["herald_rate_hz"] == pytest.approx(2.0 * b["herald_rate_hz"], rel=1e-12)
    assert full["accidentals_per_gate"] == b["accidentals_per_gate"]


def test_tu_wien_preset_returns_the_reported_rates():
    # About 7 coincidences/s behind the grating (14 without it) and about
    # 2.2 false coincidences/s (observed 2.5–3.5).
    writer = huv.HeraldedWriter.tu_wien_2026()
    assert writer.architecture == "mask_bucket"
    assert writer.optics == huv.GhostOptics.tu_wien_2026()
    assert writer.optics.electron_demagnification == 1.0
    assert writer.optics.photon_magnification == 9.5 and writer.optics.column_blur_nm == 0.0
    grating = writer.budget(0.5)
    for key, value in {
        "herald_rate_hz": 19.97282904,
        "gate_rate_hz": 149.9728290,
        "signal_rate_hz": 6.990490163,
        "accidentals_per_gate": 0.01497962178,
        "accidental_rate_hz": 2.246536256,
        "background_fraction": 0.2432098983,
        "fano_factor": 0.9647247185,
    }.items():
        assert grating[key] == pytest.approx(value, rel=1e-9), key
    assert grating["leakage_rate_hz"] == 0.0
    assert 6.5 < grating["signal_rate_hz"] < 7.5
    assert 1.5 < grating["accidental_rate_hz"] < 4.0
    assert writer.budget(1.0)["signal_rate_hz"] == pytest.approx(13.98098033, rel=1e-9)
    # Sample-plane ghost image: the correlation width is the blur.
    assert writer.address_blur_nm() == 1164.0
    # (11.5 µm / (2 × 1.164 µm))² = 24.4 resolvable spots in the beam.
    assert writer.derived_quantity("resolvable_spots") == pytest.approx(24.402241943, rel=1e-9)
    assert writer.derived_quantity("mask_scale") == 9.5


def test_chip_probe_is_a_scanned_probe():
    chip = huv.HeraldedWriter.chip_probe()
    assert chip.architecture == "scanned_probe"
    assert chip.source == huv.PairSource.photonic_chip_design_point()
    assert chip.channel.collection_efficiency == 0.5
    assert chip.channel.electron_transmission == 0.57
    # From Feist et al.: 4.6e-5 × 0.57 / 0.0011 = 2.38 % of the electrons in the
    # loss window, less 0.025 × 0.57 × (1 − 4.6e-5/0.025) undetected partners,
    # leaves a zero-loss tail; plus 0.025·(1 − 0.5·0.9)·0.57 for this chain.
    window = 4.6e-5 * 0.57 / 0.0011
    tail = window - 0.025 * 0.57 * (1.0 - 4.6e-5 / 0.025)
    assert chip.channel.filter_leakage == pytest.approx(tail + 0.025 * 0.55 * 0.57, rel=1e-12)
    assert chip.channel.filter_leakage == pytest.approx(0.01745008364, rel=1e-9)
    assert chip.address_blur_nm() == 2.0  # the probe size
    b = chip.budget(0.3)
    assert b["acceptance"] == 1.0  # a probe only dwells on open pixels
    for key, value in {
        "pair_rate_hz": 1.560377269e8,
        "herald_rate_hz": 7.021697708e7,
        "gate_duty": 7.021707709e-3,
        "delivery_probability": 0.5629201798,
        "accidentals_per_gate": 1.0891485537e-2,
        "fano_factor": 0.4477660574,
        "delivered_current_pa": 6.4554077565,
    }.items():
        assert b[key] == pytest.approx(value, rel=1e-9), key
    names = [name for name, *_ in chip.derived_quantities(0.3, 2.0)]
    assert "epr_variance_product" not in names and "field_diameter" not in names
    assert chip.derived_quantity("epr_variance_product") is None
    # A membrane source can drive a probe too: column blur, witness kept, no field.
    probe = huv.HeraldedWriter.membrane_writer("scanned_probe")
    assert probe.address_blur_nm() == 1.0
    assert probe.derived_quantity("epr_variance_product") is not None
    assert probe.derived_quantity("field_diameter") is None


# --- counting statistics (closed forms) --------------------------------------


def test_counted_and_partitioned_fano():
    def fano(q, mu=0.0, rho=0.0):
        return (q * (1.0 - q) + mu + rho * (1.0 + rho)) / (q + mu + rho)

    for args, fixture in (
        ((0.9, 0.01, 0.0), 0.109890109890),
        ((0.5, 0.05, 0.02), 0.562105263158),
        ((0.99, 0.0, 0.0), 0.01),
        ((0.7, 0.2, 0.3), 2.0 / 3.0),
    ):
        assert huv.counted_fano(*args) == pytest.approx(fixture, rel=1e-11)
        assert huv.counted_fano(*args) == pytest.approx(fano(*args), rel=1e-14)
    assert huv.counted_fano(1.0) == 0.0  # every electron counted
    assert huv.counted_fano(0.3) == pytest.approx(0.7, rel=1e-12)  # clean lossy channel: 1 − q
    assert huv.counted_fano(0.5, 500.0) == pytest.approx(1.0, rel=1e-3)  # mostly accidentals
    assert huv.counted_fano(0.5, 0.0, 5.0) > 1.0  # leakage over a random waiting time
    assert huv.counted_fano(0.0) == 1.0  # nothing delivered
    assert huv.partitioned_fano(0.0, 0.01) == pytest.approx(0.99, rel=1e-15)
    assert huv.partitioned_fano(0.3, 0.5) == pytest.approx(0.65, rel=1e-15)
    assert huv.partitioned_fano(0.0, 1.0) == 0.0
    assert huv.partitioned_fano(0.2, 0.0) == 1.0
    # One pixel of a 128 × 128 field with an exactly counted total stays Poissonian.
    assert huv.partitioned_fano(0.0, 1.0 / 16384.0) > 0.9999
    for call in (
        lambda: huv.counted_fano(1.5),
        lambda: huv.counted_fano(-0.1),
        lambda: huv.counted_fano(0.5, -1.0),
        lambda: huv.counted_fano(0.5, 0.0, float("nan")),
        lambda: huv.partitioned_fano(-0.1, 0.5),
        lambda: huv.partitioned_fano(0.3, 1.5),
    ):
        with pytest.raises(ValueError, match="invalid parameter"):
            call()


def _noise_ratio_by_quadrature(fano, pixel, address, resist):
    """1 − (1 − F)·(I/G)² per axis, from the noise spectrum S/n̄ = 1 −
    (1 − F)·sinc²(k a/2)·exp(−σ_w² k²) weighted by the resist blur's
    exp(−σ_b² k²)."""
    s = math.hypot(address, resist)
    k = np.linspace(-14.0 / s, 14.0 / s, 400_001)
    dk = k[1] - k[0]
    integral = np.sum(np.sinc(k * pixel / (2.0 * np.pi)) ** 2 * np.exp(-((s * k) ** 2))) * dk
    return 1.0 - (1.0 - fano) * (integral * resist / math.sqrt(math.pi)) ** 2


def test_noise_variance_ratio_matches_quadrature():
    for fano, pixel, address, resist, fixture in (
        (0.0, 1.0, 1.0, 3.0, 0.107447197),
        (0.4, 1.0, 1.0, 3.0, 0.464468318),
        (0.0, 2.0, 0.0, 3.0, 0.035901890),
        (0.2, 4.0, 2.0, 2.0, 0.658260333),
        (0.0, 1.0, 3.0, 3.0, 0.502305736),
        (0.3111, 1.0, 1.4385, 3.0, 0.444072304),
    ):
        ratio = huv.noise_variance_ratio(fano, pixel, address, resist)
        assert ratio == pytest.approx(fixture, abs=2e-9)
        assert ratio == pytest.approx(
            _noise_ratio_by_quadrature(fano, pixel, address, resist), abs=1e-9
        )
    # Vanishing address pixel: 1 − (1 − F)·σ_b²/(σ_b² + σ_w²).
    assert huv.noise_variance_ratio(0.0, 0.0, 3.0, 3.0) == pytest.approx(0.5, rel=1e-14)
    assert huv.noise_variance_ratio(0.25, 0.0, 1.0, 2.0) == pytest.approx(0.4, rel=1e-14)
    # Poisson counting, or no resist averaging, leaves the noise as it is.
    assert huv.noise_variance_ratio(1.0, 1.0, 1.0, 3.0) == 1.0
    assert huv.noise_variance_ratio(0.0, 1.0, 1.0, 0.0) == 1.0
    # Counting helps less as the address blur grows past the resist blur.
    assert huv.noise_variance_ratio(0.0, 1.0, 0.5, 3.0) < 0.1
    assert huv.noise_variance_ratio(0.0, 1.0, 6.0, 3.0) > 0.75
    with pytest.raises(ValueError, match="invalid parameter"):
        huv.noise_variance_ratio(0.0, 1.0, -1.0, 3.0)


def test_shot_noise_edge_sigma():
    n100 = 100.0 * 1e-20 / E_CHARGE  # electrons per nm² at 100 µC/cm²
    assert n100 == pytest.approx(6.2415090744608, rel=1e-13)
    for (density, image_blur, resist_blur), fixture in (
        ((n100, 0.0, 3.0), 0.200135993389495),
        ((n100, 1.0, 3.0), 0.210961860297069),
        ((10.0 * n100, 2.0, 4.0), 0.070758759042609),
    ):
        sigma = huv.shot_noise_edge_sigma_nm(density, image_blur, resist_blur)
        assert sigma == pytest.approx(fixture, rel=1e-12)
        assert sigma == pytest.approx(
            math.hypot(image_blur, resist_blur) / (2.0 * resist_blur * math.sqrt(density)),
            rel=1e-13,
        )
    # Four times the dose halves the roughness; no dose or no blur: unbounded.
    assert huv.shot_noise_edge_sigma_nm(4.0 * n100, 1.0, 3.0) == pytest.approx(
        0.5 * huv.shot_noise_edge_sigma_nm(n100, 1.0, 3.0), rel=1e-12
    )
    assert math.isinf(huv.shot_noise_edge_sigma_nm(0.0, 1.0, 3.0))
    assert math.isinf(huv.shot_noise_edge_sigma_nm(n100, 1.0, 0.0))
    with pytest.raises(ValueError, match="invalid parameter"):
        huv.shot_noise_edge_sigma_nm(-1.0, 1.0, 3.0)


# --- ghost image -------------------------------------------------------------


def test_ghost_image_of_line_space_matches_closed_form():
    mask, grid = _line_space()
    design = mask.rasterize_intensity(grid)
    assert design.mean() == pytest.approx(0.5, rel=1e-12)
    sigma = 1.5
    image = huv.ghost_image(design, 1.0, sigma)
    assert image.shape == (64, 64) and image.flags.writeable
    # Pixel centres x = −32 + (j + ½): x = 0.5, 7.5, 8.5, 15.5.
    for col, fixture in (
        (32, 0.000000454447),
        (39, 0.371733949860),
        (40, 0.628266050140),
        (47, 0.999999545553),
    ):
        assert image[5, col] == pytest.approx(fixture, abs=1e-10)
    # Pixel average of the continuous design (open on 8 < x mod 32 < 24)
    # convolved with the Gaussian: differences of ψ over each pixel.
    x_lo = -32.0 + np.arange(64)
    closed = [
        sum(
            sigma * (_psi((x + 1.0 - e) / sigma) - _psi((x - e) / sigma)) * sign
            for m in range(-4, 5)
            for e, sign in ((8.0 + 32.0 * m, 1.0), (24.0 + 32.0 * m, -1.0))
        )
        for x in x_lo
    ]
    # (The address kernel is cut at 6σ + 1 pixel and renormalized: 6e-12.)
    np.testing.assert_allclose(image[5], closed, rtol=0, atol=1e-10)
    np.testing.assert_allclose(image, np.tile(image[5], (64, 1)), rtol=0, atol=1e-15)
    # Blur conserves the dose; no blur returns the design.
    assert image.sum() == pytest.approx(design.sum(), rel=1e-12)
    np.testing.assert_array_equal(huv.ghost_image(design, 1.0, 0.0), design)
    # A uniform background β = 0.05: (T ⊛ g + β)/(1 + β).
    with_background = huv.ghost_image(design, 1.0, sigma, 0.05)
    np.testing.assert_allclose(with_background, (image + 0.05) / 1.05, rtol=1e-14)
    assert with_background[5, 47] == pytest.approx(0.999999567193, abs=1e-10)
    assert with_background[5, 32] == pytest.approx(0.047619480426, abs=1e-10)
    for bad in (
        lambda: huv.ghost_image(design, 0.0, 1.0),
        lambda: huv.ghost_image(design, 1.0, -1.0),
        lambda: huv.ghost_image(design, 1.0, 1.0, -0.1),
        lambda: huv.ghost_image(2.0 * design, 1.0, 1.0),
        lambda: huv.ghost_image(np.zeros((0, 0)), 1.0, 1.0),
    ):
        with pytest.raises(ValueError, match="invalid parameter"):
            bad()


def test_ghost_image_of_the_experiment_grating():
    # The 38.5 µm grating imaged 9.5× onto the sample is a 4.0526 µm period;
    # a Gaussian correlation of 1.164 µm leaves a first-harmonic visibility
    # (4/π)·exp(−2π²σ²/p²) = 0.2499 (the model's value; the article states none).
    period_nm = 38_500.0 / 9.5
    pixel_nm = period_nm / 64.0
    design = np.tile((np.arange(256) % 64 < 32).astype(float), (4, 1))
    image = huv.ghost_image(design, pixel_nm, 1164.0)
    visibility = (image.max() - image.min()) / (image.max() + image.min())
    first_harmonic = 4.0 / math.pi * math.exp(-2.0 * (math.pi * 1164.0 / period_nm) ** 2)
    assert first_harmonic == pytest.approx(0.249864, rel=1e-5)
    # Pixel averaging and the higher harmonics cost 0.15 %.
    assert visibility == pytest.approx(first_harmonic, rel=3e-3)
    assert image.mean() == pytest.approx(0.5, rel=1e-12)
    # A correlation as wide as the period erases the image.
    washed = huv.ghost_image(design, pixel_nm, period_nm)
    assert (washed.max() - washed.min()) / (washed.max() + washed.min()) < 1e-6


def test_writer_image_of_a_mask():
    mask, grid = _line_space()
    writer = huv.HeraldedWriter.membrane_writer()
    result = writer.image(mask, grid)
    assert result.open_fraction == pytest.approx(0.5, rel=1e-12)
    assert result.address_blur_nm == pytest.approx(1.439843047, rel=1e-9)
    # β = 0.5·(μ_a + ρ)/q = 4.553e-3, and the contrast 1/(1 + 2β).
    budget = result.budget
    assert budget == writer.budget(0.5)
    beta = 0.5 * (budget["accidentals_per_gate"] + budget["leakage_per_gate"])
    beta /= budget["delivery_probability"]
    assert result.background_ratio == pytest.approx(beta, rel=1e-13)
    assert result.background_ratio == pytest.approx(4.553202654e-3, rel=1e-6)
    assert result.ideal_contrast > 0.99999
    assert result.contrast == pytest.approx(1.0 / (1.0 + 2.0 * beta), rel=1e-5)
    # Both maps are AerialImageResults built once; their values are doses.
    image, ideal = result.image, result.ideal
    assert isinstance(image, huv.AerialImageResult) and result.image is image
    assert image.shape == (64, 64) and image.extent_nm == (-32.0, 32.0, -32.0, 32.0)
    assert image.image_contrast() == pytest.approx(result.contrast, rel=1e-14)
    assert ideal.image_contrast() == pytest.approx(result.ideal_contrast, rel=1e-14)
    design = mask.rasterize_intensity(grid)
    np.testing.assert_array_equal(
        ideal.intensity, huv.ghost_image(design, 1.0, result.address_blur_nm)
    )
    np.testing.assert_array_equal(
        image.intensity, huv.ghost_image(design, 1.0, result.address_blur_nm, beta)
    )
    # The dark line through the field centre is 16 nm wide at half dose.
    assert ideal.cd(threshold=0.5, tone="dark") == pytest.approx(16.0, abs=1e-3)
    assert result.status == "🧪" and "not an optical intensity" in " ".join(result.notes)
    assert "GhostImageResult(64x64" in repr(result)
    # A periodic mask on a field that cuts a period warns, as the engine does.
    with pytest.warns(UserWarning, match="incommensurate"):
        writer.image(huv.MaskConfig.line_space(15.0, 30.0), grid)


# --- counted exposure --------------------------------------------------------


def test_exposure_is_reproducible_and_counting_beats_poisson():
    mask, grid = _line_space()
    writer = huv.HeraldedWriter.membrane_writer()
    a = writer.expose(mask, grid, realizations=4, seed=3)
    b = writer.expose(mask, grid, realizations=4, seed=3)
    c = writer.expose(mask, grid, realizations=4, seed=4)
    np.testing.assert_array_equal(a.writer_dose, b.writer_dose)
    np.testing.assert_array_equal(a.poisson_dose, b.poisson_dose)
    assert a.writer == b.writer and a.poisson == b.poisson
    assert not np.array_equal(a.writer_dose, c.writer_dose)
    np.testing.assert_array_equal(a.expected_dose, c.expected_dose)

    # Statistics over 32 fields (64 rows each); the tolerances cover the
    # spread over seeds 3–7 (below).
    a = writer.expose(mask, grid, realizations=32, seed=3)
    assert a.dose_control == "counted" and a.threshold == 0.5
    assert a.pixel_nm == 1.0 and a.extent_nm == (-32.0, 32.0, -32.0, 32.0)
    assert a.electrons_per_nm2 == pytest.approx(100.0 * 1e-20 / E_CHARGE, rel=1e-13)
    assert a.electrons_per_pixel == pytest.approx(a.electrons_per_nm2, rel=1e-14)
    # Closed forms: the noise ratio of the default writer and the Poisson LER.
    # Broad beam: the stray electrons are a uniform Poisson background of which
    # a clear pixel of this half-open pattern receives half, so only the
    # partners are ordered, 1 − F → q²/(q + ½(μ_a + ρ)).
    assert a.predicted_noise_ratio == pytest.approx(0.7225647931, rel=1e-9)
    b = writer.budget(0.5)
    gates = (b["delivery_probability"], b["accidentals_per_gate"], b["leakage_per_gate"])
    blur = writer.address_blur_nm()
    assert a.predicted_noise_ratio == pytest.approx(
        huv.predicted_noise_ratio("counted", *gates, 1.0, blur, 3.0, open_fraction=0.5),
        rel=1e-14,
    )
    q, stray = gates[0], gates[1] + gates[2]
    assert a.predicted_noise_ratio == pytest.approx(
        huv.noise_variance_ratio(1.0 - q * q / (q + 0.5 * stray), 1.0, blur, 3.0), rel=1e-13
    )
    # The default open fraction 1 is the fixed-time figure of merit.
    assert huv.predicted_noise_ratio("counted", *gates, 1.0, blur, 3.0) == pytest.approx(
        huv.noise_variance_ratio(1.0 - b["variance_reduction"], 1.0, blur, 3.0), rel=1e-14
    )
    assert a.predicted_poisson_ler_3sigma_nm == pytest.approx(0.6659793351, rel=1e-9)
    assert a.predicted_poisson_ler_3sigma_nm == pytest.approx(
        3.0 * huv.shot_noise_edge_sigma_nm(a.electrons_per_nm2, writer.address_blur_nm(), 3.0),
        rel=1e-14,
    )
    # Every edge found; the Monte Carlo follows the closed forms.
    for stats in (a.poisson, a.writer):
        assert set(stats) == {
            "ler_3sigma_nm", "lwr_3sigma_nm", "cd_mean_nm", "rows_measured", "rows_lost",
        }  # fmt: skip
        assert stats["rows_measured"] == 64 * 32 and stats["rows_lost"] == 0
        assert stats["cd_mean_nm"] == pytest.approx(16.0, abs=0.2)
    # (Seeds 3–7 give LER ratios 0.80–0.92 against sqrt(0.7226) = 0.850 and
    # sampled noise ratios 0.63–0.83, mean 0.72: the plateau of two 16 nm
    # spaces is small, so 32 fields scatter by about ±9 %. Pixel binning puts
    # the sampled counted noise 0.15 % above the continuum closed form here.)
    assert a.writer["ler_3sigma_nm"] < a.poisson["ler_3sigma_nm"]
    assert a.poisson["ler_3sigma_nm"] == pytest.approx(a.predicted_poisson_ler_3sigma_nm, rel=0.15)
    assert a.writer["ler_3sigma_nm"] / a.poisson["ler_3sigma_nm"] == pytest.approx(
        math.sqrt(a.predicted_noise_ratio), rel=0.15
    )
    assert a.measured_noise_ratio == a.writer_noise_variance / a.poisson_noise_variance
    assert a.measured_noise_ratio == pytest.approx(a.predicted_noise_ratio, rel=0.2)
    # The noise-free dose is the ghost image after the resist blur.
    np.testing.assert_allclose(
        a.expected_dose,
        huv.ghost_image(np.asarray(writer.image(mask, grid).image.intensity), 1.0, 3.0),
        rtol=0,
        atol=1e-14,
    )
    for dose in (a.poisson_dose, a.writer_dose):  # about 12 800 electrons per field
        assert np.mean(dose) == pytest.approx(np.mean(a.expected_dose), rel=0.05)
    assert "counted" in repr(a) and a.status == "🧪"


def test_bucket_detector_gives_poisson_statistics():
    mask, grid = _line_space()
    bucket = huv.HeraldedWriter.membrane_writer("mask_bucket")
    r = bucket.expose(mask, grid, realizations=32, seed=3)
    assert r.dose_control == "poisson" and r.predicted_noise_ratio == 1.0
    assert r.writer["ler_3sigma_nm"] == pytest.approx(r.poisson["ler_3sigma_nm"], rel=0.2)
    assert any("Poisson dose control" in note for note in r.notes)
    assert bucket.derived_quantity("noise_variance_ratio") == 1.0
    assert bucket.derived_quantity("ler_writer_3sigma") == bucket.derived_quantity(
        "ler_poisson_3sigma"
    )
    assert any("mask_bucket" in note for note in bucket.notes)


def test_exposure_arrays_are_read_only_views():
    mask, grid = _line_space()
    r = huv.HeraldedWriter.membrane_writer().expose(mask, grid, realizations=1)
    for name in ("expected_dose", "poisson_dose", "writer_dose"):
        array = getattr(r, name)
        assert array.shape == (64, 64) and array.dtype == np.float64
        assert not array.flags.writeable and not array.flags.owndata
        assert array.base is r  # a view of the result's buffer, kept alive by it
        assert np.shares_memory(array, getattr(r, name))
        with pytest.raises(ValueError):
            array[0, 0] = 1.0
        copy = array.copy()
        copy[0, 0] = 1.0  # a copy is writable
    del array, copy
    dose = r.writer_dose
    del r
    assert np.isfinite(dose).all()  # the view outlives the name of its owner


def test_simulate_counted_exposure_on_a_design():
    # An isolated 32 nm line in a 128 nm field, lossless gates: counting
    # leaves 10.7 % of the Poisson variance (a = σ_w = 1 nm, σ_b = 3 nm).
    design = np.ones((64, 128))
    design[:, 48:80] = 0.0
    # (16 fields; the tolerances are four standard deviations of the spread
    # over seeds. The Monte Carlo bins the electrons into pixels before the
    # blur, so its own ratio is 1 − [Σ(k⊛p)²/Σk²]² = 0.1129 with the pixel
    # kernels k, p of the two blurs: 5 % above the continuum closed form.)
    fields = 16
    r = huv.simulate_counted_exposure(design, 1.0, 1.0, realizations=fields, seed=12)
    assert r.dose_control == "counted" and r.expected_dose.shape == (64, 128)
    assert r.extent_nm == (-64.0, 64.0, -32.0, 32.0)
    assert r.predicted_noise_ratio == pytest.approx(0.107447197, abs=2e-9)
    assert r.measured_noise_ratio == pytest.approx(0.107447197, rel=0.25)
    assert r.writer["ler_3sigma_nm"] / r.poisson["ler_3sigma_nm"] == pytest.approx(
        math.sqrt(0.107447197), rel=0.3
    )
    assert r.writer["rows_measured"] == 64 * fields and r.writer["rows_lost"] == 0
    assert r.writer["cd_mean_nm"] == pytest.approx(32.0, abs=0.2)
    # Poisson plateau noise 1/(4π σ_b² n̄), σ_b² = 9 + 1/6 with the pixel average.
    plateau = 1.0 / (4.0 * math.pi * (9.0 + 1.0 / 6.0) * r.electrons_per_nm2)
    assert r.poisson_noise_variance == pytest.approx(plateau, rel=0.15)
    # 40 % of the partners lost: 46 % of the variance.
    lossy = huv.simulate_counted_exposure(
        design, 1.0, 1.0, delivery_probability=0.6, realizations=fields, seed=12
    )
    assert lossy.predicted_noise_ratio == pytest.approx(0.464468318, abs=2e-9)
    assert lossy.measured_noise_ratio == pytest.approx(0.464468318, rel=0.25)
    # Without counting the "writer" is a second Poisson sample.
    poisson = huv.simulate_counted_exposure(
        design, 1.0, 1.0, control="poisson", realizations=fields, seed=11
    )
    assert poisson.dose_control == "poisson" and poisson.predicted_noise_ratio == 1.0
    assert poisson.writer_noise_variance == pytest.approx(plateau, rel=0.15)
    assert 3.0 * 0.210961860297069 == pytest.approx(
        poisson.predicted_poisson_ler_3sigma_nm, rel=1e-9
    )
    # A design without a feature through the centre measures no edges.
    clear = huv.simulate_counted_exposure(np.ones((16, 32)), 1.0, 1.0, realizations=1)
    assert clear.writer["rows_measured"] == 0 and math.isnan(clear.writer["ler_3sigma_nm"])
    assert math.isfinite(clear.writer_noise_variance)


def test_probe_and_broad_beam_place_their_stray_electrons_differently():
    # Gates with strays (q = 0.8, μ_a = 0.2, ρ = 0.1): a probe puts every
    # electron of a gate on its address (full contrast, the Fano factor
    # 0.4273 counts: noise ratio 0.4888); a broad beam spreads the strays into
    # a background β = ¾·0.3/0.8, of which a clear pixel of this a = ¾ design
    # receives the share ¾, and orders only the partners
    # (1 − q²/(q + ¾(μ_a + ρ)) = 0.3756: noise ratio 0.4427; 0.4807 if every
    # stray landed on the clear pixel).
    design = np.ones((64, 128))
    design[:, 48:80] = 0.0
    gates = {"delivery_probability": 0.8, "accidentals_per_gate": 0.2, "leakage_per_gate": 0.1}
    assert huv.counted_fano(0.8, 0.2, 0.1) == pytest.approx(0.427272727273, rel=1e-11)
    for control, predicted, floor in (
        ("counted_probe", 0.4888106673, 0.0),
        ("counted", 0.4426987376, 0.28125 / 1.28125),
    ):
        assert huv.predicted_noise_ratio(
            control, 0.8, 0.2, 0.1, 1.0, 1.0, 3.0, open_fraction=0.75
        ) == pytest.approx(predicted, rel=1e-9)
        r = huv.simulate_counted_exposure(
            design, 1.0, 1.0, **gates, control=control, realizations=8, seed=14
        )
        assert r.dose_control == control
        assert r.predicted_noise_ratio == pytest.approx(predicted, rel=1e-9)
        assert r.measured_noise_ratio == pytest.approx(predicted, rel=0.1)
        # Dose at the centre of the 32 nm opaque line: the background alone.
        assert r.expected_dose.min() == pytest.approx(floor, abs=1e-6)
        assert r.writer["ler_3sigma_nm"] < r.poisson["ler_3sigma_nm"]
        assert any(control + " dose" in note for note in r.notes)
    assert huv.predicted_noise_ratio("poisson", 0.8, 0.2, 0.1) == 1.0
    # The probe's noise ratio carries the full Fano factor, the broad beam's
    # only the partners' share; only the broad beam reads the open fraction,
    # and it defaults to 1 (every stray on the clear pixel).
    assert huv.predicted_noise_ratio("counted_probe", 0.8, 0.2, 0.1, 1.0, 1.0, 3.0) == (
        huv.noise_variance_ratio(huv.counted_fano(0.8, 0.2, 0.1), 1.0, 1.0, 3.0)
    )
    assert huv.predicted_noise_ratio(
        "counted_probe", 0.8, 0.2, 0.1, 1.0, 1.0, 3.0, open_fraction=0.25
    ) == huv.predicted_noise_ratio("counted_probe", 0.8, 0.2, 0.1, 1.0, 1.0, 3.0)
    assert huv.predicted_noise_ratio("counted", 0.8, 0.2, 0.1, 1.0, 1.0, 3.0) == pytest.approx(
        0.4806965509, rel=1e-9
    )
    for bad in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="open_fraction"):
            huv.predicted_noise_ratio("counted", 0.8, open_fraction=bad)
    with pytest.raises(ValueError, match="control must be"):
        huv.predicted_noise_ratio("counted_beam", 0.8)
    with pytest.raises(ValueError, match="control must be"):
        huv.simulate_counted_exposure(design, 1.0, 1.0, control="Counted", realizations=1)
    with pytest.raises(ValueError, match="invalid parameter"):
        huv.predicted_noise_ratio("counted", 0.0)


def test_resist_blur_below_the_address_pixel_is_rejected():
    # The electrons are binned per address pixel: a blur that does not span
    # one pixel is not resolved, and the core says so instead of guessing.
    design = np.ones((16, 32))
    design[:, 12:20] = 0.0
    huv.simulate_counted_exposure(design, 3.0, 3.0, resist_blur_nm=3.0, realizations=1)
    for pixel, blur in ((3.5, 3.0), (1.0, 0.0), (1.0, 0.5)):
        with pytest.raises(ValueError) as caught:
            huv.simulate_counted_exposure(
                design, pixel, 1.0, resist_blur_nm=blur, realizations=1
            )
        assert str(caught.value) == (
            f"invalid parameter: resist_blur_nm = {blur:g} (must be at least one address pixel: "
            "the electrons are binned per pixel, so dose noise below the pixel is not resolved "
            "(use a finer grid or a larger blur))"
        )
    # The mask-level entry point and the wrapper let the same error through;
    # the wrapper never changes the requested blur.
    writer = huv.HeraldedWriter.membrane_writer()
    mask = huv.MaskConfig.line_space(16.0, 32.0)
    with pytest.raises(ValueError, match="resist_blur_nm = 3 .*at least one address pixel"):
        writer.expose(mask, huv.GridConfig(64, 4.0), realizations=1)
    with pytest.raises(ValueError, match="resist_blur_nm = 3 .*at least one address pixel"):
        huv.simulate_ghost_lithography(pixel_nm=4.0, realizations=1)
    # (A bucket detector: the addressed writer's 1.44 nm address blur does not
    # cover a 4 nm pixel either, see the next test.)
    ok = huv.simulate_ghost_lithography(
        pixel_nm=4.0, resist_blur_nm=4.0, architecture="mask_bucket", realizations=1
    )
    assert ok.config["resist_blur_nm"] == 4.0 and ok.exposure.pixel_nm == 4.0
    # The image needs no blur rule.
    assert writer.image(mask, huv.GridConfig(64, 4.0)).open_fraction == pytest.approx(0.5)


def test_counted_exposure_needs_an_address_blur_and_gates_per_pixel():
    # Binning per pixel erases where a counted electron lands inside its
    # pixel, and far fewer than one gate per pixel adds quota noise: the core
    # refuses both for "counted" and "counted_probe"; "poisson" has no limit.
    design = np.ones((16, 32))
    design[:, 12:20] = 0.0
    for control in ("counted", "counted_probe"):
        huv.simulate_counted_exposure(design, 1.0, 1.0, control=control, realizations=1)
        for blur in (0.0, 0.5, 0.999):
            with pytest.raises(ValueError) as caught:
                huv.simulate_counted_exposure(
                    design, 1.0, blur, control=control, realizations=1
                )
            assert str(caught.value) == (
                f"invalid parameter: address_blur_nm = {blur:g} (must be at least one address "
                "pixel for a counted exposure: the electrons are binned per pixel, so where an "
                "electron lands inside its pixel is not sampled (use a finer grid, or the "
                "closed form noise_variance_ratio))"
            )
        # 0.5 gates per clear pixel at q = 1 is 0.5 electrons per 1 nm pixel.
        dose = 0.5 / (1e-20 / E_CHARGE)
        huv.simulate_counted_exposure(
            design, 1.0, 1.0, control=control, dose_uc_cm2=1.001 * dose, realizations=1
        )
        with pytest.raises(ValueError, match="fewer than 0.5 gates to the least open exposed address pixel"):
            huv.simulate_counted_exposure(
                design, 1.0, 1.0, control=control, dose_uc_cm2=0.99 * dose, realizations=1
            )
    huv.simulate_counted_exposure(design, 1.0, 0.0, control="poisson", realizations=1)
    huv.simulate_counted_exposure(
        design, 1.0, 1.0, control="poisson", dose_uc_cm2=1.0, realizations=1
    )
    # A tiny delivery probability needs more than 1e11 gates per field.
    with pytest.raises(ValueError, match="too many gates per realization"):
        huv.simulate_counted_exposure(design, 1.0, 1.0, delivery_probability=1e-9, realizations=1)
    # A blur wider than 1e4 pixels is refused, not truncated.
    with pytest.raises(ValueError, match="more than 1e4 pixels"):
        huv.ghost_image(design, 1.0, 2e4)
    # The writers: the chip probe's 2 nm probe on 4 nm pixels; the default
    # addressed writer's 1.44 nm address blur on 2 nm pixels.
    mask = huv.MaskConfig.line_space(16.0, 32.0)
    with pytest.raises(ValueError, match="address_blur_nm = 2 .*at least one address pixel"):
        huv.HeraldedWriter.chip_probe().expose(
            mask, huv.GridConfig(64, 4.0), resist_blur_nm=4.0, realizations=1
        )
    with pytest.raises(ValueError, match="address_blur_nm = 1.4398.*at least one address pixel"):
        huv.simulate_ghost_lithography(pixel_nm=2.0, realizations=1)
    huv.simulate_ghost_lithography(pixel_nm=2.0, architecture="mask_bucket", realizations=1)


def test_exposure_validation():
    design = np.ones((16, 32))
    design[:, 12:20] = 0.0
    huv.simulate_counted_exposure(design, 1.0, 1.0, realizations=1)
    for kwargs in (
        {"pixel_nm": 0.0},
        {"address_blur_nm": -1.0},
        {"delivery_probability": 0.0},
        {"accidentals_per_gate": -0.1},
        {"dose_uc_cm2": 0.0},
        {"resist_blur_nm": -1.0},
        {"threshold": 1.0},
        {"threshold": 0.0},
        {"realizations": 0},
    ):
        args = {"pixel_nm": 1.0, "address_blur_nm": 1.0, "realizations": 1}
        args.update(kwargs)
        with pytest.raises(ValueError, match="invalid parameter"):
            huv.simulate_counted_exposure(design, **args)
    with pytest.raises(ValueError, match="fully opaque"):
        huv.simulate_counted_exposure(np.zeros((16, 32)), 1.0, 1.0)
    # 512 pixels × 100 nm² × 6.2e4 electrons/nm² is far past the cap.
    with pytest.raises(ValueError, match="too many electrons"):
        huv.simulate_counted_exposure(design, 10.0, 10.0, dose_uc_cm2=1e6, resist_blur_nm=30.0)
    mask, grid = _line_space()
    with pytest.raises(ValueError, match="threshold"):
        huv.HeraldedWriter.membrane_writer().expose(mask, grid, threshold=1.5)


# --- writer: derived quantities, errors, honesty fields ----------------------


def test_derived_quantities_and_write_time():
    writer = huv.HeraldedWriter.membrane_writer()
    quantities = writer.derived_quantities()
    names = [name for name, *_ in quantities]
    assert len(names) == len(set(names)) == 30
    for name, value, unit, note in quantities:
        assert name and unit and note
        assert math.isfinite(value), name
    by_name = {name: value for name, value, _unit, _note in quantities}
    for name, value in {
        "epr_variance_product": 0.010777230117,
        "field_diameter": 1000.0,
        "resolvable_spots": 30147.38937564,
        "fano_factor": 0.6576377659,
        "pixel_fano_factor": 0.656085921907,
        "delivered_current": 0.01114418852,
        "noise_variance_ratio": 0.722564793121,
        "ler_poisson_3sigma": 0.6659793351,
        "ler_writer_3sigma": 0.566107817133,
        "equivalent_poisson_dose": 138.3958932847,
        "quota_fill_time_factor": 2.5101441998,
        "time_per_um2": 90.1395882661 * 2.5101441998,
        "wafer_time": 3.172111319e12 * 2.5750700370,
        "wafer_time_years": 258841.255702,
    }.items():
        assert by_name[name] == pytest.approx(value, rel=1e-8), name
        assert writer.derived_quantity(name) == by_name[name]
    assert writer.derived_quantity("no_such_quantity") is None
    # Only a mask architecture reports the mask scale.
    assert writer.derived_quantity("mask_scale") is None
    assert huv.HeraldedWriter.membrane_writer("mask_bucket").derived_quantity("mask_scale") == 2000.0
    units = {name: unit for name, _value, unit, _note in quantities}
    assert units["address_blur"] == "nm" and units["delivered_current"] == "pA"
    # The keywords reach the core: dose scales the write time (twice the gates
    # per pixel also wait less for the slowest one: × 1.9809 instead of 2.5101),
    # not the Fano factor.
    assert writer.derived_quantity("time_per_um2", dose_uc_cm2=200.0) == pytest.approx(
        2.0 * by_name["time_per_um2"] * 1.9808551102 / 2.5101441998, rel=1e-8
    )
    assert writer.derived_quantity("fano_factor", open_fraction=1.0) != by_name["fano_factor"]
    assert (
        writer.derived_quantity("noise_variance_ratio", address_pixel_nm=4.0)
        > by_name["noise_variance_ratio"]
    )
    assert writer.derived_quantity("ler_poisson_3sigma", resist_blur_nm=6.0) == pytest.approx(
        3.0 * math.hypot(by_name["address_blur"], 6.0) / (12.0 * math.sqrt(by_name["electrons_per_nm2"])),
        rel=1e-13,
    )
    # n̄·A / (R_g (q + a(μ_a + ρ))) = 90.14 s per µm²: only the half of the
    # stray electrons that falls on the exposed half counts (charge over the
    # whole delivered current, 6.2415e6 / 69 556.55 s⁻¹, would be 89.73 s).
    # The mask and bucket detector has that time; the addressed writer waits
    # for the slowest of its field's 3.9e5 open pixels: × 2.5101.
    bucket = huv.HeraldedWriter.membrane_writer("mask_bucket")
    mean = bucket.write_time_s(100.0, 1.0, 0.5)
    b = writer.budget(0.5)
    stray = b["accidentals_per_gate"] + b["leakage_per_gate"]
    assert mean == pytest.approx(
        6.241509074e6 / (b["gate_rate_hz"] * (b["delivery_probability"] + 0.5 * stray)), rel=1e-9
    )
    assert mean / (6.241509074e6 / 69556.55378998) == pytest.approx(1.00453256, rel=1e-8)
    assert bucket.write_time_s(200.0, 3.0, 0.5, address_pixel_nm=4.0) == pytest.approx(
        6.0 * mean, rel=1e-12
    )
    base = writer.write_time_s(100.0, 1.0, 0.5)
    assert base == pytest.approx(mean * 2.5101441998, rel=1e-8)
    assert base == pytest.approx(by_name["time_per_um2"], rel=1e-12)
    assert writer.write_time_s(100.0, 1.0, 0.5, address_pixel_nm=1.0) == base
    assert writer.write_time_s(100.0, 1.0, 0.5, address_pixel_nm=2.0) != base
    assert writer.write_time_s(100.0, 1.0) < base  # a denser pattern accepts more heralds
    # 300 mm wafer at 100 µC/cm²: dose × area / the current delivered with
    # every herald accepted (22.3 fA), whatever the pattern's open fraction,
    # × 2.5751 for a fully open field of the addressed writer.
    wafer_s = 100e-6 * math.pi * 15.0**2 / (writer.budget(1.0)["delivered_current_pa"] * 1e-12)
    assert by_name["wafer_time"] == pytest.approx(wafer_s * 2.5750700370, rel=1e-8)
    assert bucket.derived_quantity("wafer_time") == pytest.approx(wafer_s, rel=1e-12)
    assert bucket.derived_quantity("quota_fill_time_factor") is None
    assert writer.derived_quantity("wafer_time", open_fraction=0.2) == by_name["wafer_time"]
    # 100 µC/cm² counted has the dose noise of 138.4 µC/cm² Poisson.
    assert by_name["equivalent_poisson_dose"] == pytest.approx(
        100.0 / by_name["noise_variance_ratio"], rel=1e-14
    )
    # The chip-fed probe is about 1460 times faster per exposed area.
    chip = huv.HeraldedWriter.chip_probe().write_time_s(100.0, 1.0, 0.5)
    assert chip == pytest.approx(0.1549088822, rel=1e-8)
    assert 1400.0 < base / chip < 1500.0
    for call in (
        lambda: writer.write_time_s(0.0, 1.0),
        lambda: writer.write_time_s(100.0, -1.0),
        lambda: writer.write_time_s(100.0, 1.0, 0.0),
        lambda: writer.write_time_s(100.0, 1.0, 0.5, address_pixel_nm=0.0),
        lambda: writer.derived_quantities(address_pixel_nm=0.0),
        lambda: writer.derived_quantities(dose_uc_cm2=-1.0),
        lambda: writer.budget(1.5),
        lambda: huv.HeraldedWriter.chip_probe().budget(7.0),
        lambda: huv.HeraldedWriter.chip_probe().write_time_s(100.0, 1.0, float("nan")),
    ):
        with pytest.raises(ValueError, match="invalid parameter"):
            call()
    # A quantity that cannot be computed is absent, not an error: at 35 µA the
    # gates of a half-open pattern close, those of a fully open one would not.
    bright = huv.HeraldedWriter(
        huv.PairSource(
            writer.source.electron_energy_kev,
            3.5e7,
            writer.source.photon_wavelength_nm,
            writer.source.pair_probability,
            writer.source.position_correlation_nm,
            writer.source.momentum_correlation_per_um,
            writer.source.illuminated_radius_um,
            writer.source.collection_na,
        )
    )
    with pytest.raises(ValueError, match="gates overlap"):
        bright.budget(1.0)
    assert bright.derived_quantity("wafer_time") is None
    assert bright.derived_quantity("wafer_time_years") is None
    assert bright.derived_quantity("time_per_um2") > 0.0
    assert all(name != "wafer_time" for name, *_ in bright.derived_quantities())


def test_error_mapping():
    membrane = huv.PairSource.membrane_design_point()
    chip = huv.PairSource.photonic_chip_2022()
    # A single-mode source cannot drive a ghost writer.
    for architecture in ("mask_bucket", "addressed"):
        with pytest.raises(ValueError, match="needs a source with spatial correlation"):
            huv.HeraldedWriter(chip, architecture=architecture)
    assert huv.HeraldedWriter(chip, architecture="scanned_probe").address_blur_nm() == 1.0
    # An unknown architecture tag.
    for call in (
        lambda: huv.HeraldedWriter(membrane, architecture="ghost"),
        lambda: huv.HeraldedWriter.membrane_writer("Addressed"),
    ):
        with pytest.raises(ValueError, match="architecture must be"):
            call()
    with pytest.raises(ValueError, match="given together"):
        huv.PairSource(200.0, 10.0, 550.0, 1e-6, collection_na=0.17)
    for bad in (
        {"electron_demagnification": 0.0},
        {"photon_magnification": -1.0},
        {"column_blur_nm": -1.0},
    ):
        with pytest.raises(ValueError, match="invalid parameter"):
            huv.GhostOptics(**bad)
    # Wrong types are type errors, not value errors.
    with pytest.raises(TypeError):
        huv.HeraldedWriter(membrane, channel=huv.GhostOptics())
    with pytest.raises(TypeError):
        huv.HeraldedWriter("membrane")


def test_value_semantics():
    writer = huv.HeraldedWriter.membrane_writer()
    assert writer.source == writer.source and writer.source is not writer.source
    assert hash(writer.source) == hash(huv.PairSource.membrane_design_point())
    assert hash(writer.channel) == hash(huv.HeraldChannel())
    assert hash(writer.optics) == hash(huv.GhostOptics())
    assert hash(writer) == hash(huv.HeraldedWriter.membrane_writer("addressed"))
    assert writer != huv.HeraldedWriter.membrane_writer("mask_bucket")
    assert writer.source != huv.PairSource.tu_wien_2026()
    assert huv.HeraldChannel() != huv.HeraldChannel(gate_window_ps=50.0)
    assert huv.GhostOptics() != huv.GhostOptics(column_blur_nm=2.0)
    assert huv.PairSource.photonic_chip_2022() != huv.PairSource.photonic_chip_design_point()
    assert writer.source != "PairSource" and writer != writer.source
    assert len({writer, huv.HeraldedWriter.membrane_writer(), huv.HeraldedWriter.chip_probe()}) == 2
    rebuilt = huv.HeraldedWriter(writer.source, writer.channel, writer.optics, writer.architecture)
    assert rebuilt == writer
    assert repr(writer).startswith("HeraldedWriter(architecture='addressed', 200 keV, 1000 pA")
    assert "Δx₋=1164.0000 nm" in repr(huv.PairSource.tu_wien_2026())
    assert repr(huv.GhostOptics()) == (
        "GhostOptics(electron_demagnification=200, photon_magnification=10, column_blur_nm=1)"
    )
    assert "gate_window_ps=100" in repr(huv.HeraldChannel())


def test_status_and_notes():
    mask, grid = _line_space()
    for writer in (
        huv.HeraldedWriter.membrane_writer(),
        huv.HeraldedWriter.membrane_writer("mask_bucket"),
        huv.HeraldedWriter.tu_wien_2026(),
        huv.HeraldedWriter.chip_probe(),
    ):
        assert writer.status == "🧪"
        notes = writer.notes
        assert 3 <= len(notes) <= 5 and all(isinstance(n, str) and n for n in notes)
        text = " ".join(notes)
        assert "no such writer exists" in text
        assert "one counted quantum in a Gaussian blur" in text
        assert writer.architecture in text
        # Only a ghost image uses the position correlation.
        assert ("only the position correlation" in text) == (
            writer.architecture != "scanned_probe"
        )
    writer = huv.HeraldedWriter.membrane_writer()
    for result in (writer.image(mask, grid), writer.expose(mask, grid, realizations=1)):
        assert result.status == "🧪"
        assert 3 <= len(result.notes) <= 5
        assert "no such writer exists" in result.notes[0]


# --- high-level wrapper ------------------------------------------------------


def test_simulate_ghost_lithography_defaults():
    r = huv.simulate_ghost_lithography(realizations=32, seed=3)
    assert isinstance(r, huv.GhostLithographyResult)
    assert r.status == "🧪" and r.notes == r.writer.notes
    assert r.writer == huv.HeraldedWriter.membrane_writer()
    assert r.config["preset"] == "membrane" and r.config["architecture"] == "addressed"
    assert (r.config["cd_nm"], r.config["pitch_nm"]) == (16.0, 32.0)
    assert (r.config["grid_size"], r.config["pixel_nm"], r.config["field_nm"]) == (64, 1.0, 64.0)
    assert r.config["periods_in_field"] == 2 and r.config["seed"] == 3
    # The same numbers as the native calls on the same mask and grid.
    mask, grid = _line_space()
    native = r.writer.expose(mask, grid, realizations=32, seed=3)
    np.testing.assert_array_equal(r.exposure.writer_dose, native.writer_dose)
    assert r.exposure.writer == native.writer
    assert r.budget == r.image.budget == r.writer.budget(0.5)
    assert r.fano_factor == pytest.approx(0.6576377659, rel=1e-9)
    assert r.ler_poisson_3sigma_nm == native.poisson["ler_3sigma_nm"]
    assert r.ler_writer_3sigma_nm == native.writer["ler_3sigma_nm"]
    assert r.ler_writer_3sigma_nm < r.ler_poisson_3sigma_nm
    assert r.exposure.predicted_noise_ratio == pytest.approx(0.7225647931, rel=1e-9)
    assert r.witness == r.writer.source.witness() and r.witness["entangled"]
    assert r.derived["fano_factor"] == r.fano_factor
    assert r.derived["noise_variance_ratio"] == r.exposure.predicted_noise_ratio
    assert r.derived["ler_poisson_3sigma"] == pytest.approx(
        r.exposure.predicted_poisson_ler_3sigma_nm, rel=1e-13
    )
    assert r.derived == {
        name: value
        for name, value, _unit, _note in r.writer.derived_quantities(0.5, 1.0, 100.0, 3.0)
    }


def test_simulate_ghost_lithography_presets_and_architectures():
    common = {"realizations": 2}
    bucket = huv.simulate_ghost_lithography(architecture="mask_bucket", **common)
    assert bucket.config["architecture"] == "mask_bucket"
    assert bucket.exposure.dose_control == "poisson"
    assert bucket.exposure.predicted_noise_ratio == 1.0
    assert bucket.fano_factor == pytest.approx(0.6576377659, rel=1e-9)  # field total only
    assert bucket.derived["mask_scale"] == 2000.0

    chip = huv.simulate_ghost_lithography(preset="chip_probe", **common)
    assert chip.writer == huv.HeraldedWriter.chip_probe() and chip.witness is None
    assert chip.config["architecture"] == "scanned_probe"
    assert chip.budget["acceptance"] == 1.0 and chip.image.address_blur_nm == 2.0
    assert "epr_variance_product" not in chip.derived

    # The experiment's 1.164 µm correlation washes out a 32 nm pitch: no edge,
    # NaN roughness and a note that says why.
    washed = huv.simulate_ghost_lithography(preset="tu_wien_2026", **common)
    assert washed.writer == huv.HeraldedWriter.tu_wien_2026()
    assert washed.image.contrast < 1e-6
    assert math.isnan(washed.ler_writer_3sigma_nm) and math.isnan(washed.ler_poisson_3sigma_nm)
    assert len(washed.notes) == len(washed.writer.notes) + 1
    assert washed.notes[-1].startswith("no edges measured")
    # At its own scale (the 4.05 µm grating period) it images, with the model's
    # visibility. The 63 nm pixels need a resist blur of at least one pixel.
    grating = huv.simulate_ghost_lithography(
        2026.3158,
        4052.6316,
        preset="tu_wien_2026",
        pixel_nm=64.0,
        dose_uc_cm2=0.5,
        resist_blur_nm=100.0,
        **common,
    )
    assert grating.config["pixel_nm"] == pytest.approx(4052.6316 / 64.0, rel=1e-12)
    assert grating.image.ideal_contrast == pytest.approx(0.2499, abs=1e-3)
    assert grating.image.contrast < grating.image.ideal_contrast  # 24 % background

    # A ready writer replaces the preset; an explicit architecture still overrides.
    custom = huv.HeraldedWriter(
        huv.PairSource.membrane_design_point(), optics=huv.GhostOptics(column_blur_nm=3.0)
    )
    given = huv.simulate_ghost_lithography(writer=custom, **common)
    assert given.writer == custom and given.config["preset"] is None
    assert given.image.address_blur_nm == pytest.approx(custom.address_blur_nm(), rel=1e-14)
    overridden = huv.simulate_ghost_lithography(writer=custom, architecture="mask_bucket", **common)
    assert overridden.writer.architecture == "mask_bucket"
    assert overridden.writer.optics == custom.optics

    # A pitch that does not fit the requested pixel gets a commensurate grid.
    odd = huv.simulate_ghost_lithography(15.0, 30.0, **common)
    assert odd.config["pixel_nm"] == 0.9375 and odd.config["pixel_nm_requested"] == 1.0
    assert odd.config["field_nm"] == 60.0 and odd.exposure.pixel_nm == 0.9375
    assert odd.image.open_fraction == pytest.approx(0.5, rel=1e-12)


def test_simulate_ghost_lithography_reports_lost_edges():
    # 0.5 µC/cm² is 0.03 electrons per nm²: the noise erases edges in about
    # every sixth row, and the run says so. (A bucket detector: 0.09 gates per
    # 1 nm pixel are too few for the counted Monte Carlo of "addressed".)
    with pytest.raises(ValueError, match="fewer than 0.5 gates"):
        huv.simulate_ghost_lithography(dose_uc_cm2=0.5)
    r = huv.simulate_ghost_lithography(dose_uc_cm2=0.5, architecture="mask_bucket")
    diagnostics = r.notes[len(r.writer.notes) :]
    for label, rows in (("Poisson reference", r.exposure.poisson), ("writer", r.exposure.writer)):
        assert rows["rows_lost"] > 10 and rows["rows_lost"] + rows["rows_measured"] == 512
        assert any(
            note.startswith(f"{label}: an edge was lost to noise in {rows['rows_lost']} of 512")
            for note in diagnostics
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"preset": "nope"},
        {"architecture": "ghost"},
        {"preset": "chip_probe", "architecture": "addressed"},
        {"cd_nm": 32.0},
        {"cd_nm": -1.0},
        {"grid_size": 60},
        {"pixel_nm": 0.0},
        {"dose_uc_cm2": 0.0},
        {"resist_blur_nm": -1.0},
        {"threshold": 1.0},
        {"realizations": 0},
        {"seed": -1},
    ],
)
def test_simulate_ghost_lithography_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        huv.simulate_ghost_lithography(**kwargs)


# --- free-electron formulas --------------------------------------------------


def test_electron_wavelength():
    # hc / sqrt(T (T + 2 m c²)).
    for kev, pm in (
        (30.0, 6.979081272685780),
        (100.0, 3.701436451565855),
        (200.0, 2.507933935144956),
        (300.0, 1.968748814405213),
    ):
        assert huv.electron_wavelength_pm(kev) == pytest.approx(pm, rel=1e-12)
        closed = HC_EV_NM / math.sqrt(kev * 1e3 * (kev * 1e3 + 2e3 * ELECTRON_REST_KEV)) * 1e3
        assert huv.electron_wavelength_pm(kev) == pytest.approx(closed, rel=1e-13)
    for bad in (0.0, -5.0, float("nan")):
        with pytest.raises(ValueError, match="invalid parameter"):
            huv.electron_wavelength_pm(bad)


def _tr_yield_by_quadrature(beta, index, na, leaving):
    """Ginzburg–Frank single-interface yield per unit ln ω into the cone of
    numerical aperture `na`, by Gauss–Legendre quadrature of the angular
    density written out from the formula in the core's documentation."""
    eps = index * index
    nodes, weights = np.polynomial.legendre.leggauss(600)
    theta_max = math.asin(na)
    theta = 0.5 * theta_max * (nodes + 1.0)
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    root = np.sqrt(eps - sin_t**2)
    signed = -beta if leaving else beta
    amplitude = (eps - 1.0) * (1.0 - beta**2 + signed * root)
    amplitude /= (eps * cos_t + root) * (1.0 + signed * root)
    density = (
        FINE_STRUCTURE * beta**2 / math.pi**2
        * sin_t**2 * cos_t**2 / (1.0 - beta**2 * cos_t**2) ** 2
        * np.abs(amplitude) ** 2
    )  # fmt: skip
    return float(np.sum(weights * 2.0 * math.pi * sin_t * density) * 0.5 * theta_max)


def test_transition_radiation_fixtures():
    # Perfect conductor, closed form (α/π)[(1 + β²)/(2β)·ln((1 + β)/(1 − β)) − 1].
    conductor = huv.transition_radiation_yield_conductor(200.0)
    assert conductor == pytest.approx(1.930077397020e-3, rel=1e-9)
    b = BETA_200_KEV
    closed = (1.0 + b * b) / (2.0 * b) * math.log((1.0 + b) / (1.0 - b)) - 1.0
    assert conductor == pytest.approx(FINE_STRUCTURE / math.pi * closed, rel=1e-12)
    # |n| → ∞ reproduces the conductor pattern, entering or leaving: within
    # NA 0.8 a conductor emits 5.999e-4 of its 1.930e-3 per ln ω.
    for leaving in (False, True):
        assert huv.transition_radiation_yield(200.0, 1e8, na=0.8, exit=leaving) == pytest.approx(
            5.999050082295e-4, rel=1e-6
        )
    # Silicon near 600 nm, n = 3.94 + 0.02i, 200 keV.
    for leaving, na, fixture in (
        (False, 1.0, 4.646965061464e-4),
        (False, 0.8, 2.232506100019e-4),
        (False, 0.5, 4.411505852926e-5),
        (True, 1.0, 1.020067527764e-3),
        (True, 0.8, 4.867177418931e-4),
        (True, 0.5, 9.547719974432e-5),
    ):
        value = huv.transition_radiation_yield(200.0, 3.94, 0.02, na=na, exit=leaving)
        assert value == pytest.approx(fixture, rel=1e-8)
        assert value == pytest.approx(
            _tr_yield_by_quadrature(BETA_200_KEV, complex(3.94, 0.02), na, leaving), rel=1e-8
        )
    assert huv.transition_radiation_yield(200.0, 3.94, 0.02) == pytest.approx(
        4.646965061464e-4, rel=1e-8
    )  # defaults: full hemisphere, entering
    # The yield grows with the cone and with the electron energy; no interface, no light.
    assert huv.transition_radiation_yield(100.0, 3.94, 0.02) < 4.6e-4
    assert huv.transition_radiation_yield(200.0, 1.0) == 0.0


def test_transition_radiation_cherenkov_escape_and_validation():
    # Lossless n = 1.5 at 200 keV: 1/β² = 2.068 < n² = 2.25 < 3.068, so the
    # Cherenkov cone leaves the exit face at 25.2° and the single-interface
    # yield is unbounded; the entrance face and a cone inside 20° stay finite.
    assert math.isinf(huv.transition_radiation_yield(200.0, 1.5, exit=True))
    assert huv.transition_radiation_yield(200.0, 1.5) == pytest.approx(6.133276961421e-5, rel=1e-8)
    narrow = huv.transition_radiation_yield(200.0, 1.5, na=math.sin(math.radians(20.0)), exit=True)
    assert math.isfinite(narrow) and narrow > 0.0
    # Silicon keeps its Cherenkov light inside by total internal reflection.
    assert math.isfinite(huv.transition_radiation_yield(200.0, 3.94, exit=True))
    for call in (
        lambda: huv.transition_radiation_yield(0.0, 3.94),
        lambda: huv.transition_radiation_yield(200.0, 0.0),
        lambda: huv.transition_radiation_yield(200.0, 3.94, -0.1),
        lambda: huv.transition_radiation_yield(200.0, 3.94, na=0.0),
        lambda: huv.transition_radiation_yield(200.0, 3.94, na=1.5),
        lambda: huv.transition_radiation_yield_conductor(-1.0),
    ):
        with pytest.raises(ValueError, match="invalid parameter"):
            call()


# --- the GIL -----------------------------------------------------------------


def _longest_python_stall(call):
    """Run `call` while another thread executes pure Python; return the
    longest pause of that thread during the call, and the call's duration.
    A native call that keeps the GIL stalls the thread for its whole length."""
    state = {"armed": False, "stall": 0.0, "stop": False}
    started = threading.Event()

    def spin():
        last = time.perf_counter()
        started.set()
        while not state["stop"]:
            now = time.perf_counter()
            if state["armed"] and now - last > state["stall"]:
                state["stall"] = now - last
            last = now

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    started.wait()
    time.sleep(0.01)
    state["armed"] = True
    begin = time.perf_counter()
    call()
    duration = time.perf_counter() - begin
    state["armed"] = False
    state["stop"] = True
    thread.join()
    return state["stall"], duration


def _gil_workloads():
    mask = huv.MaskConfig.line_space(16.0, 32.0)
    blurred = huv.HeraldedWriter(
        huv.PairSource.membrane_design_point(), optics=huv.GhostOptics(column_blur_nm=40.0)
    )
    writer = huv.HeraldedWriter.membrane_writer()
    design = np.ones((64, 128))
    design[:, 48:80] = 0.0
    return {
        "ghost_image": lambda k: lambda: huv.ghost_image(np.ones((128, 128 * k)), 1.0, 30.0),
        "simulate_counted_exposure": lambda k: lambda: huv.simulate_counted_exposure(
            design, 1.0, 1.0, realizations=4 * k
        ),
        "image": lambda k: lambda: blurred.image(mask, huv.GridConfig(64 * k, 1.0)),
        "expose": lambda k: lambda: writer.expose(
            mask, huv.GridConfig(64, 1.0), realizations=8 * k
        ),
    }


def test_stall_detector_sees_a_held_gil():
    # The detector itself: a C-level loop that keeps the GIL (summing a
    # range) stalls the other thread for nearly its whole length.
    if not getattr(sys, "_is_gil_enabled", lambda: True)():
        pytest.skip("free-threaded build: there is no GIL to hold")
    for n in (10**6, 3 * 10**6, 10**7, 3 * 10**7, 10**8):
        stall, duration = _longest_python_stall(lambda: sum(range(n)))
        if duration >= 0.08:
            break
    assert stall > 0.5 * duration


@pytest.mark.parametrize("name", ["ghost_image", "simulate_counted_exposure", "image", "expose"])
def test_compute_calls_release_the_gil(name):
    workload = _gil_workloads()[name]
    # Grow the job until it runs long enough to time (any build profile).
    for scale in (1, 2, 4, 8, 16, 32):
        stall, duration = _longest_python_stall(workload(scale))
        if duration >= 0.08:
            break
    else:
        pytest.skip(f"{name} finishes too fast to time on this machine")
    # A held GIL stalls the other thread in every call, a busy machine only now and then: best of three.
    for _ in range(2):
        if stall < 0.5 * duration:
            break
        stall, duration = _longest_python_stall(workload(scale))
    assert stall < 0.5 * duration, (
        f"{name}: a Python thread stalled for {stall * 1e3:.0f} ms of a "
        f"{duration * 1e3:.0f} ms call (GIL held?)"
    )


def test_no_warnings_from_the_default_run():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huv.simulate_ghost_lithography(realizations=1)


def test_energy_deposition_noise_ratio():
    # (CV² + R)/(CV² + 1): the counted ratio is a best case for primaries that
    # all deposit the same energy; a random deposit dilutes it.
    assert huv.energy_deposition_noise_ratio(0.722564793121, 5.0) == pytest.approx(
        (5.0 + 0.722564793121) / 6.0, rel=1e-14
    )
    assert huv.energy_deposition_noise_ratio(0.722564793121, 5.0) == pytest.approx(
        0.953760798854, rel=1e-11
    )
    assert huv.energy_deposition_noise_ratio(0.4, 0.0) == 0.4
    assert huv.energy_deposition_noise_ratio(0.4, float("inf")) == 1.0
    # A NumPy compound Monte Carlo: binomial against Poisson counts, Gamma deposits.
    rng = np.random.default_rng(7)
    q, cv2, gates, trials = 0.6, 1.0, 30, 200_000

    def deposit(counts):
        return np.where(counts > 0, rng.gamma(np.maximum(counts, 1) / cv2, cv2), 0.0)

    counted = deposit(rng.binomial(gates, q, trials))
    poisson = deposit(rng.poisson(gates * q, trials))
    assert counted.var() / poisson.var() == pytest.approx(
        huv.energy_deposition_noise_ratio(1.0 - q, cv2), rel=0.02
    )
    for bad in ((-0.1, 1.0), (float("nan"), 1.0)):
        with pytest.raises(ValueError, match="invalid parameter: noise_ratio ="):
            huv.energy_deposition_noise_ratio(*bad)
    for bad in ((0.5, -1.0), (0.5, float("nan"))):
        with pytest.raises(ValueError, match="invalid parameter: deposit_cv2 ="):
            huv.energy_deposition_noise_ratio(*bad)


def test_simulate_ghost_lithography_names_an_enlarged_pixel():
    # Pitch 94 nm on 64 pixels: the commensurate grid turns the requested
    # 1 nm into 1.469 nm, above the addressed writer's 1.44 nm address blur.
    with pytest.raises(ValueError) as caught:
        huv.simulate_ghost_lithography(16.0, 94.0, realizations=1)
    text = str(caught.value)
    assert "address_blur_nm = 1.4398" in text
    assert "the commensurate grid enlarged the requested pixel_nm = 1 nm to 1.469 nm" in text
    # Pitch 92 nm: 1.4375 nm still lies below the address blur.
    ok = huv.simulate_ghost_lithography(16.0, 92.0, realizations=1)
    assert ok.config["pixel_nm"] == pytest.approx(1.4375)
    # Without enlargement the core message stands alone.
    with pytest.raises(ValueError) as caught:
        huv.simulate_ghost_lithography(pixel_nm=2.0, realizations=1)
    assert "commensurate" not in str(caught.value)


def test_counted_guard_uses_the_least_open_pixel():
    # A uniform 0.2-open design: 3 gates per clear pixel are 0.6 per pixel
    # (accepted), 0.6 are 0.12 (refused; it would sample 21 % high).
    grey = np.full((16, 32), 0.2)
    per_gate_dose = 1.0 / (1e-20 / E_CHARGE)  # µC/cm² for one electron per 1 nm pixel
    huv.simulate_counted_exposure(grey, 1.0, 1.0, dose_uc_cm2=3.0 * per_gate_dose, realizations=1)
    with pytest.raises(ValueError, match="least open exposed address pixel"):
        huv.simulate_counted_exposure(grey, 1.0, 1.0, dose_uc_cm2=0.6 * per_gate_dose, realizations=1)
