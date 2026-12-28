"""How far the default source sampling and the kernel limit move the contrast of dense lines.

The reference shares nothing with the engine: for 1:1 lines the mask orders lie along x, so each order passes the pupil
for |s_y| < sqrt(1 - (s_x + m f)^2), and the source integral is exact in s_y and a fine midpoint rule in s_x (Abbe, scalar,
thin mask, best focus, uniform disc, no flare), sampled at the engine's pixel centres. docs/pipeline.md quotes these numbers.

The fine sweeps are short on purpose: CI builds the extension without optimization, where one of their points takes up to
two seconds, and a pitch above 2.5 wavelength/NA fifteen.
"""

import numpy as np
import pytest

import highuvlith as huv

SAMPLES = 32  # pixels per pitch


def _reference(wavelength, na, sigma, pitch, n=4000):
    f = wavelength / (na * pitch)
    m = np.arange(-int((1 + sigma) / f), int((1 + sigma) / f) + 1)
    order = np.where(m == 0, 0.5, np.sin(np.pi * m / 2) / (np.pi * np.where(m == 0, 1, m)))
    theta = (np.arange(n) + 0.5) / n * np.pi  # s_x = -sigma cos(theta): dense at both ends of the disc
    sx, dx = -sigma * np.cos(theta), sigma * np.sin(theta) * np.pi / n
    disc = np.sqrt(sigma**2 - sx**2)[:, None]
    passes = np.sqrt(np.clip(1 - (sx[:, None] + m * f) ** 2, 0, None))
    cuts = np.sort(np.concatenate([np.zeros_like(disc), np.minimum(passes, disc), disc], axis=1), axis=1)
    wave = np.exp(2j * np.pi * np.outer(m, (np.arange(SAMPLES) + 0.5) / SAMPLES))
    image, total = np.zeros(SAMPLES), 0.0
    for lo, hi in zip(cuts.T[:-1], cuts.T[1:], strict=True):
        weight = (hi - lo) * dx
        lit = (passes > 0.5 * (lo + hi)[:, None]) * order
        image += weight @ np.abs(lit @ wave) ** 2
        total += weight.sum()
    return (image.max() - image.min()) / (image.max() + image.min())


def _errors(source, na, half_pitches, **settings):
    optics = huv.OpticsConfig(numerical_aperture=na, flare_fraction=0.0)
    errors = []
    for half_pitch in half_pitches:
        pitch = 2 * half_pitch
        mask, grid = huv.MaskConfig.line_space(half_pitch, pitch), huv.GridConfig(2 * SAMPLES, pitch / SAMPLES)
        image = huv.SimulationEngine(source, optics, mask, grid=grid, **settings).compute_aerial_image(0.0)
        errors.append(image.image_contrast() - _reference(source.wavelength_nm, na, source.sigma_outer, pitch))
    return np.array(errors)


SWEEPS = {
    "KrF, sigma 0.7": (huv.SourceConfig.krf_laser(0.7), 0.80, (85, 200)),
    "ArF, sigma 0.9": (huv.SourceConfig.arf_laser(0.9), 0.93, (56, 120)),
    "F2, sigma 0.7": (huv.SourceConfig.f2_laser(0.7), 0.75, (63, 130)),
    "F2, sigma 0.5": (huv.SourceConfig.f2_laser(0.5), 0.75, (71, 130)),
    "EUV, sigma 0.9": (huv.SourceConfig.lpp_sn_13nm5(0.9), 0.33, (11.2, 25)),
}


@pytest.mark.parametrize("sweep", SWEEPS)
def test_contrast_of_dense_lines_against_an_exact_source_integral(sweep):
    source, na, ends = SWEEPS[sweep]
    half_pitches = np.linspace(*ends, 41)
    default = _errors(source, na, half_pitches, max_kernels=400)
    assert np.abs(default).max() < 0.010  # the default source: within 0.01 ...
    assert np.sqrt((default**2).mean()) < 0.0045
    assert abs(default.mean()) < 0.001  # ... of either sign, so a swept curve ripples
    fine = _errors(source, na, half_pitches[::4], max_kernels=400, source_points_per_axis=151)
    assert np.abs(fine).max() < 0.0015
    assert np.sqrt((fine**2).mean()) < 0.0005


def test_a_nearly_coherent_source_is_the_hard_case():
    source, half_pitches = huv.SourceConfig.f2_laser(0.3), np.linspace(82, 130, 41)
    errors = _errors(source, 0.75, half_pitches, max_kernels=400)
    assert 0.010 < np.abs(errors).max() < 0.020
    fine = {"max_kernels": 400, "source_points_per_axis": 151}
    assert np.abs(_errors(source, 0.75, half_pitches[::4], **fine)).max() < 0.0015
    pinhole = _errors(huv.SourceConfig.lpp_sn_13nm5(0.05), 0.33, np.linspace(18, 21, 11), **fine)
    assert 0.0015 < np.abs(pinhole).max() < 0.006


def test_the_kernel_limit_adds_contrast_at_large_sigma():
    fine = {"source_points_per_axis": 151}
    source = huv.SourceConfig.lpp_sn_13nm5(0.9)
    errors = _errors(source, 0.33, np.linspace(11.2, 25, 11), **fine)  # default: 30 kernels
    assert 0.004 < np.abs(errors).max() < 0.009
    assert 0.001 < errors.mean() < 0.004
    wide = _errors(source, 0.33, (41, 51), **fine)  # 2 and 2.5 wavelength/NA, where it is largest
    assert 0.007 < np.abs(wide).max() < 0.011
