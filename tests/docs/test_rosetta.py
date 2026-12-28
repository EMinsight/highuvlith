"""The canonical run (65 nm lines / 180 nm pitch, F₂ 157.63 nm, NA 0.75, σ 0.7 = ``examples/sim.toml``)
gives the same numbers through every front end.

* Python ``simulate_line_space(65.0, 180.0, na=0.75)`` against the CLI transcript recorded on
  ``docs/cli.md`` (``Contrast: 0.4545 … Printed CD … 41.20 nm … NILS: 0.654``) — the numbers are
  compared with the example runner's tolerances (abs 0.02 / rel 3 %);
* the same against a live ``highuvlith simulate --config examples/sim.toml`` run when the CLI
  binary exists (``target/release/highuvlith`` or ``$HUV_CLI``), else that part skips;
* the Rosetta table on ``docs/reference/index.md`` between ``<!-- rosetta:start -->`` /
  ``<!-- rosetta:end -->`` must quote the same numbers; skips if the page or its markers
  are absent.

The heralded ghost-lithography example (``examples/ghost.toml``, 🧪) gets the same treatment, with
tighter tolerances because both front ends call the same core writer and the same seeded sampler:
``simulate_ghost_lithography`` with the example's mask, grid and exposure keys against the stderr
summary on ``docs/cli.md`` (every number to the digits it shows, the Monte Carlo ones included),
against its recorded ``exposure`` JSON (rel 1e-9), and against a live ``highuvlith deep`` run
(rel 1e-12, every derived quantity and both edge statistics).
"""

from __future__ import annotations

import os
import re
import json
import math
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ABS_TOL, REL_TOL = 0.02, 0.03
NUM = r"([-+]?\d+(?:\.\d+)?)"


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABS_TOL, REL_TOL * abs(a))


@pytest.fixture(scope="module")
def python_numbers():
    huv = pytest.importorskip("highuvlith")
    result = huv.simulate_line_space(65.0, 180.0, na=0.75)
    out = {"contrast": float(result.contrast), "nils": float(result.nils)}
    for attr in ("printed_cd_nm", "cd_nm", "printed_cd"):
        if hasattr(result, attr) and getattr(result, attr) is not None:
            out["cd"] = float(getattr(result, attr))
            break
    return out


def _cli_numbers_from_text(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m = re.search(r"Contrast:\s*" + NUM, text)
    if m:
        out["contrast"] = float(m.group(1))
    m = re.search(r"NILS:\s*" + NUM, text)
    if m:
        out["nils"] = float(m.group(1))
    m = re.search(r"Printed CD[^:]*:\s*" + NUM + r"\s*nm", text)
    if m:
        out["cd"] = float(m.group(1))
    return out


def test_fixture_self_check():
    assert _cli_numbers_from_text("Results:\n  Contrast:  0.4545\n  Printed CD (dark feature at I = 0.3000): 41.20 nm\n  NILS:      0.654\n") == {
        "contrast": 0.4545, "cd": 41.20, "nils": 0.654}
    assert _close(0.454, 0.4545) and not _close(0.40, 0.4545)


def test_python_matches_the_recorded_cli_transcript(python_numbers):
    page = ROOT / "docs" / "cli.md"
    if not page.exists():
        pytest.skip("docs/cli.md absent")
    recorded = _cli_numbers_from_text(page.read_text(encoding="utf-8"))
    if "contrast" not in recorded:
        pytest.skip("docs/cli.md carries no simulate transcript")
    assert _close(python_numbers["contrast"], recorded["contrast"]), (python_numbers, recorded)
    if "nils" in recorded:
        assert _close(python_numbers["nils"], recorded["nils"]), (python_numbers, recorded)
    if "cd" in recorded and "cd" in python_numbers:
        assert _close(python_numbers["cd"], recorded["cd"]), (python_numbers, recorded)


def _cli_binary() -> Path | None:
    env = os.environ.get("HUV_CLI")
    for c in ([Path(env)] if env else []) + [ROOT / "target" / "release" / "highuvlith"]:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def test_python_matches_a_live_cli_run(python_numbers, tmp_path):
    cli = _cli_binary()
    if cli is None:
        pytest.skip("CLI binary not built (cargo build --release -p highuvlith-cli, or set HUV_CLI)")
    proc = subprocess.run([str(cli), "simulate", "--config", str(ROOT / "examples" / "sim.toml"), "--output", str(tmp_path / "a.png")],
                          capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    live = _cli_numbers_from_text(proc.stdout + proc.stderr)
    assert "contrast" in live, (proc.stdout + proc.stderr)[-2000:]
    assert _close(python_numbers["contrast"], live["contrast"]), (python_numbers, live)
    if "nils" in live:
        assert _close(python_numbers["nils"], live["nils"])


def test_reference_rosetta_table_quotes_the_same_numbers(python_numbers):
    page = ROOT / "docs" / "reference" / "index.md"
    if not page.exists():
        pytest.skip("docs/reference/index.md absent")
    text = page.read_text(encoding="utf-8")
    a, b = text.find("<!-- rosetta:start -->"), text.find("<!-- rosetta:end -->")
    if a < 0 or b < 0:
        pytest.skip("docs/reference/index.md has no <!-- rosetta:start --> … <!-- rosetta:end --> block")
    block = text[a:b]
    nums = [float(x) for x in re.findall(r"\b0\.\d{2,4}\b", block)]
    assert any(_close(python_numbers["contrast"], n) for n in nums), f"contrast {python_numbers['contrast']:.4f} not in the Rosetta block"
    assert any(_close(python_numbers["nils"], n) for n in nums), f"NILS {python_numbers['nils']:.3f} not in the Rosetta block"


# --- heralded ghost lithography (examples/ghost.toml) -------------------------------------------

GHOST_TOML = ROOT / "examples" / "ghost.toml"


@pytest.fixture(scope="module")
def ghost_python():
    """``simulate_ghost_lithography`` on the example's mask, grid and exposure keys."""
    huv = pytest.importorskip("highuvlith")
    cfg = tomllib.loads(GHOST_TOML.read_text(encoding="utf-8"))
    deep, mask, grid = cfg["deep"], cfg["mask"], cfg["grid"]
    # The example is the default writer; an override key would need a HeraldedWriter here.
    assert deep.get("preset", "membrane") == "membrane" and deep.get("architecture", "addressed") == "addressed"
    assert set(deep) <= {"mode", "preset", "architecture", "dose_uc_cm2", "resist_blur_nm",
                         "print_threshold", "realizations", "seed"}, sorted(deep)
    return huv.simulate_ghost_lithography(
        mask["cd_nm"], mask["pitch_nm"],
        dose_uc_cm2=deep["dose_uc_cm2"], resist_blur_nm=deep["resist_blur_nm"],
        threshold=deep["print_threshold"], grid_size=grid["size"], pixel_nm=grid["pixel_nm"],
        realizations=deep["realizations"], seed=deep["seed"],
    )


def _shown(value: float, text: str) -> bool:
    """``value`` rounds to the number ``text`` shows (fixed or ``1.234e5`` notation)."""
    mantissa = text.lower().split("e")[0]
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    exponent = int(text.lower().split("e")[1]) if "e" in text.lower() else 0
    return abs(value - float(text)) <= 0.5 * 10.0 ** (exponent - decimals) * (1 + 1e-9)


def _ghost_transcript() -> str:
    page = ROOT / "docs" / "cli.md"
    if not page.exists():
        pytest.skip("docs/cli.md absent")
    text = page.read_text(encoding="utf-8")
    start = text.find("Heralded ghost lithography (")
    if start < 0:
        pytest.skip("docs/cli.md carries no ghost transcript")
    return text[start:text.find("```", start)]


def _ghost_summary_numbers(r) -> list[tuple[str, float]]:
    """(regex on the summary, the Python value it must show)."""
    e = r.exposure
    return [
        (r"Address blur:\s*" + NUM + r" nm", r.image.address_blur_nm),
        (r"Fano factor:\s*" + NUM, r.fano_factor),
        (r"Delivered current:\s*" + NUM + r" pA", r.budget["delivered_current_pa"]),
        (r"Image contrast:\s*" + NUM + r" ideal", r.image.ideal_contrast),
        (r"ideal, " + NUM + r" with the background", r.image.contrast),
        (r"LER 3σ \(Poisson\):\s*" + NUM + r" nm Monte Carlo", e.poisson["ler_3sigma_nm"]),
        (r"LER 3σ \(Poisson\):.*?Monte Carlo, " + NUM + r" nm closed form", e.predicted_poisson_ler_3sigma_nm),
        (r"LER 3σ \(writer\):\s*" + NUM + r" nm Monte Carlo", e.writer["ler_3sigma_nm"]),
        (r"LER 3σ \(writer\):.*?Monte Carlo, " + NUM + r" nm closed form", r.derived["ler_writer_3sigma"]),
        (r"writer / Poisson = " + NUM + r" Monte Carlo", e.measured_noise_ratio),
        (r"Monte Carlo, " + NUM + r" closed form\n", e.predicted_noise_ratio),
        (r"Dose equivalent:\s*" + NUM, r.derived["equivalent_poisson_dose"]),
        (r"Write time:\s*" + NUM + r" s per", r.derived["time_per_um2"]),
        (r"wafer area ([\d.]+e\d+) years", r.derived["wafer_time_years"]),
    ]


def test_ghost_python_matches_the_recorded_cli_transcript(ghost_python):
    transcript = _ghost_transcript()
    for pattern, value in _ghost_summary_numbers(ghost_python):
        m = re.search(pattern, transcript)
        assert m, f"{pattern!r} not in the ghost transcript on docs/cli.md"
        assert _shown(value, m.group(1)), f"{pattern!r}: docs/cli.md shows {m.group(1)}, Python gives {value!r}"


def test_ghost_python_matches_the_recorded_cli_json(ghost_python):
    page = (ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
    m = re.search(r"the `exposure` object of `highuvlith deep --config examples/ghost.toml[^\n]*\n\n```json\n(.*?)\n```",
                  page, re.S)
    if not m:
        pytest.skip("docs/cli.md carries no recorded ghost exposure JSON")
    recorded, e = json.loads(m.group(1)), ghost_python.exposure
    for key in ("measured_noise_ratio", "predicted_noise_ratio", "predicted_poisson_ler_3sigma_nm",
                "poisson_noise_variance", "writer_noise_variance", "electrons_per_nm2"):
        assert math.isclose(getattr(e, key), recorded[key], rel_tol=1e-9), key
    assert math.isclose(ghost_python.derived["ler_writer_3sigma"], recorded["predicted_writer_ler_3sigma_nm"], rel_tol=1e-9)
    for side in ("poisson", "writer"):
        for key, value in recorded[side].items():
            assert math.isclose(getattr(e, side)[key], value, rel_tol=1e-9), (side, key)


def test_ghost_python_matches_a_live_cli_run(ghost_python, tmp_path):
    cli = _cli_binary()
    if cli is None:
        pytest.skip("CLI binary not built (cargo build --release -p highuvlith-cli, or set HUV_CLI)")
    out = tmp_path / "ghost.json"
    proc = subprocess.run([str(cli), "deep", "--config", str(GHOST_TOML), "--output", str(out)],
                          capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    live, r = json.loads(out.read_text(encoding="utf-8")), ghost_python
    # Closed forms and budget.
    for value, cli_value in (
        (r.image.address_blur_nm, live["address_blur_nm"]),
        (r.image.ideal_contrast, live["ideal_contrast"]),
        (r.image.contrast, live["image_contrast"]),
        (r.image.background_ratio, live["background_ratio"]),
        (r.fano_factor, live["budget"]["fano_factor"]),
        (r.budget["delivered_current_pa"], live["budget"]["delivered_current_pa"]),
        (r.witness["variance_product"], live["witness"]["variance_product"]),
    ):
        assert math.isclose(value, cli_value, rel_tol=1e-12), (value, cli_value)
    derived = {d["name"]: d["value"] for d in live["derived_quantities"]}
    assert set(derived) == set(r.derived)
    for name, value in r.derived.items():
        assert math.isclose(value, derived[name], rel_tol=1e-12), name
    # The same seed through the same core sampler: the same Monte Carlo.
    e, x = r.exposure, live["exposure"]
    assert (x["realizations"], x["seed"], x["dose_control"]) == (r.config["realizations"], r.config["seed"], e.dose_control)
    for key in ("measured_noise_ratio", "predicted_noise_ratio", "poisson_noise_variance", "writer_noise_variance"):
        assert math.isclose(getattr(e, key), x[key], rel_tol=1e-12), key
    for side in ("poisson", "writer"):
        for key, value in x[side].items():
            assert math.isclose(getattr(e, side)[key], value, rel_tol=1e-12), (side, key)
    # The summary the live run prints is the one docs/cli.md records.
    for pattern, value in _ghost_summary_numbers(r):
        m = re.search(pattern, proc.stderr)
        assert m and _shown(value, m.group(1)), (pattern, m and m.group(1), value)
