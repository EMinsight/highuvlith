"""Front-end figures: the CLI output gallery.

``cli-output-gallery`` is a contact sheet of the PNGs the *built binary itself*
writes for five bundled configs (``simulate examples/sim.toml``, ``deep examples/liga.toml``,
``deep examples/volumetric.toml``, ``deep examples/talbot.toml``, ``optimize
examples/optimize_ilt.toml``). ``compute()`` runs the binary into a temporary directory,
checks that every PNG exists and is a non-blank RGB image, and keeps the pixels; ``draw()``
shows them with ``interpolation="nearest"``, in a file that keeps every colour, and never touches
the CLI's own colormap or min–max normalization — light and dark differ only in the frame and the labels.

The spec carries ``requires=("cli",)``: without ``target/release/highuvlith`` (or
``$HUV_CLI``) ``make_all.py`` skips it, and ``make_all.py --require cli`` turns the skip
into an error (the nightly builds the CLI and runs ``--verify --require cli``). The
``simulate`` panel is also written as the derived crop ``cli-output-gallery-simulate``
(``extra["crops"]``) for ``getting-started.md``.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import style as S
from common import REPO, FigureSpec, cli_binary, register

# ---------------------------------------------------------------------------
# What the CLI writes (crates/highuvlith-cli/src/commands/{simulate,deep,optimize}.rs,
# highuvlith-core/src/io/image_export.rs: save_png = RGB, min–max normalized, one colormap)
# ---------------------------------------------------------------------------

#: (key, subcommand, config, what the PNG shows, the CLI's colormap, regex for one headline number on stdout)
RUNS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("simulate", "simulate", "examples/sim.toml", "Aerial image", "Inferno", r"Contrast[^\d]*([\d.]+)"),
    ("liga", "deep", "examples/liga.toml", "Developed depth", "Viridis", r"sidewall angle:\s*([\d.]+°)"),
    ("volumetric", "deep", "examples/volumetric.toml", "Developed profile, x against depth", "Inferno", r"Developed sidewall:\s*([\d.]+°)"),
    ("talbot", "deep", "examples/talbot.toml", "Wafer-plane image", "Inferno", r"Image contrast:\s*([\d.]+)"),
    ("optimize", "optimize", "examples/optimize_ilt.toml", "Optimized mask", "Grayscale", r"optimized (\d+) \(binary"),
)
HEADLINE_WORD = {"simulate": "contrast", "liga": "sidewall", "volumetric": "sidewall", "talbot": "contrast",
                 "optimize": "misprinted px"}

#: The sheet in page pixels: (left, top, image width) of each panel. The canonical run is the large one; the
#: 4 : 1 profile and the three small squares fill the block beside it.
SHEET_H = 430
LARGE = 343
SMALL = (S.COLUMN_PX - LARGE - 3 * 20) / 3
PLACES = {
    "simulate": (0, 0, LARGE),
    "volumetric": (LARGE + 20, 0, S.COLUMN_PX - LARGE - 20),
    "liga": (LARGE + 20, 194, SMALL),
    "talbot": (LARGE + 40 + SMALL, 194, SMALL),
    "optimize": (LARGE + 60 + 2 * SMALL, 194, SMALL),
}
#: The large panel by itself (x, y, w, h), in pixels of the 2× PNG.
SIMULATE_CROP_BOX = (0, 0, 2 * (LARGE + 6), 2 * SHEET_H)


def _read_png(path: Path) -> np.ndarray:
    """The PNG as an (h, w, 3) uint8 array, exactly the bytes the CLI wrote (no resampling)."""
    import matplotlib.image as mimg  # noqa: PLC0415

    arr = mimg.imread(str(path))
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr * 255), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return np.ascontiguousarray(arr[..., :3])


def cli_compute(fast: bool):
    """Run the five commands into a temporary directory and keep what they wrote (asserts inside)."""
    binary = cli_binary()
    if binary is None:
        raise RuntimeError("the CLI is not built: cargo build --release -p highuvlith-cli (or set HUV_CLI)")
    panels = []
    with tempfile.TemporaryDirectory(prefix="huv-cli-") as tmp:
        for key, sub, cfg, what, cmap, rx in RUNS:
            out = Path(tmp) / f"{key}.png"
            proc = subprocess.run([str(binary), sub, "--config", str(REPO / cfg), "--output", str(out)],
                                  cwd=str(REPO), capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(f"highuvlith {sub} --config {cfg} failed ({proc.returncode}): {proc.stderr.strip()[-400:]}")
            assert out.is_file(), f"{sub} {cfg}: the CLI did not write {out.name}"
            rgb = _read_png(out)
            assert rgb.ndim == 3 and rgb.shape[2] == 3 and min(rgb.shape[:2]) >= 16, f"{key}: unexpected PNG shape {rgb.shape}"
            assert int(rgb.max()) > int(rgb.min()), f"{key}: the PNG is blank (min == max)"
            report = proc.stdout + "\n" + proc.stderr  # the CLI prints its report on stderr
            m = re.search(rx, report)
            panels.append({"key": key, "command": f"highuvlith {sub}", "config": cfg, "what": what, "cmap": cmap,
                           "rgb": rgb, "headline": m.group(1) if m else None, "report_tail": report.strip()[-200:]})
    sim = next(p for p in panels if p["key"] == "simulate")
    assert sim["rgb"].shape[0] == sim["rgb"].shape[1], "simulate: examples/sim.toml renders a square grid"
    assert all(p["headline"] for p in panels), "every command prints its headline number"
    return {"panels": panels, "binary": str(binary.relative_to(REPO)) if binary.is_relative_to(REPO) else binary.name}


def cli_draw(d, th: S.Theme):
    fig, ground = S.canvas(SHEET_H)
    panels = {p["key"]: p for p in d["panels"]}
    if set(panels) != set(PLACES):
        raise AssertionError(f"cli-output-gallery has places for {sorted(PLACES)}, got {sorted(panels)}")
    for key, (x, y, w) in PLACES.items():
        p = panels[key]
        rows, columns = p["rgb"].shape[:2]
        h = w * rows / columns
        S.heading(ground, x, y + 18, p["what"], th)
        ax = S.place(fig, x, y + 32, w, h)
        ax.imshow(p["rgb"], interpolation="nearest", aspect="auto")
        S.image_axes(ax, th)
        ax.set_xticks([])
        ax.set_yticks([])
        config, size = Path(p["config"]).name, f"{columns} × {rows} px"
        number = f"{HEADLINE_WORD[key]} {p['headline']}"
        # a narrow panel breaks its two lines
        command = [f"{p['command'].split()[-1]} {config}"] if w > 200 else [p["command"].split()[-1], config]
        facts = [f"{size}, {p['cmap']}, {number}"] if w > 200 else [size, number]
        for k, line in enumerate(command + facts):
            mono = k < len(command)
            ground.text(x, y + 32 + h + 16 + 16 * k, line, fontsize=S.SMALL_PT, color=th.ink if mono else th.ink2,
                        **(dict(family="monospace") if mono else {}))
    return fig


register(FigureSpec(
    name="cli-output-gallery",
    group="frontends",
    compute=cli_compute,
    draw=cli_draw,
    kind="sheet",
    requires=("cli",),
    alt="Five PNGs the highuvlith command line wrote, pixel for pixel: the aerial image of simulate examples/sim.toml "
        "(contrast 0.4545), the LIGA developed-depth map, the volumetric x–z developed profile, the Talbot wafer-plane "
        "image (contrast 0.457) and the ILT mask of optimize examples/optimize_ilt.toml.",
    caption="<strong>The CLI's own PNGs for five bundled configs, untouched.</strong> Each keeps the CLI's colormap "
            "and min–max normalization, and stands over its command, its config from <code>examples/</code>, its size "
            "and the headline number the command prints: <code>simulate</code> saves the aerial image, "
            "<code>deep</code> the mode's characteristic map (LIGA developed depth, volumetric x–z profile, Talbot "
            "wafer-plane image) and <code>optimize</code> the optimized mask. <em>Grades per command as in the "
            "At-a-glance table below; the CLI's own files.</em>",
    pages=("cli.md",),
    hero_on=("cli.md",),
    extra={
        "palette": 0,  # "pixel for pixel": the CLI's colours, not their nearest palette entries
        "crops": {
            "simulate": dict(
                pages=("getting-started.md",),
                kind="figure",
                box=SIMULATE_CROP_BOX,
                alt="The 256 × 256 px aerial-image PNG that highuvlith simulate --config examples/sim.toml --output "
                    "writes for 65 nm lines on a 180 nm pitch, through the CLI's Inferno colormap, with its printed "
                    "contrast.",
                caption="<strong>The aerial image as the command line saves it, in its own colormap.</strong> "
                        "<code>highuvlith simulate --config examples/sim.toml --output aerial.png</code> saves the "
                        "aerial image of the canonical run (65 nm lines, 180 nm pitch, F<sub>2</sub> 157.63 nm, NA "
                        "0.75, σ 0.7) as a min–max normalized RGB PNG through its own Inferno colormap; the contrast "
                        "under the panel is the one it prints. <em>The CLI's own file; the same run as the Python "
                        "example above.</em>",
            ),
        },
    },
))
