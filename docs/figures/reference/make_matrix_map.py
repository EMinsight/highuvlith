#!/usr/bin/env python3
"""The capability matrix on one page.

One entry per matrix row, the mark of its grade in front of its name, one band per domain H2. A split grade shows
every mark of its Status cell, headline first; the extra marks hang to the left, so the names stay in line. The
first band is the legend: the four marks with their counts, and the counts as a bar. Drawn from the matrix itself
through ``matrix_parse.py``, so a changed grade changes the map. The entries carry no links (an SVG inside
``<img>`` is inert on both surfaces); the jump list under the figure carries the navigation. The phone twin sets the
domain names above their entries and the entries in two columns.

    python docs/figures/reference/make_matrix_map.py            # the SVG pair and its phone twin
    python docs/figures/reference/make_matrix_map.py --check    # one entry per row, counts, labels that fit
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import matrix_parse  # noqa: E402
import registry  # noqa: E402
import svgkit as K  # noqa: E402
import tokens  # noqa: E402

OUT = registry.IMAGES / "reference"
NAME = "matrix-map"
GENERATOR = "docs/figures/reference/make_matrix_map.py"

#: Row name -> its label in the map, one line. The row text is authoritative.
SHORT: dict[str, str] = {
    "Hopkins imaging (factorized TCC/SOCS)": "Hopkins TCC/SOCS",
    "Defocus / through-focus imaging": "Through-focus",
    "Broadband imaging (`compute_multiwavelength`)": "Broadband imaging",
    "Narrow-band polychromatic (`compute_polychromatic`)": "Narrow-band imaging",
    "Vector (polarized) high-NA imaging": "Vector imaging",
    "Image normalization": "Normalization",
    "Illumination pupil fills": "Pupil fills",
    "Flare": "Flare",
    "Parallel, deterministic compute": "Parallel compute",
    "Refractive projection optics (dry)": "Refractive optics",
    "Immersion lithography (193i)": "Immersion (193i)",
    "EUV scanner projection optics (NA 0.33 / High-NA 0.55)": "EUV optics",
    "Schwarzschild reflective objective": "Schwarzschild",
    "EUV/BEUV multilayer pupil (opt-in)": "Multilayer pupil",
    "Fresnel zone plate": "Zone plate",
    "Zernike aberrations": "Zernike aberrations",
    "Optics honesty guard": "Optics guard",
    "Exact thin-mask spectrum": "Thin-mask spectrum",
    "Commensurate periodic grids": "Periodic grids",
    "Antialiased rasterization": "Antialiasing",
    "Mask model and types": "Mask types",
    "CD / ILS / NILS / MEEF metrics": "CD, NILS, MEEF",
    "Process window / ED analysis": "Process window",
    "VUV excimer (F₂ 157.63 nm; Ar₂ 126 nm)": "VUV excimer",
    "DUV/UV heritage (ArF 193.368, KrF 248.3, Hg g/h/i)": "DUV/UV heritage",
    "LPA-FEL": "LPA-FEL",
    "Laser-produced plasma (Sn 13.5; Gd 6.7; Tb 6.5 nm)": "Laser plasma",
    "Discharge-produced plasma (DPP/LDP, Xe/Sn 13.5 nm)": "Discharge plasma",
    "Synchrotron (bending magnet / undulator)": "Synchrotron",
    "High-harmonic generation": "High harmonics",
    "XFEL (SASE / seeded)": "XFEL",
    "Plasma soft-X-ray laser (Ne-like Ar 46.9, Ni-like Ag 13.9 / Cd 13.2 / Mo 18.9 nm)": "Soft-X-ray laser",
    "Hard X-ray tube (W / Mo / Cu / Rh, 5–300 kV)": "X-ray tube",
    "Inverse Compton scattering": "Inverse Compton",
    "Laser-wakefield betatron X-rays": "Betatron",
    "SSMB storage ring": "SSMB ring",
    "Smith–Purcell free-electron grating": "Smith–Purcell",
    "Entangled-photon (NOON) source": "Entangled photons",
    "Machine-parameter physics layer": "Machine physics",
    "Dose-limited wafer throughput": "Wafer throughput",
    "2D resist exposure (Dill ABC)": "2D Dill exposure",
    "2D development (Mack / threshold)": "2D development",
    "Post-exposure bake (anisotropic Gaussian)": "Post-exposure bake",
    "Chemically amplified bake (acid/quencher reaction–diffusion)": "CAR bake",
    "Volumetric (z-resolved) exposure": "Volumetric exposure",
    "3D development (fast marching)": "3D fast marching",
    "3D development (level set)": "3D level set",
    "Grayscale lithography": "Grayscale",
    "Etch and pattern transfer": "Etch and transfer",
    "LIGA / deep X-ray depth dose and exposure time": "LIGA depth dose",
    "LIGA proximity diffraction": "LIGA proximity",
    "Multi-beam interference / two-photon": "Interference",
    "Talbot / DTL / ATL proximity lithography": "Talbot, DTL, ATL",
    "Two-grating EUV interference lithography": "EUV interference",
    "Heralded ghost lithography (electron–photon pairs)": "Ghost lithography",
    "ILT mask optimization": "ILT",
    "OPC (rule, uniform model, fragment model)": "OPC",
    "SRAF insertion": "SRAF",
    "Multiple patterning (LELE, SADP, SAQP)": "Multiple patterning",
    "DSA block copolymer": "DSA",
    "Photon shot noise": "Photon shot noise",
    "Shot-to-shot dose jitter": "Dose jitter",
    "LER/LWR Monte Carlo": "LER and LWR",
    "Ptychography (ePIE)": "Ptychography",
    "Quantum lithography (N-photon / N00N)": "Quantum (N00N)",
    "MNSL (moiré nanosphere emission)": "MNSL",
    "X-ray/EUV/BEUV optical constants (CXRO/Henke)": "Optical constants",
    "X-ray attenuation (NIST)": "X-ray attenuation",
    "Materials database": "Materials database",
    "EUV/BEUV multilayer mirrors": "Multilayer mirrors",
    "Thin-film transfer matrix": "Thin-film matrix",
    "Python bindings": "Python bindings",
    "CLI (TOML, strict keys)": "Command line",
    "Desktop GUI": "Desktop GUI",
    "Jupyter notebooks": "Notebooks",
    "Documentation site": "Documentation",
    "GPU compute backend": "GPU backend",
}

#: Domain H2 -> its name in the left column, one or two lines.
DOMAIN_SHORT = {
    "Core imaging": "Core imaging",
    "Optical systems": "Optical systems",
    "Masks, metrics and process window": "Masks, metrics,\nprocess window",
    "Light sources": "Light sources",
    "Resist and development": "Resist and\ndevelopment",
    "Deep-layer and non-projection processes": "Deep-layer\nprocesses",
    "Optimization and patterning": "Optimization\nand patterning",
    "Stochastics": "Stochastics",
    "Research modules": "Research modules",
    "Materials and film optics": "Materials and\nfilm optics",
    "Frontends and infrastructure": "Front ends and\ninfrastructure",
}

class Grid(NamedTuple):
    """Where the entries stand: the columns' headline marks at ``x0``, ``x0 + step`` …"""

    width: float
    columns: int
    x0: float
    step: float
    beside: bool     # the domain's name stands beside its entries, not above them
    legend_h: float


WIDE = Grid(K.PLATE_W, 4, 144.0, 166.0, True, 78.0)
NARROW = Grid(400.0, 2, 15.0, 200.0, False, 104.0)
MARK, MARK_STEP = 12.0, 14.5
INDENT = 18.0               # from the mark next to a name to the name
LEAD = 21.0                 # one line of entries
BAND = 14.0                 # from the last baseline of a band to its hairline


def _marks(row) -> list[str]:
    """The grade slugs of a row's Status cell, headline first, each once."""
    return list(dict.fromkeys(matrix_parse.GLYPH_SLUGS[g] for g in row.glyphs))


def layout(grid: Grid = WIDE) -> dict:
    """Where every band and entry sits."""
    rows = matrix_parse.rows()
    bands, entries = [], []
    y = grid.legend_h
    for d in matrix_parse.domains():
        mine = [r for r in rows if r.domain == d]
        name = DOMAIN_SHORT.get(d, d).split("\n") if grid.beside else [DOMAIN_SHORT.get(d, d).replace("\n", " ")]
        head = y + LEAD + 2
        base = head if grid.beside else head + LEAD
        for k, r in enumerate(mine):
            marks = _marks(r)
            x = grid.x0 + (k % grid.columns) * grid.step
            entries.append(dict(row=r, marks=marks, x=x - (len(marks) - 1) * MARK_STEP, name_x=x + INDENT,
                                y=base + (k // grid.columns) * LEAD, label=SHORT.get(r.name, r.name)))
        bands.append(dict(name=name, y=y, head=head))
        lines = max((len(mine) - 1) // grid.columns + 1, len(name))
        y = base + (lines - 1) * LEAD + BAND
    return dict(grid=grid, rows=rows, bands=bands, entries=entries, height=y, counts=matrix_parse.counts())


def _legend(s: K.Svg, lay: dict) -> None:
    """The first band: the marks with their counts, then the counts as a bar."""
    grid, grades = lay["grid"], s.t["grades"]
    s.line(0, 1, grid.width, 1, "axis", 1.0)
    if grid.beside:
        s.rich(0, 25, "Headline grade", color="ink", weight=600)
        s.rich(0, 25 + LEAD, "of each row")
    for i, slug in enumerate(tokens.GRADE_ORDER):
        x, y = grid.x0 + (i % grid.columns) * grid.step, 25 + (i // grid.columns) * 26
        count = f"{lay['counts'][slug]} rows"
        K._glyph_mark(s, slug, x, y - K.NOTE * 0.34, MARK, grades[slug])
        s.text(x + INDENT, y, K.GLYPH_WORDS[slug], size=K.NOTE, anchor="start", color="ink", weight=600)
        if grid.beside:
            s.text(x + INDENT, y + LEAD, count, size=K.NOTE, anchor="start", color="ink2", cls="count")
        else:
            s.text(x + 0.85 * grid.step, y, count, size=K.NOTE, anchor="end", color="ink2", cls="count")
    x, gap = grid.x0 if grid.beside else 0.0, 2.0
    room = grid.width - x - gap * (len(tokens.GRADE_ORDER) - 1)
    for slug in tokens.GRADE_ORDER:
        w = room * lay["counts"][slug] / len(lay["rows"])
        s.rect(x, grid.legend_h - 20, w, 6, fill=grades[slug], stroke="none")
        x += w + gap


def draw(theme: str, lay: dict) -> str:
    grid = lay["grid"]
    s = K.Svg(grid.width, lay["height"], theme, "The capability matrix on one page", ALT, generator=GENERATOR, pad=2)
    grades = s.t["grades"]
    _legend(s, lay)
    for i, b in enumerate(lay["bands"]):
        s.line(0, b["y"], grid.width, b["y"], "grid" if i else "axis", 1.0)
        for k, line in enumerate(b["name"]):
            s.rich(0, b["head"] + k * 17, line, color="ink", weight=600)
    for e in lay["entries"]:
        with s.group("entry"):
            for i, slug in enumerate(e["marks"]):
                K._glyph_mark(s, slug, e["x"] + i * MARK_STEP, e["y"] - K.NOTE * 0.34, MARK, grades[slug])
            s.text(e["name_x"], e["y"], e["label"], size=K.NOTE, anchor="start", color="ink2")
    return s.render()


ALT = ("Map of the capability matrix: one entry per row in eleven domain bands, each led by the mark of its headline "
       "grade (green check implemented, orange half-filled diamond simplified, purple flask theoretical, blue dashed "
       "ring planned); split grades carry a second or third mark.")
CAPTION = ("<strong>One entry per matrix row; the row text is authoritative.</strong> More than one mark is a split grade "
           "(first mark = headline grade). <em>Drawn from the matrix itself.</em>")


def generate() -> list[Path]:
    wide, narrow = layout(WIDE), layout(NARROW)
    return K.write_pair(NAME, lambda t: draw(t, wide), OUT, narrow=lambda t: draw(t, narrow))


def check(strict: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    rows = matrix_parse.rows()
    names = {r.name for r in rows}
    missing, stale = sorted(names - set(SHORT)), sorted(set(SHORT) - names)
    if missing:
        warnings.append(f"matrix-map: {len(missing)} row(s) have no SHORT label: {missing[:3]}")
    if stale:
        warnings.append(f"matrix-map: SHORT names {len(stale)} row(s) the matrix does not have: {stale[:3]}")
    for grid, variant in ((WIDE, ""), (NARROW, "-narrow")):
        # a name ends before the first mark of its right-hand neighbour, or inside the plate
        lay = layout(grid)
        entries = lay["entries"]
        for e, after in zip(entries, [*entries[1:], None]):
            limit = after["x"] - 6 if after and after["y"] == e["y"] else grid.width
            end = e["name_x"] + K.text_width(e["label"], K.NOTE)
            if end > limit or e["x"] < 0:
                errors.append(f"matrix-map{variant}: {e['label']!r} from {e['x']:.0f} to {end:.0f}, but 0 to {limit:.0f} is free")
        for theme in ("light", "dark"):
            svg = OUT / f"{NAME}{variant}-{theme}.svg"
            if not svg.exists():
                errors.append(f"matrix-map: {registry.rel_to_repo(svg)} missing (run make_matrix_map.py)")
                continue
            text = svg.read_text(encoding="utf-8")
            drawn = text.count('<g class="entry"')
            if drawn != len(rows):
                errors.append(f"matrix-map: {drawn} entries in {svg.name} but the matrix has {len(rows)} rows (regenerate)")
            counts = [int(m) for m in re.findall(r'class="count">(\d+) rows</text>', text)]
            want = [lay["counts"][g] for g in tokens.GRADE_ORDER]
            if counts != want:
                errors.append(f"matrix-map: legend counts {counts} in {svg.name} differ from the matrix {want} (regenerate)")
    return errors, warnings


registry.register(registry.AssetSpec(
    name=NAME, kind="schematic", group="reference", subdir="reference", fmt="svg",
    alt=ALT, caption=CAPTION,
    pages=("capability-matrix.md", "reference/index.md", "README.md"),
    generator=generate, platform_independent=True, narrow=True,
    extra={"width": {"README.md": 820}},
), module="make_matrix_map.py")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        e, w = check(strict="--strict" in argv)
        for x in w:
            print("warning:", x)
        for x in e:
            print("error:", x)
        print(f"matrix-map check: {len(e)} error(s), {len(w)} warning(s)")
        return 1 if e else 0
    for p in generate():
        print(f"wrote {registry.rel_to_repo(p)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
