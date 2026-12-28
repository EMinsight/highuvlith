#!/usr/bin/env python3
"""Builds the self-hosted web fonts of the documentation site (docs/assets/fonts/*.woff2).

The outputs are committed; run this only to change the character set, the weights or the
upstream version. It needs ``fonttools`` and ``brotli`` (not part of the docs toolchain):

    python -m venv /tmp/fonts && /tmp/fonts/bin/pip install fonttools brotli
    /tmp/fonts/bin/python scripts/make_fonts.py            # downloads the pinned sources
    /tmp/fonts/bin/python scripts/make_fonts.py --src DIR   # or uses copies in DIR

Sources: the variable TrueType files of the Google Fonts repository at a pinned commit, each
checked against its SHA-256. Both families are under the SIL Open Font License 1.1 and declare
no Reserved Font Name; docs/assets/fonts/OFL.txt carries the licence and the copyright lines.

Four files, so that a page loads two or three of them:

* ``huv-serif.woff2``          Source Serif 4, text cut (optical size 16), weights 400-700: running text
* ``huv-serif-italic.woff2``   the italic of the same
* ``huv-serif-display.woff2``  Source Serif 4, display cut (optical size 44), one weight (430): page titles
* ``huv-sans.woff2``           Inter, text cut, weights 400-700: labels, tables, captions, controls

Pinning the optical-size axis per file costs less than shipping it: the text file is read at
one size, and the titles get the finer display cut. Glyphs the families lack (for example
the proportional sign) come from the reader's system fonts, as they did before.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import sys
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "fonts"
COMMIT = "66928797f271fed5ee428544e7229685e2d90127"
RAW = f"https://raw.githubusercontent.com/google/fonts/{COMMIT}/ofl/"

SOURCES = {
    "serif": ("sourceserif4/SourceSerif4[opsz,wght].ttf",
              "97b2d4da6e3cb494b5a1e66ae176914d852ccabef49e0c02c0df25f3e39aca0b"),
    "serif-italic": ("sourceserif4/SourceSerif4-Italic[opsz,wght].ttf",
                     "15fbc7e4679489a501998c3669272637a6646388ef7e4bd77eebb5bf967a1f42"),
    "sans": ("inter/Inter[opsz,wght].ttf",
             "29160a80ff49ddcab2c97711247e08b1fab27a484a329ce8b813d820dc559031"),
}

#: Text: Latin, Latin Extended-A (names), Greek, punctuation, super- and subscripts, arrows,
#: the operators and shapes the pages use. A missing glyph falls back per character.
TEXT = [*range(0x20, 0x7F), *range(0xA0, 0x180), 0x2C6, 0x2DA, 0x2DC, *range(0x300, 0x309), *range(0x391, 0x3CA),
        *range(0x2000, 0x2070), *range(0x2070, 0x20A0), 0x20AC, 0x210F, 0x2113, 0x2122, 0x2126, 0x212B,
        *range(0x2190, 0x2196), 0x21D2, *range(0x2200, 0x2300), *range(0x25A0, 0x2600), 0x2713, 0x2717]
#: Titles are Latin and Greek words with a few signs.
DISPLAY = [*range(0x20, 0x7F), *range(0xA0, 0x100), 0x107, 0x10D, *range(0x391, 0x3CA), *range(0x2010, 0x2027),
           *range(0x2080, 0x208A), 0x2212, 0x2248, 0x2192]

#: output -> (source, code points, pinned/limited axes, internal family name)
FONTS = {
    "huv-serif": ("serif", TEXT, {"opsz": 16, "wght": (400, 700)}, "HUV Serif"),
    "huv-serif-italic": ("serif-italic", TEXT, {"opsz": 16, "wght": (400, 700)}, "HUV Serif"),
    "huv-serif-display": ("serif", DISPLAY, {"opsz": 44, "wght": 430}, "HUV Serif Display"),
    "huv-sans": ("sans", TEXT, {"opsz": 14, "wght": (400, 700)}, "HUV Sans"),
}
FEATURES = ["kern", "mark", "mkmk", "ccmp", "locl", "liga", "calt", "lnum", "onum", "tnum", "pnum", "case", "sups", "subs",
            "frac", "numr", "dnom", "zero"]
#: The serif's superscript en dash stands in for the superscript minus (U+207B), which the family
#: lacks: "10⁻³" would otherwise borrow one glyph from another font.
SUPERSCRIPT_MINUS = 0x207B


def source(key: str, src: pathlib.Path | None) -> bytes:
    rel, sha = SOURCES[key]
    if src is not None:
        data = (src / rel).read_bytes()
    else:
        with urllib.request.urlopen(RAW + urllib.parse.quote(rel), timeout=60) as reply:
            data = reply.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise SystemExit(f"{rel}: SHA-256 is {got}, expected {sha}")
    return data


def add_superscript_minus(font) -> None:
    cmap = font.getBestCmap()
    if SUPERSCRIPT_MINUS in cmap or 0x2013 not in cmap:
        return
    gsub = font["GSUB"].table
    for record in gsub.FeatureList.FeatureRecord:
        if record.FeatureTag != "sups":
            continue
        for index in record.Feature.LookupListIndex:
            for sub in gsub.LookupList.Lookup[index].SubTable:
                mapping = getattr(getattr(sub, "ExtSubTable", sub), "mapping", {})
                raised = mapping.get(cmap[0x2013])
                if raised:
                    for table in font["cmap"].tables:
                        if table.isUnicode():
                            table.cmap[SUPERSCRIPT_MINUS] = raised
                    return


def tabular_digits_only(font) -> None:
    """Keeps the tabular-figures feature to digits. Inter also swaps in fixed-width punctuation, which
    sets "half-angle" in a caption with tabular figures as "half - angle"."""
    gsub = font["GSUB"].table
    users: dict[int, set[str]] = {}
    for record in gsub.FeatureList.FeatureRecord:
        for index in record.Feature.LookupListIndex:
            users.setdefault(index, set()).add(record.FeatureTag)
    cmap = font.getBestCmap()
    digits = {cmap[c] for c in range(0x30, 0x3A)}
    for index, tags in users.items():
        if tags != {"tnum"}:
            continue
        for sub in gsub.LookupList.Lookup[index].SubTable:
            table = getattr(sub, "ExtSubTable", sub)
            if getattr(table, "mapping", None):
                table.mapping = {k: v for k, v in table.mapping.items() if k in digits or k.split(".")[0] in digits}


def build(name: str, src: pathlib.Path | None) -> bytes:
    from fontTools import subset
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer

    key, points, axes, family = FONTS[name]
    font = TTFont(io.BytesIO(source(key, src)), recalcTimestamp=False)
    font = instancer.instantiateVariableFont(font, axes)
    add_superscript_minus(font)
    tabular_digits_only(font)
    limited = io.BytesIO()  # written and read back: the subsetter needs the tables the instancer rebuilds
    font.save(limited)
    font = TTFont(io.BytesIO(limited.getvalue()), recalcTimestamp=False)
    options = subset.Options()
    options.layout_features = FEATURES if points is TEXT else ["kern", "mark", "ccmp", "locl", "liga", "lnum", "pnum", "tnum"]
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14, 16, 17]
    options.notdef_outline = True
    options.drop_tables += ["DSIG", "MVAR"]
    options.hinting = False
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=[*points, SUPERSCRIPT_MINUS] if name != "huv-serif-display" else points)
    subsetter.subset(font)
    for record in font["name"].names:  # an own name for the modified version; copyright and licence stay
        if record.nameID in (1, 16):
            record.string = family
        elif record.nameID == 4:
            record.string = family
        elif record.nameID == 6:
            record.string = family.replace(" ", "")
        elif record.nameID == 3:
            record.string = f"highuvlith;{family}"
    font.flavor = "woff2"
    buffer = io.BytesIO()
    font.save(buffer, reorderTables=True)
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"files to build (default: all): {', '.join(FONTS)}")
    parser.add_argument("--src", type=pathlib.Path, help="directory holding the upstream files (ofl/ layout)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in args.names or FONTS:
        data = build(name, args.src)
        (args.out / f"{name}.woff2").write_bytes(data)
        total += len(data)
        print(f"{name}.woff2  {len(data):>7,} B  sha256 {hashlib.sha256(data).hexdigest()[:16]}")
    print(f"total {total:,} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
