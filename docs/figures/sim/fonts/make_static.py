#!/usr/bin/env python3
"""Cuts the site's sans into the two static TrueType files the matplotlib figures are set in.

matplotlib reads neither woff2 nor variable fonts, and takes kerning only from a legacy ``kern``
table. This script instantiates ``docs/assets/fonts/huv-sans.woff2`` (Inter, built by
``scripts/make_fonts.py``) at the weights the figures use, flattens its GPOS pair kerning into
``kern`` and writes ``HUVSans-Regular.ttf`` and ``HUVSans-SemiBold.ttf`` beside itself. The
licence (SIL OFL 1.1, ``docs/assets/fonts/OFL.txt``) travels in the name table.

Run it after the web font changes; it needs ``fonttools`` and ``brotli``:

    python docs/figures/sim/fonts/make_static.py
"""

from __future__ import annotations

import io
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
from fontTools.varLib import instancer

HERE = Path(__file__).resolve().parent
WEB_FONT = HERE.parents[2] / "assets" / "fonts" / "huv-sans.woff2"
WEIGHTS = {400: "Regular", 600: "SemiBold"}
#: A format-0 ``kern`` table holds at most 10 920 pairs.
MAX_PAIRS = 10_000
#: Pairs closer than this (of 2048 units per em) change nothing at figure sizes.
MIN_KERN = 8


def pair_kerning(font: TTFont) -> dict[tuple[str, str], int]:
    """The horizontal pair adjustments of the GPOS ``kern`` feature, glyph class pairs written out."""
    gpos = font["GPOS"].table
    lookups = sorted({i for rec in gpos.FeatureList.FeatureRecord if rec.FeatureTag == "kern"
                      for i in rec.Feature.LookupListIndex})
    total: dict[tuple[str, str], int] = {}
    for index in lookups:
        first: dict[tuple[str, str], int] = {}  # within a lookup the first matching subtable wins
        for sub in gpos.LookupList.Lookup[index].SubTable:
            sub = getattr(sub, "ExtSubTable", sub)
            if sub.LookupType != 2:
                continue
            if sub.Format == 1:
                for left, pairs in zip(sub.Coverage.glyphs, sub.PairSet):
                    for rec in pairs.PairValueRecord:
                        first.setdefault((left, rec.SecondGlyph), getattr(rec.Value1, "XAdvance", 0) or 0)
                continue
            by_class: dict[int, list[str]] = {}
            for glyph in font.getGlyphOrder():
                by_class.setdefault(sub.ClassDef2.classDefs.get(glyph, 0), []).append(glyph)
            for left in sub.Coverage.glyphs:
                row = sub.Class1Record[sub.ClassDef1.classDefs.get(left, 0)].Class2Record
                for cls, rec in enumerate(row):
                    for right in by_class.get(cls, ()):
                        first.setdefault((left, right), getattr(rec.Value1, "XAdvance", 0) or 0)
        for pair, value in first.items():
            total[pair] = total.get(pair, 0) + value
    return {pair: value for pair, value in total.items() if abs(value) >= MIN_KERN}


def cut(weight: int, style: str) -> Path:
    font = instancer.instantiateVariableFont(TTFont(WEB_FONT), {"wght": weight})
    font.flavor = None
    buf = io.BytesIO()
    font.save(buf)  # reload: the instancer leaves some tables lazily bound
    font = TTFont(io.BytesIO(buf.getvalue()))
    cmap = font.getBestCmap()
    kerning = pair_kerning(font)

    opts = subset.Options(layout_features=[], name_IDs=["*"], notdef_outline=True, hinting=False)
    opts.drop_tables += ["GPOS", "GSUB", "GDEF", "STAT", "gasp"]
    subsetter = subset.Subsetter(opts)
    subsetter.populate(unicodes=list(cmap))
    subsetter.subset(font)

    # printable ASCII first, then Greek, then the rest; the widest corrections first within each
    block = {}
    for code, glyph in cmap.items():
        block[glyph] = min(block.get(glyph, 2), 0 if code < 0x7F else 1 if 0x391 <= code < 0x3CA else 2)
    pairs = [(p, v) for p, v in kerning.items() if p[0] in block and p[1] in block]
    pairs.sort(key=lambda kv: (max(block[kv[0][0]], block[kv[0][1]]), -abs(kv[1]), kv[0]))
    sub = KernTable_format_0()
    sub.version = sub.format = 0
    sub.coverage, sub.apple, sub.tupleIndex = 1, False, None
    sub.kernTable = dict(pairs[:MAX_PAIRS])
    kern = newTable("kern")
    kern.version, kern.kernTables = 0, [sub]
    font["kern"] = kern

    font["OS/2"].usWeightClass = weight
    names = {1: "HUV Sans", 16: "HUV Sans", 2: style, 17: style, 3: f"highuvlith;HUV Sans {style}",
             4: f"HUV Sans {style}", 6: f"HUVSans-{style}"}
    for rec in font["name"].names:
        rec.string = names.get(rec.nameID, rec.string)
    font["head"].modified = font["head"].created  # the same bytes on every run
    font.recalcTimestamp = False
    out = HERE / f"HUVSans-{style}.ttf"
    font.save(out)
    return out


if __name__ == "__main__":
    for weight, style in WEIGHTS.items():
        path = cut(weight, style)
        print(f"{path.name}  {path.stat().st_size / 1024:.0f} KB")
