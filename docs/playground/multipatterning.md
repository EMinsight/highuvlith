---
hide:
  - toc
description: "A browser explorer for multiple patterning: which scheme (one exposure, LELE, LE³, LE⁴, SADP, SAQP) reaches a target pitch on ArF immersion, EUV or High-NA EUV, what it costs in masks, and how mandrel and spacer errors become pitch walk."
---

# Multiple patterning arithmetic

**Status:** 🔶 Simplified — the k₁ arithmetic of pitch splitting and the engine's geometric spacer model, computed in your browser; a teaching toy, not the Rust engine · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">When one exposure cannot print a pitch, the pitch is divided: several litho-etch passes each print a coarser grating, or spacers grown on a printed mandrel double or quadruple the lines. Pick a scanner and a target pitch to see which schemes reach it and how many masks each costs, then nudge the mandrel or the spacer and watch the pitch start to walk. A teaching toy: the k₁ rule stands in for imaging, and the spacers are the <a href="../research-modules.md#multiple-patterning-lele-sadp-saqp">engine's geometric model</a>.</p>

<figure markdown="span">

![Opening state, ArF immersion NA 1.35, 36 nm target, k₁ 0.28: left, k₁ per exposure against final pitch for LE, LELE/SADP, LE³, LE⁴/SAQP (0.13, 0.25, 0.38, 0.50 at 36 nm), 0.25 floor; right, the walk-free SAQP cross-section, 144 nm mandrel pitch to 18 nm lines at 36 nm pitch.](../assets/images/playground/playground-multipatterning-light.svg#gh-light-mode-only)
![Opening state, ArF immersion NA 1.35, 36 nm target, k₁ 0.28: left, k₁ per exposure against final pitch for LE, LELE/SADP, LE³, LE⁴/SAQP (0.13, 0.25, 0.38, 0.50 at 36 nm), 0.25 floor; right, the walk-free SAQP cross-section, 144 nm mandrel pitch to 18 nm lines at 36 nm pitch.](../assets/images/playground/playground-multipatterning-dark.svg#gh-dark-mode-only)

<figcaption><strong>The explorer's opening state.</strong> ArF immersion (193 nm, NA 1.35), a 36 nm target pitch and a practical k₁ of 0.28. Left: the k₁ each exposure needs, k₁ = (f·p/2)·NA/λ for a scheme that prints f times the final pitch p; at 36 nm one exposure needs 0.13, LELE or SADP 0.25 (just above the 0.25 floor, below the practical 0.28), LE³ 0.38, LE⁴ or SAQP 0.50; rings mark the smallest pitch each reaches at k₁ 0.28. Right: the walk-free SAQP recipe for that target, as the engine's geometric spacer model builds it. <em>Closed-form toy, same formulas as the explorer; not the engine. No model badge.</em></figcaption>
</figure>

<div class="huv-calc" data-huv-calc="multipatterning">
<noscript>This explorer needs JavaScript. The figure above shows its opening state and the formulas below describe what it computes.</noscript>
</div>

## What to try

1. **36 nm on immersion.** The opening state asks the home page's question for the immersion
   column. One exposure would need k₁ 0.13; LELE and SADP print 72 nm per exposure and need
   0.25, right at the floor but below a practical 0.28. LE³, LE⁴ and SAQP reach 36 nm, and the
   table's highlighted row, SAQP, does it with one mandrel mask plus one cut. Lower the practical
   k₁ to 0.25 and SADP takes over; raise it and watch LE³ drop out first. These counts are for a
   regular grating and are a lower bound: a real layout has to be split among the masks
   ("coloured"), and production has used more passes than a grating needs. The
   [22 nm to 10 nm page](../nodes/22-to-10nm.md#pitch-splitting-lele) reports a 44 nm metal
   pitch that was quadruple-patterned, where LELE needs only k₁ 0.31 here.
2. **36 nm on EUV.** Switch the scanner to EUV NA 0.33: one exposure needs k₁ 0.44 and prints
   the pitch alone. Counted in masks it only ties SAQP on immersion (two each, with one cut
   mask); what it removes is the deposition and etch steps of the spacers and their pitch walk.
   That is the trade the [7 nm and 5 nm page](../nodes/7-and-5nm.md#immersion-multipatterning-versus-euv-in-numbers)
   sets out, where EUV in production is also limited by stochastics, which the k₁ rule cannot see.
3. **A mandrel 2 nm too wide.** The scenario draws SADP for a 64 nm target, so the mandrel pitch
   is 128 nm and the walk-free mandrel and spacer are both 32 nm. Add 2 nm to the mandrel: the
   lines stay 32 nm wide, but the pitch alternates 66 and 62 nm, a 4 nm walk. Now set the
   mandrel error back to zero and thicken the spacer instead: the walk returns, and the lines
   widen with it.
4. **Three SAQP errors at once.** For a 32 nm target the SAQP mandrel pitch is 128 nm. A mandrel
   2 nm wide, a first spacer 1 nm thick and a second 1 nm thin give four different pitches, 29,
   32, 32 and 35 nm: a 6 nm walk from errors of 1 and 2 nm. The first spacer moves the walk
   fastest, three times its error.
5. **High-NA at 20 nm.** At 20 nm NA 0.55 prints in one exposure at k₁ 0.41. Switch to EUV
   NA 0.33 and one exposure would need 0.24, below the floor, so the fewest masks come from
   SADP. The IRDS rows of the [node table](../nodes/litho-math.md#node-by-node-the-k₁-each-tool-would-need)
   make the same trade at 16 nm: High-NA single patterning.
6. **Overlay walks LE, not spacers.** Set the overlay of one LE pass to 3 nm: the LELE, LE³ and
   LE⁴ rows of the table walk by 6 nm, twice the overlay, while SADP and SAQP do not move, because both
   lines of a spacer pair grow on the same mandrel.

## The model

**Which scheme reaches the pitch.** One exposure of a dense grating of pitch p needs
k₁ = (p/2)·NA/λ ([lithography arithmetic](../nodes/litho-math.md#resolution-and-the-k₁-factor)),
and no exposure goes below k₁ = 0.25. A scheme that divides the final pitch by f prints a
grating of pitch f·p in each lithography step, so it needs

```math
k_1 = \frac{f\,p}{2}\cdot\frac{\mathrm{NA}}{\lambda},
\qquad
p_\text{min} = \frac{2\,k_{1,\text{practical}}\,\lambda}{f\,\mathrm{NA}},
```

and it reaches the target when that k₁ is at least the practical k₁ you set. LEⁿ uses n masks
with f = n; SADP one mandrel mask with f = 2; SAQP one mandrel mask with f = 4. The cut or
block masks are added to every scheme, and a spacer scheme always gets at least one, because
spacers print only a grating ([cut and block masks](../nodes/22-to-10nm.md#cut-and-block-masks)).
The highlighted scheme has the fewest masks; a tie goes to fewer exposures, then to fewer spacer
steps.

**How spacers make lines.** The cross-section mirrors the engine's geometric model: one
mandrel of width W centred in each period P; each spacer step replaces every line [a, b] by the
sidewalls [a − t, a] and [b, b + t] (deposition, etch-back and mandrel pull, all ideal), and
fails when a space is not wider than 2t, because neighbouring spacers would merge. In the
spacer-is-line tone the last spacers are the final lines. Written out, as
[research modules](../research-modules.md#multiple-patterning-lele-sadp-saqp) does:

```math
\begin{aligned}
\text{SADP:}&\quad \text{pitches } W + t,\; P - W - t; \qquad \text{walk} = \lvert 2W + 2t - P \rvert, \\
\text{SAQP:}&\quad \text{spaces } t_1,\; W - 2t_2,\; t_1,\; P - W - 2t_1 - 2t_2; \quad
\text{pitches } t_1 + t_2,\; W - t_2,\; t_1 + t_2,\; P - W - 2t_1 - t_2 ,
\end{aligned}
```

with the pitch walk the largest minus the smallest centre-to-centre pitch. The explorer sets
the mandrel pitch from your target (P = 2p for SADP, 4p for SAQP) and starts from the walk-free
recipe, W = t = P/4 for SADP and W = 3P/8, t₁ = t₂ = P/8 for SAQP, which gives lines and spaces
of p/2; the error sliders move W and t away from it. Differentiating the pitches gives how fast
each error walks the pitch:

<!-- huv-table: stack -->
| Error of 1 nm in | SADP walk | SAQP walk |
|---|---|---|
| mandrel CD W | 2 nm | 2 nm |
| first spacer t (t₁) | 2 nm | 3 nm |
| second spacer t₂ | — | 2 nm |

**Overlay.** If one litho-etch pass lands δ off the others, the pitch on either side of its
lines becomes p + δ and p − δ: a walk of 2δ, the result the engine's LELE model reproduces with
imaged exposures (below).

<!-- huv-table: stack -->
| Symbol | Control | What it sets |
|---|---|---|
| λ, NA | Scanner | ArF immersion 193 nm NA 1.35, ArF dry NA 0.93, EUV 13.5 nm NA 0.33 or 0.55 (the playground's presets) |
| p | Target final pitch | the grating the layer needs; f·p is printed per exposure |
| k₁ | Practical k₁ per exposure | the lowest k₁ you accept from one exposure (0.25 is the floor) |
| — | Cut or block masks · Overlay of one LE pass | the extra masks of every scheme; δ of one LE pass |
| P, W, t₁, t₂ | Spacer scheme drawn · the three errors | the mandrel pitch from p, and W, t₁, t₂ as the walk-free recipe plus your errors |

## Verify

<!-- huv-table: stack -->
| Setting | What the explorer shows | By hand or published |
|---|---|---|
| ArF immersion, 36 nm | k₁ 0.13 (LE), 0.25 (LELE, SADP), 0.50 (SAQP) | 0.13, 0.25, 0.25, 0.50 ([lithography arithmetic](../nodes/litho-math.md#what-multipatterning-buys-in-k₁)) |
| One exposure at 36 and 40 nm | 0.13 and 0.14 on ArF immersion; 0.44 and 0.49 on EUV NA 0.33 | 0.13–0.14 and 0.44–0.49 ([7 nm and 5 nm](../nodes/7-and-5nm.md#immersion-multipatterning-versus-euv-in-numbers)) |
| Practical k₁ 0.25, the floor pitch of one exposure | 71.5 nm (ArF immersion), 20.5 nm (EUV 0.33), 12.3 nm (High-NA) | 71.5, 20.5, 12.3 nm ([scanner table](../nodes/litho-math.md#the-scanners-in-numbers)) |
| Practical k₁ 0.27, ArF immersion | one exposure to 77.2 nm, SAQP to 19.3 nm | "about 19 nm" for SAQP from a 76 nm single-exposure limit ([22 nm to 10 nm](../nodes/22-to-10nm.md#spacers-sadp-and-saqp)) |
| Practical k₁ 0.28, ArF immersion | LELE and SADP stop at 40.0 nm | the rule "any pitch 40 nm or below needs quad-patterning (or LELELE)" quoted on the same page |
| 20 nm on EUV 0.33 and High-NA | k₁ 0.24 and 0.41 | 0.24 and 0.41 (the IRDS 2025 row of the [node table](../nodes/litho-math.md#node-by-node-the-k₁-each-tool-would-need)) |
| Walk-free SADP and SAQP | lines = spaces = p/2, pitch p, no walk | W = t = P/4 halves P; W = 3P/8, t₁ = t₂ = P/8 quarters it ([research modules](../research-modules.md#multiple-patterning-lele-sadp-saqp)) |
| SADP, P 128, W 34, t 32 | pitches 66 and 62 nm, walk 4 nm, lines 32 nm | the engine, below, and its test `test_sadp_pitch_walk_formula` |
| SAQP, P 128, W 50, t₁ 17, t₂ 15 | pitches 29, 32, 32, 35 nm, walk 6 nm | the engine, below, and `test_saqp_exact_pitch_quartering_and_walk` |
| LELE, one pass 3 nm off | walk 6 nm | the engine's imaged LELE, below: pitches 73 and 79 nm |

## In the engine

The engine's `sadp` and `saqp` are the same geometric model, so for the scenarios "A mandrel
2 nm too wide" and "Three SAQP errors at once" it prints the explorer's numbers, line edges
included; it also refuses the merged case:

<!-- verify-example -->
```python
import highuvlith as huv

r = huv.sadp(128.0, 34.0, 32.0)  # mandrel pitch, mandrel CD (32 + 2), spacer
print("SADP lines", r.lines, "pitches", r.pitches_nm, "walk", r.pitch_walk_nm, r.status)
q = huv.saqp(128.0, 50.0, 17.0, 15.0)  # mandrel CD 48 + 2, spacers 16 + 1 and 16 − 1
print("SAQP lines", q.lines)
print("SAQP pitches", q.pitches_nm, "walk", q.pitch_walk_nm)
try:
    huv.sadp(128.0, 68.0, 32.0)
except ValueError as err:
    print("refused:", err)
```

???+ success "Output"

    ```text
    SADP lines [(15.0, 47.0), (81.0, 113.0)] pitches [66.0, 62.0] walk 4.0 🔶
    SAQP lines [(7.0, 22.0), (39.0, 54.0), (74.0, 89.0), (106.0, 121.0)]
    SAQP pitches [32.0, 35.0, 32.0, 29.0] walk 6.0
    refused: invalid parameter: spacer_thickness_nm = 32 (spacers of neighbouring mandrels merge (space ≤ 2·thickness))
    ```

LELE is different in the engine: it images both exposures (here 38 nm lines at 76 nm pitch on
dry ArF, NA 0.93, σ 0.8, each mask at 152 nm), prints each with a constant threshold set to give
38 nm lines, and takes the union. A 3 nm overlay error on the second exposure walks the pitch by
6 nm and leaves the widths alone, the 2δ the explorer assumes:

<!-- verify-example -->
```python
import highuvlith as huv

src, opt = huv.SourceConfig.arf_laser(0.8), huv.OpticsConfig(numerical_aperture=0.93)
grid = huv.GridConfig(256, 1.1875)  # 304 nm: two double pitches of 152 nm
for overlay in (0.0, 3.0):
    r = huv.simulate_lele(src, opt, grid, 38.0, 76.0, overlay_x_nm=overlay)
    dose = r.doses_mj_cm2[0]
    lo, hi = dose * float(r.aerial1.min()), dose * float(r.aerial1.max())
    for _ in range(50):  # dose-to-size: the threshold that prints 38 nm lines
        mid = (lo + hi) / 2
        widths = [b - a for a, b in r.lines(mid)]
        lo, hi = (mid, hi) if sum(widths) / len(widths) < 38.0 else (lo, mid)
    lines = r.lines(lo)
    cds = [b - a for a, b in lines]
    centres = sorted((a + b) / 2 for a, b in lines)
    pitches = [b - a for a, b in zip(centres, centres[1:])]
    print(f"overlay {overlay:.0f} nm: CDs {min(cds):.1f}–{max(cds):.1f} nm, "
          f"pitches {min(pitches):.1f}–{max(pitches):.1f} nm, walk {max(pitches) - min(pitches):.1f} nm")
```

???+ success "Output"

    ```text
    overlay 0 nm: CDs 38.0–38.0 nm, pitches 76.0–76.0 nm, walk 0.0 nm
    overlay 3 nm: CDs 38.0–38.0 nm, pitches 73.0–79.0 nm, walk 6.0 nm
    ```

<!-- huv-table: stack -->
| Compared | Explorer (this page) | Engine (recorded above) |
|---|---|---|
| SADP 128 / 34 / 32 nm | pitches 66, 62 nm; walk 4 nm | the same, line edges (15, 47) and (81, 113) nm |
| SAQP 128 / 50 / 17 / 15 nm | pitches 29, 32, 32, 35 nm; walk 6 nm | the same; the engine lists them from its first line |
| Spacer tone | spacer-is-line only | also `tone="spacer_is_dielectric"`, where the gaps become the lines |
| Mandrel pitch | tied to the target (2p or 4p) | any P, W, t |
| LELE | the k₁ rule, and a walk of 2δ | two imaged exposures, a threshold each, the printed union; same 2δ walk |
| Whether an exposure prints | k₁ ≥ your practical k₁ | an aerial image with contrast (see the [aerial image](aerial-image.md) explorer) |

## What the toy leaves out

What the toy leaves out, and every item matters in a real flow: it decides printability with
one number, k₁, so contrast, dose and focus latitude and mask error enhancement never appear;
the pattern is a one-dimensional grating, so there is no layout to split into masks ("colouring"),
no line ends and no placement of the cuts, whose overlay is part of the
[edge-placement budget](../nodes/22-to-10nm.md#cut-and-block-masks); the mandrel is assumed to
print at exactly the width asked for (a quarter of its pitch for SADP), with no imaging of its
own; spacers are ideal (conformal, vertical, no etch bias); only one LE pass is misplaced and
every pass prints the same width; stochastic defects, which set the practical EUV limit, are
outside the k₁ rule; and masks are counted, not costed, with no process steps, cycle time or
throughput.

| What the toy leaves out | In the engine | Grade |
|---|---|---|
| An image for each exposure | Hopkins imaging (factorized TCC/SOCS) | ✅ Implemented |
| LELE with imaged exposures, thresholds and overlay | Multiple patterning (LELE, SADP, SAQP) | 🔶 Simplified |
| Spacer-is-dielectric tone | the same row (`tone=` in `sadp`, `saqp`) | 🔶 Simplified |
| Deposition and etch physics of the spacers | Etch and pattern transfer: not in code | 🗺️ Planned |
| Photon shot noise behind stochastic defects | Photon shot noise | ✅ Implemented |

**Where next:** [Lithography arithmetic](../nodes/litho-math.md) · [22 nm to 10 nm: LELE, spacers and pitch walk](../nodes/22-to-10nm.md#pitch-walk) · [7 nm and 5 nm](../nodes/7-and-5nm.md) · [Immersion and multiple patterning](../history/immersion-multipatterning.md) · [Research modules: multiple patterning](../research-modules.md#multiple-patterning-lele-sadp-saqp) · [Resolution and depth of focus](resolution.md) · [Stochastic failures](stochastic-failures.md) · [Playground](index.md) · [Capability matrix](../capability-matrix.md#optimization-and-patterning)

## References

The pitches, scanner figures and process facts this page compares against are referenced on
the pages it links: [lithography arithmetic](../nodes/litho-math.md#references-and-further-reading),
[22 nm to 10 nm](../nodes/22-to-10nm.md) and [7 nm and 5 nm](../nodes/7-and-5nm.md). The
spacer model and its tests are in
[double_patterning.rs](../../crates/highuvlith-core/src/double_patterning.rs).

- C. A. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007) — Rayleigh
  scaling and the k₁ factor.
