// Tests for explore/multipatterning.js (owner: e9). Every expected value below comes from somewhere other than
// the function under test: the site's own pages (docs/nodes/litho-math.md, docs/nodes/7-and-5nm.md), the engine's
// Rust tests in crates/highuvlith-core/src/double_patterning.rs (and the engine itself, see the page's verify
// example), or a hand calculation written next to the pin.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics, meta } = require(js("explore/multipatterning.js"));

const ARFI = { wavelength: 193, na: 1.35 };
const EUV = { wavelength: 13.5, na: 0.33 };
const HNA = { wavelength: 13.5, na: 0.55 };
const sorted = (v) => [...v].sort((a, b) => a - b);
const close = (got, want, tol = 1e-9) => assert.ok(Math.abs(got - want) < tol, `${got} vs ${want}`);

test("k₁ arithmetic against the site's tables", () => {
  // litho-math.md "What multipatterning buys, in k₁" (36 nm final pitch on 193i): 0.13 / 0.25 / 0.25 / 0.50.
  const rows = physics.schemes({ ...ARFI, k1: 0.28, pitch: 36, cuts: 1, overlay: 0 });
  const by = Object.fromEntries(rows.map((r) => [r.id, r]));
  assert.equal(by.le.k1.toFixed(2), "0.13");
  assert.equal(by.lele.k1.toFixed(2), "0.25");
  assert.equal(by.sadp.k1.toFixed(2), "0.25");
  assert.equal(by.saqp.k1.toFixed(2), "0.50");
  // 7-and-5nm.md: one exposure at 36–40 nm needs 0.13–0.14 on 193i and 0.44–0.49 on EUV NA 0.33.
  assert.equal(physics.k1For({ ...ARFI, pitch: 40 }).toFixed(2), "0.14");
  assert.equal(physics.k1For({ ...EUV, pitch: 36 }).toFixed(2), "0.44");
  assert.equal(physics.k1For({ ...EUV, pitch: 40 }).toFixed(2), "0.49");
  // litho-math.md scanner table, "Pitch at k₁ = 0.25": 71.5, 20.5, 12.3 nm; 76 and 80 nm ↔ k₁ 0.27 and 0.28.
  assert.equal(physics.pitchAt({ ...ARFI, k1: 0.25 }).toFixed(1), "71.5");
  assert.equal(physics.pitchAt({ ...EUV, k1: 0.25 }).toFixed(1), "20.5");
  assert.equal(physics.pitchAt({ ...HNA, k1: 0.25 }).toFixed(1), "12.3");
  assert.equal(physics.k1For({ ...ARFI, pitch: 76 }).toFixed(2), "0.27");
  assert.equal(physics.k1For({ ...ARFI, pitch: 80 }).toFixed(2), "0.28");
  // litho-math.md node table, IRDS 2025 row at 20 nm: EUV 0.24 (below the floor), High-NA 0.41.
  assert.equal(physics.k1For({ ...EUV, pitch: 20 }).toFixed(2), "0.24");
  assert.equal(physics.k1For({ ...HNA, pitch: 20 }).toFixed(2), "0.41");
});

test("which schemes reach 36 nm on 193i at k₁ 0.28, masks and the tie rule", () => {
  // By hand: LE³ prints 108 nm per exposure, k₁ = 54·1.35/193 = 0.378 ≥ 0.28; LELE/SADP 0.252 < 0.28.
  const rows = physics.schemes({ ...ARFI, k1: 0.28, pitch: 36, cuts: 1, overlay: 0 });
  const reach = rows.filter((r) => r.reaches).map((r) => r.id);
  assert.deepEqual(reach, ["le3", "le4", "saqp"]);
  assert.deepEqual(rows.map((r) => r.masks), [2, 3, 4, 5, 2, 2]); // LEⁿ: n + 1 cut; SADP/SAQP: 1 mandrel + 1 cut
  assert.equal(physics.best(rows).id, "saqp");
  // At the floor itself (k₁ 0.25) LELE and SADP reach 36 nm (k₁ 0.2518); SADP wins on masks (2 against 3).
  assert.equal(physics.best(physics.schemes({ ...ARFI, k1: 0.25, pitch: 36, cuts: 1 })).id, "sadp");
  // Spacer schemes need a cut mask even when the slider says 0; LE then wins a tie on exposures (EUV, 36 nm).
  const euv = physics.schemes({ ...EUV, k1: 0.28, pitch: 36, cuts: 0 });
  assert.equal(euv.find((r) => r.id === "sadp").masks, 2);
  assert.equal(euv.find((r) => r.id === "sadp").cutForced, true);
  assert.equal(physics.best(euv).id, "le");
  const euv1 = physics.schemes({ ...EUV, k1: 0.28, pitch: 36, cuts: 1 });
  assert.equal(physics.best(euv1).id, "le");
  assert.equal(euv1[0].masks, 2);
  assert.equal(euv1.find((r) => r.id === "saqp").masks, 2);
  // Nothing reaches 10 nm on 193i: SAQP stops at 2·0.28·193/1.35/4 = 20.0 nm.
  const none = physics.schemes({ ...ARFI, k1: 0.28, pitch: 10, cuts: 1 });
  assert.equal(physics.best(none), null);
  assert.equal(none.find((r) => r.id === "saqp").minPitch.toFixed(1), "20.0");
  // 22-to-10nm.md: SAQP "can in principle reach about 19 nm pitch" from a ~76 nm single-exposure limit (k₁ 0.27:
  // 77.2 and 19.3 nm), and "any pitch 40 nm or below needs quad-patterning (or LELELE)" (k₁ 0.28: LELE/SADP stop at 40.0).
  const at = (k1) => physics.schemes({ ...ARFI, k1, pitch: 36, cuts: 1 });
  assert.equal(at(0.27)[0].minPitch.toFixed(1), "77.2");
  assert.equal(at(0.27).find((r) => r.id === "saqp").minPitch.toFixed(1), "19.3");
  assert.equal(at(0.28).find((r) => r.id === "sadp").minPitch.toFixed(1), "40.0");
  assert.equal(at(0.28).find((r) => r.id === "lele").minPitch.toFixed(1), "40.0");
});

test("LE pitch walk is twice the overlay of one pass (engine LELE test: 6 nm → 12 nm)", () => {
  assert.equal(physics.leWalk(2, 6), 12);
  assert.equal(physics.leWalk(3, 3), 6);
  assert.equal(physics.leWalk(1, 6), 0);
});

test("SADP geometry against the engine's tests", () => {
  // test_sadp_exact_pitch_halving: P 128, W = t = 32 → 32 nm lines and spaces at 64 nm, no walk.
  let r = physics.spacerFlow({ pitch: 128, cd: 32, spacers: [32] });
  assert.equal(r.ok, true);
  assert.deepEqual(r.cds, [32, 32]);
  assert.deepEqual(r.spaces, [32, 32]);
  assert.deepEqual(r.pitches, [64, 64]);
  assert.equal(r.walk, 0);
  assert.equal(r.nominal, 64);
  // test_sadp_pitch_walk_formula: W 34 → spaces 34/30, pitches 66/62, walk 4; the engine's lines (15, 47), (81, 113).
  r = physics.spacerFlow({ pitch: 128, cd: 34, spacers: [32] });
  assert.deepEqual(sorted(r.spaces), [30, 34]);
  assert.deepEqual(sorted(r.pitches), [62, 66]);
  assert.equal(r.walk, 4);
  assert.deepEqual(r.lines, [[15, 47], [81, 113]]);
  // spacer 33.5 → walk 3, CDs 33.5, no CD range.
  r = physics.spacerFlow({ pitch: 128, cd: 32, spacers: [33.5] });
  assert.equal(r.walk, 3);
  assert.deepEqual(r.cds, [33.5, 33.5]);
  assert.equal(r.cdRange, 0);
  // Closed form 2W + 2t − P (research-modules.md) over the engine's sweep.
  for (const w of [26, 30, 35.5, 40]) for (const t of [24, 29, 33]) close(physics.spacerFlow({ pitch: 128, cd: w, spacers: [t] }).walk, Math.abs(2 * w + 2 * t - 128));
  // test_spacer_pinch_off_and_invalid_inputs: P − W = 60 ≤ 2t = 64 merges; W 0 and t −1 are invalid.
  r = physics.spacerFlow({ pitch: 128, cd: 68, spacers: [32] });
  assert.equal(r.ok, false);
  assert.equal(r.reason, "merge");
  assert.equal(r.space, 60);
  assert.equal(physics.spacerFlow({ pitch: 128, cd: 0, spacers: [32] }).reason, "cd");
  assert.equal(physics.spacerFlow({ pitch: 128, cd: 32, spacers: [-1] }).reason, "spacer");
});

test("SAQP geometry against the engine's test", () => {
  // test_saqp_exact_pitch_quartering_and_walk: (48, 16, 16) → 16/16 at 32 nm.
  let r = physics.spacerFlow({ pitch: 128, cd: 48, spacers: [16, 16] });
  assert.deepEqual(r.cds, [16, 16, 16, 16]);
  assert.deepEqual(r.spaces, [16, 16, 16, 16]);
  assert.equal(r.walk, 0);
  assert.equal(r.nominal, 32);
  // (50, 17, 15) → spaces 14/17/17/20, pitches 29/32/32/35, walk 6, CDs 15. The engine run on the page prints
  // the lines (7, 22), (39, 54), (74, 89), (106, 121).
  r = physics.spacerFlow({ pitch: 128, cd: 50, spacers: [17, 15] });
  assert.deepEqual(sorted(r.spaces), [14, 17, 17, 20]);
  assert.deepEqual(sorted(r.pitches), [29, 32, 32, 35]);
  assert.equal(r.walk, 6);
  assert.deepEqual(r.cds, [15, 15, 15, 15]);
  assert.deepEqual(r.lines, [[7, 22], [39, 54], [74, 89], [106, 121]]);
  // Closed forms of research-modules.md: spaces t₁, W − 2t₂, t₁, P − W − 2t₁ − 2t₂ (by hand for (52, 15, 17)).
  r = physics.spacerFlow({ pitch: 128, cd: 52, spacers: [15, 17] });
  assert.deepEqual(sorted(r.spaces), sorted([15, 52 - 34, 15, 128 - 52 - 30 - 34]));
  // Second step merges when W ≤ 2t₂ (the core of the first mandrel closes).
  assert.equal(physics.spacerFlow({ pitch: 128, cd: 30, spacers: [16, 15] }).reason, "merge");
});

test("walk-free recipes: ideal SADP and SAQP give equal lines and spaces at T", () => {
  for (const T of [20, 36, 64]) {
    for (const id of ["sadp", "saqp"]) {
      const r = physics.spacerFlow(physics.recipe(id, T));
      assert.equal(r.walk, 0);
      r.cds.concat(r.spaces).forEach((v) => close(v, T / 2));
      r.pitches.forEach((v) => close(v, T));
    }
  }
  // Sensitivities by hand from the closed forms: SADP walk 2·ΔW, 2·Δt; SAQP 2·ΔW, 3·Δt₁, 2·Δt₂.
  const walk = (id, T, dw, dts) => { const r = physics.recipe(id, T); return physics.spacerFlow({ pitch: r.pitch, cd: r.cd + dw, spacers: r.spacers.map((t, i) => t + dts[i]) }).walk; };
  close(walk("sadp", 36, 1, [0]), 2);
  close(walk("sadp", 36, 0, [1]), 2);
  close(walk("saqp", 36, 1, [0, 0]), 2);
  close(walk("saqp", 36, 0, [1, 0]), 3);
  close(walk("saqp", 36, 0, [0, 1]), 2);
});

test("mounts, reads out, deep-links and round-trips", () => {
  const env = mountExplorer("explore/multipatterning.js", { search: "?calc=multipatterning&tool=euv&pitch=36" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  let t = tiles(env.root);
  assert.equal(t["One exposure needs"], "k₁ 0.44");
  assert.equal(t["Fewest masks"], "LE, 2 masks");
  change(env, field(env.root, "Scanner"), "arfi");
  t = tiles(env.root);
  assert.equal(t["One exposure needs"], "k₁ 0.13");
  assert.equal(t["Fewest masks"], "SAQP, 2 masks");
  assert.equal(t["Pitch walk, drawn scheme"], "0.0 nm");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=multipatterning"); // all defaults again
  input(env, field(env.root, "Mandrel CD error"), "2");
  assert.equal(tiles(env.root)["Pitch walk, drawn scheme"], "4.0 nm"); // SAQP 2·ΔW
  assert.match(env.win.history.entries.at(-1), /dw=2/);
  // The k₁ plot's keyboard readout speaks the four lines with units.
  const probe = env.root.querySelector(".huv-plot__probe");
  input(env, probe, "0");
  assert.match(probe.getAttribute("aria-valuetext"), /^final pitch 0\.0 nm/);
  input(env, probe, "36");
  assert.match(probe.getAttribute("aria-valuetext"), /: LE k₁ 0\.13, LELE and SADP k₁ 0\.25, LE³ k₁ 0\.38, LE⁴ and SAQP k₁ 0\.50$/);
  // The scheme table highlights the winner.
  const current = env.root.querySelector("tr[aria-current='true'] th");
  assert.equal(current.textContent, "SAQP");
  // A plot label states the current numbers.
  const canvases = env.root.querySelectorAll("canvas");
  assert.match(canvases[0].getAttribute("aria-label"), /LE needs 0\.13, LELE and SADP 0\.25, LE³ 0\.38, LE⁴ and SAQP 0\.50/);
});

test("the cross-section names its rows on the y axis, per scheme", () => {
  const texts = (env) => {   // the y tick labels of the last frame: the texts drawn just before the y axis title
    const all = env.root.querySelectorAll("canvas")[1].getContext("2d").calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
    let i = all.lastIndexOf("process step");
    const out = [];
    while (i > 0 && !/^[\d−-]|position/.test(all[i - 1])) out.unshift(all[--i]);
    return out;
  };

  const env = mountExplorer("explore/multipatterning.js", { search: "?calc=multipatterning" });
  assert.deepEqual(texts(env), ["mandrel", "spacer 1", "spacer 2", "lines"]);
  change(env, field(env.root, "Spacer scheme drawn"), "sadp");
  assert.deepEqual(texts(env), ["mandrel", "spacers", "lines"]);
});

test("merge and no-reach messages are words, not NaN", () => {
  const env = mountExplorer("explore/multipatterning.js", { search: "?calc=multipatterning&pitch=12&show=sadp&dw=6" });
  const text = env.root.querySelector(".huv-calc__message").textContent;
  assert.match(text, /SADP fails at spacer step 1/);
  assert.match(text, /No scheme here reaches 12 nm/);
  assert.equal(tiles(env.root)["Pitch walk, drawn scheme"], "—");
  assert.doesNotMatch(env.root.textContent, /NaN/);
});

/* Scenario notes: every number they quote is read back from the widget. */
function scenario(id) {
  const env = mountExplorer("explore/multipatterning.js", { search: `?calc=multipatterning&scenario=${id}` });
  const rows = [...env.root.querySelectorAll(".huv-calc__table tbody tr")].map((tr) => [...tr.children].map((c) => c.textContent));
  return { env, t: tiles(env.root), rows, note: env.root.querySelector(".huv-scenario-note").textContent };
}

test("every scenario applies, shows its note and marks its button", () => {
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) {
    const { env, note } = scenario(s.id);
    assert.ok(note.startsWith(s.label + ": "), s.id);
    assert.equal(env.root.querySelector(".huv-btn--scenario[aria-current='true']").textContent, s.label);
  }
});

test("scenario notes quote what the widget shows", () => {
  let s = scenario("immersion-36");
  assert.equal(s.t["One exposure needs"], "k₁ 0.13");
  assert.equal(s.rows[1][2], "0.25"); // LELE
  assert.equal(s.rows[4][2], "0.25"); // SADP
  assert.deepEqual(s.rows.filter((r) => r[5] === "yes").map((r) => r[0]), ["LE³ (LELELE)", "LE⁴", "SAQP"]);
  assert.equal(s.t["Fewest masks"], "SAQP, 2 masks");
  s = scenario("euv-36");
  assert.equal(s.t["One exposure needs"], "k₁ 0.44");
  assert.equal(s.t["Fewest masks"], "LE, 2 masks");
  assert.equal(s.rows[5][4].split(" ")[0], "2"); // SAQP masks (on EUV here; the same 1 + 1 as on immersion)
  s = scenario("mandrel-wide");
  assert.equal(s.t["Pitch walk, drawn scheme"], "4.0 nm");
  assert.equal(s.t["Final lines, drawn scheme"], "CD 32.0 nm");
  assert.match(s.t["Pitch walk, drawn scheme"] + " " + s.env.root.textContent, /62\.0–66\.0 nm/);
  const xprobe = s.env.root.querySelectorAll(".huv-plot__probe")[1];   // cross-section readout, P 128 over 256 nm
  input(s.env, xprobe, "5");
  assert.equal(xprobe.getAttribute("aria-valuetext"), "position 12.8 nm: space after line 2, width 30.0 nm");
  input(s.env, xprobe, "12");
  assert.equal(xprobe.getAttribute("aria-valuetext"), "position 30.7 nm: final line 1 of 2, width 32.0 nm, pitch to the next line 66.0 nm");
  s = scenario("saqp-errors");
  assert.equal(s.t["Pitch walk, drawn scheme"], "6.0 nm");
  const pitches = [...s.env.root.querySelectorAll(".huv-calc__data")[1].querySelectorAll("tbody tr")].map((tr) => Number(tr.children[5].textContent));
  assert.deepEqual(sorted(pitches), [29, 32, 32, 35]);
  s = scenario("high-na-20");
  assert.equal(s.t["One exposure needs"], "k₁ 0.41");
  change(s.env, field(s.env.root, "Scanner"), "euv");
  const t = tiles(s.env.root);
  assert.equal(t["One exposure needs"], "k₁ 0.24");
  assert.match(t["Fewest masks"], /^(LELE|SADP)/);
});

test("review r3: a failed spacer flow is explained by its own reason everywhere, never as 'undefined' or a merge it is not", () => {
  // Mandrel CD 10 + (−10) − … : pitch 10 nm, SADP mandrel pitch 20, CD 5 − 10 = −5 nm, an impossible mandrel, not a merge.
  const cd = mountExplorer("explore/multipatterning.js", { search: "?calc=multipatterning&pitch=10&show=sadp&dw=-10&dt=5" });
  const text = cd.root.textContent;
  assert.doesNotMatch(text, /undefined|NaN/);
  assert.match(text, /SADP pitch walk none, mandrel CD out of range\./);                 // the announcement
  const sadpRow = [...cd.root.querySelectorAll(".huv-calc__table tbody tr")].map((tr) => [...tr.children].map((c) => c.textContent)).find((r) => r[0] === "SADP");
  assert.equal(sadpRow[6], "mandrel CD out of range");
  // A real merge keeps its own words: P 40, W 15 + 10 = 25, t₁ 5 + 5 = 10: space 15 ≤ 2 × 10.
  const merge = mountExplorer("explore/multipatterning.js", { search: "?calc=multipatterning&pitch=10&dw=10&dt=5&dt2=-5" });
  assert.match(merge.root.textContent, /SAQP pitch walk none, spacers merge\./);
  assert.doesNotMatch(merge.root.textContent, /undefined|NaN/);
});

test("review r3: the page's lower-bound example and the single-exposure overlay row", () => {
  // 44 nm on 193i, LELE prints 88 nm: k₁ = 44 × 1.35 / 193 = 0.3078 (hand), above 0.28, yet 22-to-10nm reports that pitch quadruple-patterned.
  assert.equal(physics.k1For({ pitch: 2 * 44, na: 1.35, wavelength: 193 }).toFixed(2), "0.31");
  const rows = physics.schemes(Object.assign({ k1: 0.28, pitch: 36, cuts: 1, overlay: 3, walk: { sadp: 0, saqp: 0 } }, ARFI));
  assert.deepEqual(rows.map((r) => [r.id, r.walk]), [["le", 0], ["lele", 6], ["le3", 6], ["le4", 6], ["sadp", 0], ["saqp", 0]]);
});
