// Tests for explore/thinfilm.js (standing waves and swing curves). Every expected value below comes from somewhere
// other than the function under test: the engine (FilmStackConfig, run in this session and recorded on the pages),
// Fresnel and the quarter-wave condition by hand, the Airy formula re-derived here, conservation of energy, or the
// independent Python implementation in docs/figures/playground/make_thinfilm_figure.py (which asserts the same pins).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics: P, meta } = require(js("explore/thinfilm.js"));

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ""} ${a} vs ${b} (tol ${tol})`);
const F2 = { lambda: 157.63, d: 150, barc: 0, rn: 1.65, rk: 0.015, bn: 1.5, bk: 0.25, sn: 0.8842, sk: 2.1042 };
const withP = (o) => Object.assign({}, F2, o);
const stack = (lambda, layers, sub, n0) => ({ lambda, n0: n0 === undefined ? 1 : n0, layers, sub });

// Complex helpers for the independent Airy formula.
const C = (re, im = 0) => ({ re, im });
const cadd = (a, b) => C(a.re + b.re, a.im + b.im);
const cmul = (a, b) => C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const cdiv = (a, b) => { const q = b.re * b.re + b.im * b.im; return C((a.re * b.re + a.im * b.im) / q, (a.im * b.re - a.re * b.im) / q); };
const csub = (a, b) => C(a.re - b.re, a.im - b.im);
const fresnel = (n1, n2) => cdiv(csub(n1, n2), cadd(n1, n2));

test("engine pins: the default stack and the ARC stack of docs/processes/thin-film.md", () => {
  // FilmStackConfig() (150 nm, 1.65 + 0.015i on Si 0.88 + 2.10i): 0.258433 at 157 nm (test_default_stack_reflectance_regression),
  // 0.274712 at 157.63 nm (FilmStackConfig().reflectance(157.63), run 2026-12-25); + 60 nm ARC 1.8 + 0.3i: 0.0423 (the page's example).
  close(P.solve(stack(157, [[150, 1.65, 0.015]], [0.88, 2.1])).R, 0.258433, 5e-7, "default at 157");
  close(P.solve(stack(157.63, [[150, 1.65, 0.015]], [0.88, 2.1])).R, 0.274712, 5e-7, "default at 157.63");
  assert.equal(P.solve(stack(157.63, [[150, 1.65, 0.015], [60, 1.8, 0.3]], [0.88, 2.1])).R.toFixed(4), "0.0423");
  // The explorer's opening state with the database Si (0.8842 + 2.1042i): engine 0.2748 (recorded in the page's verify block).
  assert.equal(P.reflectance(F2).toFixed(4), "0.2748");
});

test("hand pins: Fresnel, quarter-wave null, R + T = 1, Beer–Lambert", () => {
  close(P.solve(stack(193, [], [1.5, 0])).R, 0.04, 1e-15, "((1 − 1.5)/(1 + 1.5))²");
  // A lossless quarter-wave layer of index √(n0 n_s) on n_s = 2.25 reflects nothing.
  close(P.solve(stack(200, [[200 / (4 * 1.5), 1.5, 0]], [2.25, 0])).R, 0, 1e-15, "quarter wave");
  // Energy conservation in a lossless three-layer stack.
  const s = P.solve(stack(248, [[73, 1.46, 0], [41, 2.1, 0], [120, 1.7, 0]], [3.2, 0]));
  close(s.R + s.T, 1, 1e-12, "R + T");
  // Index-matched substrate: no reflection from below, |E|² = |t01|² e^{−αz}, dose factor 1, estimate 0.
  const m = withP({ sn: 1.65, sk: 0.015 });
  const t01 = 4 / ((1 + 1.65) ** 2 + 0.015 ** 2), alpha = (4 * Math.PI * 0.015) / 157.63;
  const z = 97.3;
  close(Math.hypot(...P.field(P.stackOf(m), z).U) ** 2, t01 * Math.exp(-alpha * z), 1e-12, "Beer–Lambert");
  close(P.doseFactor(m), 1, 1e-12, "dose factor");
  close(P.handSwing(m), 0, 1e-15, "estimate");
});

test("the Airy formula for an absorbing film on silicon gives the same complex r", () => {
  // r = (r01 + r12 e^{2iδ}) / (1 + r01 r12 e^{2iδ}), δ = 2π N d / λ (physics convention, N = n + ik).
  for (const [lam, d, n, k] of [[157.63, 150, 1.65, 0.015], [157, 50, 1.65, 0.3], [248, 333, 1.75, 0.05]]) {
    const N = C(n, k), r01 = fresnel(C(1), N), r12 = fresnel(N, C(0.8842, 2.1042));
    const ph = (4 * Math.PI * d) / lam, e = C(Math.exp(-ph * k) * Math.cos(ph * n), Math.exp(-ph * k) * Math.sin(ph * n));
    const r = cdiv(cadd(r01, cmul(r12, e)), cadd(C(1), cmul(cmul(r01, r12), e)));
    const got = P.solve(stack(lam, [[d, n, k]], [0.8842, 2.1042])).r;
    close(got[0], r.re, 1e-12, "Re r");
    close(got[1], r.im, 1e-12, "Im r");
  }
  // The page's behaviour-change example: 50 nm of 1.65 + 0.3i on Si (0.88 + 2.10i) at 157 nm reflects 0.135.
  assert.equal(P.solve(stack(157, [[50, 1.65, 0.3]], [0.88, 2.1])).R.toFixed(3), "0.135");
});

test("swing period λ/2n: spacing of the reflectance minima (lossless resist) and of the |E|² minima", () => {
  const p = withP({ rk: 0 });
  const mins = [];
  let prev2 = null, prev = null;
  for (let i = 0; i <= 40000; i++) {
    const d = 100 + i * 0.005, R = P.reflectance(withP({ rk: 0, d }));
    if (prev !== null && prev2 !== null && prev < prev2 && prev <= R) mins.push(d - 0.005);
    prev2 = prev; prev = R;
  }
  assert.ok(mins.length >= 3);
  for (let i = 1; i < mins.length; i++) close(mins[i] - mins[i - 1], 157.63 / (2 * 1.65), 0.011, "R minima spacing");
  const prof = P.profile(withP({ rk: 0, d: 400 }), 8001), zm = [];
  for (let i = 1; i < 8000; i++) if (prof.e2[i] < prof.e2[i - 1] && prof.e2[i] <= prof.e2[i + 1]) zm.push(prof.z[i]);
  for (let i = 1; i < zm.length; i++) close(zm[i] - zm[i - 1], P.period(p), 0.06, "|E|² minima spacing");
});

test("absorbed fraction: flux difference = closed-form integral = Simpson sum of the profile", () => {
  for (const o of [{}, { barc: 86.9 }, { rk: 0.1 }, { d: 333, barc: 40 }]) {
    const p = withP(o), A = P.absorbed(p);
    close(P.absorbedFlux(p), A, 1e-12, "flux vs integral " + JSON.stringify(o));
    const n = 2000, h = p.d / n;
    let sum = 0;
    const st = P.stackOf(p);
    for (let i = 0; i <= n; i++) sum += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * Math.hypot(...P.field(st, i * h).U) ** 2;
    close(((4 * Math.PI * p.rk) / p.lambda) * p.rn * (sum * h) / 3, A, 1e-9, "Simpson");
  }
});

test("BARC minima: the lossless quarter-wave case is found at λ/4n with R = 0", () => {
  const nb = Math.sqrt(1.5 * 2.4);
  const m = P.barcMinima({ lambda: 200, d: 100, barc: 0, rn: 1.5, rk: 0, bn: nb, bk: 0, sn: 2.4, sk: 0 }, 200);
  close(m.first.d, 200 / (4 * nb), 1e-5, "first minimum");
  close(m.first.R, 0, 1e-12, "null");
  close(m.all[1].d, (3 * 200) / (4 * nb), 1e-5, "second minimum at 3λ/4n");
});

test("explorer pins (the Python figure script, written from the Airy recursion, asserts the same values)", () => {
  const sw = P.swing(F2), m = P.barcMinima(F2, 200);
  assert.equal(P.absorbed(F2).toFixed(4), "0.2445");
  assert.equal(P.absorbedRef(F2).toFixed(4), "0.1543");
  assert.equal(sw.ratio.toFixed(4), "0.5353");
  assert.equal(sw.rMin.toFixed(4), "0.1309");
  assert.equal(sw.rMax.toFixed(4), "0.5156");
  assert.equal(P.handSwing(F2).toFixed(4), "0.5421");
  assert.equal(m.first.d.toFixed(1), "37.0");
  assert.equal(m.first.R.toFixed(4), "0.0387");
  assert.equal(m.deepest.d.toFixed(1), "86.9");
  assert.equal(m.deepest.R.toExponential(2), "2.27e-4");
  const prof = P.profile(F2, 1501);
  assert.equal(Math.min(...prof.e2).toFixed(4), "0.0726");
  assert.equal(Math.max(...prof.e2).toFixed(4), "1.5720");
  const b = withP({ barc: 86.9 });
  assert.equal(P.reflectance(b).toFixed(4), "0.0661");
  assert.equal(P.swing(b).ratio.toFixed(4), "0.0126");
  // The small-reflection estimate tracks the exact dose swing (it is an expansion, so only roughly).
  close(P.handSwing(F2) / sw.ratio, 1, 0.02, "estimate vs exact, bare");
  close(P.handSwing(b) / P.swing(b).ratio, 1, 0.03, "estimate vs exact, BARC");
});

test("mounts, reads out, links, round-trips a deep link", () => {
  const env = mountExplorer("explore/thinfilm.js");
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  const t = tiles(env.root);
  assert.equal(t["Reflectance R"], "27.5 %");
  assert.equal(t["Absorbed in the resist"], "24.4 %");
  assert.equal(t["Swing period λ/2n"], "47.8 nm");
  assert.equal(t["Dose swing"], "53.5 %");
  assert.equal(t["Reflectance at the resist bottom"], "45.4 %");
  assert.equal(t["First BARC minimum"], "37.0 nm");
  assert.equal(env.root.querySelectorAll("canvas").length, 3);
  assert.equal(env.root.querySelectorAll("details.huv-calc__data").length, 3);
  input(env, field(env.root, "BARC thickness"), "86.9");
  assert.equal(tiles(env.root)["Dose swing"], "1.26 %");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=thinfilm&preset=f2&barc=86.9");
  input(env, field(env.root, "Resist k"), "0.05");
  assert.equal(field(env.root, "Optical constants").value, "custom");
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /^Custom constants/);
  const url = env.win.history.entries.at(-1);
  assert.match(url, /preset=custom/);
  assert.match(url, /rk=0\.05/);
  assert.match(url, /lambda=157\.63/); // a custom stack always writes its wavelength and constants
  // Round trip: the written link restores the same readouts.
  const env2 = mountExplorer("explore/thinfilm.js", { search: url.slice(url.indexOf("?")) });
  assert.deepEqual(tiles(env2.root), tiles(env.root));
  // The plot's keyboard readout speaks units.
  const probe = env.root.querySelector(".huv-plot__probe");
  input(env, probe, "0");
  assert.match(probe.getAttribute("aria-valuetext"), /^depth 0\.0 nm, resist/);
  // A preset deep link applies the illustrative constants and says so.
  const env3 = mountExplorer("explore/thinfilm.js", { search: "?calc=thinfilm&preset=krf&d=200" });
  assert.equal(tiles(env3.root)["Swing period λ/2n"], "70.9 nm");
  assert.match(env3.root.querySelector(".huv-calc__message").textContent, /^Illustrative constants/);
  change(env3, field(env3.root, "Optical constants"), "f2");
  assert.equal(tiles(env3.root)["Swing period λ/2n"], "47.8 nm");
  assert.equal(env3.root.querySelector(".huv-calc__message").hidden, true);
});

function scenario(id) {
  const env = mountExplorer("explore/thinfilm.js", { search: `?calc=thinfilm&scenario=${id}` });
  return { env, t: tiles(env.root), note: env.root.querySelector(".huv-scenario-note") };
}

test("every scenario applies, shows its note and marks its button", () => {
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) {
    const { env, note } = scenario(s.id);
    assert.equal(note.hidden, false);
    assert.ok(note.textContent.startsWith(s.label + ": ") && note.textContent.endsWith(s.note));
    assert.equal(env.root.querySelector(".huv-btn[aria-current='true']").textContent, s.label);
  }
  const env = mountExplorer("explore/thinfilm.js");
  click(env, env.root.querySelector(".huv-btn--scenario"));
  assert.equal(tiles(env.root)["Dose swing"], "1.26 %");
});

test("scenario notes quote the widget: BARC 86.9 nm, 53.5 % -> 1.26 %; KrF 70.9 nm, 53.2 % vs 45.4 %, 70.8 %; ArF 56.8 nm, 81.4 nm, < 0.1 %", () => {
  assert.equal(tiles(mountExplorer("explore/thinfilm.js").root)["Dose swing"], "53.5 %");
  const b = scenario("barc").t;
  assert.equal(b["Dose swing"], "1.26 %");
  assert.match(b["First BARC minimum"], /37\.0 nm/);
  assert.equal(P.barcMinima(F2, 200).deepest.d.toFixed(1), "86.9");
  const k = scenario("krf").t;
  assert.equal(k["Swing period λ/2n"], "70.9 nm");
  assert.equal(k["Reflectance at the resist bottom"], "53.2 %");
  assert.equal(tiles(mountExplorer("explore/thinfilm.js").root)["Reflectance at the resist bottom"], "45.4 %");
  assert.equal(k["Dose swing"], "70.8 %");
  const a = scenario("arf");
  assert.equal(a.t["Swing period λ/2n"], "56.8 nm");
  const arf = Object.assign({}, F2, P.PRESETS[2]);
  assert.equal(P.barcMinima(arf, 200).deepest.d.toFixed(1), "81.4");
  assert.match(a.env.root.querySelector(".huv-tiles").textContent, /deepest 81\.4 nm/);
  input(a.env, field(a.env.root, "BARC thickness"), "81.4");
  const s = parseFloat(tiles(a.env.root)["Dose swing"]);
  assert.ok(s < 0.1, `ArF swing with its BARC ${s} %`);
  // Absorbing resist: mean intensity falls with depth, the ripple keeps its size, so the minima dig deepest at the bottom.
  const ab = Object.assign({}, F2, { rk: 0.1 }), prof = P.profile(ab, 401);
  const top = prof.e2.slice(0, 60), bot = prof.e2.slice(341, 401);
  const ratio = (v) => Math.max(...v) / Math.min(...v);
  assert.ok(ratio(bot) > ratio(top), "minima deepest near the substrate");
  // The ripple 2|f||b| (downward times upward wave amplitude) is the same at every depth.
  const fb = (z) => {
    const { U, V } = P.field(P.stackOf(ab), z), N = C(ab.rn, ab.rk);
    const v = cdiv(C(V[0], V[1]), N), f = cadd(C(U[0], U[1]), v), b = csub(C(U[0], U[1]), v);
    return Math.hypot(f.re, f.im) * Math.hypot(b.re, b.im) / 4;
  };
  for (const z of [37, 90, 149]) close(fb(z) / fb(0), 1, 1e-9, "the ripple keeps its size at " + z + " nm");
  assert.ok(Math.max(...bot) < Math.max(...top), "intensity falls with depth");
  const sw1 = P.swing(Object.assign({}, ab, { d: 100 })), sw2 = P.swing(Object.assign({}, ab, { d: 400 }));
  assert.ok(sw2.rMax - sw2.rMin < (sw1.rMax - sw1.rMin) / 3, "swing flattens with thickness");
  assert.equal(scenario("absorbing").env.root.querySelector(".huv-calc__message").hidden, false);
});

test("the page's Verify table: what the widget shows for each setting", () => {
  const show = (search) => { const env = mountExplorer("explore/thinfilm.js", { search }); return { t: tiles(env.root), notes: env.root.querySelectorAll(".huv-tile__note").map((n) => n.textContent) }; };
  // Substrate index = resist index: only the top surface reflects, |(1 − N)/(1 + N)|² by hand.
  const m = show("?calc=thinfilm&preset=custom&sn=1.65&sk=0.015");
  const top = (0.65 ** 2 + 0.015 ** 2) / (2.65 ** 2 + 0.015 ** 2);
  assert.equal(m.t["Reflectance R"], (100 * top).toFixed(2) + " %");
  assert.equal(m.t["Reflectance R"], "6.02 %");
  assert.equal(m.t["Dose swing"], "0 %");
  assert.equal(m.t["Reflectance at the resist bottom"], "0 %");
  // The ARC stack of docs/processes/thin-film.md (engine 0.0423) and its Airy example (0.135 at 157 nm).
  assert.equal(show("?calc=thinfilm&preset=custom&barc=60&bn=1.8&bk=0.3&sn=0.88&sk=2.1").t["Reflectance R"], "4.23 %");
  assert.equal(show("?calc=thinfilm&preset=custom&lambda=157&d=50&rk=0.3&sn=0.88&sk=2.1").t["Reflectance R"], "13.5 %");
  // Lossless quarter-wave BARC: n_B = 1.90 ≈ √(1.5 · 2.4); first minimum at λ/4n_B, R = ((1.5·2.4 − 1.9²)/(1.5·2.4 + 1.9²))².
  const q = show("?calc=thinfilm&preset=custom&rn=1.5&rk=0&bn=1.9&bk=0&sn=2.4&sk=0");
  assert.equal(q.t["First BARC minimum"], (157.63 / (4 * 1.9)).toFixed(1) + " nm");
  assert.equal(q.t["First BARC minimum"], "20.7 nm");
  const rq = ((3.6 - 3.61) / (3.6 + 3.61)) ** 2;
  assert.equal(q.notes[5], (100 * rq).toPrecision(3) + " % into the resist");
  assert.equal(q.notes[5], "0.000192 % into the resist");
  // Opening state: exact dose swing 53.5 %, small-reflection estimate 54.2 %; lossless resist: both 64.9 %.
  const o = show("");
  assert.equal(o.t["Dose swing"], "53.5 %");
  assert.equal(o.notes[3], "max to min over one period; small-reflection estimate 54.2 %");
  const l = show("?calc=thinfilm&preset=custom&rk=0");
  assert.equal(l.t["Dose swing"], "64.9 %");
  assert.equal(l.notes[3], "max to min over one period; small-reflection estimate 64.9 %");
  assert.equal(o.notes[1], "15.4 % if nothing came back from below");
  assert.equal(o.t["Absorbed in the resist"], "24.4 %");
});

test("toy vs engine (the page's verify block, run with FilmStackConfig on 2026-12-25)", () => {
  const e2 = (p, zs) => zs.map((z) => (Math.hypot(...P.field(P.stackOf(p), z).U) ** 2).toFixed(4)).join(" / ");
  assert.equal(P.reflectance(F2).toFixed(4), "0.2748");
  assert.equal(e2(F2, [0, 75, 150]), "1.2333 / 0.7518 / 0.5437");
  const b = withP({ barc: 86.9 });
  assert.equal(P.reflectance(b).toFixed(4), "0.0661");
  assert.equal(e2(b, [0, 75, 150]), "0.5519 / 0.5302 / 0.4647");
  const rb = (p) => { const r = P.bottom(p); return (r[0] ** 2 + r[1] ** 2).toExponential(2); };
  assert.equal(rb(withP({ barc: 86.9, rk: 0 })), "1.39e-4"); // engine: real superstrate 1.65 -> 1.39e-04
  assert.equal(rb(b), "2.28e-4"); // the toy keeps the resist's k = 0.015 in the incidence medium
});

// Review r2 (2026-12-25). Expected values from a route the builder did not use: FilmStackConfig run with the presets'
// own constants at 248 and 193 nm, its intensity_profile integrated over depth (trapezoid, 4001 points) for the dose
// swing, and the Airy reflection into the resist on a 0.005 nm BARC grid.
test("review r2: illustrative presets against the engine, and the ArF BARC null is a coincidence", () => {
  const krf = withP(P.PRESETS[1]), arf = withP(P.PRESETS[2]);
  close(P.reflectance(krf), 0.5272, 5e-5, "KrF R, engine 0.5272");
  close(P.reflectance(arf), 0.4866, 5e-5, "ArF R, engine 0.4866");
  close(P.reflectance(Object.assign({}, arf, { barc: 81.4 })), 0.0670, 5e-5, "ArF R over 81.4 nm BARC, engine 0.0670");
  close(P.barcMinima(arf, 200).deepest.R, 2.8e-7, 0.05e-7, "ArF null, Airy 2.8e-7");
  // A BARC k 0.05 lower: the deepest minimum moves to 134.0 nm and returns 0.142 %, with a 3.41 % dose swing there.
  const off = Object.assign({}, arf, { bk: 0.3 }), deep = P.barcMinima(off, 200).deepest;
  close(deep.d, 134.045, 0.01, "deepest minimum, Airy 134.045 nm");
  close(deep.R, 0.001418, 5e-6, "deepest minimum, Airy 0.001418");
  close(P.swing(Object.assign({}, off, { barc: 134.0 })).ratio, 0.0341, 5e-4, "dose swing, engine profiles 0.0341");
  // ... and the widget says so, as the scenario note and the preset's message claim.
  const env = mountExplorer("explore/thinfilm.js", { search: "?calc=thinfilm&scenario=arf" });
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /by coincidence: with its k at 0\.30 instead of 0\.35, the best thickness up to 200 nm still sends 0\.142 % back/);
  assert.match(env.root.querySelector(".huv-scenario-note").textContent, /0\.142 % \(at 134\.0 nm\), where the dose swing is 3\.41 %/);
  input(env, field(env.root, "BARC k"), "0.3");
  assert.match(env.root.querySelector(".huv-tiles").textContent, /deepest 134\.0 nm at 0\.142 %/);
  input(env, field(env.root, "BARC thickness"), "134");
  assert.equal(tiles(env.root)["Dose swing"], "3.41 %");
  const k = mountExplorer("explore/thinfilm.js", { search: "?calc=thinfilm&preset=krf" });
  assert.doesNotMatch(k.root.querySelector(".huv-calc__message").textContent, /coincidence/);
});

test("review r2: the dose swing S is also the swing of a dose to clear inversely proportional to g", () => {
  // Dose needed ∝ 1/g: (1/g_min − 1/g_max) / ((1/g_min + 1/g_max)/2) = 2(g_max − g_min)/(g_max + g_min) = S.
  for (const p of [F2, withP({ rk: 0.1 }), withP(P.PRESETS[1]), withP({ barc: 37 })]) {
    const sw = P.swing(p), dose = (1 / sw.gMin - 1 / sw.gMax) / ((1 / sw.gMin + 1 / sw.gMax) / 2);
    close(dose, sw.ratio, 1e-12);
  }
});
