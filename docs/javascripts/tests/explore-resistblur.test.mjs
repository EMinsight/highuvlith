// Tests for explore/resistblur.js. Expected values come from closed forms written out here
// (two-beam image algebra, the Gaussian transfer function), not from the functions under test; the same
// numbers are asserted by docs/figures/playground/make_resistblur_figure.py, which computes the image from
// the diffraction orders instead of a DFT of the core toy.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics, meta } = require(js("explore/resistblur.js"));
const Physics = require(js("huv-physics.js"));

const OPEN = { wavelength: 13.5, na: 0.33, sigmaOut: 0.7, sigmaIn: 0, pitch: 32, duty: 0.5, blur: 5, gamma: 5, threshold: 0.3 };
const G = (s, p) => Math.exp((-2 * Math.PI ** 2 * s * s) / (p * p));
// Two-beam algebra for the 1:1 grating: a source point passing the zeroth and one first order gives
// c0² + c1² + 2c0c1 cos(2πx/p) with c0 = ½, c1 = −1/π; f = fraction of the 41 source points that pass one.
const F = 24 / 41; // |s_j| ≥ λ/(p·NA) − 1 = 0.2784 for 12 of the 20 positive midpoints s = 1.4m/41, m = 9…20
const I0 = 0.25 + F / Math.PI ** 2;
const A1 = F / Math.PI;
const close = (got, want, tol, msg) => assert.ok(Math.abs(got - want) <= tol, `${msg}: ${got} vs ${want}`);

test("closed forms: blur factor, half-contrast pitch, lens cutoff, exponent", () => {
  close(physics.blurFactor(5, 32, 1), Math.exp(-2 * Math.PI ** 2 * 25 / 1024), 1e-15, "G_1(5, 32)");
  assert.equal(physics.blurFactor(5, 32, 1).toFixed(7), "0.6176000");
  assert.equal(physics.blurFactor(5, 112, 1).toFixed(7), "0.9614238");
  assert.equal(physics.blurFactor(30, 112, 1).toFixed(7), "0.2426251");
  assert.equal(physics.blurFactor(0, 32, 3), 1);
  close(physics.blurFactor(5, 32, 2), physics.blurFactor(5, 32, 1) ** 4, 1e-15, "G_q = G_1^(q²)");
  for (const s of [2, 5, 30]) close(physics.blurFactor(s, physics.halfContrastPitch(s), 1), 0.5, 1e-14, "G at p½ is ½");
  assert.equal(physics.halfContrastPitch(5).toFixed(5), "26.68223");
  assert.equal(physics.halfContrastPitch(30).toFixed(4), "160.0934");
  assert.equal(physics.halfContrastPitch(2).toFixed(1), "10.7"); // the ~2 nm EUV acid-generation blur of future/index.md
  assert.equal(physics.lensCutoff(OPEN).toFixed(5), (13.5 / (1.7 * 0.33)).toFixed(5));
  assert.equal(physics.lensCutoff({ wavelength: 193, na: 1.35, sigmaOut: 0.7 }).toFixed(5), "84.09586");
  // steepest slope of T against log10(dose) is γ, at the threshold, where T = ½
  for (const gamma of [0.5, 1.5, 5, 12]) {
    const p = { threshold: 0.3, gamma };
    assert.equal(physics.thickness(0.3, p), 0.5);
    const h = 1e-5, slope = -(physics.thickness(0.3 * 10 ** h, p) - physics.thickness(0.3 * 10 ** -h, p)) / (2 * h);
    close(slope, gamma, 1e-6 * gamma, "−dT/dlog10 E at the threshold");
  }
  assert.equal(physics.thickness(0, OPEN), 1);
});

test("harmonics: exact DFT of the core toy; σ_b → 0 is the aerial image; blur keeps the mean", () => {
  const h = physics.harmonics(OPEN);
  for (const x of [0, 1.234, 7.7, 16, 25.01, -3.3]) {
    close(physics.blurred(h, 0).at(x), h.model.at(x), 1e-12, `reconstruction at ${x}`);
  }
  close(h.a[0], I0, 1e-12, "mean I₀ = ¼ + f/π²");
  close(h.a[1], -2 * 0.5 * A1, 1e-12, "a₁ = 2c₀c₁f");
  for (let q = 2; q < h.a.length; q++) close(h.a[q], 0, 1e-12, `two-beam image: a_${q} = 0`);
  // mean over a period of the blurred image equals the aerial mean
  const img = physics.blurred(h, 9), n = 64;
  let sum = 0;
  for (let k = 0; k < n; k++) sum += img.at((32 * k) / n);
  close(sum / n, I0, 1e-12, "blur conserves the mean");
  // a richer image (ArF dry, 400 nm pitch, three-beam and higher) also reconstructs exactly
  const big = { wavelength: 193, na: 0.93, sigmaOut: 0.5, sigmaIn: 0, pitch: 400, duty: 0.4 };
  const hb = physics.harmonics(big);
  for (const x of [0, 13, 101, 177.7]) close(physics.blurred(hb, 0).at(x), hb.model.at(x), 1e-12, `rich image at ${x}`);
});

test("opening state against the two-beam closed form", () => {
  const r = physics.analyse(OPEN);
  const g = G(5, 32), ca = A1 / I0, cb = ca * g;
  close(r.aerial.contrast, ca, 1e-9, "aerial contrast (f/π)/(¼ + f/π²)");
  close(r.blurred.contrast, cb, 1e-9, "blurred contrast");
  assert.equal(r.aerial.contrast.toFixed(7), "0.6023981");
  assert.equal(r.blurred.contrast.toFixed(7), "0.3720411");
  close(r.blurred.nils, Math.PI * cb, 1e-6, "NILS = π·C for a 1:1 cosine");
  const cd = (32 / Math.PI) * Math.acos((I0 - 0.3) / (g * A1));
  close(r.blurred.printedCd, cd, 1e-9, "printed CD");
  assert.equal(r.blurred.printedCd.toFixed(5), "15.17503");
  close(r.aerial.printedCd, (32 / Math.PI) * Math.acos((I0 - 0.3) / A1), 1e-9, "aerial CD");
  assert.equal(r.aerial.printedCd.toFixed(1), "15.5");
  close(r.aerial.nils, Math.PI * ca, 1e-6, "aerial NILS = π·C");
  const n = (4 * 5) / Math.LN10;
  close(r.lineT, 1 / (1 + ((I0 - g * A1) / 0.3) ** n), 1e-12, "thickness at the line centre");
  close(r.spaceT, 1 / (1 + ((I0 + g * A1) / 0.3) ** n), 1e-12, "thickness at the space centre");
  assert.equal(r.lineT.toFixed(6), "0.977597");
  assert.equal(r.spaceT.toFixed(6), "0.046851");
  // dipole pin of huv-physics (k₁ 0.30, σ = 1/(4k₁)) under a 10 nm blur
  const dip = { wavelength: 193, na: 0.93, sigmaOut: 5 / 6, sigmaIn: 5 / 6, pitch: (0.6 * 193) / 0.93, duty: 0.5, blur: 10, gamma: 5, threshold: 0.3 };
  const d = physics.analyse(dip), cd0 = (2 / Math.PI) / (0.5 + 2 / Math.PI ** 2);
  close(d.aerial.contrast, cd0, 1e-6, "dipole aerial contrast");
  close(d.blurred.contrast, cd0 * G(10, dip.pitch), 1e-6, "dipole blurred contrast");
  assert.equal(d.blurred.contrast.toFixed(5), "0.79773");
});

test("threshold CD does not depend on γ; contrast against pitch follows aerial × G below λ/NA", () => {
  const cds = [0.5, 1.5, 5, 20].map((gamma) => physics.analyse(Object.assign({}, OPEN, { gamma })).blurred.printedCd);
  for (const cd of cds) close(cd, cds[0], 1e-12, "CD at half thickness");
  const low = physics.analyse(Object.assign({}, OPEN, { gamma: 1.5 }));
  assert.equal(low.lineT.toFixed(6), "0.756351");
  assert.equal(low.spaceT.toFixed(6), "0.288262");
  // below λ/NA no source point passes both first orders and no second order passes: a pure first harmonic
  const lo = 26, hi = 40;
  const c = physics.contrastCurve(OPEN, [5, 10], lo, hi, 15);
  c.pitch.forEach((p, i) => {
    close(c.curves[0][i], c.aerial[i] * G(5, p), 1e-12, `blur 5 at pitch ${p}`);
    close(c.curves[1][i], c.aerial[i] * G(10, p), 1e-12, `blur 10 at pitch ${p}`);
  });
  // below the cutoff the aerial image is flat
  const flat = physics.contrastCurve(OPEN, [5], 15, 23, 5);
  flat.aerial.forEach((v) => close(v, 0, 1e-12, "no first order below the cutoff"));
  // the curves treat the source as continuous: s ≥ λ/(p·NA) − 1 = 0.2784 of σ 0.7 passes a first order, not 24 of 41 points
  const f = (0.7 - (13.5 / (32 * 0.33) - 1)) / 0.7;
  close(physics.contrastCurve(OPEN, [5], 32, 33, 2).aerial[0], (f / Math.PI) / (0.25 + f / Math.PI ** 2), 1e-9, "continuous source at 32 nm");
  // the 112 nm ArF-water grating passes the same 24 of 41 source points: the same aerial contrast
  const arfi = physics.analyse(Object.assign({}, OPEN, { wavelength: 193, na: 1.35, pitch: 112 }));
  close(arfi.aerial.contrast, A1 / I0, 1e-9, "193i at 112 nm");
  // the core's own pin agrees with the harmonic route
  const m = Physics.aerialModel({ wavelength: 13.5, na: 0.33, pitch: 32, cd: 16, sigmaOut: 0.7 });
  close(Physics.imageMetrics(m, { pitch: 32, cd: 16 }).contrast, physics.analyse(OPEN).aerial.contrast, 1e-15, "core contrast");
});

test("mounts, reads out, links, keeps k₁ across presets", () => {
  const env = mountExplorer("explore/resistblur.js", { search: "?calc=resistblur&blur=0" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  let t = tiles(env.root);
  assert.equal(t["Contrast, aerial → after blur"], "0.602 → 0.602");
  input(env, field(env.root, "Blur"), "5");
  t = tiles(env.root);
  assert.equal(t["Contrast, aerial → after blur"], "0.602 → 0.372");
  assert.equal(t["NILS at the line edge"], "1.89 → 1.17");
  assert.equal(t["Printed CD (half thickness)"], "15.2 nm");
  assert.equal(t["Blur halves contrast at"], "26.7 nm pitch");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=resistblur"); // defaults are not written
  input(env, field(env.root, "Resist contrast"), "8");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=resistblur&gamma=8");
  // the preset select keeps k₁: 32 nm at 13.5/0.33 becomes 32·(193/1.35)/(13.5/0.33) = 111.8 → 112 nm
  change(env, field(env.root, "Wavelength and NA"), "arfi");
  assert.equal(field(env.root, "Pitch").value, "112");
  assert.equal(tiles(env.root)["Contrast, aerial → after blur"].slice(0, 5), "0.602");
  assert.match(env.win.history.entries.at(-1), /preset=arfi&pitch=112&gamma=8$/);
  const probe = env.root.querySelector(".huv-plot__probe");
  input(env, probe, "0");
  assert.match(probe.getAttribute("aria-valuetext"), /^x −112\.0 nm: aerial image 0\.\d{3}, after blur 0\.\d{3}, resist left \d+ %$/);
  // a deep link round trip
  const env2 = mountExplorer("explore/resistblur.js", { search: "?calc=resistblur&preset=arfi&pitch=112&gamma=8" });
  assert.deepEqual(tiles(env2.root), tiles(env.root));
});

test("warnings: below the lens cutoff, and a blur that stops the line printing", () => {
  const msg = (search) => mountExplorer("explore/resistblur.js", { search }).root.querySelector(".huv-calc__message").textContent;
  assert.match(msg("?calc=resistblur&pitch=20"), /Below the lens cutoff .* 24\.1 nm no first order passes/);
  assert.match(msg("?calc=resistblur&blur=30"), /line does not print/);
  assert.match(msg("?calc=resistblur&threshold=0.5"), /space does not open/);
});

function scenario(id) {
  const env = mountExplorer("explore/resistblur.js", { search: `?calc=resistblur&scenario=${id}` });
  return { env, t: tiles(env.root), note: env.root.querySelector(".huv-scenario-note").textContent };
}

test("every scenario applies and its note is true of what the widget shows", () => {
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) assert.match(scenario(s.id).note, new RegExp("^" + s.label + ": "));
  const open = tiles(mountExplorer("explore/resistblur.js", {}).root);

  // no-blur: both contrast numbers agree
  assert.equal(scenario("no-blur").t["Contrast, aerial → after blur"], "0.602 → 0.602");

  // immersion: same aerial contrast as the EUV opening state; keeps 96 % instead of 62 %
  const imm = scenario("immersion").t;
  assert.equal(imm["Contrast, aerial → after blur"].slice(0, 5), open["Contrast, aerial → after blur"].slice(0, 5));
  assert.equal(physics.blurFactor(5, 112, 1).toFixed(2), "0.96");
  assert.equal(physics.blurFactor(5, 32, 1).toFixed(2), "0.62");
  assert.match(scenario("immersion").note, /96 % .* 62 %/);

  // low-gamma: thinned line, uncleared space, same printed CD
  const low = scenario("low-gamma").t;
  assert.equal(low["Printed CD (half thickness)"], open["Printed CD (half thickness)"]);
  assert.equal(low["Developed edge, 10–90 %"], "not reached");

  // long-bake: 24 %, halves at 160 nm, cutoff 84 nm, resist limits
  const lb = scenario("long-bake");
  assert.match(lb.note, /24 % .* 160 nm .* 84 nm/);
  assert.equal(physics.blurFactor(30, 112, 1).toFixed(2), "0.24");
  assert.equal(lb.t["Blur halves contrast at"], "160.1 nm pitch");
});

test("tile notes quote the numbers the scenario notes use", () => {
  const note = (id) => scenario(id).env.root.querySelector(".huv-tiles").textContent;
  assert.match(note("immersion"), /first harmonic × 0\.961/);
  assert.match(note("long-bake"), /first harmonic × 0\.243/);
  assert.match(note("long-bake"), /lens cutoff 84\.1 nm: the blur bites first/);
  assert.match(note("low-gamma"), /line keeps 76 %, space keeps 29 %/);
});

test("a continuous source is the limit of many points, runs without steps, and lies within 0.03 of the 41-point readouts", () => {
  const at = (h, x) => physics.blurred(h, 0).at(x);
  const optics = [[13.5, 0.33], [193, 1.35], [248, 0.8]], sources = [[0.7, 0], [0.3, 0], [1, 0], [0.9, 0.6]];
  for (const [wavelength, na] of optics) for (const [sigmaOut, sigmaIn] of sources) for (const duty of [0.3, 0.5, 0.7]) for (const k1 of [0.3, 0.45, 0.8, 1.7]) {
    const pitch = (2 * k1 * wavelength) / na, p = { wavelength, na, sigmaOut, sigmaIn, pitch, duty };
    const h = physics.continuousHarmonics(p);
    const many = Physics.aerialModel({ wavelength, na, sigmaOut, sigmaIn, pitch, cd: duty * pitch, sourceCount: 4001 });
    for (const x of [0, 0.13, 0.25, 0.5]) close(at(h, x * pitch), many.at(x * pitch), 2e-4, `λ ${wavelength}, σ ${sigmaOut}/${sigmaIn}, w/p ${duty}, k₁ ${k1}, x/p ${x}`);
    close(physics.contrastOf(physics.blurred(h, 0), pitch), physics.contrastOf(physics.blurred(physics.harmonics(p), 0), pitch), 0.03, `41 points at k₁ ${k1}`);
  }
  // a source without width, one point or two poles, has nothing to integrate: the same harmonics as ever
  for (const s of [0, 0.8]) {
    const p = Object.assign({}, OPEN, { sigmaOut: s, sigmaIn: s });
    assert.deepEqual(physics.continuousHarmonics(p).a, physics.harmonics(p).a);
  }
  const c = physics.contrastCurve(OPEN, [5, 10], 14.4, 96, 121);
  for (const y of [c.aerial, ...c.curves]) {
    let turns = 0, was = 0;
    for (let i = 2; i < y.length; i++) { const d = y[i] - 2 * y[i - 1] + y[i - 2], now = Math.abs(d) > 0.002 ? Math.sign(d) : 0; if (now && was && now !== was) turns++; was = now || was; }
    assert.ok(turns <= 4, `the curve changes its bend ${turns} times`);
  }
});
