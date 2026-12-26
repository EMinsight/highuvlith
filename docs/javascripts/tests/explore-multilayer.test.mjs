// Tests for explore/multilayer.js (EUV multilayer mirrors). Where each expected value comes from:
//  * ENGINE: printed by highuvlith 0.2.0 (MultilayerMirror.mo_si, tune_multilayer_period, xray_optical_constants) in the
//    verify-example blocks of docs/playground/euv-mirrors.md, which docs_gates.sh --examples re-runs (R pins to 1e-4,
//    the page's "fourth decimal");
//  * HAND: Fresnel reflectance of one interface worked by hand from the tabulated n (notes/e4.md shows the arithmetic);
//  * the engine's own acceptance criteria (crates/highuvlith-core/src/materials/multilayer.rs tests) for the
//    refraction-corrected Bragg law and saturation.
// make_multilayer_figure.py re-implements the physics with transfer matrices and asserts the same pins.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics: P, meta } = require(js("explore/multilayer.js"));
const BASE = { bilayers: 40, period: 6.9, gamma: 0.4, sigma: 0, angle: 0, pol: "u", mirrors: 11 };
const at = (over) => Object.assign({}, BASE, over);
const near = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what}: ${got} vs ${want} ± ${tol}`);

const ENGINE = {
  rows: { // lambda: [Mo delta, Mo beta, Si delta, Si beta, SiO2 delta, SiO2 beta]
    12.5: [0.0614981, 0.0050698, -0.0101004, 0.0018124, 0.0145151, 0.0088565],
    13.0: [0.0685564, 0.0055518, -0.0023889, 0.0017994, 0.0191550, 0.0097823],
    13.5: [0.0762003, 0.0064350, 0.0009994, 0.0018265, 0.0219689, 0.0107736],
    14.0: [0.0843894, 0.0075860, 0.0035450, 0.0018844, 0.0244520, 0.0118437],
    14.5: [0.0934803, 0.0090086, 0.0057430, 0.0019517, 0.0268132, 0.0129850]
  },
  peak40: 0.73, lambda40: 13.4796, fwhm40: 0.6287, n10: 0.3088, n60: 0.7389, n100: 0.7396,
  s: { 5: 0.7215, 10: 0.5315, 15: 0.1582, 20: 0.0418 }, p: { 5: 0.7148, 10: 0.4405, 15: 0.1022, 20: 0.0146 },
  rough03: 0.7192, rough05: 0.6991, tilt15: 13.0335, d15: 7.1786, train11: 0.0314, band11: 0.026,
  band15: 0.0203  // re-tuned to 7.178 nm at 15°, 11 mirrors, (Rs^11 + Rp^11)/2 over the 2 % band
};
// HAND: lambda_B = 2 d sqrt(1 - 2 delta_bar), delta_bar = 0.4 delta_Mo + 0.6 delta_Si interpolated at lambda_B
// between the 13.35 and 13.40 nm rows: delta_bar = 0.029917, lambda_B = 13.3808 nm (notes/e4.md).
const HAND_BRAGG = 13.3808;

test("optical constants: the embedded table is the engine's CXRO export (rows printed on the page)", () => {
  assert.equal(P.TABLE.rows.length, 41);
  for (const [lam, row] of Object.entries(ENGINE.rows)) {
    const i = Math.round((Number(lam) - P.TABLE.start) / P.TABLE.step);
    assert.deepEqual(P.TABLE.rows[i], row, `row ${lam} nm`);
  }
  const c = P.constants(13.5);
  near(1 - c.mo[0], 0.0762003, 1e-12, "Mo delta at a node");
  near(P.constants(13.525).mo[0], 1 - (0.0762003 + 0.0769640) / 2, 1e-12, "linear between rows");
  assert.equal(P.constants(12.4), null);
  assert.equal(P.constants(14.6), null);
});

test("one interface reflects almost nothing: Fresnel by hand", () => {
  // HAND: |(1 - n)/(1 + n)|^2 with n = 1 - 0.0219689 + 0.0107736 i (SiO2 at 13.5 nm) = 1.5301e-4;
  // Mo/Si: |(n_Si - n_Mo)/(n_Si + n_Mo)|^2 = 1.5353e-3; vacuum/Mo 1.5801e-3.
  const c = P.constants(13.5);
  near(P.model(BASE).bare, 1.5301e-4, 2e-8, "bare SiO2 substrate (N = 0) from the recursion");
  near(P.fresnel([1, 0], c.sub), 1.5301e-4, 2e-8, "fresnel(vacuum, SiO2)");
  near(P.fresnel(c.si, c.mo), 1.5353e-3, 2e-7, "fresnel(Si, Mo)");
  near(P.fresnel([1, 0], c.mo), 1.5801e-3, 2e-7, "fresnel(vacuum, Mo)");
});

test("40 x 6.9 nm, gamma 0.4: peak, bandwidth and the train against the engine", () => {
  const m = P.model(BASE);
  near(m.peak.r, ENGINE.peak40, 1e-4, "peak R");
  near(m.peak.lambda, ENGINE.lambda40, 0.005, "peak wavelength (nm)");
  near(m.fwhm.width, ENGINE.fwhm40, 0.002, "FWHM (nm)");
  near(m.trainPeak, ENGINE.train11, 1e-4, "R^11 at the peak");
  near(m.bandTrain, ENGINE.band11, 1e-4, "R^11 averaged over the 2 % band");
  assert.equal(m.fwhm.width.toFixed(2), "0.63");
  near(P.reflectance(at({ pol: "s" }), 13.5), P.reflectance(at({ pol: "p" }), 13.5), 1e-12, "s = p at normal incidence");
});

test("saturation with the number of bilayers, against the engine", () => {
  const m = P.model(BASE);
  near(m.vsN.peak[9], ENGINE.n10, 1e-4, "N = 10");
  near(m.vsN.peak[59], ENGINE.n60, 1e-4, "N = 60");
  near(m.vsN.peak[99], ENGINE.n100, 1e-4, "N = 100");
  near(m.vsN.peak[39], P.model(at({ bilayers: 40 })).peak.r, 1e-12, "the all-N pass equals a run at N");
  for (let n = 1; n < 100; n++) assert.ok(m.vsN.peak[n] > m.vsN.peak[n - 1], `rises at N = ${n + 1}`);
  assert.ok(m.vsN.peak[99] - m.vsN.peak[59] < 5e-3, "saturated (the engine's own criterion, 5e-3)");
});

test("angle, polarization and roughness against the engine", () => {
  for (const deg of [5, 10, 15, 20]) {
    near(P.reflectance(at({ angle: deg, pol: "s" }), 13.5), ENGINE.s[deg], 1e-4, `s at ${deg}°`);
    near(P.reflectance(at({ angle: deg, pol: "p" }), 13.5), ENGINE.p[deg], 1e-4, `p at ${deg}°`);
  }
  near(P.model(at({ sigma: 0.3 })).peak.r, ENGINE.rough03, 1e-4, "sigma 0.3 nm");
  near(P.model(at({ sigma: 0.5 })).peak.r, ENGINE.rough05, 1e-4, "sigma 0.5 nm");
  near(P.model(at({ angle: 15 })).peak.lambda, ENGINE.tilt15, 0.005, "peak wavelength tilted to 15°");
  near(P.tunePeriod(at({ angle: 15 }), 13.5), ENGINE.d15, 0.003, "period for a 13.5 nm peak at 15°");
});

test("unpolarized train: s and p each raised to M, then averaged (not the mean raised to M)", () => {
  const q = at({ angle: 15, period: 7.178 }), x = P.grid();
  const s = P.scan(at({ angle: 15, period: 7.178, pol: "s" }), x, 40)[40], p = P.scan(at({ angle: 15, period: 7.178, pol: "p" }), x, 40)[40];
  const m = P.model(q);
  for (const i of [150, 200, 250]) near(m.train[i], (s[i] ** 11 + p[i] ** 11) / 2, 1e-15, `sample ${i}`);
  assert.ok(m.train[200] > (((s[200] + p[200]) / 2) ** 11) * 1.01, "differs from the mean raised to M off normal incidence");
  const n = P.model(BASE);
  near(n.trainPeak, n.peak.r ** 11, 1e-6, "equal at normal incidence");
});

test("Bragg's law with refraction places the peak within 2 %, slightly shortward (the engine's criterion)", () => {
  near(P.bragg(BASE), HAND_BRAGG, 2e-4, "Bragg estimate at normal incidence (hand)");
  let previous = Infinity;
  for (const deg of [0, 10, 20]) {
    const m = P.model(at({ angle: deg, pol: "s" }));
    assert.ok(m.peak.lambda > m.bragg && m.peak.lambda / m.bragg - 1 < 0.02, `${deg}°: ${m.peak.lambda} vs ${m.bragg}`);
    assert.ok(m.peak.lambda < previous, "the peak moves to shorter wavelengths with angle");
    previous = m.peak.lambda;
  }
});

test("mounts with the opening state, reads out, links", () => {
  const env = mountExplorer("explore/multilayer.js", { search: "?calc=multilayer&bilayers=10" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  assert.equal(tiles(env.root)["Peak reflectance"], "30.9 %");                 // deep link applied (engine 0.3088)
  input(env, field(env.root, "Bilayers"), "40");
  const t = tiles(env.root);
  assert.equal(t["Peak reflectance"], "73.0 %");
  assert.equal(t["Bandwidth (FWHM)"], "0.63 nm");
  assert.equal(t["Train at the peak"], "3.1 %");
  assert.equal(t["Train over the 2 % band"], "2.6 %");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=multilayer");
  const probe = env.root.querySelector(".huv-plot__probe");                 // 0-100 % along the wavelength axis
  input(env, probe, "50");
  assert.equal(probe.getAttribute("aria-valuetext"), "λ 13.500 nm: one mirror 72.9 %, after 11 mirrors 3.1 %");
  change(env, field(env.root, "Polarization"), "p");
  input(env, field(env.root, "Angle"), "10");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=multilayer&angle=10&pol=p");
  assert.equal(env.root.querySelectorAll("details.huv-calc__data").length, 2);
  // the train panel is drawn in units of 10^-2 at the opening state (peak 0.031), unscaled for one mirror
  const labels = () => env.root.querySelector("canvas").getContext("2d").calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
  input(env, field(env.root, "Angle"), "0");
  change(env, field(env.root, "Polarization"), "u");
  assert.ok(labels().includes("Rᴹ, train (× 10⁻²)"), labels().join(" | "));
  assert.ok(labels().includes("4"), "integer ticks up to 4");
  input(env, field(env.root, "Mirrors"), "1");
  assert.ok(labels().includes("Rᴹ, train"));
});

test("the tune button brings a tilted mirror's peak back to 13.5 nm", () => {
  const env = mountExplorer("explore/multilayer.js", { search: "?calc=multilayer&angle=15" });
  assert.match(tiles(env.root)["Peak reflectance"], /^71\.3 %$/);
  const button = env.root.querySelectorAll("button.huv-btn").find((b) => /^Tune d/.test(b.textContent));
  click(env, button);
  near(field(env.root, "Period").value * 1, ENGINE.d15, 0.003, "tuned period on the slider");
  assert.match(env.root.querySelector(".huv-tiles").textContent, /at 13\.50 nm/);
  assert.match(env.win.history.entries.at(-1), /\?calc=multilayer&period=7\.1\d+&angle=15$/);
});

test("warnings: the peak at the window edge; a band wider than the window", () => {
  let env = mountExplorer("explore/multilayer.js", { search: "?calc=multilayer&period=7.5" });
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /window .* is at its edge/);
  env = mountExplorer("explore/multilayer.js", { search: "?calc=multilayer&bilayers=2" });   // band wider than the window
  assert.equal(tiles(env.root)["Bandwidth (FWHM)"], "—");
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /very few bilayers/);
  env = mountExplorer("explore/multilayer.js", { search: "?calc=multilayer&bilayers=5" });   // peak inside, half maximum not
  assert.equal(tiles(env.root)["Bandwidth (FWHM)"], "—");
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /does not fall to half/);
  env = mountExplorer("explore/multilayer.js");
  assert.equal(env.root.querySelector(".huv-calc__message").hidden, true);
});

/* Scenarios: each applies, and each claim in its note holds in the widget. */
function scenario(id) {
  const env = mountExplorer("explore/multilayer.js", { search: "?calc=multilayer&scenario=" + id });
  return { env, t: tiles(env.root), note: env.root.querySelector(".huv-scenario-note").textContent };
}

test("every scenario applies, shows its note and marks its button", () => {
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) {
    const { env, note } = scenario(s.id);
    assert.equal(note, s.label + ": " + s.note);
    assert.equal(env.root.querySelector(".huv-btn[aria-current='true']").textContent, s.label);
  }
});

test("scenario claims hold (computed with the scenario's parameters)", () => {
  const p = (id) => at(meta.scenarios.find((s) => s.id === id).params);
  const m0 = P.model(BASE);
  // ten: less than half the reflectance of forty, wider band
  const ten = P.model(p("ten"));
  assert.ok(ten.peak.r < m0.peak.r / 2 && ten.fwhm.width > m0.fwhm.width);
  // sixty: twenty more bilayers add less than one point
  const sixty = P.model(p("sixty"));
  assert.ok(sixty.peak.r > m0.peak.r && sixty.peak.r - m0.peak.r < 0.01);
  // rough: a few points per mirror (between 1 and 5), and the train loses more in proportion
  const rough = P.model(p("rough"));
  const loss = m0.peak.r - rough.peak.r;
  assert.ok(loss > 0.01 && loss < 0.05, `loss ${loss}`);
  assert.ok(rough.trainPeak / m0.trainPeak < rough.peak.r / m0.peak.r);
  near(rough.trainPeak, Math.pow(ENGINE.rough05, 11), 3e-4, "R^11 at sigma 0.5 nm (page: 1.9 %)");
  // tilted: the peak leaves the 2 % band, shortward; the train passes almost none of the band
  const tilted = P.model(p("tilted"));
  assert.ok(tilted.peak.lambda < P.BAND[0] && tilted.bandTrain < 1e-6);
  // retuned: peak back at 13.5 nm; band passes again but less than at normal incidence; p below s
  const re = P.model(p("retuned"));
  near(re.peak.lambda, 13.5, 0.005, "re-tuned peak");
  near(re.bandTrain, ENGINE.band15, 1e-4, "re-tuned train over the band (engine; page: 2.0 %)");
  assert.ok(re.bandTrain > 0.5 * m0.bandTrain && re.bandTrain < m0.bandTrain);
  const s = P.model(Object.assign(p("retuned"), { pol: "s" })).peak.r, pp = P.model(Object.assign(p("retuned"), { pol: "p" })).peak.r;
  assert.ok(pp < s, `p ${pp} < s ${s}`);
  near(p("retuned").period, P.tunePeriod(p("tilted"), 13.5), 0.0005, "the scenario period is what the Tune button gives");
});

// Review r2 (2026-12-25). A shared plane of incidence is the upper bound of the unpolarized train: for Jones matrices
// diag(r_s, r_p) joined by arbitrary rotations, |det| fixes σ1σ2 = Π√(Rs Rp) and σ1 ≤ Π√Rs, so the transmission
// (σ1² + σ2²)/2 lies in [(Rs Rp)^(M/2), (Rs^M + Rp^M)/2]. Expected band values printed by the engine on the page
// (and by an independent characteristic-matrix calculation with the engine's constants at each wavelength).
test("review r2: the train's polarization range at the re-tuned 15° setting, and the control says which case it is", () => {
  const x = P.grid(), q = at({ angle: 15, period: 7.178 });
  const s = P.scan(Object.assign({}, q, { pol: "s" }), x, 40)[40], p = P.scan(Object.assign({}, q, { pol: "p" }), x, 40)[40];
  const band = (f) => P.bandMean(x, x.map((v, i) => f(s[i], p[i])), P.BAND[0], P.BAND[1]);
  const shared = band((a, b) => (a ** 11 + b ** 11) / 2), crossed = band((a, b) => (a * b) ** 5.5), mean = band((a, b) => ((a + b) / 2) ** 11);
  near(shared, 0.0203, 1e-4, "shared plane (engine 0.0203)");
  near(crossed, 0.0185, 1e-4, "lower bound (Rs Rp)^(M/2) (engine 0.0185)");
  near(mean, 0.0187, 1e-4, "((Rs + Rp)/2)^M (engine 0.0187)");
  assert.ok(crossed <= mean && mean <= shared, "the mean raised to M lies inside the range");
  const env = mountExplorer("explore/multilayer.js");
  assert.match(env.root.textContent, /in one plane of incidence: the most favourable case/);
});
