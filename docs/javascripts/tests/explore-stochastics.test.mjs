/* Tests for explore/stochastics.js (owner e6). Expected values come from outside the function under test:
 * 50-digit exact Poisson sums (Python decimal module, recorded in work/explore/notes/e6.md), the numbers
 * future/stochastic-frontier.md prints, Python's math.erfc, direct summation in this file, and the core
 * HUVPhysics.shotNoise. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js, Physics } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics, meta } = require(js("explore/stochastics.js"));

const close = (got, want, rel, what) =>
  assert.ok(Math.abs(got - want) <= rel * Math.abs(want), `${what}: ${got} vs ${want}`);

/* Direct summation of e^−μ μ^j / j!, term by term in log space (a different algorithm from the incomplete gamma). */
function directCdf(k, mu) {
  const logs = [-mu];
  for (let j = 1; j <= k; j++) logs.push(logs[j - 1] + Math.log(mu / j));
  const top = Math.max(...logs);
  return Math.exp(top) * logs.reduce((s, l) => s + Math.exp(l - top), 0);
}

test("exact Poisson tail against 50-digit sums and the stochastic-frontier page", () => {
  // decimal-module references (log10 P(N ≤ k | μ))
  const ref = [
    [1, 10, -3.3015521338742932], [5, 10, -1.1733683424528462], [25, 50, -4.1450434675051580],
    [50, 100, -7.6195007291790124], [800, 1000, -10.490812439878566], [500, 1000, -68.080721337784441],
    [99000, 1e5, -3.1111463677327959], [90000, 1e5, -226.64727007472481],
    [990000, 1e6, -23.188575346677487], [999000, 1e6, -0.79921432325115019]
  ];
  for (const [k, mu, want] of ref) assert.ok(Math.abs(physics.log10PoissonCdf(k, mu) - want) < 1e-12, `P(N ≤ ${k} | ${mu})`);
  // the page's toy: P(X ≤ μ/2) = 2.4e-8, 2.4e-11, 3.7e-15 at μ = 100, 144, 200
  assert.equal(Math.pow(10, physics.log10PoissonCdf(50, 100)).toPrecision(2), "2.4e-8");
  assert.equal(Math.pow(10, physics.log10PoissonCdf(72, 144)).toPrecision(2), "2.4e-11");
  assert.equal(Math.pow(10, physics.log10PoissonCdf(100, 200)).toPrecision(2), "3.7e-15");
  // hand formulas
  close(Math.pow(10, physics.log10PoissonCdf(0, 7)), Math.exp(-7), 1e-13, "P(N = 0)");
  close(Math.pow(10, physics.log10PoissonCdf(1, 10)), 11 * Math.exp(-10), 1e-13, "P(N ≤ 1 | 10)");
});

test("small cases equal direct summation; non-whole thresholds sit between the two neighbouring whole ones", () => {
  for (const mu of [3, 10.5, 37, 120, 600]) {
    for (const k of [0, 1, Math.floor(mu / 3), Math.floor(mu / 2), Math.floor(0.9 * mu)]) {
      close(Math.pow(10, physics.log10PoissonCdf(k, mu)), directCdf(k, mu), 1e-12, `k ${k} mu ${mu}`);
    }
  }
  for (const [mu, m] of [[1024.8, 0.2], [163.97, 0.5], [57.3, 0.37], [12.2, 0.8]]) {
    const x = (1 - m) * mu, k = Math.floor(x);
    const smooth = Math.pow(10, physics.failure({ mean: mu, margin: m }).log10);
    assert.ok(smooth >= directCdf(k, mu) * (1 - 1e-12) && smooth <= directCdf(k + 1, mu) * (1 + 1e-12), `bracket at ${mu}, ${m}`);
    assert.ok(directCdf(k + 1, mu) / directCdf(k, mu) <= 1 / (1 - m) + 0.05, "a whole-number step is at most about 1/(1 − m)");
  }
});

test("monotonic in dose, size and margin (needed by the dose-for-target bisection)", () => {
  for (const m of [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9]) {
    let prev = 1;
    for (let l = -1; l <= 6; l += 0.002) {
      const v = physics.failure({ mean: Math.pow(10, l), margin: m }).log10;
      assert.ok(v <= prev + 1e-12, `not monotonic in N̄ at m ${m}, N̄ ${Math.pow(10, l)}`);
      prev = v;
    }
  }
  for (const mu of [20, 300, 5000]) {
    let prev = 1;
    for (let m = 0.05; m <= 0.9; m += 0.01) {
      const v = physics.failure({ mean: mu, margin: m }).log10;
      assert.ok(v <= prev + 1e-12, `not monotonic in m at ${mu}`);
      prev = v;
    }
  }
  const base = { wavelength: 13.5, shape: "circle", absorbed: 0.16, margin: 0.2, target: -12, features: 10 };
  const at = (o) => physics.summary(Object.assign({ dose: 30, size: 20 }, base, o)).log10P;
  assert.ok(at({ size: 14 }) > at({ size: 20 }) && at({ size: 20 }) > at({ size: 28 }), "size");
  assert.ok(at({ dose: 20 }) > at({ dose: 30 }) && at({ dose: 30 }) > at({ dose: 60 }), "dose");
});

test("normal approximation: Φ(−z) against math.erfc; agrees near the centre, overstates the far tail", () => {
  const erfc = [[0.5, -0.5106919892652407], [1, -0.7995455414919705], [2.9, -2.7291318153963524], [3.1, -3.014302698101927],
    [5, -6.542645672390654], [10, -23.118053405486073], [20, -88.56009534307557], [30, -197.3092092616609]];
  for (const [z, want] of erfc) assert.ok(Math.abs(physics.log10NormalTail(z) - want) < 1e-12, `Φ(−${z})`);
  const centre = physics.failure({ mean: 1e5, margin: 0.003 }); // z ≈ 0.95
  close(Math.pow(10, centre.log10), Math.pow(10, centre.log10Normal), 0.03, "near the centre");
  const deep = physics.failure({ mean: 1000, margin: 0.5 });
  assert.ok(deep.log10Normal - deep.log10 > 10, "ten orders of magnitude apart at 15.8σ");
});

test("mean count equals the core shot-noise count; the dose for a target matches the stochastic-frontier page", () => {
  for (const [lam, dose, size, fabs] of [[13.5, 30, 20, 1], [193, 30, 20, 1], [13.5, 47, 11, 0.3]]) {
    const area = physics.featureArea("square", size);
    close(physics.meanCount({ wavelength: lam, dose, area, absorbed: fabs }), Physics.shotNoise({ wavelength: lam, dose, area, absorbed: fabs }).count, 1e-14, "count");
  }
  close(physics.featureArea("circle", 20), Physics.featureArea("circle", 20), 1e-15, "contact area");
  // the page: below 10⁻⁹ needs μ ≳ 122, below 10⁻¹² μ ≳ 166 (smallest even μ, so the smooth crossing lies just below)
  const n9 = physics.countForTarget(0.5, -9), n12 = physics.countForTarget(0.5, -12);
  assert.ok(n9 > 120 && n9 <= 122, `N̄ for 1e-9: ${n9}`);
  assert.ok(n12 > 164 && n12 <= 166, `N̄ for 1e-12: ${n12}`);
  close(physics.failure({ mean: n12, margin: 0.5 }).log10, -12, 1e-9, "bisection lands on the target");
});

/* Numbers the page and the figure quote (each checked against an independent computation above or by hand). */
test("opening state and page numbers", () => {
  const open = { wavelength: 13.5, dose: 30, shape: "circle", size: 20, absorbed: 0.16, margin: 0.2, target: -12, features: 10 };
  const r = physics.summary(open);
  assert.equal(r.mean.toFixed(1), "1024.8");               // 20.388 photons/nm² × 314.16 nm² × 0.16
  assert.equal(r.z.toFixed(2), "6.40");
  assert.equal(r.log10P.toFixed(2), "-10.73");             // 1.9e-11
  assert.equal(Math.pow(10, r.log10P).toPrecision(2), "1.9e-11");
  assert.equal(Math.pow(10, r.log10Normal).toPrecision(2), "7.6e-11");
  assert.equal(r.doseForTarget.toFixed(1), "33.9");
  assert.equal(r.countForTarget.toFixed(0), "1158");
  // the hint's absorbed fractions: 1 − exp(−α t) for t = 35 nm, α = 5 and 15 µm⁻¹
  assert.equal((1 - Math.exp(-5 * 0.035)).toFixed(2), "0.16");
  assert.equal((1 - Math.exp(-15 * 0.035)).toFixed(2), "0.41");
});

test("mounts, reads out, links", () => {
  const env = mountExplorer("explore/stochastics.js", { search: "?calc=stochastics&size=28&margin=0.3" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  const t = tiles(env.root);
  const want = physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 28, absorbed: 0.16, margin: 0.3, target: -12, features: 10 });
  assert.equal(t["Mean absorbed photons"], Math.round(want.mean).toLocaleString("en-US"));
  input(env, field(env.root, "Feature size"), "20");
  input(env, field(env.root, "Dose margin"), "0.2");
  let tt = tiles(env.root);
  assert.equal(tt["Mean absorbed photons"], "1,025");
  assert.equal(tt["Failure probability"], "1.9 × 10⁻¹¹");
  assert.equal(tt["Margin in σ"], "6.40 σ");
  assert.equal(tt["Dose for the target"], "33.9 mJ/cm²");
  assert.equal(tt["Expected failures per chip"], "0.19");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=stochastics");
  change(env, field(env.root, "Wavelength"), "193");
  assert.match(env.win.history.entries.at(-1), /lambda=193/);
  assert.equal(tiles(env.root)["Failure probability"], "3.6 × 10⁻¹³⁹");
  change(env, field(env.root, "Target failure"), "-9");
  change(env, field(env.root, "Features of this kind"), "9");
  assert.match(env.win.history.entries.at(-1), /target=-9/);
  assert.match(env.win.history.entries.at(-1), /features=9/);
  const probe = env.root.querySelector(".huv-plot__probe");
  input(env, probe, "0");
  assert.match(probe.getAttribute("aria-valuetext"), /^dose 1 mJ\/cm², failure probability: 14 nm contact /);
  const canvases = env.root.querySelectorAll("canvas");
  assert.equal(canvases.length, 2);
  for (const c of canvases) assert.ok(c.getAttribute("aria-label").length > 60);
  assert.ok(env.root.querySelectorAll("details.huv-calc__data").length >= 2);
});

test("bad deep-link values fall back to the defaults", () => {
  const env = mountExplorer("explore/stochastics.js", { search: "?calc=stochastics&lambda=500&target=-40&features=99&shape=hex" });
  assert.equal(field(env.root, "Wavelength").value, "13.5");
  assert.equal(field(env.root, "Target failure").value, "-12");
  assert.equal(field(env.root, "Features of this kind").value, "10");
  assert.equal(field(env.root, "Feature shape").value, "circle");
});

/* ---------------------------------------------------------------- scenarios: every number in a note */

function scenario(id) {
  const env = mountExplorer("explore/stochastics.js", { search: `?calc=stochastics&scenario=${id}` });
  return { env, t: tiles(env.root), note: env.root.querySelector(".huv-scenario-note").textContent };
}
const opening = physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 20, absorbed: 0.16, margin: 0.2, target: -12, features: 10 });

test("every scenario applies, shows its note and marks its button", () => {
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) {
    const { env, note } = scenario(s.id);
    assert.ok(note.startsWith(s.label + ": "), s.id);
    const btn = [...env.root.querySelectorAll(".huv-btn--scenario")].find((b) => b.getAttribute("aria-current") === "true");
    assert.ok(btn && btn.textContent === s.label, s.id);
  }
});

test("scenario notes: shrink and pay with dose", () => {
  const s = scenario("shrink");
  assert.equal(field(s.env.root, "Feature size").value, "14");
  const r = physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 14, absorbed: 0.16, margin: 0.2, target: -12, features: 10 });
  close(r.mean / opening.mean, 0.49, 1e-12, "area and count halve (0.7² = 0.49)");
  const rise = r.log10P - opening.log10P;
  assert.ok(rise > 4.7 && rise < 5.3, `about a hundred-thousandfold: 10^${rise}`);
  assert.equal(Math.pow(10, opening.log10Expected).toFixed(1), "0.2");          // "about 0.2 failures per chip"
  assert.equal(s.t["Expected failures per chip"], "20,000");                    // "about 20,000"
  assert.match(s.note, /about 0\.2 failures per chip to about 20,000/);
  const p = scenario("pay");
  assert.equal(field(p.env.root, "Dose").value, "61");
  const rp = physics.summary({ wavelength: 13.5, dose: 61, shape: "circle", size: 14, absorbed: 0.16, margin: 0.2, target: -12, features: 10 });
  close(rp.mean, opening.mean, 0.01, "the photon count is restored");
  assert.ok(Math.abs(rp.log10P - opening.log10P) < 0.1, "and with it the failure rate");
  assert.equal(p.t["Dose for the target"], "69.2 mJ/cm²");
  close(rp.doseForTarget / opening.doseForTarget, 1 / 0.49, 1e-9, "dose for the target rises as 1/area");
  assert.match(p.note, /about 69 mJ\/cm²/);
});

test("scenario notes: 193 nm, a tin-based resist, half the mean", () => {
  const a = scenario("arf");
  assert.equal((193 / 13.5).toFixed(1), "14.3");                                // "14 times"
  assert.ok(physics.summary({ wavelength: 193, dose: 30, shape: "circle", size: 20, absorbed: 0.16, margin: 0.2, target: -12, features: 10 }).log10P < -100);
  assert.match(a.note, /14 times/);
  const t = scenario("tin");
  assert.equal((0.41 / 0.16).toFixed(1), "2.6");                                // "about 2.5 times"
  const rt = physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 20, absorbed: 0.41, margin: 0.2, target: -12, features: 10 });
  assert.ok(rt.log10P < -20, "below 10⁻²⁰");
  assert.match(t.note, /below 10⁻²⁰/);
  const h = scenario("half");
  const rh = physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 8, absorbed: 0.16, margin: 0.5, target: -12, features: 10 });
  assert.equal(rh.z.toFixed(1), "6.4");                                        // "6.4σ, like the opening state"
  assert.equal(opening.z.toFixed(1), "6.4");
  const gapHalf = Math.pow(10, rh.log10Normal - rh.log10P), gapOpen = Math.pow(10, opening.log10Normal - opening.log10P);
  assert.ok(gapHalf > 70 && gapHalf < 80, `more than 70 times: ${gapHalf}`);
  assert.equal(gapOpen.toFixed(0), "4");                                        // "about 4 times"
  assert.match(h.note, /6\.4σ/);
  assert.match(h.note, /more than 70 times/);
  assert.match(h.note, /about 4 times/);
});

/* Every number docs/playground/stochastic-failures.md prints, from the physics (formatted as the page writes it). */
test("page numbers: What to try, The model, Verify, In the engine", () => {
  const sci = (l10) => { const e = Math.floor(l10); return (Math.pow(10, l10 - e)).toFixed(1) + "e" + e; };
  const S = (o) => physics.summary(Object.assign({ wavelength: 13.5, dose: 30, shape: "circle", size: 20, absorbed: 0.16, margin: 0.2, target: -12, features: 10 }, o));
  const o = S({});
  assert.deepEqual([Math.round(o.mean), o.z.toFixed(2), sci(o.log10P), Math.pow(10, o.log10Expected).toFixed(1), o.doseForTarget.toFixed(1)],
    [1025, "6.40", "1.9e-11", "0.2", "33.9"]);
  const sh = S({ size: 14 });
  assert.deepEqual([sci(sh.log10P), Number(Math.pow(10, sh.log10Expected).toPrecision(1)), sh.z.toFixed(2)], ["2.0e-6", 20000, "4.48"]);
  const pay = S({ size: 14, dose: 61 });
  assert.deepEqual([sci(pay.log10P), pay.doseForTarget.toFixed(1)], ["2.0e-11", "69.2"]);
  const thin = (1 - Math.exp(-5 * 0.035 * 0.7)) / (1 - Math.exp(-5 * 0.035));   // Beer–Lambert at 0.7 × 35 nm, α 5 µm⁻¹
  assert.equal(thin.toFixed(2), "0.72");
  assert.ok(1 / 0.49 / thin > 2.8 && 1 / 0.49 / thin < 2.9, "nearly three times");
  const arf = S({ wavelength: 193 });
  assert.deepEqual([Math.round(arf.mean), sci(arf.log10P), arf.doseForTarget.toFixed(2)], [14651, "3.6e-139", "2.37"]);
  const tin = S({ absorbed: 0.41 });
  assert.deepEqual([Math.round(tin.mean), sci(tin.log10P), tin.doseForTarget.toFixed(1)], [2626, "1.4e-26", "13.2"]);
  const half = S({ margin: 0.5, size: 8 });
  assert.deepEqual([Math.round(half.mean), half.z.toFixed(2), sci(half.log10P), sci(half.log10Normal), sci(o.log10Normal)],
    [164, "6.40", "1.0e-12", "7.6e-11", "7.6e-11"]);
  const m1 = S({ margin: 0.1 }), m3 = S({ margin: 0.3 });
  assert.deepEqual([sci(m1.log10P), Math.round(m1.doseForTarget), sci(m3.log10P), m3.doseForTarget.toFixed(1)], ["6.1e-4", 140, "2.0e-24", "14.5"]);
  // The model: the whole-number step at m = 0.2 is about 1/(1 − m) = 1.25 (checked near the opening state)
  const k = Math.floor(0.8 * 1024.8);
  const step = directCdf(k + 1, 1024.8) / directCdf(k, 1024.8);
  assert.ok(Math.abs(step - 1.25) < 0.01, `step ${step}`);
  // Verify: thresholds 120.1 and 164.2; 11 e^−10 = 4.99e-4; 20.39 photons/nm²; 0.95σ; the square-mode toy values
  assert.equal(physics.countForTarget(0.5, -9).toFixed(1), "120.1");
  assert.equal(physics.countForTarget(0.5, -12).toFixed(1), "164.2");
  assert.equal((11 * Math.exp(-10)).toPrecision(3), "0.000499");
  assert.equal(physics.meanCount({ wavelength: 13.5, dose: 30, area: 1, absorbed: 1 }).toFixed(2), "20.39");
  assert.equal((0.003 * Math.sqrt(1e5)).toFixed(2), "0.95");
  const sq20 = S({ shape: "square" }), sq14 = S({ shape: "square", size: 14 });
  assert.deepEqual([Math.round(sq20.mean), sci(sq20.log10P), sq14.mean.toFixed(1), sci(sq14.log10P)], [1305, "4.1e-14", "639.4", "9.3e-8"]);
  // between the exact sums the engine example records
  assert.ok(Math.pow(10, sq20.log10P) > 3.33e-14 && Math.pow(10, sq20.log10P) < 4.18e-14);
  assert.ok(Math.pow(10, sq14.log10P) > 8.26e-8 && Math.pow(10, sq14.log10P) < 1.04e-7);
});

test("review r3: non-whole thresholds and out-of-range counts against mpmath's regularized gammainc (an independent library)", () => {
  // log10 Q((1 − m)N̄ + 1, N̄), computed by the reviewer with mpmath 1.4.1 at 40–60 digits (gammainc(a, x, inf, regularized=True),
  // or its integral by mpmath.quad where the series does not converge). None of these was computed by the code under test.
  const cases = [
    [0.0854, 0.05, -0.0289745082431224], [0.5, 0.5, -0.144959590792134], [2.562, 0.05, -0.200467227858884],
    [3, 0.9, -1.07767930247557], [9.5, 0.37, -0.786243000372539], [11, 0.37, -0.860553219965939],
    [1e7, 0.001, -3.10687595269918], [7059880, 0.05, -3900.61787003442], [8988919, 0.9, -2614565.55816399]
  ];
  for (const [mu, m, want] of cases) {
    const got = physics.failure({ mean: mu, margin: m }).log10;
    assert.ok(Math.abs(got - want) <= 1e-11 * Math.max(1, Math.abs(want)), `N̄ ${mu}, m ${m}: ${got} vs ${want}`);
  }
  // The opening state's dose for 10⁻¹² by mpmath bisection on the same formula: 33.911 mJ/cm²; 14 nm: 69.207.
  const s = physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 20, absorbed: 0.16, margin: 0.2, target: -12, features: 10 });
  assert.equal(s.doseForTarget.toFixed(2), "33.91");
  assert.equal(physics.summary({ wavelength: 13.5, dose: 30, shape: "circle", size: 14, absorbed: 0.16, margin: 0.2, target: -12, features: 10 }).doseForTarget.toFixed(2), "69.21");
});

test("review r3: the map spans the whole size slider, so the contour exists for every size the reader can set", () => {
  const env = mountExplorer("explore/stochastics.js", { search: "?calc=stochastics&size=60" });
  const sizeField = field(env.root, "Feature size");
  const heatLabel = [...env.root.querySelectorAll("canvas")].map((c) => c.getAttribute("aria-label")).find((l) => /^Map of/.test(l));
  assert.match(heatLabel, new RegExp("feature size 4 to " + sizeField.getAttribute("max") + " nm"));
  assert.match(heatLabel, /for 60 nm;/);
});
