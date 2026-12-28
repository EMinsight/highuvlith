// Tests of explore/psm.js (phase-shift masks). Every expected value below comes from outside the function under
// test: the core toy (huv-physics.js aerialModel), a closed form written out here, or a count of source points.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js, Physics } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics: F, meta } = require(js("explore/psm.js"));

const ARF = { wavelength: 193, na: 0.93, n: 1 };
const pitchOf = (k1) => (2 * k1 * ARF.wavelength) / ARF.na;
function run(mask, k1, sigma, extra = {}) {
  const p = Object.assign({ mask, pitch: pitchOf(k1), sigma, duty: 0.5, transmittance: 0.06, phase: 180 }, ARF, extra);
  const model = F.imageModel(p);
  return { p, model, m: F.metrics(model, p) };
}
const close = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what}: ${got} vs ${want}`);

test("binary mask equals the core toy's aerialModel to 1e-12 (in focus, defocused, immersion, odd duty)", () => {
  const cases = [
    { wavelength: 193, na: 0.93, n: 1, pitch: 187, cd: 94, sigma: 0.7, defocus: 0 },
    { wavelength: 193, na: 0.93, n: 1, pitch: 200, cd: 90, sigma: 0.6, defocus: 120 },
    { wavelength: 193, na: 1.35, n: 1.437, pitch: 110, cd: 40, sigma: 0.9, defocus: -60 },
    { wavelength: 13.5, na: 0.33, n: 1, pitch: 40, cd: 20, sigma: 0, defocus: 30 }
  ];
  for (const c of cases) {
    const core = Physics.aerialModel({ wavelength: c.wavelength, na: c.na, n: c.n, pitch: c.pitch, cd: c.cd, sigmaOut: c.sigma, defocus: c.defocus });
    const mine = F.imageModel({ mask: "binary", wavelength: c.wavelength, na: c.na, n: c.n, pitch: c.pitch, duty: c.cd / c.pitch, sigma: c.sigma, defocus: c.defocus });
    for (let i = 0; i <= 40; i++) {
      const x = -c.pitch / 2 + (c.pitch * i) / 40;
      close(mine.at(x), core.at(x), 1e-12, `binary vs core at x ${x} (${JSON.stringify(c)})`);
    }
  }
});

test("mask coefficients: closed forms (binary, attenuated c₀ = 1 − (1 + √T)w/p, alternating odd orders only)", () => {
  const q = { duty: 0.3, transmittance: 0.06, phase: 180 };
  close(F.coefficient("binary", 0, q).re, 0.7, 1e-15, "binary c0");
  close(F.coefficient("binary", 1, q).re, -Math.sin(0.3 * Math.PI) / Math.PI, 1e-15, "binary c1");
  close(F.coefficient("att", 0, q).re, 1 - (1 + Math.sqrt(0.06)) * 0.3, 1e-15, "att c0");
  close(F.coefficient("att", 2, q).re, -(1 + Math.sqrt(0.06)) * Math.sin(0.6 * Math.PI) / (2 * Math.PI), 1e-15, "att c2");
  assert.equal(F.coefficient("att", 1, Object.assign({}, q, { transmittance: 0 })).re, F.coefficient("binary", 1, q).re); // T = 0 is binary
  // alternating: spaces s = 1 − w/p of alternate sign on period 2p → c_n = (2/(πn))·sin(πns/2)·(−i)ⁿ
  for (const n of [-3, -1, 1, 3, 5]) {
    const want = (2 / (Math.PI * n)) * Math.sin((Math.PI * n * 0.7) / 2);
    const c = F.coefficient("alt", n, q);
    close(c.re, 0, 1e-15, `alt c${n} real part`);
    close(c.im, [1, 5].includes(n) || n === -3 ? -want : want, 1e-15, `alt c${n}`);
  }
  for (const n of [-2, 0, 2]) assert.deepEqual(F.coefficient("alt", n, q), { re: 0, im: 0 });
  // general phase: a = √T e^{iφ}
  const g = F.coefficient("att", 0, { duty: 0.5, transmittance: 0.04, phase: 90 });
  close(g.re, 0.5, 1e-15, "φ 90° c0 real");
  close(g.im, 0.1, 1e-15, "φ 90° c0 imag (0.2 · 0.5)");
});

test("coherent closed forms: three-beam binary and attenuated, two-beam alternating", () => {
  // binary 1:1, k₁ 0.6, σ 0: only orders 0, ±1 pass → E = 1/2 − (2/π)cos(2πx/p)
  let r = run("binary", 0.6, 0);
  close(r.model.at(0), (0.5 - 2 / Math.PI) ** 2, 1e-14, "binary I(0)");
  close(r.model.at(r.p.pitch / 2), (0.5 + 2 / Math.PI) ** 2, 1e-14, "binary I(p/2)");
  close(r.m.nils, 8, 1e-9, "binary NILS: (p/2)·2E·E'/E² at x = p/4 with E = 1/2, E' = 4/p");
  // 6 % / 180° attenuated 1:1: c₀ = 1 − (1 + √T)/2, c₁ = −(1 + √T)/π, NILS = 4π|c₁|/c₀
  const c0 = 1 - (1 + Math.sqrt(0.06)) / 2;
  const c1 = (1 + Math.sqrt(0.06)) / Math.PI;
  r = run("att", 0.6, 0);
  close(r.model.at(r.p.pitch / 2), (c0 + 2 * c1) ** 2, 1e-14, "att I(p/2)");
  close(r.model.at(0), (c0 - 2 * c1) ** 2, 1e-14, "att I(0)");
  close(r.m.nils, (4 * Math.PI * c1) / c0, 1e-8, "att NILS");
  assert.equal(c0.toFixed(5), "0.37753");
  assert.equal(((4 * Math.PI * c1) / c0).toFixed(3), "13.191");
  // alternating: I = (16/π²) sin²(πs/2) sin²(πx/p), s = 1 − w/p, for 0.25 ≤ k₁ < 0.75; contrast 1, NILS π at 1:1
  for (const [k1, duty] of [[0.26, 0.5], [0.4, 0.5], [0.74, 0.5], [0.5, 0.3]]) {
    r = run("alt", k1, 0, { duty });
    const s = 1 - duty;
    for (const f of [0, 0.1, 0.25, 0.4]) {
      const x = f * r.p.pitch;
      close(r.model.at(x), (16 / Math.PI ** 2) * Math.sin((Math.PI * s) / 2) ** 2 * Math.sin((Math.PI * x) / r.p.pitch) ** 2, 1e-14, `alt k1 ${k1} x ${x}`);
    }
    close(r.m.contrast, 1, 1e-12, `alt contrast at k1 ${k1}`);
  }
  close(run("alt", 0.4, 0).m.nils, Math.PI, 1e-9, "alt NILS π");
  // below k₁ = 0.25 at most one order passes: a flat image, as for binary below 0.5
  assert.equal(run("alt", 0.24, 0).m.contrast, 0);
  assert.equal(run("binary", 0.49, 0).m.contrast, 0);
  assert.ok(run("binary", 0.51, 0).m.contrast > 0.5);
});

test("two-beam count at k₁ 0.45, σ 0.7: 34 of 41 source points pass the zeroth and one first order", () => {
  // first orders at ±1/(2k₁) = ±1.111: order +1 passes for s ≤ −0.111, −1 for s ≥ 0.111, never both. Source points
  // s_j = (j − 20)·1.4/41: |j − 20| ≥ 4 → 34 points. Each gives c₀² + c₁² + 2c₀c₁cos(2πx/p), the rest c₀².
  const f = 34 / 41;
  const two = (a, b) => (2 * f * Math.abs(a * b)) / (a * a + f * b * b);
  const bin = two(0.5, 1 / Math.PI);
  const att = two(1 - (1 + Math.sqrt(0.06)) / 2, (1 + Math.sqrt(0.06)) / Math.PI);
  close(run("binary", 0.45, 0.7).m.contrast, bin, 1e-9, "binary");
  close(run("att", 0.45, 0.7).m.contrast, att, 1e-9, "attenuated");
  assert.equal(bin.toFixed(6), "0.790259");
  assert.equal(att.toFixed(6), "0.909715");
});

test("the curves against k₁ treat the source as continuous: closed form in focus, a finely sampled source out of focus, no steps", () => {
  const curve = (mask, k1s, sigma, q) => F.contrastCurve(Object.assign({ mask, sigma, duty: 0.5, transmittance: 0.06, phase: 180 }, ARF, q), k1s);
  // k₁ 0.45, σ 0.7: order −1 passes for s ≥ 1/(2k₁) − 1 = 1/9, +1 for s ≤ −1/9: the share (σ − 1/9)/σ, not 34/41
  const f = (0.7 - 1 / 9) / 0.7;
  const two = (a, b) => (2 * f * Math.abs(a * b)) / (a * a + f * b * b);
  close(curve("binary", [0.45], 0.7)[0], two(0.5, 1 / Math.PI), 1e-9, "binary");
  close(curve("att", [0.45], 0.7)[0], two(1 - (1 + Math.sqrt(0.06)) / 2, (1 + Math.sqrt(0.06)) / Math.PI), 1e-9, "attenuated");
  // both limits are where the formulas put them
  for (const sigma of [0.2, 0.5, 0.9]) {
    const lim = F.limit("binary", sigma);
    const [below, above] = curve("binary", [lim - 1e-4, lim + 1e-3], sigma);
    assert.ok(below === 0 && above > 0 && above < 0.03, `binary at its limit, σ ${sigma}: ${below}, ${above}`);
    assert.equal(curve("alt", [0.2499], sigma)[0], 0);
  }
  // defocus and a complex absorber: the mean over 2,001 images, each from one source point (a tilted plane wave)
  const k1 = 0.42, sigma = 0.6, q = { phase: 150, defocus: 120 }, p = pitchOf(k1), J = 2001;
  const xs = Array.from({ length: 101 }, (_, i) => (p * i) / 100), sum = xs.map(() => 0), fc = 0.93 / 193;
  for (let j = 0; j < J; j++) {
    const s = -sigma + ((j + 0.5) * 2 * sigma) / J, terms = [];
    for (let m = -4; m <= 4; m++) {
      const u = m / p + s * fc;
      if (Math.abs(u) > fc) continue;
      const c = F.coefficient("att", m, Object.assign({ duty: 0.5, transmittance: 0.06 }, q)), ph = 2 * Math.PI * q.defocus * (1 / 193 - Math.sqrt(1 / 193 ** 2 - u * u));
      terms.push([m, c.re * Math.cos(ph) - c.im * Math.sin(ph), c.re * Math.sin(ph) + c.im * Math.cos(ph)]);
    }
    xs.forEach((x, i) => {
      let re = 0, im = 0;
      for (const [m, a, b] of terms) { const t = (2 * Math.PI * m * x) / p; re += a * Math.cos(t) - b * Math.sin(t); im += a * Math.sin(t) + b * Math.cos(t); }
      sum[i] += (re * re + im * im) / J;
    });
  }
  const hi = Math.max(...sum), lo = Math.min(...sum);
  close(curve("att", [k1], sigma, q)[0], (hi - lo) / (hi + lo), 3e-3, "defocused, 150° absorber");
  // 41 separate points bend a curve up and down 20 times and more; a continuous source bends it where an order comes in
  const k1s = Array.from({ length: 86 }, (_, i) => 0.15 + 0.01 * i);
  const bends = (y) => { let n = 0, was = 0; for (let i = 2; i < y.length; i++) { const d = y[i] - 2 * y[i - 1] + y[i - 2], now = Math.abs(d) > 0.002 ? Math.sign(d) : 0; if (now && was && now !== was) n++; was = now || was; } return n; };
  const sampled = k1s.map((k) => run("binary", k, 0.5).m.contrast);
  assert.ok(bends(sampled) > 20, `41 points: ${bends(sampled)} changes of bend`);
  for (const mask of F.MASKS) assert.ok(bends(curve(mask, k1s, 0.5)) <= 4, `${mask}: ${bends(curve(mask, k1s, 0.5))} changes of bend`);
  // "a few hundredths" (the page): how far the readouts may lie from the curves
  for (const mask of F.MASKS) for (const s of [0.3, 0.5, 0.7, 1]) for (const duty of [0.3, 0.5, 0.7]) for (const z of [0, 150]) {
    curve(mask, k1s, s, { duty, defocus: z }).forEach((v, i) => close(v, run(mask, k1s[i], s, { duty, defocus: z }).m.contrast, 0.06, `${mask} k₁ ${k1s[i].toFixed(2)}, σ ${s}, w/p ${duty}, z ${z}`));
  }
});

test("resolution limits: binary/attenuated at 1/(2(1 + σ)), alternating at 0.25 for any σ", () => {
  assert.equal(F.limit("binary", 0.5).toFixed(4), "0.3333");
  assert.equal(F.limit("att", 0), 0.5);
  assert.equal(F.limit("alt", 0.9), 0.25);
  for (const sigma of [0.2, 0.5, 0.9]) {
    const lim = 1 / (2 * (1 + sigma));
    const sampled = 1 / (2 * (1 + (sigma * 40) / 41)); // the outermost of 41 midpoints sits at σ·40/41
    for (const mask of ["binary", "att"]) {
      assert.equal(run(mask, lim - 0.002, sigma).m.contrast, 0, `${mask} below the limit, σ ${sigma}`);
      assert.ok(run(mask, sampled + 0.002, sigma).m.contrast > 0, `${mask} above the sampled limit, σ ${sigma}`);
    }
    assert.equal(run("alt", 0.249, sigma).m.contrast, 0, `alt below 0.25, σ ${sigma}`);
    assert.ok(run("alt", 0.251, sigma).m.contrast > 0, `alt above 0.25, σ ${sigma}`);
  }
});

test("focus: the coherent alternating image does not change with defocus; a 180° absorber is symmetric in z, 150° is not", () => {
  const a0 = run("alt", 0.55, 0);
  const a1 = run("alt", 0.55, 0, { defocus: 100 });
  for (const f of [0, 0.13, 0.25, 0.37]) close(a1.model.at(f * a0.p.pitch), a0.model.at(f * a0.p.pitch), 1e-12, "alt through focus");
  close(run("att", 0.45, 0.5, { defocus: 80 }).m.contrast, run("att", 0.45, 0.5, { defocus: -80 }).m.contrast, 1e-12, "180° symmetric");
  assert.ok(Math.abs(run("att", 0.45, 0.5, { phase: 150, defocus: 80 }).m.contrast - run("att", 0.45, 0.5, { phase: 150, defocus: -80 }).m.contrast) > 0.1);
});

test("orders on the pupil axis: binary at m/(2k₁), alternating at n/(4k₁), reach classes", () => {
  const o = F.orders({ k1: 0.45, sigma: 0.7, duty: 0.5, transmittance: 0.06, phase: 180 });
  const get = (mask, n) => o.find((x) => x.mask === mask && x.n === n);
  close(get("binary", 1).u, 1 / 0.9, 1e-12, "binary +1");
  close(get("alt", -1).u, -1 / 1.8, 1e-12, "alt −1");
  assert.equal(get("alt", 0), undefined);
  assert.equal(get("binary", 2), undefined); // 1:1: even orders vanish
  assert.equal(get("binary", 0).reach, "all");
  assert.equal(get("binary", 1).reach, "part");
  assert.equal(get("att", 3), undefined); // at 3.33, outside the drawn ±2.2
  close(get("att", 1).amp, (1 + Math.sqrt(0.06)) / Math.PI, 1e-14, "att |c1|");
  assert.equal(get("att", 1).amp.toFixed(2), "0.40");
  assert.equal(get("att", 0).amp.toFixed(2), "0.38");
});

test("opening state and the numbers the page quotes", () => {
  const c = F.MASKS.map((m) => run(m, 0.4, 0.5).m.contrast.toFixed(4));
  assert.deepEqual(c, ["0.5186", "0.6661", "0.8611"]);
  // the engine comparison on the page: p 166 nm, w 83 nm, σ 0.5 (toy column)
  const at166 = F.MASKS.map((m) => {
    const p = Object.assign({ mask: m, pitch: 166, duty: 0.5, sigma: 0.5, transmittance: 0.06, phase: 180 }, ARF);
    return F.metrics(F.imageModel(p), p).contrast.toFixed(3);
  });
  assert.deepEqual(at166, ["0.519", "0.666", "0.861"]);
  // near-coherent comparison: p 249 nm, σ 0.02 → line-centre and peak intensities
  const near = (m) => {
    const p = Object.assign({ mask: m, pitch: 249, duty: 0.5, sigma: 0.02, transmittance: 0.06, phase: 180 }, ARF);
    const md = F.imageModel(p);
    return [md.at(0).toFixed(4), F.metrics(md, p).imax.toFixed(4)];
  };
  assert.deepEqual(near("binary"), ["0.0187", "1.2919"]);
  assert.deepEqual(near("att"), ["0.1723", "1.3691"]);
  // phase-error comparison: 150° absorber, p 187 nm, σ 0.5 at z = −100, 0, +100 nm
  const pe = [-100, 0, 100].map((z) => {
    const p = Object.assign({ mask: "att", pitch: 187, duty: 0.5, sigma: 0.5, transmittance: 0.06, phase: 150, defocus: z }, ARF);
    return F.metrics(F.imageModel(p), p).contrast.toFixed(3);
  });
  assert.deepEqual(pe, ["0.234", "0.845", "0.559"]);
  assert.equal(((1 + Math.sqrt(0.06)) / Math.PI).toFixed(3), "0.396");
  assert.equal((1 / Math.PI).toFixed(3), "0.318");
  assert.equal((8 / Math.PI ** 2).toFixed(3), "0.811");
  assert.equal(pitchOf(0.4).toFixed(0), "166");
});

test("page claims: sampled cut-off, T 20 %, the three-beam revival, focus with σ > 0, a 2-D disc source", () => {
  // the outermost of 41 midpoints sits at σ·40/41: the toy's binary images vanish at 0.336, not 0.333, for σ 0.5
  const sampled = 1 / (2 * (1 + (0.5 * 40) / 41));
  assert.equal(sampled.toFixed(3), "0.336");
  assert.equal(run("binary", 0.33, 0.5).m.contrast, 0);
  assert.ok(run("binary", 0.34, 0.5).m.contrast > 0);
  assert.equal(run("att", 0.45, 0.7, { transmittance: 0.2 }).m.contrast.toFixed(2), "0.84");
  assert.equal(run("att", 0.6, 0.5).m.contrast.toFixed(2), "0.88"); // well above the limit the gain is gone
  assert.equal(run("binary", 0.6, 0.5).m.contrast.toFixed(2), "0.94");
  // coherent three-beam revival: the ±1 orders lag the zeroth by π at z = λ/(2(1 − √(1 − (λ/p)²))) = 207 nm (tone
  // reversed: bright at the line centre) and by 2π at twice that, 414 nm (the in-focus image). What comes back
  // near 200 nm is therefore the tone-reversed image, shifted by half a pitch, and the page says so
  const lp = 193 / pitchOf(0.55), zPi = 193 / (2 * (1 - Math.sqrt(1 - lp * lp)));
  assert.equal(zPi.toFixed(0), "207");
  assert.equal((2 * zPi).toFixed(0), "414");
  const rev = run("binary", 0.55, 0, { defocus: 207 }), back = run("binary", 0.55, 0, { defocus: 414 });
  assert.equal(rev.m.contrast.toFixed(2), "1.00");
  assert.ok(rev.model.at(0) > rev.model.at(pitchOf(0.55) / 2), "at 207 nm the line centre is bright");
  assert.ok(back.model.at(0) < back.model.at(pitchOf(0.55) / 2) && back.m.contrast > 0.999, "at 414 nm the in-focus image is back");
  assert.ok(Math.abs(run("alt", 0.55, 0.5, { defocus: 100 }).m.contrast - run("alt", 0.55, 0.5).m.contrast) > 0.05);
  // The engine's source is a filled disc. The same scalar sum over a disc of source points (written here, not with
  // psm.js) gives the engine's p 166 nm contrasts to two decimals: the source shape explains the difference.
  const disc = (t) => {
    const fc = 0.93 / 193, p = 166, g = 81, xs = [];
    for (let i = 0; i <= 100; i++) xs.push(-p / 2 + (p * i) / 100);
    const c = (m) => (m === 0 ? 1 - (1 + t) / 2 : (-(1 + t) * Math.sin((Math.PI * m) / 2)) / (Math.PI * m));
    const I = xs.map(() => 0);
    let n = 0;
    for (let a = 0; a < g; a++) for (let b = 0; b < g; b++) {
      const sx = -0.5 + a / (g - 1), sy = -0.5 + b / (g - 1);
      if (sx * sx + sy * sy > 0.25) continue;
      n++;
      xs.forEach((x, k) => {
        let re = 0, im = 0;
        for (let m = -3; m <= 3; m++) {
          const fx = m / p / fc + sx;
          if (fx * fx + sy * sy > 1) continue;
          re += c(m) * Math.cos((2 * Math.PI * m * x) / p);
          im += c(m) * Math.sin((2 * Math.PI * m * x) / p);
        }
        I[k] += re * re + im * im;
      });
    }
    const hi = Math.max(...I) / n, lo = Math.min(...I) / n;
    return (hi - lo) / (hi + lo);
  };
  assert.equal(disc(0).toFixed(2), "0.37");
  assert.equal(disc(Math.sqrt(0.06)).toFixed(2), "0.51");
});

/* ---------------------------------------------------------------- the widget */

test("mounts, reads out, links, plots and tables", () => {
  const env = mountExplorer("explore/psm.js", { search: "?calc=psm&mask=att&k1=0.45&sigma=0.7" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  let t = tiles(env.root);
  assert.equal(t["Image contrast"], "0.910");
  assert.equal(t["Zeroth-order amplitude"], "0.378");
  assert.equal(t["Resolution limit"], "k₁ 0.294");
  assert.equal(t["k₁ and pitch"], "0.45");
  change(env, field(env.root, "Selected mask"), "binary");
  t = tiles(env.root);
  assert.equal(t["Image contrast"], "0.790");
  assert.equal(t["Zeroth-order amplitude"], "0.500");
  input(env, field(env.root, "Source σ"), "0.5");
  input(env, field(env.root, "k₁ of the half-pitch"), "0.4");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=psm"); // back at the defaults: nothing written
  assert.equal(tiles(env.root)["Image contrast"], "0.519");
  input(env, field(env.root, "k₁ of the half-pitch"), "0.3");
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /0\.333 = 1\/\(2\(1 \+ σ\)\)/);
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=psm&k1=0.3");
  change(env, field(env.root, "Selected mask"), "alt");
  assert.equal(env.root.querySelector(".huv-calc__message").hidden, true);
  assert.equal(tiles(env.root)["Zeroth-order amplitude"], "0");
  assert.equal(tiles(env.root)["Resolution limit"], "k₁ 0.250");
  input(env, field(env.root, "k₁ of the half-pitch"), "0.2");
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /Below k₁ = 0\.25/);
  // three plots, each with an accessible name and a data table
  const canvases = env.root.querySelectorAll("canvas");
  assert.equal(canvases.length, 3);
  for (const c of canvases) assert.ok((c.getAttribute("aria-label") || "").length > 40);
  assert.equal(env.root.querySelectorAll("details.huv-calc__data").length, 3);
  // keyboard readouts
  const probes = env.root.querySelectorAll(".huv-plot__probe");
  input(env, probes[0], "0");
  assert.match(probes[0].getAttribute("aria-valuetext"), /^x = −?[\d.]+ nm: /);
  input(env, probes[1], "0");
  assert.match(probes[1].getAttribute("aria-valuetext"), /order/);
  input(env, probes[2], "0");
  assert.match(probes[2].getAttribute("aria-valuetext"), /^k₁ 0\.15/);
});

test("the attenuated zeroth order can vanish: the message says so", () => {
  // c₀ = 1 − (1 + √T)·w/p = 0 at w/p = 1/(1 + √0.06) = 0.8032
  const env = mountExplorer("explore/psm.js", { search: "?calc=psm&mask=att&duty=0.8&k1=0.8&sigma=0" });
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /half the pitch/);
});

function scenario(id) {
  const env = mountExplorer("explore/psm.js", { search: `?calc=psm&scenario=${id}` });
  return { env, t: tiles(env.root), note: env.root.querySelector(".huv-scenario-note").textContent };
}

test("every scenario applies, shows its note and marks its button", () => {
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) {
    const { env, note } = scenario(s.id);
    assert.ok(note.startsWith(s.label + ": "), s.id);
    assert.equal(env.root.querySelector(`[data-scenario="${s.id}"]`).getAttribute("aria-current"), "true");
  }
});

test("scenario notes: every number they quote", () => {
  let s = scenario("below");
  assert.equal(s.t["Image contrast"], "1.000");
  assert.match(s.t["Image contrast"] && s.env.root.querySelector(".huv-tiles").textContent, /binary 0\.00 · att\. 0\.00 · alt\. 1\.00/);
  assert.equal(F.limit("binary", 0.1).toFixed(2), "0.45");
  assert.equal((1 / (4 * 0.35)).toFixed(2), "0.71");
  assert.match(s.note, /= 0\.45: at 0\.35 .* ±0\.71 /);

  s = scenario("attenuated");
  assert.equal(s.t["Image contrast"], "0.910");
  assert.equal(s.t["Zeroth-order amplitude"], "0.378");
  assert.match(s.env.root.querySelector(".huv-tiles").textContent, /binary 0\.79 · att\. 0\.91/);
  assert.match(s.note, /0\.38 .* 0\.40: contrast 0\.91 against the binary 0\.79/);

  s = scenario("focus");
  assert.equal(s.t["Image contrast"], "1.000");
  assert.equal(s.t["NILS at the line edge"], "3.14");
  assert.match(s.env.root.querySelector(".huv-tiles").textContent, /binary 0\.47/);
  assert.equal(run("binary", 0.55, 0).m.contrast.toFixed(2), "1.00");
  assert.equal((1 / (4 * 0.55)).toFixed(2), "0.45");
  assert.match(s.note, /±0\.45 .* falls from 1\.00 to 0\.47/);

  s = scenario("phase");
  input(s.env, field(s.env.root, "Defocus z"), "-100");
  assert.equal(tiles(s.env.root)["Image contrast"], "0.230");
  input(s.env, field(s.env.root, "Defocus z"), "100");
  assert.equal(tiles(s.env.root)["Image contrast"], "0.556");
  assert.match(s.note, /−100 nm \(contrast 0\.23\) and to \+100 nm \(0\.56\)/);
});

test("scenario + explicit parameter: the parameter wins; Reset returns to the opening state", () => {
  const env = mountExplorer("explore/psm.js", { search: "?calc=psm&scenario=attenuated&sigma=0.5" });
  assert.equal(field(env.root, "Source σ").value, "0.5");
  click(env, [...env.root.querySelectorAll(".huv-btn")].find((b) => b.textContent === "Reset"));
  assert.equal(tiles(env.root)["Image contrast"], "0.519");
});

// The core toy uses the engine's defocus sign. With real mask coefficients the sign is
// invisible, so the only observable check is a complex mask against the engine's recorded output (verify-example on
// phase-shift-masks.md: 150° absorber, p 187 nm, σ 0.5, contrast 0.151 / 0.741 / 0.460 at z = −100 / 0 / +100 nm,
// worse at −100 nm), and the core's convention can only be checked in its source. Every formula on the site that
// writes the defocus phase must have the engine's form n/λ − √((n/λ)² − f²).
test("one defocus sign across the site: the engine's Φ_z (worse at −100 nm for a 150° absorber)", async () => {
  const { readFileSync } = await import("node:fs");
  const lo = run("att", 187 * ARF.na / (2 * ARF.wavelength), 0.5, { phase: 150, defocus: -100 }).m.contrast;
  const hi = run("att", 187 * ARF.na / (2 * ARF.wavelength), 0.5, { phase: 150, defocus: 100 }).m.contrast;
  assert.ok(lo < hi, `150° absorber: contrast at −100 nm (${lo}) must be below +100 nm (${hi}), as in the engine`);
  const root = js("..");
  const files = {
    "javascripts/huv-physics.js": /\(kMedium - Math\.sqrt\(kMedium \* kMedium - f \* f\)\)/,
    "javascripts/explore/psm.js": /\(kMedium - Math\.sqrt\(kMedium \* kMedium - f \* f\)\)/,
    "figures/playground/make_playground_figures.py": /\(k_medium - math\.sqrt\(k_medium \* k_medium - f \* f\)\)/,
    "figures/playground/make_window_figure.py": /\(k - math\.sqrt\(k \* k - f \* f\)\)/,
    "figures/playground/make_psm_figure.py": /\(kmed - math\.sqrt\(kmed \* kmed - f \* f\)\)/,
    "playground/process-window.md": /\(1 \/ lam - np\.sqrt\(/,
    "playground/aerial-image.md": /\\phi_\{mj\} = 2\\pi z\\left\(\\frac\{n\}\{\\lambda\} - \\sqrt/,
    "playground/phase-shift-masks.md": /\\phi_\{nj\} &= 2\\pi z\\left\(\\frac\{n_\\mathrm\{m\}\}\{\\lambda\} - \\sqrt/
  };
  for (const [file, re] of Object.entries(files)) {
    const text = readFileSync(`${root}/${file}`, "utf8");
    assert.match(text, re, `${file} writes the engine's defocus sign`);
  }
});
