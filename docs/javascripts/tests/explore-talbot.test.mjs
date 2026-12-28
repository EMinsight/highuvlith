// Tests for explore/talbot.js. Every expected value comes from somewhere other than the function under
// test: a hand formula written out here, an analytic identity of the paraxial carpet, a numerical quadrature of the
// directly summed field, or the engine (highuvlith.api.simulate_talbot, recorded on docs/playground/talbot-carpet.md
// and re-run by the docs gate's --examples).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics: P, meta } = require(js("explore/talbot.js"));

const EUV = { wavelength: 13.5, period: 100, open: 0.25, orders: 10, paraxial: false };
const close = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what}: ${got} vs ${want} (tol ${tol})`);
const at = (p, z, L, xs) => P.profile(P.harmonics(p, z, L), p.period, xs);
const xs = [0, 7.5, 12.5, 20, 37.5, 50, 63, 88];
// The grating's truncated transmission t_M(x) = f + 2 Σ_{m=1}^{M} f sinc(m f) cos(2π m x / p), written out by hand.
const tM = (p, x) => {
  let s = p.open;
  for (let m = 1; m <= p.orders; m++) s += 2 * (Math.sin(Math.PI * m * p.open) / (Math.PI * m)) * Math.cos((2 * Math.PI * m * x) / p.period);
  return s;
};

test("Talbot lengths: 2p²/λ by hand, the exact 0/±1 length from the engine, the λ/p = 1/2 ratio (2 + √3)/4", () => {
  const L = P.lengths(EUV);
  close(L.paraxial, 20000 / 13.5, 1e-9, "2p²/λ");
  close(L.exact, 1474.7004433083555, 1e-9, "exact (engine talbot_length_exact_nm)");
  close(P.lengths({ wavelength: 50, period: 100 }).ratio, (2 + Math.sqrt(3)) / 4, 1e-12, "ratio at λ/p = 1/2");
  close(P.lengths({ wavelength: 0.01, period: 1000 }).ratio, 1 - 1e-10 / 4, 1e-14, "paraxial limit 1 − λ²/4p²");
  assert.ok(Number.isNaN(P.lengths({ wavelength: 120, period: 100 }).exact), "no exact length for λ ≥ p");
  // the three-beam scenario's number: z_exact / z_T = (1 + √(1 − λ²/p²)) / 2 at p = 20, λ = 13.5
  assert.equal(((1 + Math.sqrt(1 - (13.5 / 20) ** 2)) / 2).toFixed(3), "0.869");
  assert.equal(P.lengths({ wavelength: 13.5, period: 20 }).ratio.toFixed(3), "0.869");
});

test("orders: c_m = f·sinc(m f), propagating count |m| < p/λ", () => {
  const o = P.orders(EUV);
  close(o.c[0], 0.25, 0, "c0");
  close(o.c[1], (0.25 * Math.sin(Math.PI / 4)) / (Math.PI / 4), 1e-15, "c1");
  close(o.c[4], 0, 1e-17, "c4 vanishes at f = 1/4");
  assert.equal(o.propagating, 15); // 100/13.5 = 7.41 → |m| ≤ 7
  assert.equal(o.kept, 21);
  assert.equal(P.orders({ wavelength: 13.5, period: 20, open: 0.25, orders: 10 }).propagating, 3);
  assert.equal(P.orders({ wavelength: 13.5, period: 1000, open: 0.25, orders: 10 }).highest, 74);
});

test("engine pins: coherent, one-z_T DTL and stationary images at p = 100, λ = 13.5, f = 0.25, ±10 orders", () => {
  const zt = P.lengths(EUV).paraxial;
  // highuvlith.api.simulate_talbot(13.5, 100.0, duty_cycle=0.25, max_order=10, nx=8): x = 12.5, 37.5 nm (the page's verify block)
  const coh = at(EUV, zt, 0, [12.5, 37.5]), dtl = at(EUV, zt, zt, [12.5, 37.5]), st = at(EUV, zt, Infinity, [12.5]);
  close(coh[0], 0.4127427, 5e-8, "coherent_image x 12.5");
  close(coh[1], 0.02497134, 5e-9, "coherent_image x 37.5");
  close(dtl[0], 0.18575611, 5e-9, "dtl_image x 12.5");
  close(dtl[1], 0.18131825, 5e-9, "dtl_image x 37.5");
  close(st[0], 0.18119972, 5e-9, "stationary_image x 12.5");
});

test("two paths to the coherent intensity agree: direct field sum and harmonics (with evanescent orders)", () => {
  for (const z of [0, 3, 40, 700, 1481.48, 2900]) {
    const h = at(EUV, z, 0, xs);
    xs.forEach((x, i) => close(h[i], P.field(EUV, x, z).intensity, 1e-12, `z ${z} x ${x}`));
  }
  const H = P.harmonics(EUV, 500, 0);
  assert.equal(H.length, 21); // k = 0…2M
});

test("paraxial identities: half-plane shift, quarter-plane superposition (hand derivations)", () => {
  for (const f of [0.25, 0.5, 0.3]) {
    const p = Object.assign({}, EUV, { paraxial: true, open: f });
    const zt = P.lengths(p).paraxial;
    const half = at(p, zt / 2, 0, xs), zero = at(p, 0, 0, xs.map((x) => x + 50));
    xs.forEach((x, i) => close(half[i], zero[i], 1e-12, `f ${f} half plane x ${x}`));
    // U(z_T/4) = t_even − i·t_odd ⇒ I = (t_M(x)² + t_M(x + p/2)²) / 2
    const q = at(p, zt / 4, 0, xs);
    xs.forEach((x, i) => close(q[i], (tM(p, x) ** 2 + tM(p, x + 50) ** 2) / 2, 1e-12, `f ${f} quarter plane x ${x}`));
    const back = at(p, zt, 0, xs);
    xs.forEach((x, i) => close(back[i], tM(p, x) ** 2, 1e-12, `f ${f} self-image x ${x}`));
  }
  // at f = 1/2 the quarter plane is 1/4 + (t_M − 1/2)²: flat only as M → ∞
  const p = Object.assign({}, EUV, { paraxial: true, open: 0.5 });
  const q = at(p, P.lengths(p).paraxial / 4, 0, xs);
  xs.forEach((x, i) => close(q[i], 0.25 + (tM(p, x) - 0.5) ** 2, 1e-12, `f 1/2 quarter plane x ${x}`));
});

test("three beams (p < 2λ): exactly periodic with the exact length, not with 2p²/λ", () => {
  const p = { wavelength: 13.5, period: 20, open: 0.25, orders: 10, paraxial: false };
  const L = P.lengths(p), X = [0, 3, 5, 10, 14];
  const a = at(p, 300, 0, X), b = at(p, 300 + L.exact, 0, X), c = at(p, 300 + 7 * L.exact, 0, X), d = at(p, 300 + L.paraxial, 0, X);
  X.forEach((x, i) => { close(b[i], a[i], 1e-12, `+1 period x ${x}`); close(c[i], a[i], 1e-11, `+7 periods x ${x}`); });
  assert.ok(Math.max(...X.map((x, i) => Math.abs(d[i] - a[i]))) > 0.05, "not periodic with 2p²/λ");
});

test("averages: closed form against a Simpson quadrature of the direct field; stationary closed form; paraxial z_T scan", () => {
  const zt = P.lengths(EUV).paraxial;
  const simpson = (x, z1, L, n) => {
    let s = 0;
    for (let i = 0; i <= n; i++) s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * P.field(EUV, x, z1 + (L * i) / n).intensity;
    return (s * L) / (3 * n);
  };
  for (const [z1, L] of [[zt, zt], [300, 0.37 * zt], [0, 50]]) {
    const h = at(EUV, z1, L, [0, 12.5, 37.5]);
    [0, 12.5, 37.5].forEach((x, i) => close(h[i], simpson(x, z1, L, 6000) / L, 2e-9, `scan [${z1}, +${L}] x ${x}`));
  }
  // stationary: Σ_{|m|≤7} c_m² + 2 Σ_{m=1}^{7} c_m² cos(4π m x/p), c_m = f sinc(m f)
  const c = (m) => (m === 0 ? 0.25 : Math.sin(Math.PI * m * 0.25) / (Math.PI * m));
  const stat = (x) => { let s = c(0) ** 2; for (let m = 1; m <= 7; m++) s += 2 * c(m) ** 2 + 2 * c(m) ** 2 * Math.cos((4 * Math.PI * m * x) / 100); return s; };
  const st = at(EUV, 123, Infinity, xs);
  xs.forEach((x, i) => close(st[i], stat(x), 1e-14, `stationary x ${x}`));
  const H = P.harmonics(EUV, 0, Infinity);
  H.forEach((h, k) => { if (k % 2) assert.equal(h, 0, `odd harmonic ${k}`); });
  const m = P.metrics(H, 100);
  assert.equal(m.period, 50);
  assert.equal(m.residue, 0);
  // odd harmonics that only rounding leaves behind are none: no "0.00000000000002 %" in the tile
  assert.equal(P.metrics([0.3, 2e-17, 0.2, 1e-18, 0.05], 100).residue, 0);
  close(P.metrics([0.3, 2e-9, 0.2], 100).residue, 1e-8, 1e-20, "a small residue stays");
  // paraxial: a scan of exactly one z_T already equals the stationary image, from any start
  const pp = Object.assign({}, EUV, { paraxial: true }), zp = P.lengths(pp).paraxial;
  const s1 = at(pp, 437, zp, xs), s2 = at(pp, 0, Infinity, xs);
  xs.forEach((x, i) => close(s1[i], s2[i], 1e-12, `paraxial z_T scan x ${x}`));
});

test("energy: the period mean is Σ|c_m|² over the propagating orders far from the mask, over all kept orders at z = 0", () => {
  const c2 = (m) => (m === 0 ? 0.0625 : (Math.sin(Math.PI * m * 0.25) / (Math.PI * m)) ** 2);
  let prop = c2(0), kept = c2(0);
  for (let m = 1; m <= 10; m++) { kept += 2 * c2(m); if (m <= 7) prop += 2 * c2(m); }
  close(P.harmonics(EUV, 0, 0)[0], kept, 1e-15, "z = 0");
  for (const z of [200, 1481, 2962]) close(P.harmonics(EUV, z, 0)[0], prop, 1e-15, `z ${z}`);
  close(prop, 0.2374892660, 1e-10, "Σ over |m| ≤ 7");
});

test("carpet: each cell is the mean of the field over its area (brute-force sub-sampling)", () => {
  const nx = 16, ny = 12, car = P.carpet(EUV, nx, ny), dx = 200 / nx, dz = car.zmax / ny;
  for (const [ix, iy] of [[3, 2], [8, 6], [15, 11]]) {
    let s = 0, n = 0;
    for (let a = 0; a < 40; a++) for (let b = 0; b < 400; b++) {
      s += P.field(EUV, -100 + (ix + (a + 0.5) / 40) * dx, (iy + (b + 0.5) / 400) * dz).intensity; n++;
    }
    close(car.z[iy * nx + ix], s / n, 2e-4, `cell ${ix},${iy}`);
  }
  close(car.zmax, 2 * 20000 / 13.5, 1e-9, "two Talbot lengths");
});

test("mounts, reads out, links, applies every scenario", () => {
  const env = mountExplorer("explore/talbot.js");
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  let t = tiles(env.root);
  assert.equal(t["Talbot length zT"], "1,481 nm");  // the T is a <sub>
  assert.equal(t["Propagating orders"], "15");
  assert.equal(t["Averaged image, period"], "50.0 nm (p/2)");
  assert.equal(env.root.querySelectorAll("canvas").length, 2);
  // the plane and the Talbot planes are reference lines on the carpet, named in its accessible label (the plane at
  // z_T hides the z_T line; the exact length is within 4 % of it, so it is left out too)
  assert.match(env.root.querySelector(".huv-plot--heat canvas").getAttribute("aria-label"),
    /lines mark the plane at 1,481 nm and scan end at 2,963 nm, z T\/4 at 370 nm, z T\/2 at 741 nm, 3z T\/2 at 2,222 nm\./);

  input(env, field(env.root, "Grating period"), "20");
  t = tiles(env.root);
  assert.equal(t["Propagating orders"], "3");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=talbot&period=20");
  change(env, field(env.root, "Gap scan"), "inf");
  assert.match(env.win.history.entries.at(-1), /scan=inf/);
  input(env, field(env.root, "Wavelength"), "30");
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /only the zeroth order/);

  const probe = env.root.querySelector(".huv-plot .huv-plot__probe");
  assert.ok(probe);
  // the three keyboard readouts carry distinct names that say which plot they read
  const names = [...env.root.querySelectorAll(".huv-plot__probe")].map((p) => p.getAttribute("aria-label"));
  assert.deepEqual(names, ["Read the carpet along x (nm)", "Read the carpet along z (nm)", "Read the profiles along x (nm)"]);
  assert.equal(new Set(names).size, 3);

  const deep = mountExplorer("explore/talbot.js", { search: "?calc=talbot&period=200&open=0.5&z=0.25&scan=bogus&paraxial=1" });
  assert.equal(field(deep.root, "Gap scan").value, "1");
  assert.equal(field(deep.root, "Paraxial").checked, true);
  assert.equal(tiles(deep.root)["Propagating orders"], "21");

  const want = {
    "self-image": /period 100\.0 nm \(p\)/, "half-plane": /period 100\.0 nm \(p\)/, "quarter-plane": /period 50\.0 nm \(p\/2\)/,
    "three-beams": /period 20\.0 nm \(p\)/, dtl: /period 50\.0 nm \(p\/2\)/
  };
  assert.equal(meta.scenarios.length, 5);
  const buttons = env.root.querySelectorAll(".huv-btn--scenario");
  meta.scenarios.forEach((s, i) => {
    click(env, buttons[i]);
    assert.match(env.root.querySelector(".huv-scenario-note").textContent, new RegExp("^" + s.label + ": "));
    const tt = tiles(env.root);
    if (s.id === "dtl") assert.match("period " + tt["Averaged image, period"], want.dtl);
    else assert.match(Object.values(tt).join(" | ") + " " + env.root.textContent, want[s.id]);
  });
});

test("scenario notes say what the widget then shows", () => {
  const env = mountExplorer("explore/talbot.js");
  const go = (id) => click(env, [...env.root.querySelectorAll(".huv-btn--scenario")][meta.scenarios.findIndex((s) => s.id === id)]);
  const plane = (p, z) => at(p, z * P.lengths(p).paraxial, 0, [0, 50, 25]);
  // self-image: brightest under the slit (x = 0); half plane: brightest under the bar (x = 50)
  let [a, b] = plane(EUV, 1); assert.ok(a > 5 * b, "self-image bright under the slit");
  [a, b] = plane(EUV, 0.5); assert.ok(b > 5 * a, "half plane bright under the bar");
  // quarter plane: two maxima per period (dominant period p/2), unequal exactly, equal paraxially
  const q = P.metrics(P.harmonics(EUV, P.lengths(EUV).paraxial / 4, 0), 100);
  assert.equal(q.period, 50);
  const [q0, q50] = plane(EUV, 0.25), [r0, r50] = plane(Object.assign({}, EUV, { paraxial: true }), 0.25);
  assert.ok(Math.abs(q0 - q50) > 0.1, "unequal with exact phases");
  close(r0, r50, 1e-12, "equal with paraxial phases");
  go("three-beams");
  assert.match(env.root.querySelector(".huv-tiles").textContent, /exact for 0, ±1: 51 nm \(0\.869 zT\)/);
  assert.equal(field(env.root, "Plane z").value, "0.869");
  go("dtl");
  assert.match(env.root.textContent, /period-p residue 0 %/);
});

test("numbers the page quotes", () => {
  const zt = P.lengths(EUV).paraxial;
  // opening state, against the figure script's independent Simpson quadrature (make_talbot_figure.py check())
  const plane = P.metrics(P.harmonics(EUV, zt, 0), 100), scan = P.metrics(P.harmonics(EUV, zt, zt), 100);
  close(plane.contrast, 0.97941279, 1e-7, "plane contrast");
  close(scan.contrast, 0.41376488, 1e-7, "one-z_T scan contrast");
  close(scan.residue, 0.02324384, 1e-6, "one-z_T scan residue");
  assert.deepEqual([plane.contrast.toFixed(3), scan.contrast.toFixed(3), (100 * scan.residue).toFixed(1)], ["0.979", "0.414", "2.3"]);
  // paraxial, f = 1/2, z_T/4: the ripple 1/4 + (t_M − 1/2)² spans 0.25 … 0.60 for M = 10 (identity tested above)
  const pq = Object.assign({}, EUV, { paraxial: true, open: 0.5 });
  const q = P.metrics(P.harmonics(pq, zt / 4, 0), 100);
  assert.deepEqual([q.min.toFixed(2), q.max.toFixed(2)], ["0.25", "0.60"]);
  // exact 50 %, z_T/4: far from flat (contrast 0.61; the engine's coherent_image at gap z_T/4 gives 0.607 on 400 samples)
  assert.equal(P.metrics(P.harmonics(Object.assign({}, EUV, { open: 0.5 }), zt / 4, 0), 100).contrast.toFixed(2), "0.61");
  // the phase error of order m at z_T, first term of the expansion: π λ² m⁴ / (2 p²) (hand), against the exact phases
  const o = P.orders(EUV), lead = (m) => (Math.PI * 13.5 ** 2 * m ** 4) / (2 * 100 ** 2);
  assert.deepEqual([lead(1).toFixed(3), lead(2).toFixed(2), lead(3).toFixed(1)], ["0.029", "0.46", "2.3"]);
  [1, 2, 3].forEach((m) => {
    const exactErr = -(o.gr[m] + Math.PI * 13.5 * (m / 100) ** 2) * zt;
    assert.ok(Math.abs(exactErr - lead(m)) / lead(m) < 0.12, `order ${m}: exact ${exactErr} vs lead ${lead(m)}`);
  });
  // The full lags the page also quotes, 0.029 / 0.48 / 2.5 rad (an independent numpy evaluation of
  // 2π(√(1/λ² − m²/p²) − 1/λ) + πλm²/p², times z_T, gave 0.0289 / 0.4755 / 2.5311).
  const full = [1, 2, 3].map((m) => -(o.gr[m] + Math.PI * 13.5 * (m / 100) ** 2) * zt);
  [0.0289, 0.4755, 2.5311].forEach((want, i) => close(full[i], want, 1e-4, `full lag of order ${i + 1}`));
  assert.deepEqual([full[0].toFixed(3), full[1].toFixed(2), full[2].toFixed(1)], ["0.029", "0.48", "2.5"]);
  // At this pitch the self-image keeps only |m| ≤ 7 (the page's What to try 1): p/λ = 7.41.
  assert.equal(P.orders(EUV).propagating, 15);
  // longer exact scans shrink the residue: 0.7 % at 20 z_T (page, What to try 5)
  assert.equal((100 * P.metrics(P.harmonics(EUV, zt, 20 * zt), 100).residue).toFixed(1), "0.7");
  // three beams: the profile at plane 0.869 returns at 1.738 (the Verify table), and differs at plane 1
  const q3 = { wavelength: 13.5, period: 20, open: 0.25, orders: 10, paraxial: false }, z3 = P.lengths(q3).paraxial, X3 = [0, 2, 5, 7, 10];
  const a3 = at(q3, 0.869 * z3, 0, X3), b3 = at(q3, 1.738 * z3, 0, X3), c3 = at(q3, z3, 0, X3);
  X3.forEach((x, i) => close(b3[i], a3[i], 1e-5, `0.869 vs 1.738 at x ${x}`));
  assert.ok(Math.abs(c3[0] - a3[0]) > 0.05, "plane 1 differs");
  // energy: Σ_{|m|≤7} |c_m|² = 0.2375, against f = 0.25 for every order (Parseval)
  assert.equal(P.harmonics(EUV, zt, Infinity)[0].toFixed(4), "0.2375");
});
