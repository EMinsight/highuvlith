/* Tests for explore/window.js (the process-window toy). Where each expected value comes from:
 *   [engine]  highuvlith ProcessWindowResult.from_profiles (the engine's own window analysis, process.rs) run on the
 *             toy's images recomputed independently with numpy (121 focus planes over ±1.5 nλ/NA², 384 pixels per
 *             period, doses 1 ± 3·step), 2026-12-25; the page's second verify-example re-runs the opening state.
 *   [closed]  a closed form evaluated here from the mask coefficients, not from the code under test.
 *   [core]    a different function of huv-physics.js (aerialModel, imageMetrics, rayleigh) than the window code uses.
 *   [python]  docs/figures/playground/make_window_figure.py, written from the equations (continuous bisection in focus).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, change, click, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics: W, meta } = require(js("explore/window.js"));
const P = require(js("huv-physics.js"));

const near = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what}: ${got} vs ${want} (±${tol})`);
const memo = {};
const run = (p) => memo[JSON.stringify(p)] || (memo[JSON.stringify(p)] = W.analyse(p));

test("opening state: threshold, in-focus window, EL and DOF at 5 % EL", () => {
  const an = run({});
  assert.equal(an.d.pitch.toFixed(4), "186.7742");                 // 2·0.45·193/0.93
  near(an.tStar, 0.334022, 5e-7, "t_s [engine, python]");
  near(an.best.lo, 0.88998, 1e-5, "E_lo(0) [engine]");
  near(an.best.hi, 1.14106, 1e-5, "E_hi(0) [engine]");
  near(an.best.el, 24.725, 1e-3, "EL at best focus [engine]");
  near(an.dof.dof, 375.682, 0.01, "DOF at 5 % EL [python, continuous bisection]");
  near(an.dof.dof, 375.475, 0.5, "DOF at 5 % EL [engine: limits linear between 121 planes, so 0.06 % short]");
  assert.equal(an.dof.full, false);
  near(an.iso.dose, 1, 1e-6, "iso-focal dose [engine 1.000; closed: CD = p/2 at the mean-intensity crossing]");
});

test("the window code's line width agrees with the core's dark-width measurement on a normal image [core]", () => {
  const d = W.derive({});
  const model = W.image(d, 0), prof = W.profile(model, d);
  for (const t of [0.2, 0.3, 0.4, 0.5]) {
    const ours = W.lineCd(model, prof, t).cd;
    const core = P.imageMetrics(model, { pitch: d.pitch, cd: d.cd, threshold: t }).printedCd;
    near(ours, core, 1e-6, `CD at threshold ${t}`);
  }
});

test("Bossung curves are even in focus and CD never rises with dose (no aberrations; constant threshold)", () => {
  for (const p of [{}, { k1: 0.32 }, { duty: 40, step: 8 }, { preset: "hna", k1: 0.4 }]) {
    const an = run(p), n = an.z.length;
    for (let q = 0; q < an.d.doses.length; q++) {
      for (let j = 0; j < n; j++) {
        const a = an.cd[q][j], b = an.cd[q][n - 1 - j];
        assert.ok(Number.isNaN(a) ? Number.isNaN(b) : Math.abs(a - b) < 1e-6, `${JSON.stringify(p)} CD(z) = CD(−z) at dose ${q}, z ${an.z[j]}`);
        if (q > 0 && isFinite(a) && isFinite(an.cd[q - 1][j])) assert.ok(a <= an.cd[q - 1][j] + 1e-9, "CD falls with dose");
      }
    }
    for (let j = 0; j < n; j++) if (isFinite(an.lo[j])) near(an.lo[j], an.lo[n - 1 - j], 1e-9, "window even in focus");
  }
});

test("the matched dipole is two-beam imaging: flat Bossung curves, EL from the two-beam closed form [closed]", () => {
  const an = run({ k1: 0.32, illum: "matched" });
  const c0 = 0.5, c1 = 1 / Math.PI;                 // 1:1 mask: c₀ = 1 − w/p, |c₁| = sin(π/2)/π
  const a = c0 * c0 + c1 * c1, b = 2 * c0 * c1;      // I = a − b·cos(2πx/p) at every focus
  const s = Math.sin(0.05 * Math.PI);                // CD = (1 ± 0.1)·p/2 → I = a ± b·sin(0.05π)
  const el = (200 * (1 / (a - b * s) - 1 / (a + b * s))) / (1 / (a - b * s) + 1 / (a + b * s));
  assert.equal(el.toFixed(3), "28.347");
  an.lo.forEach((v, j) => { near(v, an.best.lo, 1e-9, "flat lower limit"); near(W.elPct(v, an.hi[j]), el, 1e-6, "EL at every focus"); });
  an.cd.forEach((row) => row.forEach((v) => near(v, row[60], 1e-8, "flat Bossung curve (bisection precision)")));
  near(an.tStar, a, 1e-12, "t_s = a: the in-focus image at x = p/4");
  assert.equal(an.dof.full, true);
  assert.equal(an.iso.kind, "all");
});

test("tighter k₁ shrinks the window [engine]", () => {
  const an = run({ k1: 0.32 });
  near(an.best.el, 7.203, 1e-3, "EL at best focus");
  near(an.dof.dof, 153.231, 0.01, "DOF at 5 % EL [python]");
  near(an.dof.dof, 152.945, 0.5, "DOF at 5 % EL [engine]");
});

test("same k₁ and σ at EUV NA 0.33 and 0.55: same in-focus window, DOF shrinks with λ/NA² [engine, core]", () => {
  const lo = run({ preset: "euv", k1: 0.4 }), hi = run({ preset: "hna", k1: 0.4 });
  near(lo.best.el, 20.097, 1e-3, "EL at NA 0.33 [engine]");
  near(hi.best.el, lo.best.el, 1e-9, "in focus the image depends on k₁, σ and the duty cycle only");
  near(lo.dof.dof, 236.560, 0.01, "DOF NA 0.33 [python]");
  near(lo.dof.dof, 236.443, 0.5, "DOF NA 0.33 [engine]");
  near(hi.dof.dof, 81.045, 0.01, "DOF NA 0.55 [python]");
  near(hi.dof.dof, 81.041, 0.2, "DOF NA 0.55 [engine]");
  const k2lo = lo.dof.dof / lo.d.unit, k2hi = hi.dof.dof / hi.d.unit;
  assert.equal(k2lo.toFixed(2), "1.91");
  assert.equal(k2hi.toFixed(2), "1.82");
  // Paraxially the two would be equal; the exact defocus phase grows faster at high NA. The core's quarter-wave
  // exact/paraxial DOF ratios predict the size of that shortfall to within a percent [core].
  const q = (na) => { const r = P.rayleigh({ wavelength: 13.5, na, k1: 0.4, k2: 1 }); return r.dofExact / r.dofParaxial; };
  near(k2hi / k2lo, q(0.55) / q(0.33), 0.01, "non-paraxial shortfall");
  assert.equal((q(0.55) / q(0.33)).toFixed(3), "0.944");
  assert.equal((k2hi / k2lo).toFixed(3), "0.952");
});

test("iso-focal dose [engine; closed]", () => {
  near(run({ k1: 0.6 }).iso.dose, 0.8947778, 2e-6, "k₁ 0.6: source points near the axis pass both first orders [engine]");
  // Sparse lines: no source point passes both first orders, so I(p/4; z) is the same at every focus and the
  // flattest curve is the dose at which the line prints at half the pitch: E = t_s / I(p/4; 0) [closed, core].
  const an = run({ duty: 40, step: 8 }), d = an.d;
  const m = P.aerialModel({ wavelength: 193, na: 0.93, pitch: d.pitch, cd: d.cd, sigmaOut: 0.7, sourceCount: 41 });
  near(an.iso.dose, an.tStar / m.at(d.pitch / 4), 1e-6, "sparse-line iso-focal dose");
  near(an.iso.cd, d.pitch / 2, 1e-4, "iso-focal CD = p/2");
  assert.equal(an.iso.dose.toFixed(2), "0.79");
});

test("scenario numbers quoted in the notes", () => {
  const notes = Object.fromEntries(meta.scenarios.map((s) => [s.id, s.note]));
  const t = run({ k1: 0.32 }), o = run({});
  assert.match(notes.tight, new RegExp(`${t.best.el.toFixed(1)} % EL`));
  assert.match(notes.tight, new RegExp(`${t.dof.dof.toFixed(0)} nm`));
  assert.match(notes.tight, new RegExp(`${o.best.el.toFixed(1)} % and ${o.dof.dof.toFixed(0)} nm`));
  assert.match(notes.tight, new RegExp(`${t.d.pitch.toFixed(0)} nm pitch`));
  assert.match(notes.dipole, new RegExp(`${run({ k1: 0.32, illum: "matched" }).best.el.toFixed(1)} %`));
  const e = run({ preset: "euv", k1: 0.4 }), h = run({ preset: "hna", k1: 0.4 });
  assert.match(notes.euv, new RegExp(`${e.d.pitch.toFixed(1)} nm pitch`));
  assert.match(notes.euv, new RegExp(`${e.dof.dof.toFixed(0)} nm of focus`));
  assert.match(notes.euv, new RegExp(`${(e.dof.dof / e.d.unit).toFixed(2)} λ/NA²`));
  assert.match(notes.hna, new RegExp(`${h.d.pitch.toFixed(1)} nm pitch`));
  assert.match(notes.hna, new RegExp(`${h.best.el.toFixed(1)} % EL`));
  assert.match(notes.hna, new RegExp(`${h.dof.dof.toFixed(0)} nm`));
  assert.match(notes.hna, new RegExp(`${(h.dof.dof / h.d.unit).toFixed(2)} λ/NA²`));
  assert.match(notes.sparse, new RegExp(`moves down to ${run({ duty: 40, step: 8 }).iso.dose.toFixed(2)}`));
});

test("mounts, reads out, deep-links and restores", () => {
  const env = mountExplorer("explore/window.js", { search: "?calc=window&k1=0.32" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  let t = tiles(env.root);
  assert.equal(t["EL at best focus"], "7.2 %");
  assert.equal(t["DOF at the required EL"], "153 nm");
  input(env, field(env.root, "k₁"), "0.45");
  t = tiles(env.root);
  assert.equal(t["EL at best focus"], "24.7 %");
  assert.equal(t["DOF at the required EL"], "376 nm");
  assert.equal(t["Iso-focal dose"], "1.000");
  assert.equal(t["λ/NA² for scale"], "223 nm");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=window");
  const probe = env.root.querySelector(".huv-plot__probe");
  input(env, probe, "60");
  assert.match(probe.getAttribute("aria-valuetext"), /^focus .* nm: CD at dose 0\.850 .* nm, .* in-spec dose 0\.\d{3} to 1\.\d{3}$/);
  // Every control round-trips through the link.
  change(env, field(env.root, "Wavelength preset"), "hna");
  change(env, field(env.root, "Illumination"), "dipole");
  input(env, field(env.root, "σ inner"), "0.6");
  input(env, field(env.root, "Line width"), "45");
  input(env, field(env.root, "CD tolerance"), "8");
  input(env, field(env.root, "Exposure latitude"), "6");
  input(env, field(env.root, "Dose step"), "4");
  const url = env.win.history.entries.at(-1);
  assert.equal(url, "/highuvlith/playground/?calc=window&preset=hna&illum=dipole&sin=0.6&duty=45&tol=8&el=6&step=4");
  const back = mountExplorer("explore/window.js", { search: url.slice(url.indexOf("?")) });
  assert.deepEqual(tiles(back.root), tiles(env.root));
  assert.equal(field(back.root, "Numerical aperture").value, "0.55");
});

test("an unresolved grating says so in words instead of drawing a window", () => {
  const env = mountExplorer("explore/window.js", { search: "?calc=window&k1=0.25&sout=0.5" });
  const msg = env.root.querySelector(".huv-calc__message");
  assert.equal(msg.hidden, false);
  assert.match(msg.textContent, /no line prints/);
  assert.equal(tiles(env.root)["EL at best focus"], "none");
});

test("every scenario applies and its button is marked", () => {
  const env = mountExplorer("explore/window.js", { search: "" });
  assert.ok(meta.scenarios.length >= 3 && meta.scenarios.length <= 5);
  for (const s of meta.scenarios) {
    click(env, env.root.querySelector(`[data-scenario="${s.id}"]`));
    assert.equal(env.root.querySelector(`[data-scenario="${s.id}"]`).getAttribute("aria-current"), "true");
    assert.match(env.root.querySelector(".huv-scenario-note").textContent, new RegExp("^" + s.label + ": "));
    const want = run(Object.assign({}, s.params));
    assert.equal(tiles(env.root)["EL at best focus"], want.best.el > 0 ? want.best.el.toFixed(1) + " %" : "none", s.id);
  }
});

test("numbers the page quotes (docs/playground/process-window.md)", () => {
  const o = run({});
  assert.equal(o.d.pitch.toFixed(1), "186.8");
  assert.equal(o.d.cd.toFixed(1), "93.4");
  assert.equal(o.best.el.toFixed(1), "24.7");
  assert.equal(o.best.el.toFixed(3), "24.725");
  assert.equal(o.best.lo.toFixed(3), "0.890");
  assert.equal(o.best.hi.toFixed(3), "1.141");
  assert.equal(o.dof.dof.toFixed(0), "376");
  assert.equal(o.iso.dose.toFixed(3), "1.000");
  const t = run({ k1: 0.32 });
  assert.deepEqual([t.d.pitch.toFixed(0), t.best.el.toFixed(1), t.dof.dof.toFixed(0)], ["133", "7.2", "153"]);
  const m = run({ k1: 0.32, illum: "matched" });
  assert.deepEqual([m.best.el.toFixed(1), m.best.el.toFixed(3)], ["28.3", "28.347"]);
  const e = run({ preset: "euv", k1: 0.4 }), h = run({ preset: "hna", k1: 0.4 });
  assert.deepEqual([e.best.el.toFixed(1), e.dof.dof.toFixed(0), h.dof.dof.toFixed(0)], ["20.1", "237", "81"]);
  assert.equal(run({ duty: 40, step: 8 }).iso.dose.toFixed(2), "0.79");
  // The Resolution calculator's quarter-wave DOFs quoted in the Verify table (k₂ = 1; k₁ does not enter).
  const r = (na) => P.rayleigh({ wavelength: 13.5, na, k1: 0.3, k2: 1 });
  assert.deepEqual([r(0.55).dofExact.toFixed(2), r(0.55).dofParaxial.toFixed(2), r(0.33).dofExact.toFixed(2), r(0.33).dofParaxial.toFixed(2)],
    ["40.95", "44.63", "120.49", "123.97"]);
  // The neck of the opening window lies past ±250 nm: EL there is far below the in-focus value and rises again at the edge.
  const elAt = (zt) => { const j = o.z.findIndex((z) => z >= zt); return W.elPct(o.lo[j], o.hi[j]); };
  assert.ok(elAt(280) < 3 && elAt(o.z.at(-1)) > elAt(280) && elAt(250) < 5);
});
