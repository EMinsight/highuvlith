/* explore/window.js — Process window: Bossung curves and the focus–exposure window of a line/space grating
 * (owner: e1). A closed-form teaching toy, not the Rust engine: the core 1-D scalar Abbe image
 * (HUVPhysics.aerialModel, thin mask, 41 source points on one pupil diameter, exact defocus phase) read by a
 * constant-threshold resist. No aberrations, no flare, no resist blur.
 *
 * Exports: name, physics { derive(p), image(d, z), profile(model, d), lineCd(model, prof, t), limitsAt(model, prof, d),
 *          analyse(p), elCurve(lo, hi), dofAtEl(an, el), isofocal(an), elPct(lo, hi) }, meta { title, needs, scenarios },
 *          init(root, link, kit).
 * Deep link: ?calc=window&scenario=<id>&preset=<id>&na=<NA>&illum=conv|matched|dipole&sout=<σ>&sin=<σ>&k1=<k₁>
 *            &duty=<line % of pitch>&tol=<±CD %>&el=<required EL %>&step=<dose step %>
 *
 * Model (docs/playground/process-window.md "The model"). Relative dose E (E = 1 prints the target CD in focus);
 * a point clears where E·I(x) ≥ tₛ, so the printed edge is the contour I = tₛ/E. The line is the dark region
 * around x = 0; because the image is even in x, its width at threshold T is CD = 2·x₁(T), x₁(T) = the first x ≥ 0
 * with I(x) ≥ T. x₁ only grows with T, and x₁(T) lies in [a, b] exactly when M(a) < T ≤ M(b), M(c) = max of I over
 * [0, c] (the running maximum; M = I for an image rising from the line centre). Hence, with the spec
 * CD ∈ [w(1 − tol), w(1 + tol)] and tₛ = M₀(w/2):
 *     E_lo(z) = tₛ / M_z(w(1 + tol)/2),   E_hi(z) = tₛ / M_z(w(1 − tol)/2),
 * and CD never rises with dose. EL = (E_hi − E_lo) / ½(E_hi + E_lo) (the engine's definition); DOF at an EL is
 * the longest focus extent of a rectangle inside the window whose EL reaches it; the iso-focal dose minimizes
 * max_z CD − min_z CD over the focus samples where every Bossung dose prints (the engine's definitions).
 *
 * Pinned sample points (tests/explore-window.test.mjs; make_window_figure.py asserts the same values):
 *   opening state, ArF 193 nm, NA 0.93, conventional σ 0.7, k₁ 0.45 (p 186.77 nm), 1:1, ±10 %, 5 % EL:
 *     tₛ = 0.334022, in-focus dose window 0.88998–1.14106, EL at best focus 24.725 %, DOF at 5 % EL 375.68 nm
 *   k₁ 0.32: EL 7.203 %, DOF 153.23 nm · EUV NA 0.33 / 0.55 at k₁ 0.40: EL 20.097 %, DOF 236.56 / 81.05 nm
 *   k₁ 0.60: iso-focal dose 0.89478 · lines 40 % of the pitch: iso-focal dose tₛ/I(p/4) = 0.786
 *   matched dipole (σ = 1/(4k₁)), 1:1, ±10 %: EL 28.347 % at every focus (two-beam closed form 2·b·sin(0.05π)/a)
 */
(function (root, factory) {
  "use strict";
  var node = typeof module === "object" && module.exports;
  // The core physics (huv-physics.js) is read when first needed, never at load time.
  var mod = factory(function () { return node ? require("../huv-physics.js") : root.HUVPhysics; });
  if (node) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function (core) {
  "use strict";

  var NZ = 121;       // focus samples over ±range
  var NX = 96;        // profile intervals over half a period [0, p/2]
  var DOSES = 7;      // Bossung curves: E = 1 + (k − 3)·step
  var SOURCES = 41;   // the core toy's source sampling
  var REFINE = 8;     // the rectangle search runs on a REFINE× finer focus grid (limits linear between samples)

  function preset(id) {
    var list = core().PRESETS;
    for (var i = 0; i < list.length; i++) if (list[i].id === id) return list[i];
    return null;
  }

  function elPct(lo, hi) { return hi > lo && hi + lo > 0 ? (200 * (hi - lo)) / (hi + lo) : 0; }

  /* Plain parameters → the derived set every other function takes. p: { preset, na, illum, sout, sin, k1, duty (%),
     tol (%), el (%), step (%) }; missing values take the opening state. */
  function derive(p) {
    var pr = preset(p.preset || "arf") || preset("arf");
    var na = p.na === undefined ? pr.na : p.na;
    var n = pr.n;
    var k1 = p.k1 === undefined ? 0.45 : p.k1;
    var lambda = pr.wavelength;
    var pitch = (2 * k1 * lambda) / na;
    var duty = (p.duty === undefined ? 50 : p.duty) / 100;
    var tol = (p.tol === undefined ? 10 : p.tol) / 100;
    var illum = p.illum || "conv";
    var sout = p.sout === undefined ? 0.7 : p.sout;
    var sin = p.sin === undefined ? 0.5 : p.sin;
    var matched = 1 / (4 * k1); // λ/(2p·NA): each pole then sends orders 0 and −1 symmetric about the pupil centre
    var sigmaIn = illum === "conv" ? 0 : illum === "matched" ? matched : Math.min(sin, sout);
    var sigmaOut = illum === "matched" ? matched : sout;
    var unit = lambda / (na * na);
    var step = (p.step === undefined ? 5 : p.step) / 100;
    var doses = [];
    for (var k = 0; k < DOSES; k++) doses.push(1 + (k - (DOSES - 1) / 2) * step);
    return {
      preset: pr.id, wavelength: lambda, na: na, n: n, k1: k1, pitch: pitch, cd: duty * pitch, duty: duty,
      cdLo: duty * pitch * (1 - tol), cdHi: duty * pitch * (1 + tol), tol: tol, illum: illum,
      sigmaIn: sigmaIn, sigmaOut: sigmaOut, matched: matched, unit: unit,
      range: 1.5 * n * unit, // half-width of the focus range shown: 1.5 nλ/NA² (the defocus phase scales with nλ/NA²)
      el: (p.el === undefined ? 5 : p.el) / 100, step: step, doses: doses
    };
  }

  function image(d, z) {
    return core().aerialModel({ wavelength: d.wavelength, n: d.n, na: d.na, pitch: d.pitch, cd: d.cd,
      sigmaIn: d.sigmaIn, sigmaOut: d.sigmaOut, sourceCount: SOURCES, defocus: z });
  }

  /* The image on [0, p/2] (NX intervals) and its running maximum. */
  function profile(model, d) {
    var xs = new Float64Array(NX + 1), I = new Float64Array(NX + 1), M = new Float64Array(NX + 1);
    var run = -Infinity;
    for (var i = 0; i <= NX; i++) {
      xs[i] = (d.pitch / 2) * (i / NX);
      I[i] = model.at(xs[i]);
      run = Math.max(run, I[i]);
      M[i] = run;
    }
    return { xs: xs, I: I, M: M, h: d.pitch / 2 / NX };
  }

  /* M(c): the running maximum of I over [0, c], exact at c. */
  function runMax(model, prof, c) {
    var j = Math.min(NX, Math.floor(c / prof.h));
    var m = model.at(c);
    for (var i = 0; i <= j; i++) if (prof.xs[i] < c && prof.I[i] > m) m = prof.I[i];
    return m;
  }

  /* Printed line width at intensity threshold t: 2·x₁(t). NaN with why = "open" (I(0) ≥ t: no line) or
     "merged" (I < t over the whole half period: the space closed). Crossing refined by bisection. */
  function lineCd(model, prof, t) {
    if (prof.I[0] >= t) return { cd: NaN, why: "open" };
    if (prof.M[NX] < t) return { cd: NaN, why: "merged" };
    var i = 1;
    while (prof.I[i] < t) i++;
    var a = prof.xs[i - 1], b = prof.xs[i];
    for (var it = 0; it < 30; it++) {
      var mid = 0.5 * (a + b);
      if (model.at(mid) < t) a = mid; else b = mid;
    }
    return { cd: a + b, why: "" };
  }

  /* In-spec relative-dose interval at one focus: [tₛ/M(cdHi/2), tₛ/M(cdLo/2)], or NaNs if empty. */
  function limitsAt(model, prof, d, tStar) {
    var tLo = runMax(model, prof, d.cdLo / 2); // smallest threshold that still prints ≥ cdLo … (exclusive)
    var tHi = runMax(model, prof, d.cdHi / 2); // … largest threshold that prints ≤ cdHi
    if (!(tHi > tLo) || !(tLo > 0)) return { lo: NaN, hi: NaN };
    return { lo: tStar / tHi, hi: tStar / tLo };
  }

  /* The window's limits on a REFINE× finer focus grid, linear between samples (NaN where either end is). */
  function refine(z, lo, hi) {
    var rz = [], rlo = [], rhi = [], n = z.length;
    for (var j = 0; j < n; j++) {
      var steps = j === n - 1 ? 1 : REFINE;
      for (var s = 0; s < steps; s++) {
        var u = s / REFINE, j1 = Math.min(n - 1, j + 1);
        rz.push(z[j] + u * (z[j1] - z[j]));
        rlo.push(u === 0 ? lo[j] : lo[j] + u * (lo[j1] - lo[j]));
        rhi.push(u === 0 ? hi[j] : hi[j] + u * (hi[j1] - hi[j]));
      }
    }
    return { z: rz, lo: rlo, hi: rhi, h: (z[1] - z[0]) / REFINE };
  }

  /* Largest-EL rectangle of focus extent F inside the window (the engine's best_rectangle on the refined grid):
     every start sample, the end interpolated; sliding maximum of lo and minimum of hi. Null if none fits. */
  function bestRect(g, F) {
    var n = g.z.length, L = Math.floor(F / g.h + 1e-9), u = F / g.h - L;
    if (u < 1e-9) u = 0;
    if (L > n - 1 || (L === n - 1 && u > 0)) return null;
    var qa = [], qb = [], ha = 0, hb = 0, lastBad = -1, best = null;
    for (var j = 0; j < n; j++) {
      if (!(isFinite(g.lo[j]) && isFinite(g.hi[j]))) lastBad = j;
      while (qa.length > ha && g.lo[qa[qa.length - 1]] <= g.lo[j]) qa.pop();
      qa.push(j);
      while (qb.length > hb && g.hi[qb[qb.length - 1]] >= g.hi[j]) qb.pop();
      qb.push(j);
      var i = j - L;
      if (i < 0) continue;
      while (qa[ha] < i) ha++;
      while (qb[hb] < i) hb++;
      if (lastBad >= i) continue;
      var a = g.lo[qa[ha]], b = g.hi[qb[hb]];
      if (u > 0) {
        if (j + 1 >= n || !(isFinite(g.lo[j + 1]) && isFinite(g.hi[j + 1]))) continue;
        a = Math.max(a, g.lo[j] + u * (g.lo[j + 1] - g.lo[j]));
        b = Math.min(b, g.hi[j] + u * (g.hi[j + 1] - g.hi[j]));
      }
      if (!(b > a)) continue;
      var e = elPct(a, b);
      if (!best || e > best.el) best = { el: e, z1: g.z[i], z2: g.z[i] + F, lo: a, hi: b };
    }
    return best;
  }

  /* EL against DOF: the best rectangle's EL (%) for `count` extents from 0 to the full range (0 where none fits).
     It never rises with the extent: a longer focus range only adds constraints. */
  function elCurve(g, count) {
    var span = g.z[g.z.length - 1] - g.z[0], dof = [], el = [];
    for (var k = 0; k < count; k++) {
      var F = (span * k) / (count - 1), r = bestRect(g, F);
      dof.push(F);
      el.push(r ? r.el : 0);
    }
    return { dof: dof, el: el };
  }

  /* DOF at a required EL (%): the largest extent whose best rectangle reaches it (bisection, like the engine's
     dof_at_el). Returns { dof, z1, z2, lo, hi, el, full } (full = the whole range shown qualifies) or null. */
  function dofAtEl(g, elReq) {
    var span = g.z[g.z.length - 1] - g.z[0];
    var ok = function (F) { var r = bestRect(g, F); return r && r.el >= elReq ? r : null; };
    var first = ok(0);
    if (!first) return null;
    var all = ok(span);
    if (all) { all.dof = span; all.full = true; return all; }
    var a = 0, b = span, best = first;
    for (var it = 0; it < 50 && b - a > 1e-7 * span; it++) {
      var mid = 0.5 * (a + b), r = ok(mid);
      if (r) { a = mid; best = r; } else b = mid;
    }
    best.dof = a;
    best.full = false;
    return best;
  }

  /* Polish a grid rectangle in continuous focus: take the window's limits from fresh images at the two ends (and
     from the focus samples between them) and bisect the extent within ±2 focus steps. The toy's window is even in
     focus (no aberrations), so a rectangle the grid search centred within a step of z = 0 is centred on it. */
  function polish(an, r, elReq) {
    var h = an.z[1] - an.z[0], n = an.z.length, d = an.d, c = 0.5 * (r.z1 + r.z2);
    if (Math.abs(c) <= h) c = 0;
    function at(F) {
      var z1 = c - F / 2, z2 = c + F / 2, a = -Infinity, b = Infinity;
      if (z1 < an.z[0] - 1e-9 || z2 > an.z[n - 1] + 1e-9) return null;
      [z1, z2].forEach(function (z) {
        var m = image(d, z), L = limitsAt(m, profile(m, d), d, an.tStar);
        a = Math.max(a, L.lo); b = Math.min(b, L.hi);
      });
      for (var j = 0; j < n; j++) if (an.z[j] > z1 && an.z[j] < z2) { a = Math.max(a, an.lo[j]); b = Math.min(b, an.hi[j]); }
      return b > a ? { el: elPct(a, b), z1: z1, z2: z2, lo: a, hi: b } : null;
    }
    var lo = Math.max(0, r.dof - 2 * h), hi = r.dof + 2 * h, best = at(lo), top = at(hi);
    if (!best || best.el < elReq || (top && top.el >= elReq)) return r;
    for (var it = 0; it < 40 && hi - lo > 1e-6; it++) {
      var mid = 0.5 * (lo + hi), q = at(mid);
      if (q && q.el >= elReq) { lo = mid; best = q; } else hi = mid;
    }
    best.dof = lo;
    best.full = false;
    return best;
  }

  /* Iso-focal dose: minimizes the CD range over the focus samples where every Bossung dose prints (the engine's
     iso_focal_dose definition), searched over the Bossung dose range: a 41-point grid, then golden section. */
  function isofocal(an) {
    var d = an.d, support = [];
    for (var j = 0; j < an.z.length; j++) {
      var all = true;
      for (var q = 0; q < d.doses.length; q++) if (!isFinite(an.cd[q][j])) { all = false; break; }
      if (all) support.push(j);
    }
    if (support.length < 3) return { kind: "none" };
    function spread(E) {
      var mn = Infinity, mx = -Infinity;
      for (var s = 0; s < support.length; s++) {
        var j = support[s], c = lineCd(an.models[j], an.profiles[j], an.tStar / E).cd;
        if (!isFinite(c)) return Infinity;
        mn = Math.min(mn, c); mx = Math.max(mx, c);
      }
      return mx - mn;
    }
    var e0 = d.doses[0], e1 = d.doses[d.doses.length - 1], G = 41, best = 0, vals = [];
    for (var g = 0; g < G; g++) {
      vals.push(spread(e0 + ((e1 - e0) * g) / (G - 1)));
      if (vals[g] < vals[best]) best = g;
    }
    var worst = Math.max.apply(null, vals);
    if (worst <= 1e-6 * d.cd) return { kind: "all", spread: worst, support: support.length };
    var a = e0 + ((e1 - e0) * Math.max(0, best - 1)) / (G - 1), b = e0 + ((e1 - e0) * Math.min(G - 1, best + 1)) / (G - 1);
    var r = 0.5 * (Math.sqrt(5) - 1), x1 = b - r * (b - a), x2 = a + r * (b - a), f1 = spread(x1), f2 = spread(x2);
    for (var it = 0; it < 40; it++) {
      if (f1 <= f2) { b = x2; x2 = x1; f2 = f1; x1 = b - r * (b - a); f1 = spread(x1); }
      else { a = x1; x1 = x2; f1 = f2; x2 = a + r * (b - a); f2 = spread(x2); }
    }
    var E = 0.5 * (a + b);
    var edge = best === 0 || best === G - 1;
    var mid = (an.z.length - 1) / 2;
    return { kind: edge ? "edge" : "ok", dose: E, spread: spread(E), support: support.length, low: best === 0,
      cd: lineCd(an.models[mid], an.profiles[mid], an.tStar / E).cd };
  }

  /* Everything the widget draws, for one parameter set. */
  function analyse(p) {
    var d = p.pitch ? p : derive(p);
    var z = [], models = [], profiles = [], lo = [], hi = [], cd = [], why = [];
    for (var q = 0; q < d.doses.length; q++) { cd.push([]); why.push([]); }
    var m0 = image(d, 0), prof0 = profile(m0, d);
    var tStar = runMax(m0, prof0, d.cd / 2);
    for (var j = 0; j < NZ; j++) {
      var zj = -d.range + (2 * d.range * j) / (NZ - 1);
      var m = image(d, zj), prof = profile(m, d), lim = limitsAt(m, prof, d, tStar);
      z.push(zj); models.push(m); profiles.push(prof); lo.push(lim.lo); hi.push(lim.hi);
      for (q = 0; q < d.doses.length; q++) {
        var r = lineCd(m, prof, tStar / d.doses[q]);
        cd[q].push(r.cd); why[q].push(r.why);
      }
    }
    var an = { d: d, z: z, models: models, profiles: profiles, lo: lo, hi: hi, cd: cd, why: why, tStar: tStar,
      resolved: m0.passesFirstOrder, contrast: (prof0.M[NX] - minOf(prof0.I)) / (prof0.M[NX] + minOf(prof0.I)) };
    var mid = (NZ - 1) / 2;
    an.best = { z: 0, lo: lo[mid], hi: hi[mid], el: elPct(lo[mid], hi[mid]) };
    an.grid = refine(z, lo, hi);
    an.curve = elCurve(an.grid, NZ);
    an.dof = dofAtEl(an.grid, 100 * d.el);
    if (an.dof && !an.dof.full) an.dof = polish(an, an.dof, 100 * d.el);
    an.iso = isofocal(an);
    return an;
  }

  function minOf(a) { var m = Infinity; for (var i = 0; i < a.length; i++) m = Math.min(m, a[i]); return m; }

  var physics = { derive: derive, image: image, profile: profile, runMax: runMax, lineCd: lineCd, limitsAt: limitsAt,
    refine: refine, bestRect: bestRect, polish: polish, elCurve: elCurve, dofAtEl: dofAtEl, isofocal: isofocal, analyse: analyse, elPct: elPct, NZ: NZ, NX: NX };

  var meta = {
    title: "Process window",
    needs: ["plots"],
    scenarios: [
      { id: "tight", label: "Tight k₁", params: { k1: 0.32 },
        note: "The same σ 0.7 source at k₁ 0.32 (a 133 nm pitch): the window shrinks to 7.2 % EL in focus and 153 nm of focus at 5 % EL, against 24.7 % and 376 nm at the opening k₁ 0.45." },
      { id: "dipole", label: "Matched dipole", params: { k1: 0.32, illum: "matched" },
        note: "Two poles at σ = 1/(4k₁) send the zeroth and one first order through the pupil at equal distances from its centre, so defocus delays both alike: the Bossung curves are flat and the window is 28.3 % tall at every focus shown." },
      { id: "euv", label: "EUV, NA 0.33", params: { preset: "euv", k1: 0.4 },
        note: "k₁ 0.40 at 13.5 nm and NA 0.33 (a 32.7 nm pitch): 237 nm of focus at 5 % EL, which is 1.91 λ/NA²." },
      { id: "hna", label: "High-NA EUV", params: { preset: "hna", k1: 0.4 },
        note: "The same k₁ at NA 0.55 (a 19.6 nm pitch): the in-focus window is the same 20.1 % EL, but the depth of focus falls to 81 nm, 1.82 λ/NA². It shrinks as λ/NA², and a little more because the exact defocus phase outgrows the paraxial one at high NA." },
      { id: "sparse", label: "Sparse lines", params: { duty: 40, step: 8 },
        note: "Lines 40 % of the pitch: the iso-focal dose, where the CD changes least through focus, moves down to 0.79, where the line prints at half the pitch, well over size, and the 5 % EL rectangle sits against the bottom of the window." }
    ]
  };

  var ILLUM = [["conv", "Conventional (a disc, σ outer)"], ["matched", "Dipole matched to the pitch"], ["dipole", "Dipole (σ inner to σ outer)"]];
  var SOUT_HINT = "the radius of the disc, or the outer edge of the poles", SIN_HINT = "used only by the σ inner to σ outer dipole";
  var UNDER = 1, OVER = 2, NOMINAL = 7, WINDOW = 3, RECT = 8; // series slots

  function init(root, link, kit) {
    var box = kit.card(root, "Process window (teaching toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var touch = run.touch;
    var P = core();

    function usePreset(id) {
      var pr = preset(id);
      if (!pr) return;
      presetSel.set(id);
      na.setLimits(0.2, Math.min(1.5, +(pr.n - 0.02).toFixed(2)), 0.01);
      na.set(pr.na);
    }
    var presetSel = kit.selectField({
      label: "Wavelength preset (* = illustrative NA)",
      options: P.PRESETS.map(function (q) { return [q.id, q.label + (q.illustrative ? " *" : "")]; }),
      value: "arf",
      onChange: function (id) { usePreset(id); touch(); }
    });
    var na = kit.rangeField({ label: "Numerical aperture NA", min: 0.2, max: 0.98, step: 0.01, value: 0.93, onInput: touch,
      hint: "the preset sets λ and the medium index; NA stays below it" });
    var illum = kit.selectField({ label: "Illumination", options: ILLUM, value: "conv", onChange: touch });
    var sout = kit.rangeField({ label: "σ outer", min: 0.1, max: 1, step: 0.01, value: 0.7, onInput: touch, hint: SOUT_HINT });
    var sin = kit.rangeField({ label: "σ inner (dipole only)", min: 0, max: 1, step: 0.01, value: 0.5, onInput: touch, hint: SIN_HINT });
    var k1 = kit.rangeField({ label: "k₁ of the half-pitch", min: 0.25, max: 0.8, step: 0.01, value: 0.45, onInput: touch,
      hint: "sets the pitch to 2·k₁·λ/NA" });
    var duty = kit.rangeField({ label: "Line width", unit: "% of pitch", min: 20, max: 70, step: 1, value: 50, onInput: touch,
      hint: "the mask line, also the target CD" });
    var tol = kit.rangeField({ label: "CD tolerance ±", unit: "%", min: 2, max: 20, step: 1, value: 10, onInput: touch });
    var el = kit.rangeField({ label: "Exposure latitude required", unit: "%", min: 1, max: 30, step: 0.5, value: 5, onInput: touch,
      hint: "the DOF readout is the widest window rectangle this tall" });
    var step = kit.rangeField({ label: "Dose step between Bossung curves", unit: "%", min: 1, max: 10, step: 0.5, value: 5, onInput: touch,
      hint: "seven curves, centred on the dose-to-size" });

    var out = kit.tiles([["el", "EL at best focus"], ["dof", "DOF at the required EL"], ["iso", "Iso-focal dose"],
      ["unit", "λ/NA² for scale"], ["geom", "Pitch"]]);
    var msg = kit.message();
    var speak = kit.announcer();
    var an = null;

    var key = kit.legend([[UNDER, "under-dose (E < 1)", "dashed"], [NOMINAL, "dose-to-size E = 1"], [OVER, "over-dose (E > 1)"],
      [WINDOW, "CD tolerance band; in-spec window", "square"], [RECT, "rectangle at the required EL", "dashed"],
      [null, "iso-focal dose (grey)", "dashed"]]);
    var plot = kit.linePlot({
      root: root, label: "Bossung curves and the focus–exposure window", xLabel: "focus z (nm)", height: "30rem",
      panels: [{ yLabel: "printed CD (nm)" }, { yLabel: "relative dose E" }],
      readout: function (i) {
        var rows = an.d.doses.map(function (E, q) {
          var c = an.cd[q][i];
          return [colorOf(E), E < 1, isFinite(c) ? kit.nm(c) : an.why[q][i] === "open" ? "no line" : "space closed", "CD at dose " + kit.fixed(E, 3)];
        });
        rows.push([WINDOW, false, isFinite(an.lo[i]) ? kit.fixed(an.lo[i], 3) + " to " + kit.fixed(an.hi[i], 3) : "none", "in-spec dose"]);
        return { title: "focus " + kit.minus(kit.fixed(an.z[i], 0)) + " nm", rows: rows };
      }
    });
    var elPlot = kit.linePlot({
      root: root, label: "Exposure latitude against depth of focus", xLabel: "depth of focus (nm)", height: "13rem",
      panels: [{ yLabel: "EL (%)" }],
      readout: function (i) {
        return { title: "DOF " + kit.fixed(an.curve.dof[i], 0) + " nm", rows: [[WINDOW, false, kit.fixed(an.curve.el[i], 1) + " %", "best EL"]] };
      }
    });
    var table = kit.dataTable("Bossung curves and the in-spec doses, every tenth focus sample", ["Focus (nm)"], "Show the Bossung curves and window as a table");
    var elTable = kit.dataTable("Exposure latitude against depth of focus", ["DOF (nm)", "Best EL (%)"], "Show EL against DOF as a table");

    kit.layout(box, {
      readouts: [out, msg, speak],
      main: [key, plot, kit.hint("H" + kit.HINT.slice(1)), elPlot],
      side: [kit.controls("Process-window inputs", [
        kit.group("Optics", [presetSel, na, illum, sout, sin]),
        kit.group("Pattern", [k1, duty]),
        kit.group("Specification", [tol, el, step])
      ])],
      after: [table, elTable]
    });

    var presetField = { get: presetSel.get, set: usePreset };
    run.write = kit.linkFields("window", link, {
      fields: [
        ["preset", presetField, function () { return "arf"; }, function (v) { return preset(v) ? v : undefined; }],
        ["na", na, function () { var q = preset(presetSel.get()); return q ? q.na : undefined; }],
        ["illum", illum, function () { return "conv"; }, function (v) { return v === "matched" || v === "dipole" || v === "conv" ? v : undefined; }],
        ["sout", sout, function () { return 0.7; }],
        ["sin", sin, function () { return 0.5; }],
        ["k1", k1, function () { return 0.45; }],
        ["duty", duty, function () { return 50; }],
        ["tol", tol, function () { return 10; }],
        ["el", el, function () { return 5; }],
        ["step", step, function () { return 5; }]
      ]
    });

    function colorOf(E) { return Math.abs(E - 1) < 1e-9 ? NOMINAL : E < 1 ? UNDER : OVER; }

    update = function () {
      var p = { preset: presetSel.get(), na: na.get(), illum: illum.get(), sout: sout.get(), sin: sin.get(), k1: k1.get(),
        duty: duty.get(), tol: tol.get(), el: el.get(), step: step.get() };
      an = analyse(p);
      var d = an.d, pc = 100 * d.el, R = d.range;
      sin.setHint(d.illum === "dipole" ? "the inner edge of the two poles" : SIN_HINT);
      sout.setHint(d.illum === "matched" ? "not used: the matched poles sit at λ/(2p·NA) = " + kit.fixed(d.matched, 3) : SOUT_HINT);

      // Tiles.
      var best = an.best, dof = an.dof, iso = an.iso;
      out.set.el(best.el > 0 ? kit.fixed(best.el, 1) + " %" : "none",
        best.el > 0 ? "dose " + kit.fixed(best.lo, 3) + " to " + kit.fixed(best.hi, 3) + " at z = 0" : "no dose prints in spec");
      out.set.dof(dof ? (dof.full ? "≥ " : "") + kit.nm(dof.dof, 0) : "none",
        dof ? (dof.full ? "the whole ±" + kit.nm(R, 0) + " shown" : "at " + kit.fixed(pc, 1) + " % EL, dose " + kit.fixed(dof.lo, 3) + " to " + kit.fixed(dof.hi, 3))
          : "the window never reaches " + kit.fixed(pc, 1) + " % EL");
      if (iso.kind === "all") out.set.iso("every dose", "the Bossung curves are flat");
      else if (iso.kind === "none") out.set.iso("—", "too few focus planes print at every dose");
      else if (iso.kind === "edge") out.set.iso((iso.low ? "≤ " : "≥ ") + kit.fixed(iso.dose, 2), "edge of the dose range: raise the dose step");
      else out.set.iso(kit.fixed(iso.dose, 3), "CD there " + kit.nm(iso.cd) + " at best focus");
      out.set.unit(kit.nm(d.unit, 0), dof && !dof.full ? "DOF = " + kit.fixed(dof.dof / d.unit, 2) + " λ/NA²" : "λ " + kit.nm(d.wavelength) + ", NA " + kit.fixed(d.na, 2));
      out.set.geom(kit.nm(d.pitch), "target CD " + kit.nm(d.cd) + " ± " + kit.fixed(100 * d.tol, 0) + " %");

      if (!an.resolved) msg.show("No first diffraction order passes the pupil with the zeroth for any source point, so the image is flat and no line prints. Raise k₁ or σ outer.");
      else if (d.illum === "matched" && d.k1 >= 0.75) msg.show("At k₁ ≥ 0.75 a second first order also enters the pupil, so the matched dipole is no longer two-beam imaging.");
      else if (!(best.el > 0)) msg.show("No dose prints the line within ±" + kit.fixed(100 * d.tol, 0) + " % even in focus: the image is too weak for this tolerance.");
      else if (!dof) msg.show("Even in focus the window is only " + kit.fixed(best.el, 1) + " % tall, short of the " + kit.fixed(pc, 1) + " % exposure latitude asked for, so there is no depth of focus at that latitude.");
      else msg.show(null);

      // Bossung panel: CD against focus per dose, values outside the panel left as gaps.
      var cMin = Math.max(0, 0.5 * d.cd), cMax = Math.min(d.pitch, 1.5 * d.cd);
      var clip = function (v, a, b) { return v >= a && v <= b ? v : NaN; };
      var series = d.doses.map(function (E, q) {
        var nom = Math.abs(E - 1) < 1e-9;
        return { y: an.cd[q].map(function (v) { return clip(v, cMin, cMax); }), color: colorOf(E), dashed: E < 1 - 1e-9, width: nom ? 3 : 1.75 };
      });
      // Dose labels sit at best focus, where the curves are ordered (their ends can leave the panel anywhere):
      // label-only carriers with a single point at z = 0 draw no line.
      var mid = (an.z.length - 1) / 2;
      d.doses.forEach(function (E, q) {
        var y = an.z.map(function (v, j) { return j === mid ? clip(an.cd[q][mid], cMin, cMax) : NaN; });
        series.push({ y: y, color: colorOf(E), width: 0, label: "E " + kit.fixed(E, 2) });
      });
      var band = { lower: an.z.map(function () { return d.cdLo; }), upper: an.z.map(function () { return d.cdHi; }), color: WINDOW, alpha: 0.16 };

      // Window panel.
      var lo = an.lo, hi = an.hi, finite = [];
      for (var j = 0; j < lo.length; j++) if (isFinite(lo[j])) finite.push(lo[j], hi[j]);
      var yMin = Math.max(0.3, Math.floor((Math.min.apply(null, finite.concat([d.doses[0]])) - 0.02) * 20) / 20);
      var yMax = Math.min(2, Math.ceil((Math.max.apply(null, finite.concat([d.doses[d.doses.length - 1]])) + 0.02) * 20) / 20);
      var cl = function (v) { return Math.max(yMin, Math.min(yMax, v)); };
      var polys = [], seg = [];
      for (j = 0; j <= lo.length; j++) {
        if (j < lo.length && isFinite(lo[j])) { seg.push(j); continue; }
        if (seg.length > 1) {
          var pts = seg.map(function (k) { return [an.z[k], cl(hi[k])]; }).concat(seg.slice().reverse().map(function (k) { return [an.z[k], cl(lo[k])]; }));
          polys.push({ points: pts, color: WINDOW, alpha: 0.22 });
        }
        seg = [];
      }
      if (dof) polys.push({ points: [[dof.z1, cl(dof.lo)], [dof.z2, cl(dof.lo)], [dof.z2, cl(dof.hi)], [dof.z1, cl(dof.hi)]], color: RECT, alpha: 0.08, dashed: true });
      var refs = [];
      if (iso.kind === "ok") refs.push({ y: iso.dose });
      plot.set({
        x: an.z, xmin: -R, xmax: R,
        panels: [
          { min: cMin, max: cMax, series: series, bands: [band] },
          { min: yMin, max: yMax, polygons: polys, refs: refs,
            series: [{ y: hi.map(function (v) { return isFinite(v) ? cl(v) : NaN; }), color: WINDOW },
              { y: lo.map(function (v) { return isFinite(v) ? cl(v) : NaN; }), color: WINDOW }] }
        ]
      });
      var sentence = "Bossung curves: printed CD against focus from " + kit.minus(kit.nm(-R, 0)) + " to " + kit.nm(R, 0) + " for doses " +
        kit.fixed(d.doses[0], 2) + " to " + kit.fixed(d.doses[d.doses.length - 1], 2) + " of the dose-to-size, with the ±" + kit.fixed(100 * d.tol, 0) +
        " % band around " + kit.nm(d.cd) + ". Below, the in-spec window: " + (best.el > 0 ? "dose " + kit.fixed(best.lo, 3) + " to " + kit.fixed(best.hi, 3) + " at best focus" : "empty") +
        (dof ? "; the " + kit.fixed(pc, 1) + " % EL rectangle spans " + kit.nm(dof.dof, 0) + " of focus." : ".");
      plot.label(sentence);

      // EL against DOF.
      var elMax = Math.max(5, Math.ceil((Math.max.apply(null, an.curve.el) + 2) / 5) * 5);
      elPlot.set({
        x: an.curve.dof, xmin: 0, xmax: 2 * R,
        panels: [{ min: 0, max: elMax, series: [{ y: an.curve.el, color: WINDOW, label: "best EL" }],
          refs: [{ y: pc, label: kit.fixed(pc, 1) + " % EL" }],
          points: dof ? [{ x: dof.dof, y: pc, color: RECT, ring: true }] : [] }]
      });
      elPlot.label("Exposure latitude against depth of focus: " + kit.fixed(an.curve.el[0], 1) + " % at zero DOF, falling as the focus range grows" +
        (dof ? "; " + kit.fixed(pc, 1) + " % EL holds up to " + (dof.full ? "the whole range shown, " : "") + kit.nm(dof.dof, 0) + "." : "."));

      // Tables.
      table.headers(["Focus (nm)"].concat(d.doses.map(function (E) { return "CD at " + kit.fixed(E, 2) + " (nm)"; }), ["Dose min", "Dose max"]));
      var rows = [];
      for (j = 0; j < an.z.length; j += 10) {
        rows.push({ cells: [kit.minus(kit.fixed(an.z[j], 0))].concat(an.cd.map(function (r) { return isFinite(r[j]) ? kit.fixed(r[j], 1) : "—"; }),
          [isFinite(lo[j]) ? kit.fixed(lo[j], 3) : "—", isFinite(hi[j]) ? kit.fixed(hi[j], 3) : "—"]), current: j === (an.z.length - 1) / 2 });
      }
      table.rows(rows);
      var er = [];
      for (j = 0; j < an.curve.dof.length; j += 10) er.push({ cells: [kit.fixed(an.curve.dof[j], 0), kit.fixed(an.curve.el[j], 2)] });
      elTable.rows(er);

      speak.say("Exposure latitude at best focus " + (best.el > 0 ? kit.fixed(best.el, 1) + " %" : "none") + "; depth of focus at " + kit.fixed(pc, 1) +
        " % EL " + (dof ? (dof.full ? "at least " : "") + kit.nm(dof.dof, 0) : "none") + ".");
    };
    update();
    return kit.watch([plot, elPlot], update);
  }

  return { name: "window", physics: physics, meta: meta, init: init };
});
