/* explore/thinfilm.js — Standing waves and swing curves. Teaching toy, not the Rust engine.
 * Normal-incidence characteristic-matrix optics of air / resist / optional BARC / substrate, in the convention of
 * docs/processes/thin-film.md: N = n + ik with k >= 0, fields e^{i(kz - wt)}, |E(z)|^2 for a unit incident field.
 * Exports: name, physics { solve(stack), field(stack, z), stackOf(p), reflectance(p), period(p), profile(p, count),
 *   absorbed(p), absorbedFlux(p), absorbedRef(p), doseFactor(p), handSwing(p), swing(p), swingCurve(p, lo, hi, count),
 *   barcCurve(p, hi, count), barcMinima(p, hi), PRESETS }, meta { title, scenarios }, init(root, link, kit).
 *   p = { lambda, d, barc, rn, rk, bn, bk, sn, sk } (nm; indices); stack = { lambda, n0, layers: [[d, n, k]], sub: [n, k] }.
 * Deep link: ?calc=thinfilm&preset=<f2|krf|arf|custom>&lambda=<nm>&d=<nm>&barc=<nm>&rn=&rk=&bn=&bk=&sn=&sk=
 * Pinned in tests/explore-thinfilm.test.mjs against values from elsewhere (make_thinfilm_figure.py asserts the same):
 *   engine FilmStackConfig 150 nm 1.65+0.015i on Si 0.88+2.10i: R 0.258433 at 157 nm, 0.274712 at 157.63 nm;
 *   + 60 nm ARC 1.8+0.3i: R 0.0423 (docs/processes/thin-film.md); Fresnel 0.04 for n = 1.5; quarter-wave null;
 *   R + T = 1 lossless; absorbed fraction by flux difference = by the closed-form depth integral.
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  /* ---- complex numbers as [re, im] */
  function cx(v) { return typeof v === "number" ? [v, 0] : v; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1]]; }
  function mul(a, b) { return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]; }
  function div(a, b) { var q = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / q, (a[1] * b[0] - a[0] * b[1]) / q]; }
  function scale(a, s) { return [a[0] * s, a[1] * s]; }
  function conj(a) { return [a[0], -a[1]]; }
  function abs2(a) { return a[0] * a[0] + a[1] * a[1]; }
  function cexp(a) { var m = Math.exp(a[0]); return [m * Math.cos(a[1]), m * Math.sin(a[1])]; }
  function timesI(a) { return [-a[1], a[0]]; }
  function cossin(a) { // cos a and sin a of a complex angle
    var e1 = cexp(timesI(a)), e2 = cexp(timesI(scale(a, -1)));
    return [scale(add(e1, e2), 0.5), scale(timesI(sub(e2, e1)), 0.5)];
  }

  /* ---- the characteristic matrix (docs/processes/thin-film.md, "Layer matrix and admittances", at s = 0) */
  var TWO_PI = 2 * Math.PI;

  // Fields (U = E, V = H in admittance units) one layer of index N and thickness t further down: the inverse of M_j.
  function down(U, V, N, t, lambda) {
    var cs = cossin(scale(N, TWO_PI * t / lambda));
    return [add(mul(cs[0], U), timesI(div(mul(cs[1], V), N))), add(timesI(mul(mul(N, cs[1]), U)), mul(cs[0], V))];
  }

  function solve(stack) {
    var eta0 = cx(stack.n0 === undefined ? 1 : stack.n0), etaS = [stack.sub[0], stack.sub[1]];
    var m = [[1, 0], [0, 0], [0, 0], [1, 0]]; // m00 m01 m10 m11
    stack.layers.forEach(function (L) {
      var N = [L[1], L[2]], cs = cossin(scale(N, TWO_PI * L[0] / stack.lambda));
      var a = cs[0], b = timesI(scale(div(cs[1], N), -1)), c = timesI(scale(mul(N, cs[1]), -1)), d = cs[0];
      m = [add(mul(m[0], a), mul(m[1], c)), add(mul(m[0], b), mul(m[1], d)), add(mul(m[2], a), mul(m[3], c)), add(mul(m[2], b), mul(m[3], d))];
    });
    var B = add(m[0], mul(m[1], etaS)), C = add(m[2], mul(m[3], etaS));
    var den = add(mul(eta0, B), C);
    var r = div(sub(mul(eta0, B), C), den), t = div(scale(eta0, 2), den);
    return { r: r, t: t, R: abs2(r), T: (etaS[0] / eta0[0]) * abs2(t) };
  }

  // U, V at depth z below the top of the stack (z >= 0; below the last layer: the substrate's transmitted wave).
  function field(stack, z) {
    var eta0 = cx(stack.n0 === undefined ? 1 : stack.n0), r = solve(stack).r;
    var U = add([1, 0], r), V = mul(eta0, sub([1, 0], r)), top = 0;
    for (var j = 0; j < stack.layers.length; j++) {
      var L = stack.layers[j], N = [L[1], L[2]];
      var f = down(U, V, N, Math.min(L[0], Math.max(0, z - top)), stack.lambda);
      if (z <= top + L[0]) return { U: f[0], V: f[1] };
      U = f[0]; V = f[1]; top += L[0];
    }
    var s = [stack.sub[0], stack.sub[1]], ph = cexp(timesI(scale(s, TWO_PI * (z - top) / stack.lambda)));
    return { U: mul(U, ph), V: mul(V, ph) };
  }

  function flux(f, eta0) { return mul(f.U, conj(f.V))[0] / cx(eta0)[0]; }

  /* ---- the explorer's stack: p = { lambda, d, barc, rn, rk, bn, bk, sn, sk } */
  function stackOf(p) {
    var layers = [[p.d, p.rn, p.rk]];
    if (p.barc > 0) layers.push([p.barc, p.bn, p.bk]);
    return { lambda: p.lambda, n0: 1, layers: layers, sub: [p.sn, p.sk] };
  }

  function reflectance(p) { return solve(stackOf(p)).R; }
  function period(p) { return p.lambda / (2 * p.rn); }

  // integral_0^d e^{s z} dz for real s (-> d as s -> 0)
  function expInt(s, d) { return Math.abs(s * d) < 1e-9 ? d * (1 + s * d / 2) : (Math.exp(s * d) - 1) / s; }

  // Closed-form depth integral of |E|^2 through the resist, from its forward and backward waves.
  function resistIntegral(p) {
    var st = stackOf(p), f = field(st, 0), N = [p.rn, p.rk], k0 = TWO_PI / p.lambda;
    var a = scale(add(f.U, div(f.V, N)), 0.5), b = scale(sub(f.U, div(f.V, N)), 0.5);
    var kr = k0 * p.rn, ki = k0 * p.rk, cross;
    if (Math.abs(kr * p.d) < 1e-12) cross = [p.d, 0];
    else cross = div(sub(cexp([0, 2 * kr * p.d]), [1, 0]), [0, 2 * kr]); // integral of e^{2i kr z}
    return abs2(a) * expInt(-2 * ki, p.d) + abs2(b) * expInt(2 * ki, p.d) + 2 * mul(mul(a, conj(b)), cross)[0];
  }

  // The same light without anything below the resist: the transmitted travelling wave |t01|^2 e^{-alpha z}.
  function refIntegral(p) {
    var t01 = div([2, 0], [1 + p.rn, p.rk]);
    return abs2(t01) * expInt(-4 * Math.PI * p.rk / p.lambda, p.d);
  }

  // Fraction of the incident power absorbed in the resist: alpha * n * integral |E|^2 dz (alpha = 4 pi k / lambda, n0 = 1)
  function absorbed(p) { return (4 * Math.PI * p.rk / p.lambda) * p.rn * resistIntegral(p); }
  function absorbedRef(p) { return (4 * Math.PI * p.rk / p.lambda) * p.rn * refIntegral(p); }
  // ... and by the Poynting flux entering the resist minus the flux leaving its bottom (a conservation check).
  function absorbedFlux(p) { var st = stackOf(p); return flux(field(st, 0), 1) - flux(field(st, p.d), 1); }

  // Mean |E|^2 in the resist over that of the reflection-free wave: the swing factor of the coupled dose.
  function doseFactor(p) { return resistIntegral(p) / refIntegral(p); }

  function withD(p, d) { var q = {}; for (var key in p) q[key] = p[key]; q.d = d; return q; }
  function withBarc(p, b) { var q = withD(p, p.d); q.barc = b; return q; }

  // Reflection coefficient seen from inside the resist, looking down at BARC + substrate.
  function bottom(p) {
    return solve({ lambda: p.lambda, n0: [p.rn, p.rk], layers: p.barc > 0 ? [[p.barc, p.bn, p.bk]] : [], sub: [p.sn, p.sk] }).r;
  }

  // Small-reflection estimate of the dose swing: 4 rho / (1 + rho^2), rho = |r_top| |r_bottom| e^{-alpha d}.
  function handSwing(p) {
    var rTop = Math.sqrt(abs2(div([p.rn - 1, p.rk], [p.rn + 1, p.rk])));
    var rho = rTop * Math.sqrt(abs2(bottom(p))) * Math.exp(-4 * Math.PI * p.rk * p.d / p.lambda);
    return 4 * rho / (1 + rho * rho);
  }

  // Max and min of R and of the dose factor over one swing period centred on the current thickness.
  function swing(p) {
    var L = period(p), lo = Math.max(1, p.d - L / 2), rMin = Infinity, rMax = -Infinity, gMin = Infinity, gMax = -Infinity;
    for (var i = 0; i <= 96; i++) {
      var q = withD(p, lo + (L * i) / 96), R = reflectance(q), g = doseFactor(q);
      rMin = Math.min(rMin, R); rMax = Math.max(rMax, R); gMin = Math.min(gMin, g); gMax = Math.max(gMax, g);
    }
    return { period: L, rMin: rMin, rMax: rMax, gMin: gMin, gMax: gMax, ratio: (gMax - gMin) / ((gMax + gMin) / 2) };
  }

  function profile(p, count) {
    var st = stackOf(p), total = p.d + (p.barc > 0 ? p.barc : 0), z = [], e2 = [], ref = [];
    var t2 = abs2(div([2, 0], [1 + p.rn, p.rk])), alpha = 4 * Math.PI * p.rk / p.lambda;
    for (var i = 0; i < count; i++) {
      var zi = (total * i) / (count - 1);
      z.push(zi);
      e2.push(abs2(field(st, zi).U));
      ref.push(zi <= p.d + 1e-9 ? t2 * Math.exp(-alpha * zi) : NaN);
    }
    return { z: z, e2: e2, ref: ref };
  }

  function swingCurve(p, lo, hi, count) {
    var d = [], R = [], A = [], A0 = [];
    for (var i = 0; i < count; i++) {
      var q = withD(p, lo + ((hi - lo) * i) / (count - 1));
      d.push(q.d); R.push(reflectance(q)); A.push(absorbed(q)); A0.push(absorbedRef(q));
    }
    return { d: d, R: R, A: A, A0: A0 };
  }

  function barcCurve(p, hi, count) {
    var d = [], R = [];
    for (var i = 0; i < count; i++) { var b = (hi * i) / (count - 1); d.push(b); R.push(abs2(bottom(withBarc(p, b)))); }
    return { d: d, R: R };
  }

  // Local minima of the reflectance into the resist against BARC thickness in (0, hi], refined by golden section.
  function barcMinima(p, hi) {
    var c = barcCurve(p, hi, Math.round(hi * 2) + 1), out = [];
    function f(b) { return abs2(bottom(withBarc(p, b))); }
    for (var i = 1; i < c.d.length - 1; i++) {
      if (!(c.R[i] < c.R[i - 1] && c.R[i] <= c.R[i + 1])) continue;
      var a = c.d[i - 1], b = c.d[i + 1], g = (Math.sqrt(5) - 1) / 2, x1 = b - g * (b - a), x2 = a + g * (b - a), f1 = f(x1), f2 = f(x2);
      for (var it = 0; it < 60; it++) {
        if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - g * (b - a); f1 = f(x1); } else { a = x1; x1 = x2; f1 = f2; x2 = a + g * (b - a); f2 = f(x2); }
      }
      out.push({ d: (a + b) / 2, R: f((a + b) / 2) });
    }
    var deepest = null;
    out.forEach(function (m) { if (!deepest || m.R < deepest.R) deepest = m; });
    return { all: out, first: out[0] || null, deepest: deepest };
  }

  /* Constants: f2 = the engine's materials database at 157.63 nm (huv.refractive_index("VUV_resist" | "VUV_BARC" | "Si"),
     printed on the page); krf and arf are illustrative round numbers (the database has no entries there). */
  var PRESETS = [
    { id: "f2", label: "F₂ 157.63 nm, engine database", lambda: 157.63, rn: 1.65, rk: 0.015, bn: 1.5, bk: 0.25, sn: 0.8842, sk: 2.1042 },
    { id: "krf", label: "KrF 248 nm, illustrative", lambda: 248, rn: 1.75, rk: 0.01, bn: 1.6, bk: 0.4, sn: 1.6, sk: 3.6, illustrative: true },
    { id: "arf", label: "ArF 193 nm, illustrative", lambda: 193, rn: 1.7, rk: 0.02, bn: 1.8, bk: 0.35, sn: 0.9, sk: 2.8, illustrative: true,
      caveat: " Their BARC cancels the silicon's reflection almost perfectly at 81.4 nm by coincidence: with its k at 0.30 instead of 0.35, the best thickness up to 200 nm still sends 0.142 % back." }
  ];
  var KEYS = ["lambda", "rn", "rk", "bn", "bk", "sn", "sk"];
  function presetById(id) { for (var i = 0; i < PRESETS.length; i++) if (PRESETS[i].id === id) return PRESETS[i]; return null; }

  var physics = {
    solve: solve, field: field, stackOf: stackOf, reflectance: reflectance, period: period, profile: profile,
    absorbed: absorbed, absorbedFlux: absorbedFlux, absorbedRef: absorbedRef, doseFactor: doseFactor, handSwing: handSwing,
    swing: swing, swingCurve: swingCurve, barcCurve: barcCurve, barcMinima: barcMinima, bottom: bottom, PRESETS: PRESETS
  };

  var meta = {
    title: "Standing waves and swing curves",
    scenarios: [
      { id: "barc", label: "Add a BARC", params: { barc: 86.9 },
        note: "An 86.9 nm BARC, its deepest minimum, sends almost nothing back up: the standing wave flattens into an almost smooth decay and the dose swing falls from 53.5 % on bare silicon to 1.26 %." },
      { id: "absorbing", label: "Absorbing resist", params: { rk: 0.1 },
        note: "With k = 0.1 the light dies away on its way down and again on its way back up: the mean intensity falls with depth while the ripple keeps its size, so the minima dig deepest near the substrate; the swing curve flattens as the film gets thicker." },
      { id: "krf", label: "KrF 248 nm", params: { preset: "krf" },
        note: "Illustrative KrF constants: the layers stand λ/2n = 70.9 nm apart, and this silicon sends 53.2 % back into the resist (45.4 % at 157.63 nm), so the dose swing grows to 70.8 %." },
      { id: "arf", label: "ArF 193 nm", params: { preset: "arf" },
        note: "Illustrative ArF constants: the period is 56.8 nm, and at the deepest BARC minimum, 81.4 nm, the dose swing drops below 0.1 %, but only because these round numbers happen to cancel almost exactly. Lower the BARC k to 0.30 and no thickness on the plot returns less than 0.142 % (at 134.0 nm), where the dose swing is 3.41 %." }
    ]
  };

  var D_MIN = 20, D_MAX = 500, B_MAX = 200;

  function init(root, link, kit) {
    /* A percentage to three figures. */
    function pct(v) {
      if (!isFinite(v)) return "—";
      var x = v * 100;
      if (Math.abs(x) < 5e-6) return "0 %"; // rounding noise of an exact zero (e.g. an index-matched substrate)
      return (x >= 10 ? kit.fixed(x, 1) : x < 1e-4 ? kit.sci(x, 3) : x.toPrecision(3)) + " %";
    }

    var box = kit.card(root, "Standing waves and swing curves (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var start = PRESETS[0];

    function usePreset(id) {
      var pr = presetById(id);
      preset.set(pr ? id : "custom");
      if (pr) fields.forEach(function (f, i) { f.set(pr[KEYS[i]]); });
    }
    function edited() {
      var pr = presetById(preset.get());
      if (pr && fields.some(function (f, i) { return Math.abs(f.get() - pr[KEYS[i]]) > 1e-9; })) preset.set("custom");
    }
    function changed() { edited(); run.touch(); }

    var preset = kit.selectField({
      label: "Optical constants", value: start.id,
      options: PRESETS.map(function (pr) { return [pr.id, pr.label]; }).concat([["custom", "Custom values"]]),
      onChange: function (id) { usePreset(id); run.touch(); }
    });
    var lambda = kit.rangeField({ label: "Wavelength λ", unit: "nm", min: 100, max: 500, step: 0.01, value: start.lambda, onInput: changed,
      hint: "the constants below do not follow it: they are set for the preset's wavelength" });
    var thick = kit.rangeField({ label: "Resist thickness d", unit: "nm", min: D_MIN, max: D_MAX, step: 1, value: 150, onInput: run.touch });
    var barc = kit.rangeField({ label: "BARC thickness", unit: "nm", min: 0, max: B_MAX, step: 0.1, value: 0, onInput: run.touch,
      hint: "0 = no BARC: the resist sits on the substrate" });
    function idx(label, min, max, step, v, hint) { return kit.rangeField({ label: label, min: min, max: max, step: step, value: v, onInput: changed, hint: hint }); }
    var rn = idx("Resist n", 1.2, 2.2, 0.01, start.rn), rk = idx("Resist k", 0, 0.5, 0.001, start.rk, "N = n + ik; k > 0 absorbs, α = 4πk/λ");
    var bn = idx("BARC n", 1.2, 2.5, 0.01, start.bn), bk = idx("BARC k", 0, 1, 0.01, start.bk);
    var sn = idx("Substrate n", 0.1, 5, 0.0001, start.sn), sk = idx("Substrate k", 0, 5, 0.0001, start.sk);
    var fields = [lambda, rn, rk, bn, bk, sn, sk];

    var out = kit.tiles([["R", "Reflectance R", "reflectance"], ["A", "Absorbed in the resist", "absorbed"], ["L", "Swing period λ/2n"],
      ["S", "Dose swing", "dose swing"], ["Rb", "Reflectance at the resist bottom"], ["min", "First BARC minimum"]]);
    var note = kit.message();
    var speak = kit.announcer();
    var state = null;

    var wave = kit.linePlot({
      root: root, label: "Standing wave", xLabel: "depth below the resist top (nm)", panels: [{ yLabel: "|E|² (incident = 1)" }],
      readout: function (i) {
        var z = state.prof.z[i], rows = [[1, false, kit.fixed(state.prof.e2[i], 3), "intensity"]];
        if (isFinite(state.prof.ref[i])) rows.push([2, true, kit.fixed(state.prof.ref[i], 3), "without reflection from below"]);
        return { title: "depth " + kit.fixed(z, 1) + " nm, " + (z <= state.p.d + 1e-9 ? "resist" : "BARC"), rows: rows };
      }
    });
    var curve = kit.linePlot({
      root: root, label: "Swing curve", xLabel: "resist thickness d (nm)", height: "20rem",
      panels: [{ yLabel: "reflectance R" }, { yLabel: "absorbed in resist" }],
      readout: function (i) {
        var c = state.curve;
        return { title: "thickness " + kit.fixed(c.d[i], 0) + " nm", rows: [[1, false, pct(c.R[i]), "reflectance"],
          [3, false, pct(c.A[i]), "absorbed in the resist"], [2, true, pct(c.A0[i]), "absorbed without reflection from below"]] };
      }
    });
    var barcPlot = kit.linePlot({
      root: root, label: "BARC curve", xLabel: "BARC thickness (nm)", height: "14rem", panels: [{ yLabel: "R into the resist" }],
      readout: function (i) {
        return { title: "BARC " + kit.fixed(state.bc.d[i], 1) + " nm", rows: [[4, false, pct(state.bc.R[i]), "reflectance into the resist"]] };
      }
    });
    var waveTable = kit.dataTable("Intensity against depth", ["Depth (nm)", "|E|²", "Without reflection from below"], "Show the standing wave as a table");
    var curveTable = kit.dataTable("Swing curve", ["Resist thickness (nm)", "Reflectance", "Absorbed in the resist", "Absorbed without reflection"], "Show the swing curve as a table");
    var barcTable = kit.dataTable("Reflectance into the resist against BARC thickness", ["BARC thickness (nm)", "Reflectance into the resist"], "Show the BARC curve as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [
        note,
        kit.legend([[1, "|E|²"], [2, "no reflection from below", "dashed"]]), wave,
        kit.legend([[1, "reflectance R"], [3, "absorbed"], [2, "absorbed, no reflection from below", "dashed"]]), curve,
        barcPlot, kit.hint(kit.HINT)
      ],
      side: [kit.controls("Thin-film inputs", [
        kit.group("Light and stack", [preset, lambda, thick, barc]),
        kit.group("Resist index", [rn, rk]),
        kit.group("BARC index", [bn, bk]),
        kit.group("Substrate index", [sn, sk])
      ])],
      after: [waveTable, curveTable, barcTable]
    });

    function presetDefault(key) { return function () { var pr = presetById(preset.get()); return pr ? pr[key] : undefined; }; }
    run.write = kit.linkFields("thinfilm", link, {
      preset: { field: preset, apply: usePreset },
      fields: [["d", thick, function () { return 150; }], ["barc", barc, function () { return 0; }]].concat(
        KEYS.map(function (key, i) { return [key, fields[i], presetDefault(key)]; })),
      after: edited
    });

    update = function () {
      var p = { lambda: lambda.get(), d: thick.get(), barc: barc.get(), rn: rn.get(), rk: rk.get(), bn: bn.get(), bk: bk.get(), sn: sn.get(), sk: sk.get() };
      var prof = physics.profile(p, 401), c = physics.swingCurve(p, D_MIN, D_MAX, 481), bc = physics.barcCurve(p, B_MAX, 401);
      var mins = physics.barcMinima(p, B_MAX), sw = physics.swing(p), R = physics.reflectance(p), A = physics.absorbed(p);
      var A0 = physics.absorbedRef(p), Rb = abs2(physics.bottom(p)), hand = physics.handSwing(p);
      state = { p: p, prof: prof, curve: c, bc: bc };

      var pr = presetById(preset.get());
      out.set.R(pct(R), "from the air, at d = " + kit.nm(p.d, 0));
      out.set.A(p.rk > 0 ? pct(A) : "0 %", p.rk > 0 ? pct(A0) + " if nothing came back from below" : "a resist with k = 0 absorbs nothing");
      out.set.L(kit.nm(sw.period, 1), "λ " + kit.sig(p.lambda, 5) + " nm, n " + kit.fixed(p.rn, 2));
      out.set.S(pct(sw.ratio), "max to min over one period; small-reflection estimate " + pct(hand));
      out.set.Rb(pct(Rb), p.barc > 0 ? "resist onto a " + kit.nm(p.barc, 1) + " BARC" : "resist directly on the substrate");
      if (mins.first) {
        var deep = mins.deepest !== mins.first ? "; deepest " + kit.nm(mins.deepest.d, 1) + " at " + pct(mins.deepest.R) : "";
        out.set.min(kit.nm(mins.first.d, 1), pct(mins.first.R) + " into the resist" + deep);
      } else out.set.min("none", "no minimum below " + kit.nm(B_MAX, 0));

      if (pr && pr.illustrative) note.show("Illustrative constants: the engine's materials database has no resist, BARC or silicon entry at " + kit.nm(p.lambda, 0) + ", so these are round numbers chosen to show the effect, not measured data." + (pr.caveat || ""));
      else if (!pr) note.show("Custom constants, as entered: they are not from the engine's database and do not change with the wavelength.");
      else note.show(null);

      speak.say("Reflectance " + pct(R) + ", dose swing " + pct(sw.ratio) + ", swing period " + kit.nm(sw.period, 1) + ".");

      var total = prof.z[prof.z.length - 1], emax = 0;
      prof.e2.forEach(function (v) { emax = Math.max(emax, v); });
      var refs = [{ x: p.d, label: p.barc > 0 ? "resist | BARC" : "resist | substrate" }];
      if (p.barc > 0) refs.push({ x: total, label: "BARC | substrate" });
      var nodes = 0;
      for (var i = 1; i < prof.e2.length - 1; i++) if (prof.z[i] <= p.d && prof.e2[i] < prof.e2[i - 1] && prof.e2[i] <= prof.e2[i + 1]) nodes++;
      wave.set({ x: prof.z, xmin: 0, xmax: total, panels: [{ min: 0, max: Math.max(1, Math.ceil(emax * 4) / 4),
        series: [{ y: prof.e2, color: 1, label: "|E|²" }, { y: prof.ref, color: 2, dashed: true, label: "no reflection" }], refs: refs }] });
      var emin = Infinity;
      prof.e2.forEach(function (v, k) { if (prof.z[k] <= p.d) emin = Math.min(emin, v); });
      wave.label("Standing wave through " + kit.nm(p.d, 0) + " of resist" + (p.barc > 0 ? " over a " + kit.nm(p.barc, 1) + " BARC" : "") +
        ": |E|² ranges from " + kit.fixed(emin, 2) + " to " + kit.fixed(emax, 2) + " of the incident value, " + nodes + " minima " + kit.nm(sw.period, 1) + " apart in the resist.");
      waveTable.rows(prof.z.filter(function (v, k) { return k % 20 === 0; }).map(function (v, k) {
        return { cells: [kit.fixed(v, 1), kit.fixed(prof.e2[k * 20], 3), isFinite(prof.ref[k * 20]) ? kit.fixed(prof.ref[k * 20], 3) : "—"] };
      }));

      var rmax = 0, amax = 0;
      c.R.forEach(function (v) { rmax = Math.max(rmax, v); });
      c.A.forEach(function (v, k) { amax = Math.max(amax, v, c.A0[k]); });
      curve.set({ x: c.d, xmin: D_MIN, xmax: D_MAX, marks: [p.d], panels: [
        { min: 0, max: Math.max(0.05, Math.ceil(rmax * 20) / 20), series: [{ y: c.R, color: 1, label: "R" }] },
        { min: 0, max: Math.max(0.05, Math.ceil(amax * 20) / 20), series: [{ y: c.A, color: 3, label: "absorbed" }, { y: c.A0, color: 2, dashed: true, label: "no reflection" }] }
      ] });
      curve.label("Swing curve from " + D_MIN + " to " + D_MAX + " nm of resist: at " + kit.nm(p.d, 0) + " the reflectance is " + pct(R) +
        " and the resist absorbs " + pct(A) + "; over one period R swings from " + pct(sw.rMin) + " to " + pct(sw.rMax) + ".");
      curveTable.rows(c.d.filter(function (v, k) { return k % 20 === 0; }).map(function (v, k) {
        return { cells: [kit.fixed(v, 0), pct(c.R[k * 20]), pct(c.A[k * 20]), pct(c.A0[k * 20])] };
      }));

      var bmax = 0;
      bc.R.forEach(function (v) { bmax = Math.max(bmax, v); });
      barcPlot.set({ x: bc.d, xmin: 0, xmax: B_MAX, marks: [p.barc], panels: [{ min: 0, max: Math.max(0.05, Math.ceil(bmax * 20) / 20),
        series: [{ y: bc.R, color: 4, label: "R into resist" }],
        points: mins.all.map(function (m) { return { x: m.d, y: m.R, color: 4, ring: m === mins.deepest }; }) }] });
      barcPlot.label("Reflectance into the resist against BARC thickness, 0 to " + B_MAX + " nm: " + pct(bc.R[0]) + " with no BARC" +
        (mins.first ? ", first minimum " + pct(mins.first.R) + " at " + kit.nm(mins.first.d, 1) : ", no minimum") +
        (mins.deepest && mins.deepest !== mins.first ? ", deepest " + pct(mins.deepest.R) + " at " + kit.nm(mins.deepest.d, 1) : "") + ".");
      barcTable.rows(bc.d.filter(function (v, k) { return k % 20 === 0; }).map(function (v, k) {
        return { cells: [kit.fixed(v, 0), pct(bc.R[k * 20])] };
      }));
    };
    update();
    return kit.watch([wave, curve, barcPlot], update);
  }

  return { name: "thinfilm", physics: physics, meta: meta, init: init };
});
