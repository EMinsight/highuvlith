/* explore/psm.js — Phase-shift masks. A closed-form teaching toy, not the Rust engine: the 1-D scalar,
 * thin-mask Abbe image of a line/space grating for three masks (binary, attenuated PSM, alternating PSM).
 * Exports: name, physics { MASKS, coefficient(mask, n, q), sourcePoints(σ, J), imageModel(p), metrics(model, p),
 *   orders(p), contrastCurve(p, k1s), limit(mask, σ) }, meta { title, scenarios }, init(root, link, kit).
 * Deep link: ?calc=psm&scenario=<id>&mask=binary|att|alt&optics=<core preset id>&k1=&sigma=&z=<nm>&duty=<w/p>
 *   &t=<att. transmittance %>&phase=<att. absorber phase °>
 *
 * Model (derived in the page's "The model"). Lines of width w = duty·p centred at x = 0 on pitch p.
 *   binary:      clear 1, line 0                 c₀ = 1 − w/p,  c_m = −(w/p)·sinc(πmw/p)
 *   attenuated:  clear 1, line a = √T·e^{iφ}     c₀ = 1 + (a − 1)·w/p,  c_m = (a − 1)·(w/p)·sinc(πmw/p)  (φ = 180°: a − 1 = −(1 + √T))
 *   alternating: lines 0, spaces +1 / −1 in turn, mask period 2p, s = 1 − w/p:
 *                c_n = s·sinc(πns/2)·(−i)ⁿ for odd n, 0 for even n (no zeroth order); orders at n/(2p)
 *   Image (Abbe, 41 midpoint source points over |s| ≤ σ, clear field = 1), written as an intensity Fourier series:
 *   φ_nj = 2πz(n/λ − √((n/λ)² − f²)) (the engine's Φ_z sign, as in the core toy; only a complex mask can tell the
 *   sign apart), a_nj = c_n·e^{iφ_nj} for |n/P + s_j·NA/λ| ≤ NA/λ, B_q = mean_j Σ a_nj·conj(a_{n−q,j}), I(x) = Re Σ_q B_q e^{2πiqx/P}.
 *   The curves against k₁ weight each product by the part of the point's stretch of the source from which both orders pass.
 *
 * Pinned sample points (tests/explore-psm.test.mjs; make_psm_figure.py re-derives them by a direct field sum):
 *   binary equals HUVPhysics.aerialModel to 1e-12 (in focus, defocused, immersion)
 *   coherent three-beam 1:1 binary: I(0) = (1/2 − 2/π)², I(p/2) = (1/2 + 2/π)², NILS 8
 *   coherent 6 % / 180° attenuated 1:1: c₀ = 1 − (1 + √0.06)/2 = 0.37753, NILS 4π|c₁|/c₀ = 13.191
 *   coherent alternating, 0.25 ≤ k₁ < 0.75: I = (16/π²)·sin²(πs/2)·sin²(πx/p), contrast 1, NILS π (1:1); flat below 0.25
 *   k₁ 0.45, σ 0.7 (34 of 41 source points two-beam): contrast 2f|c₀c₁|/(c₀² + f c₁²), f = 34/41:
 *     binary 0.790259, attenuated 0.909715
 *   opening state (ArF 193 nm, NA 0.93, k₁ 0.40, σ 0.5, w/p 0.5): contrast binary 0.5186, attenuated 0.6661, alternating 0.8611
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var MASKS = ["binary", "att", "alt"];
  var NAMES = { binary: "binary", att: "attenuated PSM", alt: "alternating PSM" };
  var TITLES = { binary: "Binary", att: "Attenuated PSM", alt: "Alternating PSM" };

  function sinc(u) { return u === 0 ? 1 : Math.sin(u) / u; }

  /* Fourier coefficient c_n of one mask over its own period (p for binary and attenuated, 2p for alternating).
     q = { duty: w/p, transmittance: intensity T of the attenuated absorber (0–1), phase: its phase in degrees }. */
  function coefficient(mask, n, q) {
    if (mask === "alt") {
      if (n % 2 === 0) return { re: 0, im: 0 };
      var s = 1 - q.duty;
      var amp = s * sinc((Math.PI * n * s) / 2);
      return { re: 0, im: ((n % 4) + 4) % 4 === 1 ? -amp : amp }; // (−i)ⁿ: −i for n ≡ 1, +i for n ≡ 3 (mod 4)
    }
    var dr = -1;
    var di = 0;
    if (mask === "att") {
      var t = Math.sqrt(Math.max(0, q.transmittance || 0));
      var deg = q.phase === undefined ? 180 : q.phase;
      var red = ((deg % 360) + 360) % 360;
      if (red === 180) dr = -t - 1;
      else if (red === 0) dr = t - 1;
      else { dr = t * Math.cos((deg * Math.PI) / 180) - 1; di = t * Math.sin((deg * Math.PI) / 180); }
    }
    var g = n === 0 ? q.duty : q.duty * sinc(Math.PI * n * q.duty);
    return { re: (n === 0 ? 1 : 0) + dr * g, im: di * g };
  }

  /* The core toy's 1-D source: `count` midpoints over [−σ, σ]; σ = 0 is the single on-axis point. */
  function sourcePoints(sigma, count) {
    if (!(sigma > 0)) return [0];
    var pts = [];
    for (var j = 0; j < count; j++) pts.push(-sigma + ((j + 0.5) * 2 * sigma) / count);
    return pts;
  }

  /* p = { mask, wavelength, na, n, pitch, duty, sigma, defocus, transmittance, phase, continuous }. With `continuous`
     each source point stands for its stretch of the source, and a pair of orders counts for the part of the stretch
     from which both pass: exact in focus, and a sweep over the pitch runs without a step for every point. */
  function imageModel(p) {
    var lambda = p.wavelength;
    var kMedium = (p.n === undefined ? 1 : p.n) / lambda;
    var fc = p.na / lambda;
    var P = (p.mask === "alt" ? 2 : 1) * p.pitch;
    var z = p.defocus || 0;
    var sigma = Math.max(0, p.sigma || 0);
    var sources = sourcePoints(sigma, 41);
    var half = p.continuous ? (sigma * fc) / sources.length : 0; // half a stretch, as a spatial frequency
    var nMax = Math.floor((1 + sigma) * fc * P) + 1;
    var tol = 1e-12 * fc;
    var q = { duty: p.duty, transmittance: p.transmittance, phase: p.phase };
    var coef = [];
    for (var m = -nMax; m <= nMax; m++) coef.push(coefficient(p.mask, m, q));
    var Q = 2 * nMax;
    var bre = new Float64Array(Q + 1);
    var bim = new Float64Array(Q + 1);
    var om = [], ar = [], ai = [], lo = [], hi = [];
    for (var j = 0; j < sources.length; j++) {
      var shift = sources[j] * fc;
      om.length = ar.length = ai.length = lo.length = hi.length = 0;
      for (m = -nMax; m <= nMax; m++) {
        var c = coef[m + nMax];
        if (c.re === 0 && c.im === 0) continue;
        var u = m / P + shift;
        if (Math.abs(u) > fc + half + tol) continue;
        var f = Math.min(fc, Math.abs(u)); // even in f; a stretch cut by the pupil's edge takes the phase at the edge
        var ph = z === 0 ? 0 : 2 * Math.PI * z * (kMedium - Math.sqrt(kMedium * kMedium - f * f)); // the engine's sign (pipeline.md Φ_z)
        var cs = Math.cos(ph), sn = Math.sin(ph);
        om.push(m); ar.push(c.re * cs - c.im * sn); ai.push(c.re * sn + c.im * cs);
        lo.push(Math.max(-half, -fc - u)); hi.push(Math.min(half, fc - u)); // the part of the stretch it passes from
      }
      for (var a = 0; a < om.length; a++) {
        for (var b = 0; b <= a; b++) { // B_q += a_a · conj(a_b), q = m_a − m_b ≥ 0
          var d = om[a] - om[b];
          var w = half ? Math.max(0, Math.min(hi[a], hi[b]) - Math.max(lo[a], lo[b])) / (2 * half) : 1;
          bre[d] += w * (ar[a] * ar[b] + ai[a] * ai[b]);
          bim[d] += w * (ai[a] * ar[b] - ar[a] * ai[b]);
        }
      }
    }
    var top = 0;
    for (var k = 0; k <= Q; k++) { bre[k] /= sources.length; bim[k] /= sources.length; if (k > 0 && Math.abs(bre[k]) + Math.abs(bim[k]) > 1e-13) top = k; }

    function series(x, deriv) {
      var th = (2 * Math.PI * x) / P;
      var c1 = Math.cos(th), s1 = Math.sin(th), cq = 1, sq = 0, sum = deriv ? 0 : bre[0];
      for (var k2 = 1; k2 <= top; k2++) {
        var nc = cq * c1 - sq * s1;
        sq = sq * c1 + cq * s1;
        cq = nc;
        if (deriv) sum += ((4 * Math.PI * k2) / P) * (-bre[k2] * sq - bim[k2] * cq);
        else sum += 2 * (bre[k2] * cq - bim[k2] * sq);
      }
      return sum;
    }
    var onAxis = [];
    for (m = -nMax; m <= nMax; m++) {
      var cc = coef[m + nMax];
      if ((cc.re !== 0 || cc.im !== 0) && Math.abs(m / P) <= fc + tol) onAxis.push(m);
    }
    return {
      at: function (x) { return Math.max(0, series(x, false)); }, // clamps rounding below zero (−1e-17)
      slope: function (x) { return series(x, true); },
      period: P, pitch: p.pitch, sourceCount: sources.length, ordersOnAxis: onAxis, modulated: top > 0
    };
  }

  /* Contrast over one pitch, NILS = w·|dI/dx|/I at the nominal line edge x = w/2. `half` samples [0, p/2] only
     (every image here is even in x: the source and the masks are symmetric). */
  function metrics(model, p, samples, half) {
    var n = samples || 801;
    var lo = half ? 0 : -p.pitch / 2;
    var imax = -Infinity, imin = Infinity;
    for (var i = 0; i < n; i++) {
      var v = model.at(lo + ((p.pitch / 2 - lo) * i) / (n - 1));
      if (v > imax) imax = v;
      if (v < imin) imin = v;
    }
    var edge = (p.duty * p.pitch) / 2;
    var iEdge = model.at(edge);
    return {
      imax: imax, imin: imin, contrast: imax + imin > 0 ? (imax - imin) / (imax + imin) : 0,
      intensityAtEdge: iEdge, nils: iEdge > 1e-12 ? (p.duty * p.pitch * Math.abs(model.slope(edge))) / iEdge : NaN
    };
  }

  /* The orders of every mask on the pupil axis (on-axis source point), in pupil units (NA/λ = 1), with their
     amplitude, phase and how much of a σ source can pass them (|u| ≤ 1 − σ: all; ≤ 1 + σ: part; else none). */
  function orders(p) {
    var out = [];
    var range = p.range || 2.2;
    var sigma = Math.max(0, p.sigma || 0);
    var q = { duty: p.duty, transmittance: p.transmittance, phase: p.phase };
    MASKS.forEach(function (mask) {
      var period = mask === "alt" ? 2 : 1;
      var spacing = 1 / (2 * period * p.k1); // order spacing in pupil units: λ/(P·NA)
      var nMax = Math.floor(range / spacing);
      for (var n = -nMax; n <= nMax; n++) {
        var c = coefficient(mask, n, q);
        var amp = Math.sqrt(c.re * c.re + c.im * c.im);
        if (amp < 1e-12) continue;
        var u = n * spacing;
        var au = Math.abs(u);
        out.push({ mask: mask, n: n, u: u, re: c.re, im: c.im, amp: amp, phase: (Math.atan2(c.im, c.re) * 180) / Math.PI,
          reach: au <= 1 - sigma + 1e-9 ? "all" : au <= 1 + sigma + 1e-9 ? "part" : "none" });
      }
    });
    return out;
  }

  /* Contrast against k₁ (pitch = 2k₁λ/NA) for one mask at fixed everything else, from a continuous source. */
  function contrastCurve(p, k1s) {
    return k1s.map(function (k1) {
      var pp = Object.assign({}, p, { pitch: (2 * k1 * p.wavelength) / p.na, continuous: true });
      return metrics(imageModel(pp), pp, 201, true).contrast;
    });
  }

  /* Smallest k₁ that still images (continuous source): two orders 1/p apart must share the pupil for some source
     point — binary and attenuated need the zeroth and a first order inside (1 + σ)·NA/λ; the alternating mask's
     ±1 orders sit symmetric about the axis and fit a pupil of width 2NA/λ down to k₁ = 1/4 for any σ. */
  function limit(mask, sigma) { return mask === "alt" ? 0.25 : 1 / (2 * (1 + Math.max(0, sigma || 0))); }

  var physics = { MASKS: MASKS, coefficient: coefficient, sourcePoints: sourcePoints, imageModel: imageModel, metrics: metrics,
    orders: orders, contrastCurve: contrastCurve, limit: limit };

  var meta = {
    title: "Phase-shift masks (toy)",
    needs: ["plots"],
    scenarios: [
      { id: "below", label: "Below the binary limit", params: { mask: "alt", k1: 0.35, sigma: 0.1 },
        note: "With nearly coherent light (σ 0.1) the binary and attenuated masks need k₁ ≥ 1/(2(1 + σ)) = 0.45: at 0.35 their first orders miss the pupil and the images are flat. The alternating mask has no zeroth order; its ±1 orders sit at ±0.71 of the pupil radius, both pass, and the image has full contrast." },
      { id: "attenuated", label: "6 % attenuated, σ 0.7", params: { mask: "att", k1: 0.45, sigma: 0.7 },
        note: "Each source point here passes the zeroth order and at most one first order, and a two-beam fringe is deepest when the two are equally strong. The 6 % absorber lowers the zeroth order to 0.38 and raises the first to 0.40: contrast 0.91 against the binary 0.79." },
      { id: "focus", label: "Alternating, defocused", params: { mask: "alt", k1: 0.55, sigma: 0, z: 100 },
        note: "With a point source the alternating mask sends two beams, at ±0.45 of the pupil radius, which pick up the same defocus phase: 100 nm out of focus its image is the in-focus one (NILS π). The binary mask's three beams dephase: its contrast falls from 1.00 to 0.47." },
      { id: "phase", label: "Phase error, 150°", params: { mask: "att", k1: 0.45, sigma: 0.5, phase: 150 },
        note: "An absorber at 150° instead of 180° leaves the zeroth order out of antiphase with the first orders, so focus is no longer symmetric: drag defocus to −100 nm (contrast 0.23) and to +100 nm (0.56)." }
    ]
  };

  var OPTICS = ["g", "i", "krf", "arf", "arfi", "f2", "euv", "hna", "beuv"];
  var STYLE = { binary: { color: 1, dash: null, marker: "circle", legend: null }, att: { color: 2, dash: [7, 5], marker: "square", legend: "dashed" },
    alt: { color: 3, dash: [2, 4], marker: "triangle", legend: "dotted" } };
  var REACH = { all: "every source point", part: "part of the source", none: "no source point" };

  function init(root, link, kit) {
    var box = kit.card(root, "Phase-shift masks (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var fx = kit.fixed;
    var presets = OPTICS.map(kit.presetById).filter(Boolean);
    var optionList = kit.presetOptions(presets).filter(function (o) { return o[0] !== "custom"; });
    function pick(list, dflt) { return function (v) { return list.indexOf(v) >= 0 ? v : dflt; }; }

    var mask = kit.selectField({ label: "Selected mask (readouts)", value: "binary", onChange: run.touch,
      options: [["binary", "Binary (chrome on glass)"], ["att", "Attenuated PSM"], ["alt", "Alternating PSM"]] });
    var duty = kit.rangeField({ label: "Line width w/p", min: 0.1, max: 0.9, step: 0.01, value: 0.5, onInput: run.touch,
      hint: "opaque (or attenuating) fraction of the pitch; lines centred at x = 0" });
    var trans = kit.rangeField({ label: "Attenuated: transmittance T", unit: "%", min: 0, max: 20, step: 0.5, value: 6, onInput: run.touch,
      hint: "intensity through the absorber; amplitude √T (the engine's default is 6 %)" });
    var phase = kit.rangeField({ label: "Attenuated: absorber phase φ", unit: "°", min: 0, max: 360, step: 1, value: 180, onInput: run.touch,
      hint: "180° puts the absorber light in antiphase" });
    var optics = kit.selectField({ label: "Wavelength and NA (* = illustrative NA)", options: optionList, value: "arf", onChange: run.touch });
    var k1 = kit.rangeField({ label: "k₁ of the half-pitch (sets the pitch)", min: 0.15, max: 1, step: 0.01, value: 0.4, onInput: run.touch,
      hint: "pitch p = 2k₁λ/NA" });
    var sigma = kit.rangeField({ label: "Source σ", min: 0, max: 1, step: 0.01, value: 0.5, onInput: run.touch,
      hint: "0 = coherent; a line of 41 source points over |s| ≤ σ" });
    var focus = kit.rangeField({ label: "Defocus z", unit: "nm", min: -1000, max: 1000, step: 1, value: 0, onInput: run.touch });

    var out = kit.tiles([["k1", "k₁ and pitch"], ["contrast", "Image contrast", "contrast"], ["nils", "NILS at the line edge", "NILS"],
      ["imin", "Minimum intensity", "minimum"], ["c0", "Zeroth-order amplitude"], ["limit", "Resolution limit"]]);
    var note = kit.message();
    var speak = kit.announcer();
    var state = null;
    var legendItems = MASKS.map(function (m) { return { key: m, label: TITLES[m], color: STYLE[m].color, style: STYLE[m].legend }; });

    function rowsFor(values, i, dashed) {
      return MASKS.map(function (m) { return [STYLE[m].color, dashed && m !== "binary", fx(values[m][i], 3), NAMES[m], m]; });
    }
    var image = kit.linePlot({
      root: root, label: "Aerial images of the three masks", xLabel: "x (nm)", xExtra: 16, probeLabel: "Read the images along x",
      panels: [{ yLabel: "intensity (clear field = 1)" }], legend: legendItems,
      extras: function (ctx, g, pal, d) { strip(ctx, g, pal, d); },
      readout: function (i) { return { title: "x = " + fx(state.x[i], 1) + " nm", rows: rowsFor(state.y, i, true) }; }
    });
    var pupil = kit.linePlot({
      root: root, label: "Diffraction orders in the pupil", xLabel: "position in the pupil (NA/λ = 1)", height: "22rem",
      probeLabel: "Read the diffraction orders",
      extras: function (ctx, g, pal) { // the pupil |u| ≤ 1, shaded in every panel
        ctx.save();
        ctx.globalAlpha = 0.1;
        ctx.fillStyle = pal.ink;
        g.top.forEach(function (t, i) { ctx.fillRect(g.sx(-1), t, g.sx(1) - g.sx(-1), g.bottom[i] - t); });
        ctx.restore();
      },
      panels: MASKS.map(function (m) { return { yLabel: "|c| " + (m === "binary" ? "binary" : m === "att" ? "att." : "alt.") }; }),
      readoutPoint: function (pt, g) {
        return { title: TITLES[pt.mask] + ", order " + signed(pt.n) + " at " + fx(pt.x, 2) + " NA/λ (phase " + phaseText(pt.phase) +
          ", passes for " + REACH[pt.reach] + ")", rows: [[g.color, false, fx(pt.y, 3), "amplitude |c|"]] };
      }
    });
    var curve = kit.linePlot({
      root: root, label: "Contrast against k₁", xLabel: "k₁ of the half-pitch", panels: [{ yLabel: "contrast" }], legend: legendItems,
      probeLabel: "Read the contrast along k₁",
      readout: function (i) { return { title: "k₁ " + fx(state.k1s[i], 2), rows: rowsFor(state.curves, i, true) }; }
    });
    var imageTable = kit.dataTable("Aerial images over one pitch (clear field = 1)", ["x (nm)", "Binary", "Attenuated PSM", "Alternating PSM"], "Show the images as a table");
    var orderTable = kit.dataTable("Diffraction orders in the pupil (on-axis source point)", ["Mask", "Order", "Position (NA/λ)", "Amplitude |c|", "Phase", "Passes for"], "Show the orders as a table");
    var curveTable = kit.dataTable("Image contrast against k₁", ["k₁", "Binary", "Attenuated PSM", "Alternating PSM"], "Show the contrast curves as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [note, image, kit.hint("The strip under the image is the selected mask: solid blocks are opaque lines, half-tone blocks the attenuating absorber, hatched gaps the spaces shifted by π."),
        pupil, kit.hint("Each stem is one diffraction order on the pupil axis, its height the amplitude |c|; the bar across its top is where the σ source carries it. The shaded band is the pupil (NA/λ); the dashed lines are the (1 + σ)·NA/λ reach."),
        curve, kit.hint("The curves against k₁ treat the source as continuous; the images and the readouts add up 41 points of it and can lie a few hundredths off them. " + kit.HINT)],
      side: [kit.controls("Phase-shift mask inputs", [kit.group("Mask", [mask, duty, trans, phase]), kit.group("Optics and illumination", [optics, k1, sigma, focus])])],
      after: [imageTable, orderTable, curveTable]
    });

    run.write = kit.linkFields("psm", link, {
      fields: [
        ["mask", mask, function () { return "binary"; }, pick(MASKS, "binary")],
        ["optics", optics, function () { return "arf"; }, pick(OPTICS, "arf")],
        ["k1", k1, function () { return 0.4; }],
        ["sigma", sigma, function () { return 0.5; }],
        ["duty", duty, function () { return 0.5; }],
        ["t", trans, function () { return 6; }],
        ["phase", phase, function () { return 180; }],
        ["z", focus, function () { return 0; }]
      ]
    });
    applyFocusLimits(true);

    function preset() { return kit.presetById(optics.get()) || kit.presetById("arf"); }
    function applyFocusLimits(keep) {
      var pr = preset();
      var span = Math.max(50, Math.ceil((4 * pr.wavelength) / (pr.na * pr.na) / 50) * 50);
      var v = focus.get();
      focus.setLimits(-span, span, pr.wavelength < 50 ? 0.5 : 1);
      if (keep) focus.set(v);
    }
    function signed(n) { return n === 0 ? "0" : (n > 0 ? "+" : "−") + Math.abs(n); }
    function phaseText(deg) {
      var r = Math.round(deg);
      if (r === 0) return "0";
      if (Math.abs(r) === 180) return "π";
      if (r === 90) return "+π/2";
      if (r === -90) return "−π/2";
      return kit.minus(String(r)) + "°";
    }
    function strip(ctx, g, pal, d) {
      if (!d.pitch) return;
      var top = g.bottom[0] + 6 * g.k, h = 9;
      ctx.save();
      ctx.fillStyle = pal.grid;
      ctx.fillRect(g.left, top, g.plotW, h);
      var p = d.pitch, w = d.duty * p;
      for (var k = Math.floor(d.xmin / p) - 1; k <= Math.ceil(d.xmax / p) + 1; k++) {
        var a = Math.max(d.xmin, k * p - w / 2), b = Math.min(d.xmax, k * p + w / 2);
        if (b > a) {
          ctx.globalAlpha = d.mask === "att" ? 0.5 : 1;
          ctx.fillStyle = pal.muted;
          ctx.fillRect(g.sx(a), top, g.sx(b) - g.sx(a), h);
          ctx.globalAlpha = 1;
        }
        if (d.mask === "alt" && ((k % 2) + 2) % 2 === 1) { // the space centred at (k + ½)p, k odd: phase π
          var sa = Math.max(d.xmin, k * p + w / 2), sb = Math.min(d.xmax, (k + 1) * p - w / 2);
          if (sb > sa) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(g.sx(sa), top, g.sx(sb) - g.sx(sa), h);
            ctx.clip();
            ctx.strokeStyle = pal.ink;
            ctx.lineWidth = 1;
            ctx.beginPath();
            for (var hx = g.sx(sa) - h; hx < g.sx(sb) + h; hx += 4) { ctx.moveTo(hx, top + h); ctx.lineTo(hx + h, top); }
            ctx.stroke();
            ctx.restore();
          }
        }
      }
      ctx.restore();
    }

    var cache = { key: null };
    update = function () {
      var pr = preset();
      applyFocusLimits(true);
      var sel = mask.get();
      var base = { wavelength: pr.wavelength, na: pr.na, n: pr.n, duty: duty.get(), sigma: sigma.get(), defocus: focus.get(),
        transmittance: trans.get() / 100, phase: phase.get() };
      var pitch = (2 * k1.get() * pr.wavelength) / pr.na;
      var models = {}, mets = {};
      MASKS.forEach(function (m) {
        var pp = Object.assign({ mask: m, pitch: pitch }, base);
        models[m] = imageModel(pp);
        mets[m] = metrics(models[m], pp);
      });
      var mt = mets[sel];

      // the image over two pitches
      var samples = Math.min(801, Math.max(241, Math.round(image.canvas.clientWidth || 480)));
      var xs = [], ys = { binary: [], att: [], alt: [] };
      for (var i = 0; i < samples; i++) {
        var x = -pitch + (2 * pitch * i) / (samples - 1);
        xs.push(x);
        MASKS.forEach(function (m) { ys[m].push(models[m].at(x)); });
      }
      // contrast against k₁: recomputed only when something other than k₁ or the selection changed
      var key = JSON.stringify(base);
      if (cache.key !== key) {
        var k1s = [];
        for (var kk = 0.15; kk <= 1.0 + 1e-9; kk += 0.01) k1s.push(Math.round(kk * 100) / 100);
        var curves = {};
        MASKS.forEach(function (m) { curves[m] = contrastCurve(Object.assign({ mask: m }, base), k1s); });
        cache = { key: key, k1s: k1s, curves: curves };
      }
      state = { x: xs, y: ys, k1s: cache.k1s, curves: cache.curves };

      // tiles
      var c0 = coefficient(sel, 0, { duty: base.duty, transmittance: base.transmittance, phase: base.phase });
      var c0abs = Math.sqrt(c0.re * c0.re + c0.im * c0.im);
      var lim = limit(sel, base.sigma);
      out.set.k1(fx(k1.get(), 2), "p = " + kit.nm(pitch, 1) + ", w = " + kit.nm(base.duty * pitch, 1));
      out.set.contrast(fx(mt.contrast, 3), "binary " + fx(mets.binary.contrast, 2) + " · att. " + fx(mets.att.contrast, 2) + " · alt. " + fx(mets.alt.contrast, 2));
      out.set.nils(isFinite(mt.nils) ? fx(mt.nils, 2) : "—", "w·|d ln I/dx| at x = w/2");
      out.set.imin(fx(mt.imin, 3), "maximum " + fx(mt.imax, 3) + " (clear field = 1)");
      out.set.c0(sel === "alt" ? "0" : fx(c0abs, 3), sel === "alt" ? "the ±1 phases cancel it" : sel === "att" ? (base.phase === 180 ? "1 − (1 + √T)·w/p" : "|1 + (√T·e^(iφ) − 1)·w/p|") : "1 − w/p");
      out.set.limit("k₁ " + fx(lim, 3), sel === "alt" ? "±1 orders 1/p apart in a 2NA/λ pupil" : "1/(2(1 + σ)): orders 0 and ±1 in (1 + σ)·NA/λ");

      var name = NAMES[sel];
      if (!models[sel].modulated) {
        note.show(sel === "alt"
          ? "Below k₁ = 0.25 the ±1 orders, 1/p apart, cannot both pass a pupil 2NA/λ wide for any source point: the alternating image is flat. No mask prints dense lines below k₁ = 0.25 in one exposure."
          : "Below k₁ = " + fx(lim, 3) + " = 1/(2(1 + σ)) no source point passes the zeroth and a first order together: the " + name + " image is flat.");
      } else if (sel === "att" && c0abs < 0.02) {
        note.show("The zeroth order has almost vanished (|c₀| = " + fx(c0abs, 3) + "): without it the ±1 orders beat with each other and the image repeats at half the pitch.");
      } else note.show(null);

      speak.say(TITLES[sel] + " mask: contrast " + fx(mt.contrast, 2) + ", NILS " + (isFinite(mt.nils) ? fx(mt.nils, 1) : "undefined") +
        "; binary " + fx(mets.binary.contrast, 2) + ", attenuated " + fx(mets.att.contrast, 2) + ", alternating " + fx(mets.alt.contrast, 2) + ".");

      // image plot
      var ymax = 1;
      MASKS.forEach(function (m) { ymax = Math.max(ymax, mets[m].imax); });
      image.set({ x: xs, xmin: -pitch, xmax: pitch, pitch: pitch, duty: base.duty, mask: sel,
        panels: [{ min: 0, max: ymax * 1.08, refs: [{ y: 1, label: "clear field" }], series: MASKS.map(function (m) {
          return { y: ys[m], color: STYLE[m].color, dash: STYLE[m].dash, width: m === sel ? 3 : 1.6, alpha: m === sel ? 1 : 0.8, key: m };
        }) }] });
      image.label("Aerial images over two pitches of " + kit.nm(pitch, 0) + " at k₁ " + fx(k1.get(), 2) + ", σ " + fx(base.sigma, 2) +
        ": contrast binary " + fx(mets.binary.contrast, 2) + ", attenuated " + fx(mets.att.contrast, 2) + ", alternating " + fx(mets.alt.contrast, 2) +
        "; the selected " + name + " runs from " + fx(mt.imin, 2) + " to " + fx(mt.imax, 2) + " of the clear field.");
      var rows = [];
      for (i = 0; i <= 20; i++) {
        var xr = -pitch / 2 + (pitch * i) / 20;
        rows.push({ cells: [fx(xr, 1)].concat(MASKS.map(function (m) { return fx(models[m].at(xr), 4); })) });
      }
      imageTable.rows(rows);

      // pupil plot
      var ords = orders({ k1: k1.get(), sigma: base.sigma, duty: base.duty, transmittance: base.transmittance, phase: base.phase });
      var amax = 0.5;
      ords.forEach(function (o) { amax = Math.max(amax, o.amp); });
      amax = Math.ceil(amax * 1.15 * 10) / 10;
      var s = base.sigma, reach = 1 + s;
      pupil.set({ xmin: -2.2, xmax: 2.2, panels: MASKS.map(function (m, pi) {
        var mine = ords.filter(function (o) { return o.mask === m; });
        var polys = [];
        mine.forEach(function (o) {
          polys.push({ points: [[o.u, 0], [o.u, o.amp]], color: STYLE[m].color, alpha: 0 });
          if (s > 0) polys.push({ points: [[Math.max(-2.2, o.u - s), o.amp], [Math.min(2.2, o.u + s), o.amp]], color: STYLE[m].color, alpha: 0 });
        });
        return { min: 0, max: amax, polygons: polys,
          refs: [{ x: -reach }, { x: reach, label: pi === 0 && s >= 0.05 ? "(1+σ)" : null }, { x: -1, dashed: false, label: pi === 0 ? "NA/λ" : null }, { x: 1, dashed: false }],
          scatter: [{ key: m, label: TITLES[m], color: STYLE[m].color, marker: STYLE[m].marker,
            points: mine.map(function (o) { return { x: o.u, y: o.amp, mask: m, n: o.n, phase: o.phase, reach: o.reach }; }) }] };
      }) });
      var passText = MASKS.map(function (m) {
        var list = ords.filter(function (o) { return o.mask === m && o.reach !== "none"; }).map(function (o) { return signed(o.n); });
        return NAMES[m] + " " + (list.length ? list.join(", ") : "none");
      }).join("; ");
      pupil.label("Diffraction orders on the pupil axis for k₁ " + fx(k1.get(), 2) + " and σ " + fx(s, 2) + ", one panel per mask, height = amplitude |c|. Orders reaching the pupil for some source point: " +
        passText + ". The alternating mask has no zeroth order and its orders sit at half the binary spacing.");
      orderTable.rows(ords.map(function (o) {
        return { cells: [TITLES[o.mask], signed(o.n), fx(o.u, 3), fx(o.amp, 4), phaseText(o.phase), REACH[o.reach]] };
      }));

      // contrast against k₁
      curve.set({ x: cache.k1s, xmin: 0.15, xmax: 1, marks: [k1.get()],
        panels: [{ min: 0, max: 1.05, refs: [{ x: limit("binary", s), label: "binary, att." }, { x: 0.25, label: "alt." }],
          series: MASKS.map(function (m) { return { y: cache.curves[m], color: STYLE[m].color, dash: STYLE[m].dash, width: m === sel ? 3 : 1.6, key: m }; }) }] });
      curve.label("Image contrast against k₁ from 0.15 to 1 at σ " + fx(s, 2) + ": binary and attenuated images vanish below k₁ " + fx(limit("binary", s), 3) +
        ", the alternating image below 0.25; at the current k₁ " + fx(k1.get(), 2) + " the contrasts are " + fx(mets.binary.contrast, 2) + ", " +
        fx(mets.att.contrast, 2) + " and " + fx(mets.alt.contrast, 2) + ".");
      var crow = [];
      for (i = 0; i < cache.k1s.length; i += 5) crow.push({ cells: [fx(cache.k1s[i], 2)].concat(MASKS.map(function (m) { return fx(cache.curves[m][i], 3); })) });
      curveTable.rows(crow);
    };
    update();
    return kit.watch([image, pupil, curve], update);
  }

  return { name: "psm", physics: physics, meta: meta, init: init };
});
