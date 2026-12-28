/* explore/stochastics.js — Stochastic failures. Teaching toy, not the Rust engine.
 *
 * How the Poisson tail of the photon count becomes a failure probability for one small feature, and
 * why billions of features per chip keep the dose from falling as features shrink. Photon shot noise
 * only: no resist chemistry, no secondary electrons, no blur, features independent.
 *
 * Model. Mean absorbed photons N̄ = D·A·f_abs / (hc/λ) (the same closed form as HUVPhysics.shotNoise).
 * The count N is Poisson(N̄). ASSUMED failure rule (the user sets m): the feature fails when
 * N ≤ (1 − m)·N̄. Because a count is a whole number, P(N ≤ k) = Q(k + 1, N̄) with Q the regularized
 * upper incomplete gamma function; the toy evaluates Q((1 − m)·N̄ + 1, N̄), which is that exact Poisson
 * probability whenever (1 − m)·N̄ is a whole number and interpolates smoothly (and monotonically)
 * between whole numbers, where the stepwise value would jump by up to 1/(1 − m). Q is computed in
 * log space (series or Lentz continued fraction with a cancellation-free prefactor), so it stays
 * accurate to ~1e-13 relative down to 1e-200 and beyond. The normal approximation Φ(−m√N̄) is shown
 * for comparison. Expected failures among M features = M·P; all print with probability (1 − P)^M.
 *
 * Exports: name, physics { meanCount(p), featureArea(shape, size), logGamma(a), logQ(a, x),
 *   log10PoissonCdf(k, mu), log10NormalTail(z), failure(p), countForTarget(m, log10Target), summary(p) },
 *   meta { title, needs, scenarios }, init(root, link, kit).
 * Deep link: ?calc=stochastics&scenario=<id>&lambda=<13.5|6.7|193|248>&dose=<mJ/cm²>&shape=<circle|square>
 *   &size=<nm>&fabs=<0..1>&margin=<m>&target=<log10 P>&features=<log10 M>
 *
 * Pinned sample points (tests/explore-stochastics.test.mjs and make_stochastics_figure.py assert them;
 * expected values from 50-digit exact summation in Python's decimal module and from
 * future/stochastic-frontier.md):
 *   P(N ≤ 50 | 100) = 2.4015922356168e-8 · P(N ≤ 72 | 144) = 2.3552480842524e-11 · P(N ≤ 100 | 200) = 3.7236412152017e-15
 *   log10 P(N ≤ 500 | 1000) = −68.080721337784 · log10 P(N ≤ 90000 | 1e5) = −226.64727007472
 *   log10 P(N ≤ 990000 | 1e6) = −23.188575346677 · P(N ≤ 1 | 10) = 11·e^−10
 *   opening state (13.5 nm, 30 mJ/cm², 20 nm contact, f_abs 0.16, m 0.2): N̄ 1024.8
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var HC_EV_NM = 1239.84193;           // h·c in eV·nm (CODATA), as in huv-physics.js
  var EV_IN_J = 1.602176634e-19;       // exact since the 2019 SI
  var MJ_PER_CM2_IN_J_PER_NM2 = 1e-17; // 1e-3 J / 1e14 nm²
  var LN10 = Math.LN10;
  var HALF_LN_2PI = 0.5 * Math.log(2 * Math.PI);
  var TINY = 1e-300;

  /* ---- pure physics: plain objects in, numbers out, no DOM */

  function featureArea(shape, size) { return shape === "circle" ? (Math.PI * size * size) / 4 : size * size; }

  /* Mean absorbed photons in the feature (dose mJ/cm², area nm², absorbed fraction). */
  function meanCount(p) {
    var ePhotonJ = (HC_EV_NM / p.wavelength) * EV_IN_J;
    return ((p.dose * MJ_PER_CM2_IN_J_PER_NM2) / ePhotonJ) * p.area * (p.absorbed === undefined ? 1 : p.absorbed);
  }

  /* Stirling's correction lnΓ(a) − [(a − ½)ln a − a + ½ln 2π], valid to < 1e-15 for a ≥ 10. */
  function stirling(a) {
    var r = 1 / a, r2 = r * r;
    return r * (1 / 12 - r2 * (1 / 360 - r2 * (1 / 1260 - r2 * (1 / 1680 - r2 * (1 / 1188 - (r2 * 691) / 360360)))));
  }

  function logGamma(a) {
    var shift = 0;
    while (a < 10) { shift += Math.log(a); a += 1; }
    return (a - 0.5) * Math.log(a) - a + HALF_LN_2PI + stirling(a) - shift;
  }

  /* t − ln(1 + t), without cancellation for small t. */
  function phi(t) {
    if (Math.abs(t) >= 0.1) return t - Math.log1p(t);
    var s = 0, pw = t * t;
    for (var n = 2; n < 60; n++) {
      var term = pw / n;
      s += n % 2 ? -term : term;
      if (Math.abs(term) < 1e-17 * Math.abs(s)) break;
      pw *= t;
    }
    return s;
  }

  /* ln[x^a e^−x / Γ(a)]; for a ≥ 10 as −a·φ((x − a)/a) + ½ln a − ½ln 2π − stirling(a), which avoids
     subtracting two numbers of size a·ln x when a and x are both large. */
  function logPrefactor(a, x) {
    if (a >= 10) return -a * phi((x - a) / a) + 0.5 * Math.log(a) - HALF_LN_2PI - stirling(a);
    return a * Math.log(x) - x - logGamma(a);
  }

  /* ln Q(a, x), the regularized upper incomplete gamma function, a > 0, x ≥ 0. */
  function logQ(a, x) {
    if (!(x > 0)) return 0;
    var lp = logPrefactor(a, x), i;
    if (x < a + 1) { // series for P(a, x); Q = 1 − P is not small here
      var ap = a, del = 1 / a, sum = del;
      for (i = 0; i < 100000; i++) { ap += 1; del *= x / ap; sum += del; if (del < sum * 1e-17) break; }
      return Math.log1p(-Math.min(1, sum * Math.exp(lp)));
    }
    var b = x + 1 - a, c = 1 / TINY, d = 1 / b, h = d; // Lentz's continued fraction for Q
    for (i = 1; i < 100000; i++) {
      var an = -i * (i - a);
      b += 2;
      d = an * d + b; if (Math.abs(d) < TINY) d = TINY;
      c = b + an / c; if (Math.abs(c) < TINY) c = TINY;
      d = 1 / d;
      var step = d * c;
      h *= step;
      if (Math.abs(step - 1) < 1e-16) break;
    }
    return lp + Math.log(h);
  }

  /* log10 P(N ≤ k) for N ~ Poisson(mu), k a whole number ≥ 0. */
  function log10PoissonCdf(k, mu) { return logQ(Math.floor(k) + 1, mu) / LN10; }

  /* log10 Φ(−z), z ≥ 0: Marsaglia's series below 3, the continued fraction of the Mills ratio above. */
  function log10NormalTail(z) {
    if (z < 3) {
      var s = z, term = z, z2 = z * z;
      for (var n = 1; n < 200 && Math.abs(term) > 1e-17 * Math.abs(s); n++) { term *= z2 / (2 * n + 1); s += term; }
      return Math.log10(0.5 - Math.exp(-0.5 * z2 - HALF_LN_2PI) * s);
    }
    var r = 0;
    for (var k = 120; k >= 1; k--) r = k / (z + r);
    return (-0.5 * z * z - HALF_LN_2PI - Math.log(z + r)) / LN10;
  }

  /* The failure probability of one feature with mean count `mean` under margin m.
     floor (optional, log10): skip the evaluation when a Chernoff bound is already below it. */
  function failure(p) {
    var mu = p.mean, m = p.margin, x = (1 - m) * mu;
    var out = { threshold: x, z: m * Math.sqrt(mu), log10: 0, below: false };
    out.log10Normal = log10NormalTail(out.z);
    if (!(mu > 0)) return out;
    if (p.floor !== undefined && x + 1 < mu) { // P ≤ P(N ≤ x + 1) ≤ e^−μ (eμ/(x+1))^(x+1)
      var bound = (-mu + (x + 1) * (1 + Math.log(mu / (x + 1)))) / LN10;
      if (bound < p.floor) { out.log10 = p.floor; out.below = true; return out; }
    }
    out.log10 = Math.min(0, logQ(x + 1, mu) / LN10);
    return out;
  }

  /* The mean count at which the failure probability equals 10^log10Target (bisection in ln N̄; the
     failure probability falls monotonically with N̄ for 0 < m < 1, which the tests check on a grid). */
  function countForTarget(m, log10Target) {
    var lo = Math.log(1e-3), hi = Math.log(1e9);
    if (failure({ mean: Math.exp(hi), margin: m }).log10 > log10Target) return NaN;
    for (var i = 0; i < 80; i++) {
      var mid = 0.5 * (lo + hi);
      if (failure({ mean: Math.exp(mid), margin: m }).log10 > log10Target) lo = mid; else hi = mid;
    }
    return Math.exp(0.5 * (lo + hi));
  }

  /* Everything the tiles show. p: { wavelength, dose, shape, size, absorbed, margin, target (log10), features (log10) } */
  function summary(p) {
    var area = featureArea(p.shape, p.size);
    var mean = meanCount({ wavelength: p.wavelength, dose: p.dose, area: area, absorbed: p.absorbed });
    var f = failure({ mean: mean, margin: p.margin });
    var need = countForTarget(p.margin, p.target);
    var pf = Math.pow(10, f.log10);
    return {
      area: area, mean: mean, sigma: Math.sqrt(mean), relSigma: 1 / Math.sqrt(mean), threshold: f.threshold, z: f.z,
      log10P: f.log10, log10Normal: f.log10Normal, countForTarget: need, doseForTarget: (p.dose * need) / mean,
      log10Expected: p.features + f.log10,
      allPrint: Math.exp(Math.pow(10, p.features) * Math.log1p(-pf)) // (1 − P)^M; 1 when P underflows
    };
  }

  var physics = {
    meanCount: meanCount, featureArea: featureArea, logGamma: logGamma, logQ: logQ, log10PoissonCdf: log10PoissonCdf,
    log10NormalTail: log10NormalTail, failure: failure, countForTarget: countForTarget, summary: summary
  };

  var meta = {
    title: "Stochastic failures",
    needs: ["plots"],
    scenarios: [
      { id: "shrink", label: "Shrink to 14 nm", params: { size: 14 },
        note: "A 0.7× shrink halves the area, and so the photon count, at the same dose: the failure probability rises about a hundred-thousandfold, from about 0.2 failures per chip to about 20,000." },
      { id: "pay", label: "Pay with dose", params: { size: 14, dose: 61 },
        note: "Doubling the dose restores the photon count of the 20 nm contact, and with it the failure rate; the dose for the target doubles too, to about 69 mJ/cm². At a fixed failure rule the dose must rise as one over the area." },
      { id: "arf", label: "Same contact at 193 nm", params: { lambda: "193" },
        note: "A 193 nm photon carries 14 times less energy, so the same dose brings 14 times as many photons and the failure probability drops far below the chart: at ArF this failure mechanism is out of reach." },
      { id: "tin", label: "A resist absorbing more", params: { fabs: 0.41 },
        note: "A tin-based resist absorbs about 2.5 times more of the light than the organic one assumed here: the same dose now gives a failure probability below 10⁻²⁰." },
      { id: "half", label: "Fail at half the mean", params: { margin: 0.5, size: 8 },
        note: "The stochastic-frontier page's rule, fail at half the mean count, on an 8 nm contact: 6.4σ, like the opening state, yet the dashed normal approximation now overstates the exact tail more than 70 times, against about 4 times at m 0.2." }
    ]
  };

  /* ---- widget */

  var SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  function sup(n) { return String(n).replace(/[-0-9]/g, function (ch) { return SUP[ch]; }); }
  function pow10(e) { return e === 0 ? "1" : "10" + sup(e); }
  var FLOOR = -30; // the plots stop at 10⁻³⁰; tiles and readouts give the exact value below it
  var WAVELENGTHS = [["13.5", "EUV, 13.5 nm"], ["6.7", "Beyond-EUV, 6.7 nm (hypothetical)"], ["193", "ArF, 193 nm"], ["248", "KrF, 248 nm"]];
  var TARGETS = [["-6", "10⁻⁶"], ["-9", "10⁻⁹"], ["-12", "10⁻¹²"], ["-15", "10⁻¹⁵"], ["-18", "10⁻¹⁸"]];
  var FEATURES = [["6", "10⁶"], ["8", "10⁸"], ["9", "10⁹"], ["10", "10¹⁰"], ["11", "10¹¹"]];
  function whitelist(list, fallback) {
    return function (v) { for (var i = 0; i < list.length; i++) if (list[i][0] === String(v)) return list[i][0]; return fallback; };
  }

  function init(root, link, kit) {
    /* A probability (or count) from its log10, any magnitude: "0.42", "3.1 × 10⁻¹²", "2.0 × 10⁻¹³⁹". */
    function fmtLog(l10, plainAbove) {
      if (!isFinite(l10)) return "—";
      if (l10 >= (plainAbove === undefined ? -2 : plainAbove) && l10 < 6) return Number(Math.pow(10, l10).toPrecision(2)).toLocaleString("en-US");
      var e = Math.floor(l10), mant = Math.pow(10, l10 - e);
      if (mant >= 9.95) { mant = 1; e += 1; }
      return mant.toFixed(1) + " × 10" + sup(e);
    }
    function fmtP(l10) { return fmtLog(l10, -2); }
    function shown(l10) { return l10 <= FLOOR ? "below 10⁻³⁰" : fmtP(l10); } // the map stores the floor for cells below it

    var box = kit.card(root, "Stochastic failures (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var touch = run.touch;
    var lambda = kit.selectField({ label: "Wavelength", options: WAVELENGTHS, value: "13.5", onChange: touch });
    var dose = kit.rangeField({ label: "Dose", unit: "mJ/cm²", min: 1, max: 200, step: 1, value: 30, onInput: touch });
    var shape = kit.selectField({ label: "Feature shape", options: [["circle", "Round contact (size = diameter)"], ["square", "Square (size = side)"]], value: "circle", onChange: touch });
    var size = kit.rangeField({ label: "Feature size", unit: "nm", min: 4, max: 60, step: 1, value: 20, onInput: touch });
    var fabs = kit.rangeField({ label: "Fraction absorbed in the resist", min: 0.01, max: 1, step: 0.01, value: 0.16, onInput: touch,
      hint: "Illustrative: 0.16 for a 35 nm organic resist at 5 µm⁻¹, 0.41 for a tin-based one at 15 µm⁻¹ (the stochastic-frontier page's examples)" });
    var margin = kit.rangeField({ label: "Dose margin m", min: 0.05, max: 0.9, step: 0.01, value: 0.2, onInput: touch,
      hint: "The assumed failure rule: a feature fails if it absorbs (1 − m) × its mean count or fewer photons" });
    var target = kit.selectField({ label: "Target failure probability per feature", options: TARGETS, value: "-12", onChange: touch });
    var features = kit.selectField({ label: "Features of this kind per chip", options: FEATURES, value: "10", onChange: touch });

    var out = kit.tiles([["mean", "Mean absorbed photons", "photons"], ["margin", "Margin in σ"], ["pfail", "Failure probability", "fails"],
      ["chip", "Expected failures per chip"], ["dose", "Dose for the target", "for the target"]]);
    var warn = kit.message();
    var speak = kit.announcer();
    var state = null;

    var key = kit.legend([[2, "0.7 × size"], [1, "this size, exact Poisson"], [1, "this size, normal approximation", "dashed"], [3, "1.4 × size"]]);
    var plot = kit.linePlot({
      root: root, label: "Failure probability against dose", xLabel: "dose (mJ/cm²)", height: "18rem",
      panels: [{ yLabel: "log₁₀ failure probability" }],
      readout: function (i) {
        return {
          title: "dose " + kit.fixed(state.doses[i], 1).replace(/\.0$/, "") + " mJ/cm², failure probability",
          rows: [[2, false, fmtP(state.curves[0][i]), kit.nm(state.sizes[0]) + " " + state.noun],
            [1, false, fmtP(state.curves[1][i]), kit.nm(state.sizes[1]) + " " + state.noun + ", exact"],
            [1, true, fmtP(state.normal[i]), kit.nm(state.sizes[1]) + ", normal approximation"],
            [3, false, fmtP(state.curves[2][i]), kit.nm(state.sizes[2]) + " " + state.noun]]
        };
      }
    });
    var heat = kit.heatmap({
      root: root, label: "Failure probability over feature size and dose", xLabel: "feature size (nm)", yLabel: "dose (mJ/cm²)",
      zLabel: "failure probability", format: function (z) { return pow10(Math.round(z)); },
      readout: function (ix, iy) {
        var s = state.map.xs[ix], d = state.map.ys[iy];
        return { title: kit.nm(s, 1) + " " + state.noun + ", " + kit.fixed(d, 0) + " mJ/cm²",
          rows: [[null, false, shown(state.map.z[iy * state.map.nx + ix]), "failure probability"]] };
      }
    });
    var curveTable = kit.dataTable("Failure probability against dose", ["Dose (mJ/cm²)"], "Show the curves as a table");
    var mapTable = kit.dataTable("Failure probability over feature size and dose, sampled", ["dose \\ size"], "Show the map as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [warn, key, plot, kit.hint(kit.HINT), heat,
        kit.hint("The map's contour is the target: below and left of it features fail more often than the target allows.")],
      side: [kit.controls("Stochastic-failure inputs", [kit.group("Exposure", [lambda, dose]), kit.group("Feature and resist", [shape, size, fabs]),
        kit.group("Failure rule (an assumption)", [margin, target, features])])],
      after: [curveTable, mapTable]
    });

    run.write = kit.linkFields("stochastics", link, {
      fields: [
        ["lambda", lambda, function () { return "13.5"; }, whitelist(WAVELENGTHS, "13.5")],
        ["dose", dose, function () { return 30; }],
        ["shape", shape, function () { return "circle"; }, function (v) { return v === "square" ? "square" : "circle"; }],
        ["size", size, function () { return 20; }],
        ["fabs", fabs, function () { return 0.16; }],
        ["margin", margin, function () { return 0.2; }],
        ["target", target, function () { return "-12"; }, whitelist(TARGETS, "-12")],
        ["features", features, function () { return "10"; }, whitelist(FEATURES, "10")]
      ]
    });

    var DOSES = [];
    for (var i = 0; i <= 398; i++) DOSES.push(1 + i * 0.5);

    update = function () {
      var p = { wavelength: parseFloat(lambda.get()), dose: dose.get(), shape: shape.get(), size: size.get(), absorbed: fabs.get(),
        margin: margin.get(), target: parseFloat(target.get()), features: parseFloat(features.get()) };
      var r = summary(p);
      var noun = p.shape === "circle" ? "contact" : "square";
      var sizes = [0.7 * p.size, p.size, 1.4 * p.size];
      var perDose = sizes.map(function (s) { return meanCount({ wavelength: p.wavelength, dose: 1, area: featureArea(p.shape, s), absorbed: p.absorbed }); });

      /* Curves: exact values kept for the readout and table; the drawn copy stops at the floor. */
      var curves = sizes.map(function () { return []; }), normal = [];
      DOSES.forEach(function (d) {
        perDose.forEach(function (c, k) { curves[k].push(failure({ mean: c * d, margin: p.margin }).log10); });
        normal.push(log10NormalTail(p.margin * Math.sqrt(perDose[1] * d)));
      });
      function clip(arr) {
        var hit = false;
        return arr.map(function (v) { if (hit) return NaN; if (v < FLOOR) { hit = true; return FLOOR; } return v; });
      }

      /* Map: 112 × 100 cells over 4–60 nm (the size slider's range) and 0–200 mJ/cm². */
      var nx = 112, ny = 100, xs = [], ys = [], z = new Array(nx * ny), ix, iy;
      for (ix = 0; ix < nx; ix++) xs.push(4 + (56 * (ix + 0.5)) / nx);
      for (iy = 0; iy < ny; iy++) ys.push((200 * (iy + 0.5)) / ny);
      for (ix = 0; ix < nx; ix++) {
        var c = meanCount({ wavelength: p.wavelength, dose: 1, area: featureArea(p.shape, xs[ix]), absorbed: p.absorbed });
        for (iy = 0; iy < ny; iy++) z[iy * nx + ix] = Math.max(FLOOR, failure({ mean: c * ys[iy], margin: p.margin, floor: FLOOR - 1 }).log10);
      }
      state = { doses: DOSES, sizes: sizes, curves: curves, normal: normal, noun: noun, map: { nx: nx, xs: xs, ys: ys, z: z } };

      var targetText = pow10(p.target);
      out.set.mean(kit.sig(r.mean, 4), "1σ = √mean = " + kit.sig(r.sigma, 3) + " (" + kit.percent(r.relSigma) + ")");
      out.set.margin(kit.fixed(r.z, 2) + " σ", "fails at " + kit.sig(r.threshold, 4) + " photons or fewer");
      out.set.pfail(fmtP(r.log10P), "normal approximation " + fmtP(r.log10Normal));
      out.set.chip(fmtLog(r.log10Expected, -2), "among " + pow10(p.features) + "; all print: " +
        (r.allPrint > 0.999 ? "> 99.9 %" : r.allPrint < 0.001 ? "< 0.1 %" : kit.percent(r.allPrint)));
      out.set.dose(isFinite(r.doseForTarget) ? kit.sig(r.doseForTarget, 3) + " mJ/cm²" : "—",
        "P = " + targetText + " needs a mean of " + kit.sig(r.countForTarget, 4));
      warn.show(r.doseForTarget > 200 ? "The target needs " + kit.sig(r.doseForTarget, 3) + " mJ/cm², beyond this explorer's dose range (200 mJ/cm²)." :
        r.log10P > Math.log10(0.5) ? "More than half of these features fail: the margin is inside the ordinary shot-noise spread." : null);
      speak.say("At " + kit.fixed(p.dose, 0) + " mJ/cm², " + kit.sig(r.mean, 3) + " absorbed photons per " + kit.nm(p.size) + " " + noun +
        ": failure probability " + fmtP(r.log10P) + ", target " + targetText + " needs " + (isFinite(r.doseForTarget) ? kit.sig(r.doseForTarget, 3) + " mJ/cm²" : "no reachable dose") + ".");

      var lineOf = function (k) { return kit.nm(sizes[k]); };
      plot.set({
        x: DOSES, xmin: 0, xmax: 200, marks: [p.dose],
        panels: [{
          min: FLOOR, max: 0,
          series: [
            { y: clip(curves[0]), color: 2, width: 1.6, label: lineOf(0) },
            { y: clip(normal), color: 1, dashed: true, width: 1.6 },
            { y: clip(curves[1]), color: 1, width: 2.6, label: lineOf(1) },
            { y: clip(curves[2]), color: 3, width: 1.6, label: lineOf(2) }
          ],
          refs: [{ y: p.target, label: "target " + targetText }].concat(r.doseForTarget <= 200 ? [{ x: r.doseForTarget, label: "dose for target" }] : [])
        }]
      });
      plot.label("Failure probability against dose for " + lineOf(0) + ", " + lineOf(1) + " and " + lineOf(2) + " " + noun + "s at " + lambda.get() +
        " nm, margin " + kit.fixed(p.margin, 2) + ": at " + kit.fixed(p.dose, 0) + " mJ/cm² the " + lineOf(1) + " " + noun + " fails with probability " +
        fmtP(r.log10P) + " (normal approximation " + fmtP(r.log10Normal) + "); the target " + targetText + " needs " +
        (isFinite(r.doseForTarget) ? kit.sig(r.doseForTarget, 3) + " mJ/cm²" : "no reachable dose") + ".");
      curveTable.headers(["Dose (mJ/cm²)"].concat(sizes.map(function (s, k) { return lineOf(k) + (k === 1 ? ", exact" : ""); }), [lineOf(1) + ", normal approximation"]));
      var rows = [];
      for (var d = 10; d <= 200; d += 10) {
        var j = (d - 1) * 2;
        rows.push({ cells: [String(d), shown(curves[0][j]), shown(curves[1][j]), shown(curves[2][j]), shown(normal[j])], current: d === Math.round(p.dose / 10) * 10 });
      }
      curveTable.rows(rows);

      heat.set({ nx: nx, ny: ny, z: z, xmin: 4, xmax: 60, ymin: 0, ymax: 200, zmin: FLOOR, zmax: 0, contour: p.target,
        points: [{ x: p.size, y: p.dose, label: "this setting" }] });
      heat.label("Map of the failure probability of a " + noun + " over feature size 4 to 60 nm and dose 0 to 200 mJ/cm² at " + lambda.get() +
        " nm; the contour marks the target " + targetText + ", reached at " + (isFinite(r.doseForTarget) ? kit.sig(r.doseForTarget, 3) + " mJ/cm²" : "no dose") +
        " for " + kit.nm(p.size) + "; dose along the contour rises as one over the area.");
      heat.table(mapTable, { cols: 6, rows: 9, corner: "dose (mJ/cm²) \\ size (nm)", x: function (v) { return kit.fixed(v, 0); },
        y: function (v) { return kit.fixed(v, 0); }, z: shown });
    };
    update();
    return kit.watch([plot, heat], update);
  }

  return { name: "stochastics", physics: physics, meta: meta, init: init };
});
