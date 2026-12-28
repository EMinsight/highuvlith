/* explore/resistblur.js — Resist blur and contrast. Teaching toy, not the Rust engine.
 *
 * The core 1-D Abbe image of a line/space grating (HUVPhysics.aerialModel, the aerial-image page's toy)
 * is blurred by a Gaussian of standard deviation σ_b before a resist records it, then developed column by
 * column through a smooth contrast curve. Pure physics first (no DOM), then the widget on the kit.
 *
 *   I(x)   = Σ_q [a_q cos(2πqx/p) + b_q sin(2πqx/p)]   harmonics by an exact DFT of the band-limited image
 *   Ĩ(x)   = Σ_q G_q [a_q cos + b_q sin],   G_q = exp(−2π²σ_b²q²/p²)   (σ_b = the engine's PEB length L_D)
 *   T(x)   = 1 / (1 + (Ĩ(x)/t)^n),   n = 4γ/ln 10   (positive resist: thickness left; γ = steepest
 *            −dT/dlog₁₀(dose), reached at Ĩ = t, so the half-thickness width is the threshold CD for any γ)
 *   p½     = πσ_b·√(2/ln 2) ≈ 5.336σ_b   (G_1 = ½: blur halves a two-beam image's contrast)
 *   cutoff = λ/((1 + σ_out)·NA)   (no first order passes below it: the lens's own limit)
 *
 * Exports: name, physics { blurFactor(σ_b, p, q), halfContrastPitch(σ_b), lensCutoff(p), exponent(γ),
 *   harmonics(p), continuousHarmonics(p), blurred(h, σ_b) -> at(x), thickness(I, p), analyse(p),
 *   contrastCurve(p, blurs) },
 *   meta { title, needs, scenarios }, init(root, link, kit).
 * Deep link: ?calc=resistblur&preset=<krf|arf|arfi|euv|hna>&sigma=<σ out>&sigmain=<σ in>&pitch=<nm>
 *   &duty=<w/p>&blur=<nm>&gamma=<γ>&threshold=<t>&scenario=<id>
 *
 * Pinned sample points (tests/explore-resistblur.test.mjs; make_resistblur_figure.py asserts the same):
 *   opening state EUV 13.5 nm, NA 0.33, σ 0.7, p 32 nm, 1:1, σ_b 5 nm, γ 5, t 0.3 — a two-beam image
 *   (24 of 41 source points pass one first order, f = 24/41):
 *     aerial contrast (f/π)/(¼ + f/π²) = 0.6023981; G_1 = exp(−2π²·25/32²) = 0.6176000; blurred 0.3720411
 *     NILS = π·contrast = 1.168802 (1:1, edge at p/4); printed CD (p/π)·acos((I₀ − t)/(G_1 f/π)) = 15.17503 nm,
 *     I₀ = ¼ + f/π² = 0.3093100; thickness left at the line centre 0.977597, at the space centre 0.046851
 *     (γ 1.5: 0.756351 and 0.288262; the 112 nm ArF-water grating has the same f, so the same aerial contrast)
 *   G_1 at 112 nm: 5 nm 0.9614238, 30 nm 0.2426251 (the engine's Gaussian bake gives the same ratios)
 *   p½(5 nm) 26.68223 nm, p½(30 nm) 160.0934 nm; cutoff EUV 0.33 σ 0.7 24.06417 nm, ArF water NA 1.35 84.09586 nm
 *   k₁ 0.30 dipole σ 0.8333 at ArF 193/0.93 (p 124.516 nm): (2/π)/(½ + 2/π²) = 0.9060367, × G_1(10 nm) → 0.7977260
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;          // node: tests import it
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta); // site
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var CORE = null;
  /* HUVPhysics: on the site the loader has put it on window before this script; in node, require it. */
  function core() {
    if (CORE) return CORE;
    if (typeof window !== "undefined" && window.HUVPhysics) CORE = window.HUVPhysics;
    else if (typeof require === "function") CORE = require("../huv-physics.js");
    return CORE;
  }

  var TWO_PI = 2 * Math.PI;

  /* ---------------------------------------------------------------- pure physics */

  function blurFactor(sigma, pitch, q) {
    var k = (Math.PI * sigma * q) / pitch;
    return Math.exp(-2 * k * k);
  }

  function halfContrastPitch(sigma) { return Math.PI * sigma * Math.sqrt(2 / Math.LN2); }

  function lensCutoff(p) { return p.wavelength / ((1 + Math.max(0, p.sigmaOut)) * p.na); }

  function exponent(gamma) { return (4 * gamma) / Math.LN10; }

  /* Harmonics of the core toy's in-focus image over one period. The image holds harmonics up to
     q = 2·mMax (pairs of passing orders), so N = 4·mMax + 16 samples give an exact DFT. */
  function harmonics(p) {
    var P = core();
    var pitch = p.pitch;
    var model = P.aerialModel({ wavelength: p.wavelength, na: p.na, pitch: pitch, cd: p.duty * pitch,
      sigmaIn: p.sigmaIn, sigmaOut: p.sigmaOut });
    var sMax = Math.max(Math.abs(p.sigmaIn || 0), Math.abs(p.sigmaOut || 0));
    var mMax = Math.floor(((1 + sMax) * p.na * pitch) / p.wavelength) + 1;
    var Q = 2 * mMax;
    var N = 4 * mMax + 16;
    var ys = new Float64Array(N);
    for (var k = 0; k < N; k++) ys[k] = model.at((pitch * k) / N);
    var a = new Float64Array(Q + 1);
    var b = new Float64Array(Q + 1);
    for (var q = 0; q <= Q; q++) {
      var sa = 0, sb = 0;
      for (k = 0; k < N; k++) {
        var ph = (TWO_PI * q * k) / N;
        sa += ys[k] * Math.cos(ph);
        sb += ys[k] * Math.sin(ph);
      }
      a[q] = q === 0 ? sa / N : (2 * sa) / N;
      b[q] = q === 0 ? 0 : (2 * sb) / N;
    }
    return { pitch: pitch, a: a, b: b, model: model, firstOrder: model.passesFirstOrder };
  }

  /* The same harmonics from a continuous source: a pair of orders counts for the share of the source from which both
     pass, an overlap of intervals. A sweep over the pitch then runs without a step for every source point. */
  function continuousHarmonics(p) {
    var outer = Math.max(0, p.sigmaOut), inner = Math.max(0, Math.min(p.sigmaIn || 0, outer));
    if (inner === outer) return harmonics(p); // one point, or two
    var c = core().maskCoefficient, cd = p.duty * p.pitch;
    var step = p.wavelength / (p.na * p.pitch); // order spacing in pupil units
    var top = Math.floor((1 + outer) / step);
    var a = new Float64Array(2 * top + 1);
    function overlap(lo, hi, from, to) { return Math.max(0, Math.min(hi, to) - Math.max(lo, from)); }
    for (var m = -top; m <= top; m++) {
      for (var n = m; n <= top; n++) {
        var lo = -1 - m * step, hi = 1 - n * step; // m passes from lo upwards, n up to hi
        var share = (overlap(lo, hi, inner, outer) + overlap(lo, hi, -outer, -inner)) / (2 * (outer - inner));
        a[n - m] += (n === m ? 1 : 2) * c(m, cd, p.pitch) * c(n, cd, p.pitch) * share;
      }
    }
    return { pitch: p.pitch, a: a, b: new Float64Array(2 * top + 1) };
  }

  /* The blurred image Ĩ(x) as a model object (P.imageMetrics only needs `at`). */
  function blurred(h, sigma) {
    var Q = h.a.length - 1;
    var A = new Float64Array(Q + 1);
    var B = new Float64Array(Q + 1);
    for (var q = 0; q <= Q; q++) {
      var g = blurFactor(sigma, h.pitch, q);
      A[q] = h.a[q] * g;
      B[q] = h.b[q] * g;
    }
    return {
      at: function (x) {
        var t = (TWO_PI * x) / h.pitch;
        var c1 = Math.cos(t), s1 = Math.sin(t), c = 1, s = 0, sum = A[0];
        for (var q = 1; q <= Q; q++) {
          var nc = c * c1 - s * s1;
          s = s * c1 + c * s1;
          c = nc;
          sum += A[q] * c + B[q] * s;
        }
        return sum;
      }
    };
  }

  /* Thickness left by a positive resist at relative dose I (threshold t = the half-thickness dose). */
  function thickness(I, p) {
    if (!(I > 0)) return 1;
    return 1 / (1 + Math.pow(I / p.threshold, exponent(p.gamma)));
  }

  function contrastOf(model, pitch, samples) {
    var n = samples || 96, hi = -Infinity, lo = Infinity;
    for (var i = 0; i < n; i++) {
      var v = model.at((pitch * i) / n);
      if (v > hi) hi = v;
      if (v < lo) lo = v;
    }
    return hi + lo > 0 ? (hi - lo) / (hi + lo) : 0;
  }

  /* First x in [0, p/2] (line centre → space centre) where the image rises through `level`. */
  function riseAt(model, pitch, level) {
    var n = 240, x0 = 0, v0 = model.at(0);
    if (v0 >= level) return 0;
    for (var i = 1; i <= n; i++) {
      var x1 = (pitch * i) / (2 * n), v1 = model.at(x1);
      if (v1 >= level) {
        for (var it = 0; it < 50; it++) {
          var mid = 0.5 * (x0 + x1);
          if (model.at(mid) >= level) x1 = mid; else x0 = mid;
        }
        return 0.5 * (x0 + x1);
      }
      x0 = x1;
    }
    return null;
  }

  /* Everything the readouts show for one parameter set. */
  function analyse(p) {
    var P = core();
    var h = harmonics(p);
    var img = blurred(h, p.blur);
    var mp = { pitch: p.pitch, cd: p.duty * p.pitch, threshold: p.threshold };
    var aer = P.imageMetrics(h.model, mp);
    var blu = P.imageMetrics(img, mp);
    var n = exponent(p.gamma);
    var level90 = p.threshold * Math.pow(9, -1 / n);   // T = 0.9
    var level10 = p.threshold * Math.pow(9, 1 / n);    // T = 0.1
    var lineT = thickness(img.at(0), p);
    var spaceT = thickness(img.at(p.pitch / 2), p);
    var edge = null;
    if (lineT >= 0.9 && spaceT <= 0.1) {
      var x90 = riseAt(img, p.pitch, level90), x10 = riseAt(img, p.pitch, level10);
      if (x90 !== null && x10 !== null) edge = x10 - x90;
    }
    return {
      harmonics: h, image: img, aerial: aer, blurred: blu, mean: h.a[0],
      factor: blurFactor(p.blur, p.pitch, 1), half: p.blur > 0 ? halfContrastPitch(p.blur) : null,
      cutoff: lensCutoff(p), lineT: lineT, spaceT: spaceT, edge: edge
    };
  }

  /* Contrast against pitch at fixed duty for the aerial image and each blur length in `blurs`, from a continuous source. */
  function contrastCurve(p, blurs, lo, hi, count) {
    var pitches = [], aerial = [], curves = blurs.map(function () { return []; });
    for (var i = 0; i < count; i++) {
      var pitch = lo + ((hi - lo) * i) / (count - 1);
      var h = continuousHarmonics(Object.assign({}, p, { pitch: pitch }));
      pitches.push(pitch);
      aerial.push(contrastOf(blurred(h, 0), pitch));
      for (var j = 0; j < blurs.length; j++) curves[j].push(contrastOf(blurred(h, blurs[j]), pitch));
    }
    return { pitch: pitches, aerial: aerial, curves: curves };
  }

  var physics = {
    blurFactor: blurFactor, halfContrastPitch: halfContrastPitch, lensCutoff: lensCutoff, exponent: exponent,
    harmonics: harmonics, continuousHarmonics: continuousHarmonics, blurred: blurred, thickness: thickness,
    contrastOf: contrastOf, analyse: analyse, contrastCurve: contrastCurve
  };

  /* ---------------------------------------------------------------- scenarios */

  var meta = {
    title: "Resist blur and contrast",
    needs: ["plots"],
    scenarios: [
      { id: "no-blur", label: "No blur", params: { blur: 0 },
        note: "With no blur the solid curve lies on the dashed aerial image and both contrast numbers agree: the resist records the image as the lens formed it." },
      { id: "immersion", label: "Immersion, same blur", params: { preset: "arfi", pitch: 112 },
        note: "At nearly the same k₁ the 193 nm immersion image on a 112 nm pitch has the same aerial contrast as the 32 nm EUV one, but the same 5 nm blur keeps 96 % of it instead of 62 %." },
      { id: "low-gamma", label: "Low-contrast resist", params: { gamma: 1.5 },
        note: "A low γ leaves the line short of full thickness and the space short of clearing, while the printed CD, read at half thickness, does not move." },
      { id: "long-bake", label: "30 nm bake", params: { preset: "arfi", pitch: 112, blur: 30 },
        note: "The engine's default 30 nm bake keeps 24 % of the contrast at 112 nm and halves it already at a 160 nm pitch, well above the lens cutoff of 84 nm: here the resist, not the lens, limits." }
    ]
  };

  var PRESET_IDS = ["krf", "arf", "arfi", "euv", "hna"];
  var DEFAULTS = { preset: "euv", sigma: 0.7, sigmain: 0, pitch: 32, duty: 0.5, blur: 5, gamma: 5, threshold: 0.3 };

  /* ---------------------------------------------------------------- the widget */

  function init(root, link, kit) {
    var box = kit.card(root, "Resist blur and contrast (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    function presetOf(id) { return kit.presetById(id) || kit.presetById(DEFAULTS.preset); }
    function pitchLimits(pr) {
      var u = pr.wavelength / pr.na, step = u < 100 ? 0.1 : 1;
      return { min: Math.ceil((0.4 * u) / step) * step, max: Math.floor((4 * u) / step) * step, step: step };
    }
    function round(v, step) { return Number((Math.round(v / step) * step).toFixed(step < 1 ? 1 : 0)); }

    var preset = kit.selectField({
      label: "Wavelength and NA",
      options: PRESET_IDS.map(function (id) { var pr = presetOf(id); return [id, pr.label + ", NA " + pr.na]; }),
      value: DEFAULTS.preset,
      onChange: function () { applyPreset(true); run.touch(); },
      hint: "changing it keeps k₁, so the aerial image keeps its shape"
    });
    var sigmaOut = kit.rangeField({ label: "σ outer", min: 0, max: 1, step: 0.01, value: DEFAULTS.sigma, onInput: run.touch });
    var sigmaIn = kit.rangeField({ label: "σ inner", min: 0, max: 1, step: 0.01, value: DEFAULTS.sigmain, onInput: run.touch,
      hint: "above 0 the 1-D source becomes two poles" });
    var lim0 = pitchLimits(presetOf(DEFAULTS.preset));
    var pitch = kit.rangeField({ label: "Pitch", unit: "nm", min: lim0.min, max: lim0.max, step: lim0.step, value: DEFAULTS.pitch, onInput: run.touch });
    var duty = kit.rangeField({ label: "Line width, fraction of the pitch", min: 0.2, max: 0.8, step: 0.01, value: DEFAULTS.duty, onInput: run.touch });
    var blur = kit.rangeField({ label: "Blur length", unit: "nm", min: 0, max: 50, step: 0.5, value: DEFAULTS.blur, onInput: run.touch,
      hint: "the Gaussian's standard deviation σ_b, the engine's PEB diffusion length" });
    var gamma = kit.rangeField({ label: "Resist contrast γ (illustrative)", min: 0.5, max: 20, step: 0.1, value: DEFAULTS.gamma, onInput: run.touch });
    var threshold = kit.rangeField({ label: "Threshold (clear field = 1)", min: 0.05, max: 0.95, step: 0.01, value: DEFAULTS.threshold, onInput: run.touch,
      hint: "the dose that leaves half the thickness, in units of the nominal dose" });

    /* Preset as a link field: setting it also moves the pitch limits (and, from the select, keeps k₁). */
    var lastPreset = DEFAULTS.preset;
    function applyPreset(keepK1) {
      var from = presetOf(lastPreset), to = presetOf(preset.get());
      var lim = pitchLimits(to);
      var v = pitch.get();
      if (keepK1) v = v * (to.wavelength / to.na) / (from.wavelength / from.na);
      pitch.setLimits(lim.min, lim.max, lim.step);
      pitch.set(round(v, lim.step));
      lastPreset = preset.get();
    }
    var presetLink = {
      get: preset.get,
      set: function (v) { preset.set(v); applyPreset(false); }
    };

    var out = kit.tiles([["contrast", "Contrast, aerial → after blur", "contrast"], ["nils", "NILS at the line edge", "NILS"],
      ["cd", "Printed CD (half thickness)", "printed CD"], ["edge", "Developed edge, 10–90 %"], ["half", "Blur halves contrast at"]]);
    var warn = kit.message();
    var speak = kit.announcer();
    var state = null;

    var imagePlot = kit.linePlot({
      root: root, label: "Image and developed profile", xLabel: "x (nm), line centred at 0",
      panels: [{ yLabel: "intensity" }, { yLabel: "resist left" }],
      readout: function (i) {
        return { title: "x " + kit.fixed(state.x[i], 1) + " nm", rows: [
          [1, true, kit.fixed(state.aer[i], 3), "aerial image"],
          [2, false, kit.fixed(state.blu[i], 3), "after blur"],
          [3, false, kit.percent(state.res[i]), "resist left"]] };
      }
    });
    var pitchPlot = kit.linePlot({
      root: root, label: "Contrast against pitch", xLabel: "pitch (nm)", panels: [{ yLabel: "contrast" }],
      readout: function (i) {
        var c = state.curve, rows = [[1, true, kit.fixed(c.aerial[i], 3), "aerial"]];
        state.blurs.forEach(function (s, j) { rows.push([j ? 4 : 2, j > 0, kit.fixed(c.curves[j][i], 3), "blur " + kit.nm(s, 1)]); });
        if (state.blurs.length) rows.push([5, true, kit.fixed(blurFactor(state.blurs[0], c.pitch[i], 1), 3), "blur alone"]);
        return { title: "pitch " + kit.nm(c.pitch[i], 1), rows: rows };
      }
    });
    var imageTable = kit.dataTable("Image and developed profile over one period", ["x (nm)", "Aerial image", "After blur", "Resist left"],
      "Show the image as a table");
    var pitchTable = kit.dataTable("Contrast against pitch", ["Pitch (nm)", "Aerial"], "Show the contrast curves as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [
        warn,
        kit.legend([[1, "aerial image", "dashed"], [2, "after blur"], [3, "resist left (fill)", "square"], [null, "threshold; half thickness", "dashed"]]), imagePlot,
        kit.legend([[1, "aerial", "dashed"], [2, "blur"], [4, "twice the blur", "dashed"], [5, "blur alone (perfect two-beam image); dot: where it halves contrast", "dotted"]]), pitchPlot,
        kit.hint("The curves against pitch treat the source as continuous; the image and the readouts add up 41 points of it and lie within 0.03 of them. " + kit.HINT)
      ],
      side: [kit.controls("Resist blur inputs", [
        kit.group("Optics", [preset, sigmaOut, sigmaIn]),
        kit.group("Mask", [pitch, duty]),
        kit.group("Resist", [blur, gamma, threshold])
      ])],
      after: [imageTable, pitchTable]
    });

    run.write = kit.linkFields("resistblur", link, {
      fields: [
        ["preset", presetLink, function () { return DEFAULTS.preset; }, function (v) { return PRESET_IDS.indexOf(v) >= 0 ? v : undefined; }],
        ["sigma", sigmaOut, function () { return DEFAULTS.sigma; }],
        ["sigmain", sigmaIn, function () { return DEFAULTS.sigmain; }],
        ["pitch", pitch, function () { return preset.get() === DEFAULTS.preset ? DEFAULTS.pitch : undefined; }],
        ["duty", duty, function () { return DEFAULTS.duty; }],
        ["blur", blur, function () { return DEFAULTS.blur; }],
        ["gamma", gamma, function () { return DEFAULTS.gamma; }],
        ["threshold", threshold, function () { return DEFAULTS.threshold; }]
      ]
    });

    function cdText(m, pitchNm) {
      if (m.printedCd === null) return "—";
      if (m.printedCd <= 0) return "does not print";
      if (m.printedCd >= pitchNm - 1e-9) return "space closes";
      return kit.nm(m.printedCd, 1);
    }

    update = function () {
      var pr = presetOf(preset.get());
      var p = { wavelength: pr.wavelength, na: pr.na, sigmaOut: sigmaOut.get(), sigmaIn: Math.min(sigmaIn.get(), sigmaOut.get()),
        pitch: pitch.get(), duty: duty.get(), blur: blur.get(), gamma: gamma.get(), threshold: threshold.get() };
      var r = analyse(p);
      var ca = r.aerial.contrast, cb = r.blurred.contrast;

      /* image over two periods */
      var n = 481, xs = [], aer = [], blu = [], res = [], zero = [];
      for (var i = 0; i < n; i++) {
        var x = -p.pitch + (2 * p.pitch * i) / (n - 1);
        xs.push(x);
        aer.push(r.harmonics.model.at(x));
        blu.push(r.image.at(x));
        res.push(thickness(blu[i], p));
        zero.push(0);
      }
      /* contrast against pitch */
      var lo = 0.6 * Math.min(r.cutoff, p.pitch);
      var hi = Math.max(4 * r.cutoff, 1.25 * p.pitch, r.half ? 1.5 * r.half : 0);
      var blurs = p.blur > 0 ? [p.blur, 2 * p.blur] : [];
      var curve = contrastCurve(p, blurs, lo, hi, 121);
      state = { x: xs, aer: aer, blu: blu, res: res, curve: curve, blurs: blurs };

      out.set.contrast(kit.fixed(ca, 3) + " → " + kit.fixed(cb, 3), p.blur > 0 ? "first harmonic × " + kit.fixed(r.factor, 3) : "no blur: the same image");
      out.set.nils(kit.fixed(r.aerial.nils, 2) + " → " + kit.fixed(r.blurred.nils, 2), "at x = w/2, the mask edge");
      out.set.cd(cdText(r.blurred, p.pitch), "aerial image alone: " + cdText(r.aerial, p.pitch));
      out.set.edge(r.edge === null ? "not reached" : kit.nm(r.edge, 1),
        "line keeps " + kit.percent(r.lineT) + ", space keeps " + kit.percent(r.spaceT));
      if (r.half) {
        out.set.half(kit.nm(r.half, 1) + " pitch", "lens cutoff " + kit.nm(r.cutoff, 1) + (r.half > r.cutoff ? ": the blur bites first" : ": the lens cuts off first"));
      } else {
        out.set.half("never", "no blur; lens cutoff " + kit.nm(r.cutoff, 1));
      }

      var msg = null;
      if (!r.harmonics.firstOrder) {
        msg = "Below the lens cutoff λ/((1 + σ)·NA) = " + kit.nm(r.cutoff, 1) + " no first order passes: the aerial image is flat before any blur.";
      } else if (r.blurred.printedCd !== null && r.blurred.printedCd <= 0) {
        msg = "The blurred image never falls below the threshold, so the line does not print: every column keeps at most " + kit.percent(r.lineT) + " of the film.";
      } else if (r.blurred.printedCd !== null && r.blurred.printedCd >= p.pitch - 1e-9) {
        msg = "The blurred image never rises above the threshold, so the space does not open: every column keeps at least " + kit.percent(r.spaceT) + " of the film.";
      }
      warn.show(msg);
      speak.say("Contrast " + kit.fixed(ca, 3) + " before blur, " + kit.fixed(cb, 3) + " after; printed line " + cdText(r.blurred, p.pitch) + ".");

      imagePlot.set({
        x: xs, xmin: -p.pitch, xmax: p.pitch,
        panels: [
          { min: 0, max: Math.max(0.2, Math.ceil(10 * Math.max(p.threshold, Math.max.apply(null, aer)) * 1.08) / 10),
            series: [{ y: aer, color: 1, dashed: true }, { y: blu, color: 2 }],
            refs: [{ y: p.threshold, label: "threshold " + kit.fixed(p.threshold, 2), dashed: true }] },
          { min: 0, max: 1.05,
            bands: [{ lower: zero, upper: res, color: 3, alpha: 0.3 }],
            series: [{ y: res, color: 3 }],
            refs: [{ y: 0.5, label: "half thickness", dashed: true }] }
        ]
      });
      imagePlot.label("Over two periods of a " + kit.nm(p.pitch, 1) + " pitch the aerial image (contrast " + kit.fixed(ca, 3) +
        ") is blurred by " + kit.nm(p.blur, 1) + " to contrast " + kit.fixed(cb, 3) + "; the developed line keeps " + kit.percent(r.lineT) +
        " of the film at its centre and the space keeps " + kit.percent(r.spaceT) + ".");

      var series = [{ y: curve.aerial, color: 1, dashed: true }];
      var points = [];
      if (blurs.length) {
        series.push({ y: curve.curves[0], color: 2 });
        series.push({ y: curve.curves[1], color: 4, dash: [10, 3, 2, 3] });
        series.push({ y: curve.pitch.map(function (q) { return blurFactor(blurs[0], q, 1); }), color: 5, dash: [2, 3] });
        if (r.half <= hi) points.push({ x: r.half, y: 0.5, color: 5, ring: true });
      }
      var refs = [{ x: r.cutoff, label: "lens cutoff", dashed: true }, { x: p.pitch, label: "this pitch", dashed: true, set: true }];
      pitchPlot.set({ x: curve.pitch, xmin: lo, xmax: hi, panels: [{ min: 0, max: 1.05, series: series, refs: refs, points: points }] });
      pitchPlot.label("Contrast against pitch from " + kit.nm(lo, 0) + " to " + kit.nm(hi, 0) + ": the aerial contrast rises from zero at the lens cutoff, " +
        kit.nm(r.cutoff, 1) + (blurs.length ? "; a " + kit.nm(p.blur, 1) + " blur halves a two-beam image's contrast at " + kit.nm(r.half, 1) +
        " and pulls the curve down most at small pitch." : "; with no blur only the aerial curve is drawn."));

      var step = (n - 1) / 32;   // one period, x from 0 to p, 17 rows
      var rows = [];
      for (var k = 16; k <= 32; k++) {
        var j = Math.round(k * step);
        rows.push({ cells: [kit.fixed(xs[j], 1), kit.fixed(aer[j], 3), kit.fixed(blu[j], 3), kit.percent(res[j])] });
      }
      imageTable.rows(rows);
      pitchTable.headers(["Pitch (nm)", "Aerial"].concat(blurs.map(function (s) { return "Blur " + kit.nm(s, 1); }), blurs.length ? ["Blur alone"] : []));
      var prow = [];
      for (k = 0; k < curve.pitch.length; k += 10) {
        var cells = [kit.fixed(curve.pitch[k], 1), kit.fixed(curve.aerial[k], 3)];
        for (var b = 0; b < blurs.length; b++) cells.push(kit.fixed(curve.curves[b][k], 3));
        if (blurs.length) cells.push(kit.fixed(blurFactor(blurs[0], curve.pitch[k], 1), 3));
        prow.push({ cells: cells, current: Math.abs(curve.pitch[k] - p.pitch) < (hi - lo) / 240 });
      }
      pitchTable.rows(prow);
    };
    update();
    return kit.watch([imagePlot, pitchPlot], update);
  }

  return { name: "resistblur", physics: physics, meta: meta, init: init };
});
