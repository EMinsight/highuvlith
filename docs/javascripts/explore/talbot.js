/* explore/talbot.js — Talbot carpet. Teaching toy, not the Rust engine: the scalar field behind a thin
 * binary amplitude grating (open slit of width f·p centred at x = 0) under a normally incident plane wave, built from
 * its orders |m| ≤ M with the exact angular-spectrum phase (or the paraxial one), as docs/processes/talbot.md writes it.
 *   c_0 = f, c_m = f·sinc(m f);  U(x, z) = Σ c_m e^{2πimx/p} e^{iγ_m z};  γ_m = −2π f_m² / (ν + √(ν² − f_m²)), ν = 1/λ
 *   (evanescent orders, f_m > ν, decay as e^{−2π√(f_m² − ν²) z}); paraxial γ_m = −π λ f_m².
 *   Mean over a gap scan [z, z + L]: ⟨e^{i(γ_m − γ_n*)z}⟩ in closed form; L → ∞ keeps only |m| = |n| (period p/2).
 * Exports: name, physics { lengths(p), orders(p), field(p, x, z), harmonics(p, z, L), profile(H, period, xs),
 *   metrics(H, period), carpet(p, nx, ny) }, meta { title, needs, scenarios }, init(root, link, kit).
 * p = { wavelength (nm), period (nm), open (fraction), orders (M), paraxial (bool) }.
 * Pinned sample points (tests/explore-talbot.test.mjs, make_talbot_figure.py check()): z_T = 1481.48 nm and exact 1474.70 nm
 * at p = 100, λ = 13.5; exact/paraxial ratio (2 + √3)/4 at λ/p = 1/2; at p = 100, λ = 13.5, f = 0.25, M = 10 the engine's
 * coherent image at z_T (x = 12.5 nm) 0.4127427, its one-z_T DTL image 0.1857561 and its stationary image 0.1811997.
 * Deep link: ?calc=talbot&scenario=<id>&lambda=<nm>&period=<nm>&open=<0..1>&orders=<M>&paraxial=<0|1>&z=<z/z_T>&scan=<0|0.5|1|2|5|20|inf>
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var TWO_PI = 2 * Math.PI;

  function sinc(u) { return u === 0 ? 1 : Math.sin(Math.PI * u) / (Math.PI * u); }

  /* ⟨e^{iκz}⟩ over [z1, z1 + L] for complex κ = kr + i·ki (ki ≥ 0): L = 0 is the value at z1, L = ∞ the limit. */
  function meanPhasor(kr, ki, z1, L) {
    var e, re, im;
    if (L === 0) { e = Math.exp(-ki * z1); return [e * Math.cos(kr * z1), e * Math.sin(kr * z1)]; }
    if (L === Infinity) return kr === 0 && ki === 0 ? [1, 0] : [0, 0];
    var size = Math.sqrt(kr * kr + ki * ki) * L;
    if (size < 1e-7) { var zm = z1 + L / 2; e = Math.exp(-ki * zm); return [e * Math.cos(kr * zm), e * Math.sin(kr * zm)]; }
    var z2 = z1 + L, e2 = Math.exp(-ki * z2), e1 = Math.exp(-ki * z1);
    re = e2 * Math.cos(kr * z2) - e1 * Math.cos(kr * z1);
    im = e2 * Math.sin(kr * z2) - e1 * Math.sin(kr * z1);
    // (re + i·im) / (i·κ·L), with i·κ = −ki + i·kr
    var ar = -ki * L, ai = kr * L, d = ar * ar + ai * ai;
    return [(re * ar + im * ai) / d, (im * ar - re * ai) / d];
  }

  var physics = {
    /* Talbot lengths: paraxial 2p²/λ, and the exact 0/±1 rephasing length (p²/λ)(1 + √(1 − λ²/p²)) (NaN for λ ≥ p). */
    lengths: function (p) {
      var e = p.wavelength / p.period, par = (2 * p.period * p.period) / p.wavelength;
      var exact = e < 1 ? ((p.period * p.period) / p.wavelength) * (1 + Math.sqrt(1 - e * e)) : NaN;
      return { paraxial: par, exact: exact, ratio: exact / par };
    },

    /* Orders by |m| = 0…M: coefficient c, phase rate gr (rad/nm) and decay rate gi (1/nm, amplitude) of e^{iγz}. */
    orders: function (p) {
      var M = Math.max(0, Math.round(p.orders)), nu = 1 / p.wavelength, c = [], gr = [], gi = [], prop = 0;
      for (var a = 0; a <= M; a++) {
        var f2 = (a / p.period) * (a / p.period);
        c.push(a === 0 ? p.open : p.open * sinc(a * p.open));
        var propagates = f2 < nu * nu;
        if (p.paraxial) { gr.push(-Math.PI * p.wavelength * f2); gi.push(0); }
        else if (propagates) { gr.push((-TWO_PI * f2) / (nu + Math.sqrt(nu * nu - f2))); gi.push(0); }
        else { gr.push(-TWO_PI * nu); gi.push(TWO_PI * Math.sqrt(f2 - nu * nu)); }
        if (propagates) prop += a === 0 ? 1 : 2;
      }
      var highest = Math.ceil(p.period / p.wavelength) - 1; // largest |m| with m/p < 1/λ
      return { M: M, c: c, gr: gr, gi: gi, propagating: prop, kept: 2 * M + 1, highest: Math.max(0, highest) };
    },

    /* The coherent field by direct summation over m = −M…M (an independent path to the same intensity). */
    field: function (p, x, z) {
      var o = physics.orders(p), re = 0, im = 0;
      for (var m = -o.M; m <= o.M; m++) {
        var a = Math.abs(m), amp = o.c[a] * Math.exp(-o.gi[a] * z), ph = (TWO_PI * m * x) / p.period + o.gr[a] * z;
        re += amp * Math.cos(ph);
        im += amp * Math.sin(ph);
      }
      return { re: re, im: im, intensity: re * re + im * im };
    },

    /* Cosine harmonics of the mean intensity over [z, z + L]: I(x) = H[0] + 2 Σ_{k≥1} H[k] cos(2πkx/p), k = 0…2M.
       H_k = Σ_{m−n=k} c_m c_n Re⟨e^{i(γ_m − γ_n*)z}⟩ (real for this even grating). `o` may be passed to reuse orders(p). */
    harmonics: function (p, z, L, o) {
      o = o || physics.orders(p);
      var M = o.M, E = [], a, b, m, n;
      for (a = 0; a <= M; a++) {
        E.push([]);
        for (b = 0; b <= M; b++) E[a].push(meanPhasor(o.gr[a] - o.gr[b], o.gi[a] + o.gi[b], z, L)[0]);
      }
      var H = [];
      for (var k = 0; k <= 2 * M; k++) H.push(0);
      for (m = -M; m <= M; m++) {
        for (n = -M; n <= M; n++) {
          if (m - n < 0) continue;
          H[m - n] += o.c[Math.abs(m)] * o.c[Math.abs(n)] * E[Math.abs(m)][Math.abs(n)];
        }
      }
      return H;
    },

    /* Intensity at positions xs from harmonics H. */
    profile: function (H, period, xs) {
      return xs.map(function (x) {
        var s = H[0];
        for (var k = 1; k < H.length; k++) s += 2 * H[k] * Math.cos((TWO_PI * k * x) / period);
        return s;
      });
    },

    /* Contrast (from 201 samples over half a period: the profile is even and p-periodic), the dominant harmonic and
       its period p/k, and the largest odd harmonic as a fraction of the largest harmonic (0 = period p/2 exactly). */
    metrics: function (H, period) {
      var xs = [];
      for (var j = 0; j <= 200; j++) xs.push((j * period) / 400);
      var ys = physics.profile(H, period, xs);
      var hi = Math.max.apply(null, ys), lo = Math.min.apply(null, ys);
      var best = 0, bestK = 0, odd = 0;
      for (var k = 1; k < H.length; k++) {
        var v = Math.abs(H[k]);
        if (v > best * (1 + 1e-9)) { best = v; bestK = k; }
        if (k % 2 === 1) odd = Math.max(odd, v);
      }
      if (odd < 1e-12 * best) odd = 0; // rounding noise of an exact zero
      var flat = best <= 1e-9 * Math.max(1e-30, Math.abs(H[0]));
      return {
        contrast: hi + lo > 0 ? (hi - lo) / (hi + lo) : 0, max: hi, min: lo, mean: H[0],
        k: flat ? 0 : bestK, period: flat ? NaN : period / bestK, residue: flat ? 0 : odd / best
      };
    },

    /* The carpet over two periods (x from −p to p) and two paraxial Talbot lengths, each cell the exact mean of the
       intensity over its own area (closed form in z, a sinc factor in x): no aliasing of the fine structure. */
    carpet: function (p, nx, ny) {
      var o = physics.orders(p), zmax = 2 * physics.lengths(p).paraxial, dz = zmax / ny, dx = (2 * p.period) / nx;
      var K = 2 * o.M, cosT = [], k, ix, iy;
      for (k = 0; k <= K; k++) {
        var w = sinc((k * dx) / p.period), row = new Array(nx);
        for (ix = 0; ix < nx; ix++) row[ix] = w * Math.cos((TWO_PI * k * (-p.period + (ix + 0.5) * dx)) / p.period);
        cosT.push(row);
      }
      var z = new Array(nx * ny), max = 0;
      for (iy = 0; iy < ny; iy++) {
        var H = physics.harmonics(p, iy * dz, dz, o);
        for (ix = 0; ix < nx; ix++) {
          var s = H[0];
          for (k = 1; k <= K; k++) s += 2 * H[k] * cosT[k][ix];
          z[iy * nx + ix] = s;
          if (s > max) max = s;
        }
      }
      return { nx: nx, ny: ny, z: z, zmax: zmax, max: max };
    }
  };

  var SCANS = [["0", "off: the plane only"], ["0.5", "½ Talbot length"], ["1", "1 Talbot length"], ["2", "2 Talbot lengths"],
    ["5", "5 Talbot lengths"], ["20", "20 Talbot lengths"], ["inf", "endless (stationary image)"]];
  function scanLength(v) { return v === "inf" ? Infinity : parseFloat(v); }

  var meta = {
    title: "Talbot carpet",
    needs: ["plots"],
    scenarios: [
      { id: "self-image", label: "Self-image", params: { z: 1, scan: "0" },
        note: "One Talbot length behind the mask the bright lines sit under the open slits again: the grating has re-imaged itself without a lens." },
      { id: "half-plane", label: "Half plane", params: { z: 0.5, scan: "0" },
        note: "Half way, the image is back but shifted by half a period: the bright lines now sit under the opaque bars." },
      { id: "quarter-plane", label: "Quarter plane", params: { z: 0.25, scan: "0" },
        note: "At a quarter Talbot length a 25 % open grating shows two bright lines per period: the period has halved. The two are unequal because the higher orders are not quite paraxial; tick Paraxial phases and they match." },
      { id: "three-beams", label: "Three beams", params: { period: 20, z: 0.869, scan: "0" },
        note: "With p < 2λ only the orders 0 and ±1 propagate, and the carpet repeats exactly, but every 0.869 z_T (the exact length), not every 2p²/λ." },
      { id: "dtl", label: "Endless scan", params: { scan: "inf" },
        note: "Averaging over an endless gap scan leaves only pairs of orders +m and −m, which share their phase: the dashed curve has period p/2 and no period-p residue at any plane." }
    ]
  };

  function init(root, link, kit) {
    var box = kit.card(root, "Talbot carpet (closed-form toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var D = { lambda: 13.5, period: 100, open: 0.25, orders: 10, paraxial: false, z: 1, scan: "1" };
    var period = kit.rangeField({ label: "Grating period p", unit: "nm", min: 10, max: 4000, step: 1, value: D.period, onInput: run.touch });
    var open = kit.rangeField({ label: "Open fraction f", min: 0.05, max: 0.95, step: 0.01, value: D.open, onInput: run.touch,
      hint: "the open slit's width over the period (binary amplitude grating)" });
    var orders = kit.rangeField({ label: "Highest order kept M", min: 1, max: 20, step: 1, value: D.orders, onInput: run.touch,
      hint: "orders −M…M (the engine's default is 10)" });
    var lambda = kit.rangeField({ label: "Wavelength λ", unit: "nm", min: 1, max: 500, step: 0.1, value: D.lambda, onInput: run.touch });
    var paraxial = kit.checkField({ label: "Paraxial phases (−πλm²/p²)", value: D.paraxial, onChange: run.touch });
    var plane = kit.rangeField({ label: "Plane z", unit: "z_T", min: 0, max: 2, step: 0.001, value: D.z, onInput: run.touch,
      hint: "in Talbot lengths z_T = 2p²/λ; marked on the carpet" });
    var scan = kit.selectField({ label: "Gap scan from the plane", options: SCANS, value: D.scan, onChange: run.touch,
      hint: "displacement Talbot: the exposure averaged over the gaps z to z + L" });
    var out = kit.tiles([["zt", "Talbot length z_T", "z_T"], ["orders", "Propagating orders"], ["plane", "Contrast at the plane", "contrast"], ["avg", "Averaged image, period", "scan period"]]);
    var warn = kit.message();
    var speak = kit.announcer();
    var state = null;

    var heat = kit.heatmap({
      root: root, label: "Talbot carpet", xLabel: "x (nm)", yLabel: "z (nm)", zLabel: "intensity", height: "22rem",
      format: function (v) { return kit.fixed(v, 2); },
      readout: function (ix, iy) {
        var x = -state.p.period + ((ix + 0.5) * 2 * state.p.period) / state.nx, z = ((iy + 0.5) * state.carpet.zmax) / state.ny;
        return { title: "x " + kit.fixed(x, 1) + " nm, z " + kit.fixed(z, 0) + " nm (" + kit.fixed(z / state.zt, 3) + " z_T)",
          rows: [[null, false, kit.fixed(state.carpet.z[iy * state.nx + ix], 3), "intensity (cell mean)"]] };
      }
    });
    var plot = kit.linePlot({
      root: root, label: "Intensity profiles", xLabel: "x (nm)", panels: [{ yLabel: "intensity (clear field = 1)" }],
      probeLabel: "Read the profiles along x (nm)",
      legend: [{ key: "plane", label: "at the plane", color: 1 }, { key: "avg", label: "averaged over the scan", color: 2, style: "dashed" },
        { key: "mask", label: "open slits of the mask", color: 3, style: "square" }],
      readout: function (i) {
        var rows = [[1, false, kit.fixed(state.yPlane[i], 3), "at the plane", "plane"]];
        if (state.yAvg) rows.push([2, true, kit.fixed(state.yAvg[i], 3), "averaged", "avg"]);
        return { title: "x " + kit.fixed(state.xs[i], 1) + " nm", rows: rows };
      }
    });
    // Readout names that say which plot they read (the heat map takes no probeLabel; its probes are returned as nodes).
    heat.probes[0].setAttribute("aria-label", "Read the carpet along x (nm)");
    heat.probes[1].setAttribute("aria-label", "Read the carpet along z (nm)");
    var heatTable = kit.dataTable("Talbot carpet, sampled (cell means)", ["z \\ x"], "Show the carpet as a table");
    var lineTable = kit.dataTable("Intensity profiles", ["x (nm)", "At the plane", "Averaged over the scan"], "Show the profiles as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [warn, heat, plot, kit.hint(kit.HINT + " On the carpet the grating sits at the bottom edge (z = 0) and the light travels up.")],
      side: [kit.controls("Talbot carpet inputs", [
        kit.group("Grating", [period, open, orders]),
        kit.group("Light", [lambda, paraxial]),
        kit.group("Plane and scan", [plane, scan])
      ])],
      after: [heatTable, lineTable]
    });

    run.write = kit.linkFields("talbot", link, {
      fields: [
        ["lambda", lambda, function () { return D.lambda; }],
        ["period", period, function () { return D.period; }],
        ["open", open, function () { return D.open; }],
        ["orders", orders, function () { return D.orders; }],
        ["paraxial", paraxial, function () { return D.paraxial; }, kit.flag],
        ["z", plane, function () { return D.z; }],
        ["scan", scan, function () { return D.scan; }, function (v) { return SCANS.some(function (s) { return s[0] === v; }) ? v : D.scan; }]
      ]
    });

    var NX = 160, NY = 120, NS = 401;

    update = function () {
      var p = { wavelength: lambda.get(), period: period.get(), open: open.get(), orders: orders.get(), paraxial: paraxial.get() };
      var len = physics.lengths(p), o = physics.orders(p), zt = len.paraxial, z = plane.get() * zt;
      var L = scanLength(scan.get()) * zt, scanning = scan.get() !== "0";
      var carpet = physics.carpet(p, NX, NY);
      var hPlane = physics.harmonics(p, z, 0, o), mPlane = physics.metrics(hPlane, p.period);
      var hAvg = scanning ? physics.harmonics(p, z, L, o) : null, mAvg = hAvg ? physics.metrics(hAvg, p.period) : null;
      var xs = [];
      for (var i = 0; i < NS; i++) xs.push(-p.period + (2 * p.period * i) / (NS - 1));
      var yPlane = physics.profile(hPlane, p.period, xs), yAvg = hAvg ? physics.profile(hAvg, p.period, xs) : null;
      state = { p: p, nx: NX, ny: NY, carpet: carpet, zt: zt, xs: xs, yPlane: yPlane, yAvg: yAvg };

      var periodText = function (m) { return isFinite(m.period) ? kit.nm(m.period, m.period < 10 ? 2 : 1) + (m.k === 1 ? " (p)" : " (p/" + m.k + ")") : "none (flat)"; };
      out.set.zt(kit.nm(zt, 0), isFinite(len.exact) ? "2p²/λ; exact for 0, ±1: " + kit.nm(len.exact, 0) + " (" + kit.fixed(len.ratio, 3) + " z_T)" : "2p²/λ; no first order propagates");
      var oNote = (p.paraxial ? "all " + o.kept + " kept orders, paraxially; physically " + o.propagating + "; " : "of " + o.kept + " kept; ") +
        (o.highest > o.M ? "up to ±" + o.highest + " propagate" : "|m| < p/λ = " + kit.sig(p.period / p.wavelength, 3)) +
        "; mean intensity " + kit.fixed(mPlane.mean, 3);
      out.set.orders(String(p.paraxial ? o.kept : o.propagating), oNote);
      out.set.plane(kit.fixed(mPlane.contrast, 3), kit.fixed(plane.get(), 3) + " z_T = " + kit.nm(z, 0) + "; period " + periodText(mPlane));
      if (mAvg) {
        out.set.avg(periodText(mAvg), "contrast " + kit.fixed(mAvg.contrast, 3) + "; period-p residue " + kit.percent(mAvg.residue) +
          "; scan " + (L === Infinity ? "endless" : kit.sig(L / zt, 2) + " z_T"));
      } else out.set.avg("—", "choose a gap scan to average");

      warn.show(p.wavelength >= p.period ? "With λ ≥ p only the zeroth order propagates: a few nanometres behind the mask the field is uniform and nothing self-images." : null);

      speak.say("Plane at " + kit.fixed(plane.get(), 3) + " Talbot lengths: contrast " + kit.fixed(mPlane.contrast, 3) + ", period " + periodText(mPlane) +
        (mAvg ? "; averaged over the scan: period " + periodText(mAvg) + ", contrast " + kit.fixed(mAvg.contrast, 3) : "") + ".");

      // Reference lines: the plane (solid), the quarter, half and full Talbot lengths, the exact length when it is apart
      // from z_T, and the end of the gap scan (dashed); a dashed line that would sit on top of another is left out.
      var refs = [{ y: z, label: "plane", dashed: false }], near = function (v) {
        return refs.some(function (r) { return Math.abs(r.y - v) < 0.04 * zt; });
      };
      var cand = [[0.25 * zt, "z_T/4"], [0.5 * zt, "z_T/2"], [zt, "z_T"], [1.5 * zt, "3z_T/2"]];
      if (isFinite(len.exact)) cand.splice(3, 0, [len.exact, "exact z_T"]);
      if (scanning && isFinite(L) && z + L <= carpet.zmax) cand.unshift([z + L, "scan end"]);
      cand.forEach(function (c) { if (!near(c[0])) refs.push({ y: c[0], label: c[1] }); });
      heat.set({ nx: NX, ny: NY, z: carpet.z, xmin: -p.period, xmax: p.period, ymin: 0, ymax: carpet.zmax, zmin: 0, zmax: carpet.max, refs: refs });
      heat.table(heatTable, { cols: 6, rows: 9, x: function (v) { return kit.fixed(v, 1); }, y: function (v) { return kit.fixed(v, 0); }, z: function (v) { return kit.fixed(v, 3); } });
      heat.label("Talbot carpet: intensity behind a " + kit.nm(p.period, 0) + " grating, " + kit.percent(p.open) + " open, at " + kit.nm(p.wavelength, 1) +
        ", over two periods and two Talbot lengths (0 to " + kit.nm(carpet.zmax, 0) + "); lines mark the plane at " + kit.nm(z, 0) + " and " +
        refs.slice(1).map(function (r) { return r.label + " at " + kit.nm(r.y, 0); }).join(", ") + ".");

      var top = Math.max(1, mPlane.max, mAvg ? mAvg.max : 0) * 1.08, slits = [];
      for (var j = -1; j <= 1; j++) {
        var x0 = Math.max(-p.period, j * p.period - (p.open * p.period) / 2), x1 = Math.min(p.period, j * p.period + (p.open * p.period) / 2);
        if (x1 > x0) slits.push({ points: [[x0, 0], [x1, 0], [x1, top], [x0, top]], color: 3, alpha: 0.16, stroke: false, key: "mask" });
      }
      var series = [{ y: yPlane, color: 1, key: "plane", label: "plane" }];
      if (yAvg) series.push({ y: yAvg, color: 2, dashed: true, key: "avg", label: "averaged" });
      plot.set({ x: xs, xmin: -p.period, xmax: p.period, panels: [{ min: 0, max: top, series: series, polygons: slits, refs: [{ y: 1, label: "clear field" }] }] });
      plot.label("Intensity across two periods at the plane z = " + kit.nm(z, 0) + ": contrast " + kit.fixed(mPlane.contrast, 3) + ", period " + periodText(mPlane) +
        (mAvg ? "; dashed, averaged over the gap scan: contrast " + kit.fixed(mAvg.contrast, 3) + ", period " + periodText(mAvg) : "") + ". Shaded: the open slits.");
      var rows = [];
      for (i = 0; i < NS; i += 20) rows.push({ cells: [kit.fixed(xs[i], 1), kit.fixed(yPlane[i], 3), yAvg ? kit.fixed(yAvg[i], 3) : "—"] });
      lineTable.rows(rows);
    };
    update();
    return kit.watch([heat, plot], update);
  }

  return { name: "talbot", physics: physics, meta: meta, init: init };
});
