/* explore/multilayer.js — EUV multilayer mirrors. Teaching toy, not the Rust engine: the engine's
 * Parratt recursion for a periodic Mo/Si stack, written again in plain JavaScript, with Mo, Si and SiO2 optical
 * constants exported from the engine's CXRO/Henke tables (TABLE, 12.5-14.5 nm every 0.05 nm, linear in between).
 * Geometry as MultilayerMirror.mo_si(N, d, gamma): N x (Si on top of Mo), Mo thickness gamma*d, Si (1-gamma)*d,
 * on SiO2; Si 2.33, Mo 10.22, SiO2 2.2 g/cm3; angle from the surface normal; s, p or their mean; one Nevot-Croce
 * roughness on every interface. A train of M identical mirrors transmits R(lambda)^M per polarization
 * (unpolarized: (Rs^M + Rp^M)/2).
 * Exports: name, physics { TABLE, constants(lambda), fresnel(n1, n2), scan(p, lambdas, nmax), reflectance(p, lambda),
 *   grid(), peakOf(x, y), fwhmOf(x, y, peak), bandMean(x, y, lo, hi), bragg(p), tunePeriod(p, target), model(p) },
 *   meta { title, scenarios }, init(root, link, kit).
 *   p = { bilayers, period (nm), gamma, sigma (nm), angle (deg), pol ("u" | "s" | "p"), mirrors }.
 * Deep link: ?calc=multilayer&scenario=<id>&bilayers=<N>&period=<nm>&gamma=<0-1>&sigma=<nm>&angle=<deg>&pol=<u|s|p>&mirrors=<M>
 * Pinned (tests/explore-multilayer.test.mjs; engine values printed on docs/playground/euv-mirrors.md):
 *   40 x 6.9 nm, gamma 0.4, normal incidence: peak 0.7300 at 13.480 nm, FWHM 0.629 nm (engine 0.7300, 13.4796, 0.6287);
 *   bare SiO2 R(13.5) = Fresnel |(1-n)/(1+n)|^2; R saturates with N; the Bragg estimate sits < 2 % shortward of the peak.
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  /* delta, beta of Mo (10.22 g/cm3), Si (2.33) and SiO2 (2.2); n = 1 - delta + i beta. Printed by
   * `make_multilayer_figure.py --export-table` from highuvlith.xray_optical_constants (CXRO/Henke tables). */
  var TABLE = {
    start: 12.5, step: 0.05,
    columns: ["Mo delta", "Mo beta", "Si delta", "Si beta", "SiO2 delta", "SiO2 beta"],
    rows: [
      [0.0614981, 0.0050698, -0.0101004, 0.0018124, 0.0145151, 0.0088565],
      [0.0621796, 0.0051044, -0.0089833, 0.0018067, 0.0151266, 0.0089466],
      [0.0628653, 0.0051392, -0.0078604, 0.0018011, 0.0157408, 0.0090373],
      [0.0635552, 0.0051740, -0.0067236, 0.0017955, 0.0163614, 0.0091288],
      [0.0642492, 0.0052167, -0.0055728, 0.0017900, 0.0169884, 0.0092209],
      [0.0649466, 0.0052752, -0.0049768, 0.0017908, 0.0173767, 0.0093127],
      [0.0656404, 0.0053098, -0.0044028, 0.0017919, 0.0177559, 0.0094051],
      [0.0663635, 0.0053621, -0.0038218, 0.0017931, 0.0181385, 0.0094982],
      [0.0670910, 0.0054148, -0.0032337, 0.0017942, 0.0185245, 0.0095918],
      [0.0678197, 0.0054843, -0.0027988, 0.0017967, 0.0188449, 0.0096867],
      [0.0685564, 0.0055518, -0.0023889, 0.0017994, 0.0191550, 0.0097823],
      [0.0693069, 0.0056013, -0.0019741, 0.0018022, 0.0194675, 0.0098786],
      [0.0700433, 0.0056886, -0.0015544, 0.0018049, 0.0197825, 0.0099755],
      [0.0707836, 0.0057777, -0.0011948, 0.0018076, 0.0200721, 0.0100730],
      [0.0715546, 0.0058536, -0.0008635, 0.0018103, 0.0203497, 0.0101712],
      [0.0723045, 0.0059422, -0.0005285, 0.0018130, 0.0206293, 0.0102700],
      [0.0730759, 0.0060158, -0.0001896, 0.0018157, 0.0209109, 0.0103694],
      [0.0738475, 0.0061073, 0.0001282, 0.0018184, 0.0211837, 0.0104695],
      [0.0746379, 0.0062198, 0.0004154, 0.0018211, 0.0214437, 0.0105702],
      [0.0753999, 0.0063105, 0.0007058, 0.0018238, 0.0217055, 0.0106716],
      [0.0762003, 0.0064350, 0.0009994, 0.0018265, 0.0219689, 0.0107736],
      [0.0769640, 0.0065228, 0.0012915, 0.0018295, 0.0222321, 0.0108764],
      [0.0777657, 0.0066317, 0.0015495, 0.0018349, 0.0224808, 0.0109810],
      [0.0785615, 0.0067259, 0.0018102, 0.0018403, 0.0227310, 0.0110861],
      [0.0793881, 0.0068340, 0.0020737, 0.0018457, 0.0229827, 0.0111920],
      [0.0802195, 0.0069433, 0.0023400, 0.0018511, 0.0232360, 0.0112985],
      [0.0810503, 0.0070672, 0.0025847, 0.0018575, 0.0234801, 0.0114061],
      [0.0818802, 0.0072070, 0.0028228, 0.0018642, 0.0237218, 0.0115145],
      [0.0827133, 0.0073451, 0.0030634, 0.0018709, 0.0239648, 0.0116236],
      [0.0835444, 0.0074648, 0.0033065, 0.0018777, 0.0242092, 0.0117333],
      [0.0843894, 0.0075860, 0.0035450, 0.0018844, 0.0244520, 0.0118437],
      [0.0852392, 0.0077087, 0.0037677, 0.0018911, 0.0246881, 0.0119548],
      [0.0860938, 0.0078330, 0.0039927, 0.0018979, 0.0249254, 0.0120666],
      [0.0869532, 0.0079588, 0.0042199, 0.0019046, 0.0251641, 0.0121790],
      [0.0878614, 0.0081319, 0.0044492, 0.0019113, 0.0254040, 0.0122921],
      [0.0888089, 0.0082504, 0.0046658, 0.0019181, 0.0256386, 0.0124059],
      [0.0896613, 0.0084114, 0.0048795, 0.0019248, 0.0258722, 0.0125203],
      [0.0906265, 0.0085187, 0.0050952, 0.0019315, 0.0261070, 0.0126355],
      [0.0915444, 0.0086937, 0.0053129, 0.0019382, 0.0263429, 0.0127513],
      [0.0925011, 0.0088543, 0.0055312, 0.0019450, 0.0265794, 0.0128678],
      [0.0934803, 0.0090086, 0.0057430, 0.0019517, 0.0268132, 0.0129850]
    ]
  };
  var LMIN = 12.5, LMAX = 14.5, SAMPLES = 401, NMAX = 100;
  var BAND = [13.5 * 0.99, 13.5 * 1.01];      // the 2 % band around 13.5 nm (13.365-13.635 nm)
  var DEFAULTS = { bilayers: 40, period: 6.9, gamma: 0.4, sigma: 0, angle: 0, pol: "u", mirrors: 11 };

  /* ---- complex numbers as [re, im] (setup only; the inner loop works on scalars) */
  function cadd(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
  function csub(a, b) { return [a[0] - b[0], a[1] - b[1]]; }
  function cmul(a, b) { return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]; }
  function cdiv(a, b) { var m = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / m, (a[1] * b[0] - a[0] * b[1]) / m]; }
  function cexp(a) { var e = Math.exp(a[0]); return [e * Math.cos(a[1]), e * Math.sin(a[1])]; }
  function csqrt(a) {
    var r = Math.sqrt(a[0] * a[0] + a[1] * a[1]);
    var re = Math.sqrt(Math.max(0, (r + a[0]) / 2)), im = Math.sqrt(Math.max(0, (r - a[0]) / 2));
    if (a[1] < 0) im = -im;
    return [re, im];
  }
  function abs2(a) { return a[0] * a[0] + a[1] * a[1]; }

  /* Optical constants at lambda (nm), linear between table rows; null outside the table. */
  function constants(lambda) {
    var rows = TABLE.rows, t = (lambda - TABLE.start) / TABLE.step;
    if (!(t > -1e-9 && t < rows.length - 1 + 1e-9)) return null;
    var i = Math.max(0, Math.min(rows.length - 2, Math.floor(t))), f = t - i, a = rows[i], b = rows[i + 1], v = [];
    for (var k = 0; k < 6; k++) v.push(a[k] + f * (b[k] - a[k]));
    return { mo: [1 - v[0], v[1]], si: [1 - v[2], v[3]], sub: [1 - v[4], v[5]], delta: { mo: v[0], si: v[2], sub: v[4] } };
  }

  /* Normal-incidence Fresnel reflectance of one interface, |(n1 - n2)/(n1 + n2)|^2. */
  function fresnel(n1, n2) { return abs2(cdiv(csub(n1, n2), cadd(n1, n2))); }

  /* q = sqrt(n^2 - sin^2 theta) on the branch where the field decays downward (Im q >= 0). */
  function qOf(n, s2) {
    var q = csqrt(csub(cmul(n, n), [s2, 0]));
    if (q[1] < 0 || (q[1] === 0 && q[0] < 0)) q = [-q[0], -q[1]];
    return q;
  }

  /* Reflectance of N = 0..nmax bilayers at each wavelength, one polarization ("s" or "p"): out[N][i].
   * Parratt from the substrate up; adding a bilayer on top only needs the amplitude under it, so one pass gives all N. */
  function scanPol(p, lambdas, nmax, pol, out) {
    var s = Math.sin(p.angle * Math.PI / 180), s2 = s * s, dMo = p.gamma * p.period, dSi = (1 - p.gamma) * p.period;
    var sig2 = p.sigma * p.sigma;
    for (var i = 0; i < lambdas.length; i++) {
      var c = constants(lambdas[i]);
      if (!c) { for (var z = 0; z <= nmax; z++) out[z][i] = NaN; continue; }
      var k0 = 2 * Math.PI / lambdas[i];
      var m = [[1, 0], c.si, c.mo, c.sub], q = [], eta = [];
      for (var j = 0; j < 4; j++) {
        q.push(qOf(m[j], s2));
        eta.push(pol === "p" ? cdiv(cmul(m[j], m[j]), q[j]) : q[j]);
      }
      var iface = function (a, b) {          // Fresnel times the Nevot-Croce factor exp(-2 k0^2 qa qb sigma^2)
        var r = cdiv(csub(eta[a], eta[b]), cadd(eta[a], eta[b]));
        if (sig2 > 0) { var qq = cmul(q[a], q[b]); r = cmul(r, cexp([-2 * k0 * k0 * sig2 * qq[0], -2 * k0 * k0 * sig2 * qq[1]])); }
        return r;
      };
      var rvs = iface(0, 1), rsm = iface(1, 2), rms = iface(2, 1), rmb = iface(2, 3), rvb = iface(0, 3);
      var pSi = cexp([-2 * k0 * dSi * q[1][1], 2 * k0 * dSi * q[1][0]]);   // exp(2 i k0 q d)
      var pMo = cexp([-2 * k0 * dMo * q[2][1], 2 * k0 * dMo * q[2][0]]);
      out[0][i] = abs2(rvb);
      var cr = rmb[0], ci = rmb[1];            // amplitude at the top of the substrate, seen from inside the Mo
      for (var n = 1; n <= nmax; n++) {
        var xr = cr * pMo[0] - ci * pMo[1], xi = cr * pMo[1] + ci * pMo[0];                 // through the Mo
        var den = [1 + rsm[0] * xr - rsm[1] * xi, rsm[0] * xi + rsm[1] * xr];
        var b = cdiv([rsm[0] + xr, rsm[1] + xi], den);                                    // at the Si/Mo interface
        var yr = b[0] * pSi[0] - b[1] * pSi[1], yi = b[0] * pSi[1] + b[1] * pSi[0];       // through the Si
        var top = cdiv([rvs[0] + yr, rvs[1] + yi], [1 + rvs[0] * yr - rvs[1] * yi, rvs[0] * yi + rvs[1] * yr]);
        out[n][i] = abs2(top);                                                            // vacuum on top: N bilayers
        var cc = cdiv([rms[0] + yr, rms[1] + yi], [1 + rms[0] * yr - rms[1] * yi, rms[0] * yi + rms[1] * yr]);
        cr = cc[0]; ci = cc[1];                                                           // Mo of the next bilayer on top
      }
    }
    return out;
  }

  /* { r: out[N][i] for p.pol, s, p: the two polarizations' own scans when p.pol is "u" (mean), else null }. */
  function scanAll(p, lambdas, nmax) {
    function blank() { var o = []; for (var n = 0; n <= nmax; n++) o.push(new Array(lambdas.length)); return o; }
    if (p.pol === "s" || p.pol === "p") return { r: scanPol(p, lambdas, nmax, p.pol, blank()), s: null, p: null };
    var a = scanPol(p, lambdas, nmax, "s", blank()), b = scanPol(p, lambdas, nmax, "p", blank()), u = blank();
    for (var n = 0; n <= nmax; n++) for (var i = 0; i < lambdas.length; i++) u[n][i] = 0.5 * (a[n][i] + b[n][i]);
    return { r: u, s: a, p: b };
  }

  function scan(p, lambdas, nmax) { return scanAll(p, lambdas, nmax).r; }

  function reflectance(p, lambda) { return scan(p, [lambda], p.bilayers)[p.bilayers][0]; }

  function grid() { var x = []; for (var i = 0; i < SAMPLES; i++) x.push(LMIN + ((LMAX - LMIN) * i) / (SAMPLES - 1)); return x; }

  /* Largest sample, refined by a parabola through it and its neighbours; edge = true when it is a window end. */
  function peakOf(x, y) {
    var i = 0;
    for (var k = 1; k < y.length; k++) if (y[k] > y[i]) i = k;
    if (i === 0 || i === y.length - 1) return { lambda: x[i], r: y[i], index: i, edge: true };
    var a = y[i - 1], b = y[i], c = y[i + 1], den = a - 2 * b + c, off = den < 0 ? 0.5 * (a - c) / den : 0;
    return { lambda: x[i] + off * (x[i + 1] - x[i]), r: b - 0.25 * (a - c) * off, index: i, edge: false };
  }

  /* Half-maximum crossings either side of the peak (linear between samples); null if one lies outside the window. */
  function fwhmOf(x, y, peak) {
    var half = peak.r / 2, lo = null, hi = null, i;
    for (i = peak.index; i > 0; i--) if (y[i - 1] < half) { lo = x[i - 1] + (half - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]); break; }
    for (i = peak.index; i < y.length - 1; i++) if (y[i + 1] < half) { hi = x[i] + (y[i] - half) * (x[i + 1] - x[i]) / (y[i] - y[i + 1]); break; }
    return lo === null || hi === null ? null : { lo: lo, hi: hi, width: hi - lo };
  }

  /* Mean of y over [lo, hi] by the trapezoid rule, interpolating at the ends. */
  function bandMean(x, y, lo, hi) {
    function at(v) { var t = (v - x[0]) / (x[1] - x[0]), i = Math.min(x.length - 2, Math.max(0, Math.floor(t))); return y[i] + (t - i) * (y[i + 1] - y[i]); }
    var pts = [[lo, at(lo)]], sum = 0;
    for (var i = 0; i < x.length; i++) if (x[i] > lo && x[i] < hi) pts.push([x[i], y[i]]);
    pts.push([hi, at(hi)]);
    for (i = 1; i < pts.length; i++) sum += 0.5 * (pts[i][1] + pts[i - 1][1]) * (pts[i][0] - pts[i - 1][0]);
    return sum / (hi - lo);
  }

  /* First-order Bragg law with refraction: lambda = 2 d sqrt(cos^2 theta - 2 delta_bar), delta_bar the
   * thickness-weighted mean decrement at that lambda (a few fixed-point steps). NaN outside the table. */
  function bragg(p) {
    var c2 = Math.pow(Math.cos(p.angle * Math.PI / 180), 2), lam = 2 * p.period * Math.sqrt(c2);
    for (var k = 0; k < 6; k++) {
      var c = constants(lam);
      if (!c) return NaN;
      lam = 2 * p.period * Math.sqrt(c2 - 2 * (p.gamma * c.delta.mo + (1 - p.gamma) * c.delta.si));
    }
    return lam;
  }

  /* Period that puts the peak at target (nm): d <- d * target / lambda_peak, as the engine's tune_period_nm.
   * The top of the peak is flat and the table interpolation puts kinks of a few pm in it, so the iteration can
   * wander by that much: keep the best period seen and stop once the peak is within 0.5 pm of the target. */
  function tunePeriod(p, target) {
    var x = grid(), d = p.period, best = null;
    for (var k = 0; k < 12; k++) {
      var q = Object.assign({}, p, { period: d });
      var pk = peakOf(x, scan(q, x, q.bilayers)[q.bilayers]), miss = Math.abs(pk.lambda - target);
      if (!best || miss < best.miss) best = { d: d, miss: miss };
      if (miss < 5e-4) break;
      d = d * target / pk.lambda;
    }
    return best.d;
  }

  /* Everything the widget shows for p. A train of M mirrors sharing a plane of incidence keeps s as s and p as p,
   * so unpolarized light (half s, half p) leaves it as (Rs^M + Rp^M)/2, not ((Rs + Rp)/2)^M; equal at normal incidence. */
  function model(p) {
    var x = grid(), sc = scanAll(p, x, NMAX), all = sc.r, r = all[p.bilayers], m = p.mirrors, N = p.bilayers;
    var train = sc.s ? r.map(function (v, i) { return 0.5 * (Math.pow(sc.s[N][i], m) + Math.pow(sc.p[N][i], m)); })
      : r.map(function (v) { return Math.pow(v, m); });
    var peak = peakOf(x, r), fwhm = peak.edge ? null : fwhmOf(x, r, peak);
    var i135 = Math.round((13.5 - LMIN) / ((LMAX - LMIN) / (SAMPLES - 1)));
    var ns = [], peaks = [], at135 = [];
    for (var n = 1; n <= NMAX; n++) { ns.push(n); peaks.push(peakOf(x, all[n]).r); at135.push(all[n][i135]); }
    return {
      x: x, r: r, train: train, peak: peak, fwhm: fwhm, r135: r[i135],
      trainPeak: peakOf(x, train).r, trainLambda: peakOf(x, train).lambda, bandOne: bandMean(x, r, BAND[0], BAND[1]), bandTrain: bandMean(x, train, BAND[0], BAND[1]),
      bragg: bragg(p), bare: all[0][i135], vsN: { n: ns, peak: peaks, at135: at135 }
    };
  }

  var physics = {
    TABLE: TABLE, BAND: BAND, DEFAULTS: DEFAULTS, LMIN: LMIN, LMAX: LMAX, NMAX: NMAX,
    constants: constants, fresnel: fresnel, scan: scan, reflectance: reflectance, grid: grid, peakOf: peakOf,
    fwhmOf: fwhmOf, bandMean: bandMean, bragg: bragg, tunePeriod: tunePeriod, model: model
  };

  var meta = {
    title: "EUV multilayer mirrors",
    scenarios: [
      { id: "ten", label: "10 bilayers", params: { bilayers: 10 },
        note: "Ten bilayers reflect less than half as much as forty, over a wider band: too few weak reflections to add up." },
      { id: "sixty", label: "60 bilayers", params: { bilayers: 60 },
        note: "Twenty more bilayers add less than one point: absorption stops the light before it reaches the deepest layers, so the stack has saturated." },
      { id: "rough", label: "Rough interfaces", params: { sigma: 0.5 },
        note: "Half a nanometre of interface roughness costs a few points per mirror, and the train multiplies that loss." },
      { id: "tilted", label: "Tilted 15°", params: { angle: 15 },
        note: "At 15° from the normal the peak moves to shorter wavelengths, off the 2 % band at 13.5 nm, and the train passes almost none of that band." },
      { id: "retuned", label: "Tilted, re-tuned", params: { angle: 15, period: 7.178 },
        note: "A longer period brings the peak back to 13.5 nm and the train passes the band again, but less of it than at normal incidence: at 15° p-polarized light reflects less than s." }
    ]
  };

  function init(root, link, kit) {
    var box = kit.card(root, "EUV multilayer mirrors (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var D = DEFAULTS;
    var bilayers = kit.rangeField({ label: "Bilayers N", min: 1, max: NMAX, step: 1, value: D.bilayers, onInput: run.touch });
    var period = kit.rangeField({ label: "Period d", unit: "nm", min: 6.5, max: 7.5, step: 0.01, value: D.period, onInput: run.touch });
    var tune = kit.el("button", { type: "button", className: "huv-btn", text: "Tune d to put the peak at 13.5 nm" });
    var gamma = kit.rangeField({ label: "Mo fraction Γ", min: 0.1, max: 0.9, step: 0.01, value: D.gamma, onInput: run.touch, hint: "Mo thickness Γ·d, Si (1 − Γ)·d" });
    var sigma = kit.rangeField({ label: "Interface roughness σ", unit: "nm", min: 0, max: 1, step: 0.05, value: D.sigma, onInput: run.touch });
    var angle = kit.rangeField({ label: "Angle from the normal θ", unit: "°", min: 0, max: 20, step: 0.5, value: D.angle, onInput: run.touch });
    var pol = kit.selectField({ label: "Polarization", options: [["u", "unpolarized (mean of s and p)"], ["s", "s (TE)"], ["p", "p (TM)"]], value: D.pol, onChange: run.touch });
    var mirrors = kit.rangeField({ label: "Mirrors in the train M", min: 1, max: 14, step: 1, value: D.mirrors, onInput: run.touch, hint: "all identical, at one angle, in one plane of incidence: the most favourable case (see the page)" });
    var out = kit.tiles([["peak", "Peak reflectance", "peak"], ["fwhm", "Bandwidth (FWHM)", "bandwidth"], ["train", "Train at the peak", "train"], ["band", "Train over the 2 % band"]]);
    var warn = kit.message();
    var speak = kit.announcer();
    var state = null;

    function pct(v) { return !isFinite(v) ? "—" : (v >= 0.01 ? kit.fixed(100 * v, 1) : v >= 1e-4 ? kit.sig(100 * v, 2) : kit.sci(100 * v, 2)) + " %"; }

    /* The train panel is drawn in units of a power of ten named in its axis label, so its ticks read 0-4 rather
     * than 0.000-0.040; the label goes through set() (data.panels[i].yLabel). */
    var specPanels = [{ yLabel: "R, one mirror" }, { yLabel: "Rᴹ, train" }];
    var spec = kit.linePlot({
      root: root, label: "Reflectance against wavelength", xLabel: "wavelength (nm)", panels: specPanels,
      readout: function (i) {
        return { title: "λ " + kit.fixed(state.x[i], 3) + " nm", rows: [[1, false, pct(state.r[i]), "one mirror"],
          [2, true, pct(state.train[i]), state.m === 1 ? "after 1 mirror" : "after " + state.m + " mirrors"]] };
      }
    });
    var sat = kit.linePlot({
      root: root, label: "Peak reflectance against the number of bilayers", xLabel: "bilayers N", height: "13rem",
      panels: [{ yLabel: "reflectance" }],
      readout: function (i) {
        return { title: (i + 1) + (i === 0 ? " bilayer" : " bilayers"), rows: [[1, false, pct(state.vsN.peak[i]), "peak"],
          [3, true, pct(state.vsN.at135[i]), "at 13.5 nm"]] };
      }
    });
    var specTable = kit.dataTable("Reflectance against wavelength", ["λ (nm)", "R, one mirror (%)", "Train of M mirrors (%)"], "Show the spectrum as a table");
    var satTable = kit.dataTable("Reflectance against the number of bilayers", ["Bilayers N", "Peak R (%)", "R at 13.5 nm (%)"], "Show the bilayer curve as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [warn, spec, kit.legend([[1, "R at the peak"], [3, "R at 13.5 nm", "dashed"]]), sat, kit.hint(kit.HINT)],
      side: [kit.controls("Mirror inputs", [
        kit.group("Stack", [bilayers, period, tune, gamma, sigma]),
        kit.group("Light", [angle, pol]),
        kit.group("Train", [mirrors])
      ])],
      after: [specTable, satTable]
    });

    run.write = kit.linkFields("multilayer", link, {
      fields: [
        ["bilayers", bilayers, function () { return D.bilayers; }],
        ["period", period, function () { return D.period; }],
        ["gamma", gamma, function () { return D.gamma; }],
        ["sigma", sigma, function () { return D.sigma; }],
        ["angle", angle, function () { return D.angle; }],
        ["pol", pol, function () { return D.pol; }, function (v) { return v === "s" || v === "p" ? v : "u"; }],
        ["mirrors", mirrors, function () { return D.mirrors; }]
      ]
    });

    function params() {
      return { bilayers: Math.round(bilayers.get()), period: period.get(), gamma: gamma.get(), sigma: sigma.get(),
        angle: angle.get(), pol: pol.get(), mirrors: Math.round(mirrors.get()) };
    }

    tune.addEventListener("click", function () {
      var d = tunePeriod(params(), 13.5);
      period.set(Math.round(d * 1000) / 1000);
      run.touch();
    });

    function ceilNice(v) {
      var e = Math.pow(10, Math.floor(Math.log(v) / Math.LN10)), steps = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
      for (var k = 0; k < steps.length; k++) if (steps[k] * e >= v) return steps[k] * e;
      return 10 * e;
    }

    update = function () {
      var p = params(), md = model(p), m = p.mirrors;
      state = { x: md.x, r: md.r, train: md.train, vsN: md.vsN, m: m };
      var pk = md.peak, fw = md.fwhm;
      out.set.peak(pct(pk.r), pk.edge ? "largest in the window, at its " + kit.nm(pk.lambda, 1) + " edge" : "at " + kit.nm(pk.lambda, 2));
      out.set.fwhm(fw ? kit.nm(fw.width, 2) : "—", fw ? kit.fixed(100 * fw.width / pk.lambda, 1) + " % of the peak wavelength" : "wider than the window");
      out.set.train(pct(md.trainPeak), (m === 1 ? "one mirror" : m + " mirrors") + ", at " + kit.nm(md.trainLambda, 2));
      out.set.band(pct(md.bandTrain), "flat source, 13.365–13.635 nm");
      warn.show(pk.edge ? "The largest reflectance in the 12.5–14.5 nm window is at its edge: the peak lies outside (change the period or the angle), or the band of very few bilayers is wider than the window." :
        (!fw ? "The reflectance does not fall to half its peak on both sides inside the 12.5–14.5 nm window, so no bandwidth is shown." : null));
      speak.say("Peak " + pct(pk.r) + " at " + kit.nm(pk.lambda, 2) + (fw ? ", bandwidth " + kit.nm(fw.width, 2) : "") +
        "; after " + m + (m === 1 ? " mirror " : " mirrors ") + pct(md.trainPeak) + " at the peak, " + pct(md.bandTrain) + " over the 2 % band.");

      var tpk = Math.max.apply(null, md.train), ex = tpk > 0 && tpk < 0.1 ? Math.floor(Math.log(tpk) / Math.LN10 + 1e-9) : 0;
      var scale = Math.pow(10, ex), shown = md.train.map(function (v) { return v / scale; });
      var tmax = tpk > 0 ? ceilNice(1.12 * tpk / scale) : 1;
      var trainLabel = ex === 0 ? "Rᴹ, train" : "Rᴹ, train (× " + kit.sci(scale, 1).replace(/^1 × /, "") + ")";
      var refs = isFinite(md.bragg) ? [{ x: md.bragg, label: "Bragg", dashed: true }] : [];
      spec.set({
        x: md.x, xmin: LMIN, xmax: LMAX,
        panels: [
          { min: 0, max: 0.8, series: [{ y: md.r, color: 1, label: "1 mirror" }], refs: refs },
          { min: 0, max: tmax, yLabel: trainLabel, series: [{ y: shown, color: 2, dashed: true, label: m + (m === 1 ? " mirror" : " mirrors") }],
            refs: [{ x: BAND[0], label: "2 % band" }, { x: BAND[1], label: "" }] }
        ]
      });
      spec.label("Reflectance of one mirror against wavelength from 12.5 to 14.5 nm, peak " + pct(pk.r) + " at " + kit.nm(pk.lambda, 2) +
        (fw ? ", bandwidth " + kit.nm(fw.width, 2) : "") + "; below it the train of " + m + ", peak " + pct(md.trainPeak) +
        ", and " + pct(md.bandTrain) + " averaged over the 2 % band at 13.5 nm.");
      var nIdx = p.bilayers - 1;
      sat.set({
        x: md.vsN.n, xmin: 1, xmax: NMAX,
        panels: [{ min: 0, max: 0.8,
          series: [{ y: md.vsN.peak, color: 1, label: "R at the peak" }, { y: md.vsN.at135, color: 3, dashed: true, label: "R at 13.5 nm" }],
          points: [{ x: p.bilayers, y: md.vsN.peak[nIdx], color: 1 }],
          refs: [{ x: p.bilayers, label: "N = " + p.bilayers, set: true }] }]
      });
      sat.label("Peak reflectance against the number of bilayers from 1 to 100: " + pct(md.vsN.peak[9]) + " at 10, " + pct(md.vsN.peak[39]) +
        " at 40, " + pct(md.vsN.peak[99]) + " at 100; " + pct(md.vsN.peak[nIdx]) + " at the chosen " + p.bilayers + ".");

      specTable.rows(md.x.filter(function (v, i) { return i % 20 === 0; }).map(function (v, k) {
        var i = k * 20;
        return { cells: [kit.fixed(v, 2), kit.fixed(100 * md.r[i], 2), kit.sig(100 * md.train[i], 3)], current: Math.abs(i - pk.index) < 10 };
      }));
      var rowsN = [1].concat([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]);
      satTable.rows(rowsN.map(function (n) {
        return { cells: [String(n), kit.fixed(100 * md.vsN.peak[n - 1], 2), kit.fixed(100 * md.vsN.at135[n - 1], 2)], current: n === p.bilayers };
      }));
    };
    update();
    return kit.watch([spec, sat], update);
  }

  return { name: "multilayer", physics: physics, meta: meta, init: init };
});
