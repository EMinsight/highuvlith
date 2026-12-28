/* explore/throughput.js — Dose, power and throughput. Teaching toy, not the Rust engine: the engine's
 * lumped dose-limited scanner model (crates/highuvlith-core/src/source_models/throughput.rs, reached from Python as
 * SourceConfig.wafer_throughput) re-implemented in the browser, formula for formula, with its preset numbers.
 *
 * Exports: name, physics { PRESETS, WAFER_MM, transmission(p), countFields(waferMm, fieldW, fieldH), throughput(p), powerFor(p, wph) },
 *   meta { title, scenarios }, init(root, link, kit).
 *   p = { power W, dose mJ/cm², optics "mirrors"|"lens", mirrors N, refl R, trans T, mask, fw mm (slit length),
 *         fh mm (field length), slit mm (slit height), tField s, tWafer s, vmax mm/s or null, rep kHz (0 = CW),
 *         wafer mm (default 300), fields (optional override, as the engine's fields_per_wafer) }
 *   throughput(p) -> { tOptics, tColumn, powerAtWafer, fields, exposedAreaCm2, vDose, v, stageLimited, perField,
 *     exposure, overheads, total, wph, perDay, pulses, ceiling, knee, stagePower, exposureShare }
 *   powerFor(p, target wph) -> { power W or NaN, reason null|"ceiling"|"stage" }  (the inverse of throughput in power)
 * Deep link: ?calc=throughput&preset=<sn250|sn500|gd|arf|krf|custom>&power=&dose=&rep=&lambda=&optics=&mirrors=&refl=
 *   &trans=&mask=&fw=&fh=&slit=&tfield=&twafer=&stage=0|1&vmax=&target=
 *
 * Pinned sample points (tests/explore-throughput.test.mjs and make_throughput_figure.py assert them; the expected
 * values are SourceConfig.wafer_throughput output from the Rust engine, and the first one is also done by hand):
 *   Sn LPP 250 W, 30 mJ/cm², EUV defaults (10 × 0.70, mask 0.65, 26 × 33 mm, 2 mm slit, 0.1 s + 10 s)
 *       → 84 fields, 4.590222796 W at the wafer, 588.490102 mm/s, 23.395835936 s, 153.873535865 wph, 169.926 pulses
 *   Gd LPP 13.565891 W, 30 mJ/cm², La/B 0.641¹⁰ × 0.641 → 0.101832560 W, 14.778737738 wph, 1531.93 pulses (10 kHz)
 *   ArF 90 W, 30 mJ/cm², lens 0.30 × 0.90, 8 mm slit → 24.3 W, 184.563503517 wph, 15.4074 pulses (6 kHz)
 *   500 W, 20 mJ/cm², 11 × 0.68, mask 0.70, 26 × 16.5 mm, stage cap 500 mm/s, 0.05 s + 8 s
 *       → 170 fields, stage-limited, 157.964019307 wph, 200 pulses (50 kHz)
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var WAFER_MM = 300;

  /* The engine's source presets (average_power_w, rep_rate_hz, wavelength) with the scanner column the engine's
     wafer_throughput preset gives each one ("euv", "beuv", "refractive"). Every number is printed by the page's
     verify-example. Hidden column fields keep the other column's defaults so a link stays short. */
  var PRESETS = [
    { id: "sn250", label: "Sn LPP, 250 W at IF", power: 250, rep: 50, lambda: "13.5", optics: "mirrors", mirrors: 10, refl: 0.70, trans: 0.30, mask: 0.65, slit: 2 },
    { id: "sn500", label: "Sn LPP, 500 W at IF", power: 500, rep: 50, lambda: "13.5", optics: "mirrors", mirrors: 10, refl: 0.70, trans: 0.30, mask: 0.65, slit: 2 },
    { id: "gd", label: "Gd LPP, 13.6 W at IF (projection)", power: 13.565891472868218, rep: 10, lambda: "6.7", optics: "mirrors", mirrors: 10, refl: 0.641, trans: 0.30, mask: 0.641, slit: 2 },
    { id: "arf", label: "ArF laser, 90 W", power: 90, rep: 6, lambda: "193.368", optics: "lens", mirrors: 10, refl: 0.70, trans: 0.30, mask: 0.90, slit: 8 },
    { id: "krf", label: "KrF laser, 40 W", power: 40, rep: 4, lambda: "248.3", optics: "lens", mirrors: 10, refl: 0.70, trans: 0.30, mask: 0.90, slit: 8 }
  ];
  var OWNED = ["power", "rep", "lambda", "optics", "mirrors", "refl", "trans", "mask", "slit"];
  var LAMBDAS = [["13.5", "13.5 nm (Sn)"], ["6.7", "6.7 nm (Gd)"], ["157.63", "157.63 nm (F₂)"], ["193.368", "193.368 nm (ArF)"], ["248.3", "248.3 nm (KrF)"]];
  var SCANNER = { fw: 26, fh: 33, tField: 0.1, tWafer: 10, vmax: 500 };

  function presetById(id) {
    for (var i = 0; i < PRESETS.length; i++) if (PRESETS[i].id === id) return PRESETS[i];
    return null;
  }

  /* Pure physics: plain objects in, plain objects out. */
  function transmission(p) {
    return p.optics === "lens" ? p.trans : Math.pow(p.refl, p.mirrors);
  }

  /* Fields of fieldW × fieldH mm whose centres lie on the wafer, best of the four grid registrations
     (a grid vertex or a field centre at the wafer centre, in x and in y). */
  function countFields(waferMm, fieldW, fieldH) {
    if (!(waferMm > 0 && fieldW > 0 && fieldH > 0)) return 0;
    var r = waferMm / 2;
    var nx = Math.ceil(r / fieldW) + 1, ny = Math.ceil(r / fieldH) + 1, best = 0;
    [0, 0.5].forEach(function (ox) {
      [0, 0.5].forEach(function (oy) {
        var n = 0;
        for (var i = -nx; i <= nx; i++) {
          for (var j = -ny; j <= ny; j++) if (Math.hypot((i + ox) * fieldW, (j + oy) * fieldH) <= r) n++;
        }
        best = Math.max(best, n);
      });
    });
    return best;
  }

  function throughput(p) {
    var tOptics = transmission(p);
    var powerAtWafer = p.power * tOptics * p.mask;
    var fields = p.fields !== undefined && p.fields !== null ? p.fields : countFields(p.wafer || WAFER_MM, p.fw, p.fh);
    var doseJmm2 = p.dose * 1e-5; // mJ/cm² → J/mm²
    var vDose = doseJmm2 > 0 && p.fw > 0 ? powerAtWafer / (doseJmm2 * p.fw) : Infinity;
    var capped = p.vmax !== undefined && p.vmax !== null && p.vmax < vDose;
    var v = capped ? p.vmax : vDose;
    var perField = v > 0 ? (p.fh + p.slit) / v : Infinity;
    var exposure = fields * perField;
    var overheads = fields * p.tField + p.tWafer;
    var total = exposure + overheads;
    var wph = isFinite(total) && total > 0 ? 3600 / total : 0;
    var exposureAtDose = vDose > 0 ? fields * (p.fh + p.slit) / vDose : Infinity;
    return {
      tOptics: tOptics,
      tColumn: tOptics * p.mask,
      powerAtWafer: powerAtWafer,
      fields: fields,
      exposedAreaCm2: (fields * p.fw * p.fh) / 100,
      vDose: vDose,
      v: v,
      stageLimited: capped,
      perField: perField,
      exposure: exposure,
      overheads: overheads,
      total: total,
      wph: wph,
      perDay: 24 * wph,
      pulses: p.rep > 0 && v > 0 && isFinite(v) ? (p.rep * 1e3 * p.slit) / v : null,
      ceiling: overheads > 0 ? 3600 / overheads : Infinity,
      knee: overheads > 0 && isFinite(exposureAtDose) ? (p.power * exposureAtDose) / overheads : NaN,
      stagePower: capped || (p.vmax !== undefined && p.vmax !== null) ? (p.power * p.vmax) / vDose : NaN,
      exposureShare: total > 0 && isFinite(total) ? exposure / total : 1
    };
  }

  /* Source power that gives `target` wafers per hour: solve 3600 / target = N (H + h) / v + overheads for v, then
     v = P T_optics T_mask / (D W) for P. Unreachable at or above the overhead ceiling, or if v exceeds the stage cap. */
  function powerFor(p, target) {
    var r = throughput(Object.assign({}, p, { power: 1 }));
    var scan = 3600 / target - r.overheads;
    if (!(target > 0) || !(scan > 0)) return { power: NaN, reason: "ceiling" };
    var v = (r.fields * (p.fh + p.slit)) / scan;
    if (p.vmax !== undefined && p.vmax !== null && v > p.vmax) return { power: NaN, reason: "stage" };
    return { power: (v * p.dose * 1e-5 * p.fw) / (r.tOptics * p.mask), reason: null };
  }

  var physics = { PRESETS: PRESETS, WAFER_MM: WAFER_MM, transmission: transmission, countFields: countFields, throughput: throughput, powerFor: powerFor };

  var meta = {
    title: "Dose, power and throughput",
    scenarios: [
      { id: "double-dose", label: "Double the dose", params: { dose: 60 },
        note: "At 250 W, 60 mJ/cm² instead of 30 takes the model from 154 to 127 wafers per hour, not to half: the scan time per wafer doubles from 5.00 s to 9.99 s while the 18.4 s of overheads stay. The 1σ photon noise in a 20 nm square falls only by √2, to 0.78 %." },
      { id: "sn500", label: "500 W source", params: { preset: "sn500" },
        note: "Twice the power (the NXE:3800E-class preset, 500 W at IF) gives 172 wafers per hour instead of 154: the model's overheads cap it near 196. ASML rates the NXE:3800E at ≥ 220 wafers per hour at 30 mJ/cm², which needs shorter overheads than these illustrative ones." },
      { id: "kilowatt", label: "1 kW source", params: { power: 1000 },
        note: "At 1 kW, the source power reported as demonstrated, a wafer scans in 1.25 s, yet the model gives only 183 wafers per hour: overheads are 94 % of the wafer time. Read the power plot: the curve has left the dose-limited slope for the ceiling." },
      { id: "gd", label: "Gd at 6.7 nm", params: { preset: "gd" },
        note: "A projected 13.6 W gadolinium source through eleven La/B reflections at 0.641 leaves 0.102 W on the wafer: 14.8 wafers per hour, deep in the dose-limited regime, where wafers per hour rise almost in proportion to power." },
      { id: "arf", label: "ArF laser, 90 W", params: { preset: "arf" },
        note: "A 90 W ArF laser through a lens column (0.30 × 0.90) puts 24.3 W on the wafer, more than five times the 4.59 W the EUV preset gets from 250 W: 185 wafers per hour from only 15.4 pulses per point, and 14 times as many photons per square at 193 nm." }
    ]
  };

  function core() {
    if (typeof window !== "undefined" && window.HUVPhysics) return window.HUVPhysics;
    return typeof require === "function" ? require("../huv-physics.js") : null;
  }

  function init(root, link, kit) {
    var P = core();
    var box = kit.card(root, "Dose, power and throughput (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var state = null;
    var C = { a: 1, b: 2, c: 3, d: 4 };
    var SCALED = [[0.5, C.b, [7, 5]], [1, C.a, null], [2, C.c, [2, 4]], [4, C.d, [10, 4, 2, 4]]]; // the dose plot: times the power, colour, dash

    function owned(fn) { return function () { edited(); fn(); }; }
    var preset = kit.selectField({
      label: "Source preset (engine values)",
      options: PRESETS.map(function (s) { return [s.id, s.label]; }).concat([["custom", "Custom"]]),
      value: "sn250",
      onChange: function (id) { usePreset(id); run.touch(); }
    });
    var power = kit.rangeField({ label: "Source power", unit: "W", min: 1, max: 2000, step: 1, value: 250, onInput: owned(run.touch),
      hint: "usable in-band power: at intermediate focus for plasma sources, the laser output for excimers" });
    var dose = kit.rangeField({ label: "Dose", unit: "mJ/cm²", min: 1, max: 150, step: 1, value: 30, onInput: run.touch });
    var target = kit.rangeField({ label: "Target wafers per hour", min: 1, max: 400, step: 1, value: 150, onInput: run.touch,
      hint: "the power tile solves for the source power that reaches it" });
    var rep = kit.rangeField({ label: "Repetition rate", unit: "kHz", min: 0, max: 100, step: 0.1, value: 50, onInput: owned(run.touch),
      hint: "0 = continuous; sets only the pulses per point" });
    var lambda = kit.selectField({ label: "Wavelength (photon count only)", options: LAMBDAS, value: "13.5", onChange: owned(run.touch) });
    var optics = kit.selectField({ label: "Optics column", options: [["mirrors", "Mirrors: T = R^N"], ["lens", "Lenses: one transmission T"]],
      value: "mirrors", onChange: owned(function () { visibility(); run.touch(); }) });
    var mirrors = kit.rangeField({ label: "Mirrors N (illuminator + projection)", min: 0, max: 16, step: 1, value: 10, onInput: owned(run.touch) });
    var refl = kit.rangeField({ label: "Mirror reflectivity R", min: 0.4, max: 0.8, step: 0.001, value: 0.7, onInput: owned(run.touch) });
    var trans = kit.rangeField({ label: "Optics transmission T", min: 0.01, max: 1, step: 0.01, value: 0.3, onInput: owned(run.touch) });
    var mask = kit.rangeField({ label: "Mask efficiency", min: 0.1, max: 1, step: 0.001, value: 0.65, onInput: owned(run.touch),
      hint: "multilayer reflectance (EUV) or transmittance (lens tools)" });
    var fw = kit.rangeField({ label: "Field width W (slit length)", unit: "mm", min: 5, max: 26, step: 0.5, value: 26, onInput: run.touch });
    var fh = kit.rangeField({ label: "Field length H (along the scan)", unit: "mm", min: 5, max: 33, step: 0.5, value: 33, onInput: run.touch });
    var slit = kit.rangeField({ label: "Slit height h", unit: "mm", min: 0.5, max: 10, step: 0.1, value: 2, onInput: owned(run.touch) });
    var tField = kit.rangeField({ label: "Overhead per field (illustrative)", unit: "s", min: 0, max: 0.5, step: 0.01, value: 0.1, onInput: run.touch,
      hint: "step, settle, scan reversal" });
    var tWafer = kit.rangeField({ label: "Overhead per wafer (illustrative)", unit: "s", min: 0, max: 30, step: 0.5, value: 10, onInput: run.touch,
      hint: "exchange, alignment, levelling" });
    var stage = kit.checkField({ label: "Cap the stage scan speed", value: false, onChange: function () { visibility(); run.touch(); } });
    var vmax = kit.rangeField({ label: "Stage speed limit (illustrative)", unit: "mm/s", min: 50, max: 5000, step: 10, value: SCANNER.vmax, onInput: run.touch });

    var out = kit.tiles([
      ["wafer", "Power at the wafer", "at the wafer"], ["speed", "Scan speed"], ["field", "Exposure time per field"],
      ["exposure", "Exposure time per wafer"], ["wph", "Wafers per hour", "wafers/h"], ["day", "Wafers per day"],
      ["pulses", "Pulses per exposure point"], ["photons", "Photons in a 20 nm square"], ["need", "Source power for the target", "for the target"]
    ]);
    var shotLink = kit.el("a", { href: "../shot-noise/" }, ["the shot-noise explorer"]);
    var shotLine = kit.el("p", { className: "huv-field__hint" }, ["Dose sets the photon statistics: open this dose and wavelength in ", shotLink, "."]);
    var msg = kit.message();
    var speak = kit.announcer();

    var doseTable = kit.dataTable("Wafers per hour against dose", ["Dose (mJ/cm²)"], "Show the dose plot as a table");
    var powerTable = kit.dataTable("Wafers per hour against source power", ["Source power (W)", "Wafers per hour", "Scan time only (wph)", "Exposure time per wafer (s)"], "Show the power plot as a table");
    var dosePlot = kit.linePlot({
      root: root, label: "Wafers per hour against dose", xLabel: "dose (mJ/cm²)", panels: [{ yLabel: "wafers per hour" }], padRight: 18,
      probeLabel: "Read wafers per hour along dose",
      readout: function (i) {
        return { title: "dose " + kit.fixed(state.doses[i], 1) + " mJ/cm²", rows: state.curves.map(function (c) {
          return [c.color, !!c.dash, kit.sig(c.y[i], 3) + " wph", "at " + c.name];
        }) };
      }
    });
    var powerPlot = kit.linePlot({
      root: root, label: "Wafers per hour against source power", xLabel: "source power (W, log scale)", logX: true,
      panels: [{ yLabel: "wafers per hour (log scale)", logY: true }], probeLabel: "Read wafers per hour along source power", padRight: 26,
      readout: function (i) {
        return { title: "source power " + watts(state.powers[i]), rows: [
          [C.a, false, kit.sig(state.model[i], 3) + " wph", "model"],
          [C.b, true, kit.sig(state.scanOnly[i], 3) + " wph", "scan time only"]
        ] };
      }
    });

    kit.layout(box, {
      readouts: [out, shotLine, speak],
      main: [
        msg,
        kit.legend(SCALED.map(function (c) { return [c[1], c[0] === 1 ? "this power" : c[0] + " × power", c[2]]; })), dosePlot,
        powerPlot, kit.legend([[C.a, "power plot: model"], [C.b, "power plot: scan time only (no overheads)", "dashed"]]),
        kit.hint("The dashed vertical line marks the current dose (top) and power (bottom). " + kit.HINT)
      ],
      side: [kit.controls("Throughput inputs", [
        kit.group("Source and dose", [preset, power, dose, rep, lambda, target]),
        kit.group("Optics", [optics, mirrors, refl, trans, mask]),
        kit.group("Scanner", [fw, fh, slit, tField, tWafer, stage, vmax])
      ])],
      after: [doseTable, powerTable]
    });

    var fields = { power: power, rep: rep, lambda: lambda, optics: optics, mirrors: mirrors, refl: refl, trans: trans, mask: mask, slit: slit };
    function usePreset(id) {
      var s = presetById(id);
      preset.set(id);
      if (s) OWNED.forEach(function (k) { fields[k].set(s[k]); });
      visibility();
    }
    function edited() {
      var s = presetById(preset.get());
      if (!s) return;
      var differs = OWNED.some(function (k) {
        var v = fields[k].get();
        return typeof s[k] === "number" ? Math.abs(v - s[k]) > 1e-9 * Math.max(1, Math.abs(s[k])) : v !== s[k];
      });
      if (differs) preset.set("custom");
    }
    function show(f, on) { f.node.hidden = !on; f.node.style.display = on ? "" : "none"; } // .huv-field sets display
    function visibility() {
      var lens = optics.get() === "lens";
      show(mirrors, !lens);
      show(refl, !lens);
      show(trans, lens);
      show(vmax, stage.get());
    }
    function byPreset(k) { return function () { var s = presetById(preset.get()); return s ? s[k] : undefined; }; }
    function constant(v) { return function () { return v; }; }
    function pick(list) { return function (v) { return list.indexOf(v) >= 0 ? v : undefined; }; }

    run.write = kit.linkFields("throughput", link, {
      preset: { field: preset, apply: usePreset },
      fields: [
        ["power", power, byPreset("power")],
        ["dose", dose, constant(30)],
        ["rep", rep, byPreset("rep")],
        ["lambda", lambda, byPreset("lambda"), pick(LAMBDAS.map(function (l) { return l[0]; }))],
        ["optics", optics, byPreset("optics"), pick(["mirrors", "lens"])],
        ["mirrors", mirrors, byPreset("mirrors")],
        ["refl", refl, byPreset("refl")],
        ["trans", trans, byPreset("trans")],
        ["mask", mask, byPreset("mask")],
        ["fw", fw, constant(SCANNER.fw)],
        ["fh", fh, constant(SCANNER.fh)],
        ["slit", slit, byPreset("slit")],
        ["tfield", tField, constant(SCANNER.tField)],
        ["twafer", tWafer, constant(SCANNER.tWafer)],
        ["stage", stage, constant(false), kit.flag],
        ["vmax", vmax, constant(SCANNER.vmax)],
        ["target", target, constant(150)]
      ],
      after: function () { edited(); visibility(); }
    });
    visibility();

    function watts(v) { return v >= 1000 ? kit.sig(v / 1000, 3) + " kW" : kit.sig(v, 3) + " W"; }
    function secs(t) {
      if (!isFinite(t)) return "—";
      return (t >= 100 ? kit.fixed(t, 0) : t >= 10 ? kit.fixed(t, 1) : t >= 1 ? kit.fixed(t, 2) : kit.sig(t, 3)) + " s";
    }
    function params() {
      return {
        power: power.get(), dose: dose.get(), rep: rep.get(), optics: optics.get(), mirrors: mirrors.get(), refl: refl.get(),
        trans: trans.get(), mask: mask.get(), fw: fw.get(), fh: fh.get(), slit: slit.get(), tField: tField.get(),
        tWafer: tWafer.get(), vmax: stage.get() ? vmax.get() : null
      };
    }

    var DOSE_ROWS = [1, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150];
    var POWER_ROWS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000];

    update = function () {
      var p = params();
      var r = throughput(p);
      var lam = parseFloat(lambda.get());
      var shot = P ? P.shotNoise({ wavelength: lam, dose: p.dose, area: 400 }) : null;
      var at = function (extra) { return throughput(Object.assign({}, p, { fields: r.fields }, extra)); };
      // With a stage cap the rate levels off at the capped scan, below the overhead ceiling; with no overheads it never does.
      var capped = isFinite(r.stagePower), plateau = capped ? at({ power: Infinity }).wph : r.ceiling;

      out.set.wafer(kit.sig(r.powerAtWafer, 3) + " W", "T × mask = " + kit.percent(r.tColumn) + " of " + watts(p.power));
      out.set.speed(kit.sig(r.v, 3) + " mm/s", r.stageLimited ? "capped by the stage; the dose allows " + kit.sig(r.vDose, 3) : "set by the dose: P_w / (D · W)");
      out.set.field(secs(r.perField), "(H + h) / v = " + kit.sig(p.fh + p.slit, 3) + " mm / v");
      out.set.exposure(secs(r.exposure), r.fields + " fields; + " + secs(r.overheads) + " overheads = " + secs(r.total));
      out.set.wph(kit.sig(r.wph, 3), "ceiling " + kit.sig(plateau, 3) + " at unlimited power");
      out.set.day(kit.sig(r.perDay, 3), "24 h, no downtime modelled");
      out.set.pulses(r.pulses === null ? "—" : kit.sig(r.pulses, 3), r.pulses === null ? "continuous source" : "f · h / v; jitter averages as 1/√N");
      out.set.photons(shot ? kit.sig(shot.count, 3) : "—", shot ? "1σ " + kit.percent(shot.relSigma) + " at " + lambda.get() + " nm" : "");
      var need = powerFor(p, target.get());
      out.set.need(need.reason ? "unreachable" : watts(need.power), need.reason === "ceiling" ? "at or above the " + kit.sig(r.ceiling, 3) + " wph overhead ceiling" :
        need.reason === "stage" ? "the stage cap is too slow for " + kit.sig(target.get(), 3) + " wph" : "for " + kit.sig(target.get(), 3) + " wph at this dose and column");
      var shotPreset = lambda.get() === "13.5" ? "euv" : lambda.get() === "6.7" ? "beuv" : null;
      shotLink.setAttribute("href", "../shot-noise/?calc=shotnoise&preset=" + (shotPreset || "custom&lambda=" + lambda.get()) + "&dose=" + p.dose);

      msg.show(r.stageLimited ? "The stage speed limit of " + kit.sig(p.vmax, 3) + " mm/s, not the dose, sets the scan speed: " +
        "above " + watts(r.stagePower) + " more source power no longer shortens the scan." : null);
      speak.say(kit.sig(r.wph, 3) + " wafers per hour at " + watts(p.power) + " and " + kit.sig(p.dose, 3) + " millijoules per square centimetre; scanning is " +
        kit.percent(r.exposureShare) + " of the " + secs(r.total) + " per wafer.");

      // Plot 1: wafers per hour against dose for four source powers.
      var doses = [];
      for (var d = 1; d <= 150.0001; d += 0.5) doses.push(d);
      var curves = SCALED.map(function (c) {
        var pw = p.power * c[0];
        return { name: watts(pw), color: c[1], dash: c[2], power: pw, y: doses.map(function (dd) { return at({ power: pw, dose: dd }).wph; }) };
      });
      var top = Math.max(plateau, curves[3].y[0]);
      state = { doses: doses, curves: curves };
      dosePlot.set({ x: doses, xmin: 0, xmax: 150, marks: [p.dose], panels: [{ min: 0, max: (isFinite(top) ? top : 200) * 1.08,
        series: curves.map(function (c) { return { y: c.y, color: c.color, dash: c.dash, width: c.power === p.power ? 2.5 : 1.6, label: c.name }; }),
        refs: isFinite(plateau) ? [{ y: plateau, label: (capped ? "stage" : "overhead") + " ceiling " + kit.sig(plateau, 3) + " wph" }] : [] }] });
      dosePlot.label("Wafers per hour against dose from 1 to 150 mJ/cm² at " + curves.map(function (c) { return c.name; }).join(", ") +
        "; at " + kit.sig(p.dose, 3) + " mJ/cm² and " + watts(p.power) + " the model gives " + kit.sig(r.wph, 3) +
        " wafers per hour" + (isFinite(plateau) ? r.stageLimited ? ", the most this stage allows" : ", below a ceiling of " + kit.sig(plateau, 3) : "") + ".");
      doseTable.headers(["Dose (mJ/cm²)"].concat(curves.map(function (c) { return c.name + " (wph)"; })));
      doseTable.rows(DOSE_ROWS.map(function (dd) {
        return { current: dd === p.dose, cells: [String(dd)].concat(curves.map(function (c) { return kit.sig(at({ power: c.power, dose: dd }).wph, 3); })) };
      }));
      doseTable.caption("Wafers per hour against dose at four source powers; the other inputs as set.");

      // Plot 2: wafers per hour against source power at this dose, with the scan-only asymptote and the ceiling.
      var powers = [], model = [], scanOnly = [], lo = Infinity;
      for (var i = 0; i <= 240; i++) {
        var pw = Math.pow(10, 5 * i / 240);
        var q = at({ power: pw });
        powers.push(pw);
        model.push(q.wph);
        scanOnly.push(q.exposure > 0 ? 3600 / q.exposure : Infinity); // drawn only up to 2.5 × the overhead ceiling (see below)
        lo = Math.min(lo, q.wph);
      }
      state.powers = powers;
      state.model = model;
      state.scanOnly = scanOnly;
      var ymin = Math.pow(10, Math.floor(Math.log10(Math.max(lo, 1e-6))));
      var ymax = Math.pow(10, Math.ceil(Math.log10((isFinite(r.ceiling) ? r.ceiling : Math.max.apply(null, model)) * 1.2)));
      var refs = [];
      if (isFinite(plateau)) refs.push({ y: plateau, label: "ceiling " + kit.sig(plateau, 3) + " wph" });
      if (isFinite(r.knee) && r.knee > 0) refs.push({ x: r.knee, label: "knee " + watts(r.knee) });
      if (isFinite(r.stagePower)) refs.push({ x: r.stagePower, label: "stage cap", color: C.c });
      powerPlot.set({ x: powers, xmin: 1, xmax: 1e5, marks: [p.power], panels: [{ min: ymin, max: ymax, refs: refs, series: [
        { y: model, color: C.a, width: 2.5 },
        { y: scanOnly.map(function (v) { return v <= 2.5 * r.ceiling ? v : NaN; }), color: C.b, dashed: true, width: 1.6 }
      ] }] });
      powerPlot.label("Wafers per hour against source power from 1 W to 100 kW at " + kit.sig(p.dose, 3) + " mJ/cm²: " +
        (isFinite(r.knee) ? "nearly proportional to power well below the knee at " + watts(r.knee) +
          ", where scanning takes as long as the overheads, and " : "proportional to power, since there are no overheads, ") +
        (capped ? "level at " + kit.sig(plateau, 3) + " above " + watts(r.stagePower) + ", where the stage cap binds" :
          isFinite(plateau) ? "flattening towards " + kit.sig(plateau, 3) + " above it" : "without a ceiling") + "; " + kit.sig(r.wph, 3) + " at " + watts(p.power) + ".");
      var rows = POWER_ROWS.slice();
      if (rows.indexOf(p.power) < 0) rows.push(p.power);
      rows.sort(function (a, b) { return a - b; });
      powerTable.rows(rows.map(function (pw) {
        var q = at({ power: pw });
        return { current: pw === p.power, cells: [kit.sig(pw, 4), kit.sig(q.wph, 3), kit.sig(q.exposure > 0 ? 3600 / q.exposure : Infinity, 3), secs(q.exposure)] };
      }));
      powerTable.caption("Wafers per hour against source power at " + kit.sig(p.dose, 3) + " mJ/cm²; the current power is marked.");
    };
    update();
    return kit.watch([dosePlot, powerPlot], update);
  }

  return { name: "throughput", physics: physics, meta: meta, init: init };
});
