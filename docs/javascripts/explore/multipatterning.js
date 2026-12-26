/* explore/multipatterning.js — Multiple patterning arithmetic (owner: e9). Teaching toy, not the Rust engine.
 * Which scheme reaches a target pitch on a given scanner, what it costs in masks, and how spacer geometry
 * turns mandrel-CD and spacer-thickness errors into pitch walk.
 *
 * Exports: name, physics { SCHEMES, k1For(p), pitchAt(p), schemes(p), best(rows), leWalk(n, overlay),
 *          recipe(id, target), spacerFlow(p) }, meta { title, needs, scenarios }, init(root, link, kit).
 * Deep link: ?calc=multipatterning&scenario=<id>&tool=<arf|arfi|euv|hna>&pitch=<nm>&k1=<k₁>&cuts=<n>
 *            &overlay=<nm>&show=<sadp|saqp>&dw=<nm>&dt=<nm>&dt2=<nm>
 *
 * Model (derived in docs/playground/multipatterning.md, "The model"):
 *   k₁ of one exposure of pitch p: k₁ = (p/2)·NA/λ (docs/nodes/litho-math.md); a scheme that splits the final
 *   pitch by f prints f·p per lithography step, so it reaches p when (f·p/2)·NA/λ ≥ the practical k₁.
 *   LEⁿ: n masks, f = n. SADP: 1 mandrel mask, f = 2. SAQP: 1 mandrel mask, f = 4. Plus cut/block masks
 *   (at least one for a spacer scheme: spacers print only a grating).
 *   Spacers: the engine's geometric interval model (crates/highuvlith-core/src/double_patterning.rs,
 *   spacer_process): one mandrel [(P − W)/2, (P + W)/2] per period P; each spacer step replaces every line
 *   [a, b] by [a − t, a] and [b, b + t] and fails if a space between lines is ≤ 2t (merge). Spacer-is-line tone.
 *   LEⁿ pitch walk: one pass placed δ off the others alternates the pitch p ± δ, a walk of 2δ (engine LELE test).
 *
 * Pinned sample points (tests/explore-multipatterning.test.mjs; make_multipatterning_figure.py re-derives them):
 *   k₁ for a 36 nm final pitch on ArF immersion (193 nm, NA 1.35): LE 0.13, LELE/SADP 0.25, SAQP 0.50
 *     (docs/nodes/litho-math.md, "What multipatterning buys, in k₁"); EUV NA 0.33: 0.44 (docs/nodes/7-and-5nm.md).
 *   Pitch at k₁ = 0.25: 71.5 nm (193i), 20.5 nm (EUV 0.33), 12.3 nm (High-NA 0.55) (litho-math scanner table).
 *   20 nm pitch: EUV 0.33 k₁ 0.24, High-NA k₁ 0.41 (litho-math node table, IRDS 2025 row).
 *   SADP P 128, W 32, t 32: lines and spaces 32 nm, pitch 64 nm, walk 0; W 34: spaces 34/30, pitches 66/62,
 *     walk 4; t 33.5: walk 3, CDs 33.5 (engine test_sadp_pitch_walk_formula). W 68, t 32: spacers merge.
 *   SAQP P 128, W 48, t 16, 16: 16/16 at 32 nm; W 50, t 17, 15: spaces 14/17/17/20, pitches 29/32/32/35,
 *     walk 6 (engine test_saqp_exact_pitch_quartering_and_walk).
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  /* ---- pure arithmetic: plain objects in, plain objects out */

  // id, label, f = final-pitch division, litho = mask exposures for the grating, spacer = spacer steps.
  var SCHEMES = [
    { id: "le", label: "LE (single exposure)", short: "LE", f: 1, litho: 1, spacer: 0 },
    { id: "lele", label: "LELE", short: "LELE", f: 2, litho: 2, spacer: 0 },
    { id: "le3", label: "LE³ (LELELE)", short: "LE³", f: 3, litho: 3, spacer: 0 },
    { id: "le4", label: "LE⁴", short: "LE⁴", f: 4, litho: 4, spacer: 0 },
    { id: "sadp", label: "SADP", short: "SADP", f: 2, litho: 1, spacer: 1 },
    { id: "saqp", label: "SAQP", short: "SAQP", f: 4, litho: 1, spacer: 2 }
  ];
  var FLOOR = 0.25;

  function k1For(p) { return (p.pitch / 2) * p.na / p.wavelength; }
  function pitchAt(p) { return (2 * p.k1 * p.wavelength) / p.na; }
  function leWalk(n, overlay) { return n >= 2 ? 2 * Math.abs(overlay) : 0; }

  /* Every scheme at a target: p = { wavelength, na, k1, pitch, cuts, overlay, walk: { sadp, saqp } }. */
  function schemes(p) {
    return SCHEMES.map(function (s) {
      var k1 = k1For({ pitch: s.f * p.pitch, na: p.na, wavelength: p.wavelength });
      var cuts = s.spacer ? Math.max(p.cuts, 1) : p.cuts;
      var walk = s.spacer ? (p.walk ? p.walk[s.id] : NaN) : leWalk(s.litho, p.overlay || 0);
      return {
        id: s.id, label: s.label, short: s.short, f: s.f, litho: s.litho, spacer: s.spacer,
        lithoPitch: s.f * p.pitch, k1: k1, minPitch: pitchAt(p) / s.f,
        aboveFloor: k1 >= FLOOR - 1e-12, reaches: k1 >= p.k1 - 1e-12,
        cuts: cuts, cutForced: s.spacer > 0 && p.cuts < 1, masks: s.litho + cuts, walk: walk
      };
    });
  }

  /* The reaching scheme with the fewest masks; ties go to fewer exposures, then fewer spacer steps. */
  function best(rows) {
    var ok = rows.filter(function (r) { return r.reaches; });
    ok.sort(function (a, b) { return a.masks - b.masks || a.litho - b.litho || a.spacer - b.spacer; });
    return ok[0] || null;
  }

  /* Walk-free recipe for a final pitch T: SADP P = 2T, W = t = P/4; SAQP P = 4T, W = 3P/8, t₁ = t₂ = P/8. */
  function recipe(id, target) {
    return id === "sadp" ? { pitch: 2 * target, cd: target / 2, spacers: [target / 2] }
      : { pitch: 4 * target, cd: 1.5 * target, spacers: [target / 2, target / 2] };
  }

  function spaces(pat) {
    var n = pat.lines.length;
    return pat.lines.map(function (l, i) { return (i + 1 < n ? pat.lines[i + 1][0] : pat.lines[0][0] + pat.period) - l[1]; });
  }

  function normalize(period, lines) {
    return { period: period, lines: lines.map(function (l) {
      var s = ((l[0] % period) + period) % period;
      return [s, s + (l[1] - l[0])];
    }).sort(function (a, b) { return a[0] - b[0]; }) };
  }

  /* Geometric spacer flow (engine spacer_process): p = { pitch P, cd W, spacers: [t₁] or [t₁, t₂] }.
     Returns { ok, reason?, stages: [patterns], lines, cds, spaces, pitches, walk, cdRange, nominal }. */
  function spacerFlow(p) {
    var P = p.pitch, W = p.cd;
    if (!(W > 0 && W < P)) return { ok: false, reason: "cd", value: W };
    var pat = { period: P, lines: [[(P - W) / 2, (P + W) / 2]] };
    var stages = [pat];
    for (var k = 0; k < p.spacers.length; k++) {
      var t = p.spacers[k];
      if (!(t > 0)) return { ok: false, reason: "spacer", step: k + 1, value: t, stages: stages };
      var minSpace = Math.min.apply(null, spaces(pat));
      if (minSpace <= 2 * t) return { ok: false, reason: "merge", step: k + 1, space: minSpace, value: t, stages: stages };
      var next = [];
      pat.lines.forEach(function (l) { next.push([l[0] - t, l[0]], [l[1], l[1] + t]); });
      pat = normalize(P, next);
      stages.push(pat);
    }
    var n = pat.lines.length;
    var centre = function (i) { return (pat.lines[i][0] + pat.lines[i][1]) / 2; };
    var pitches = pat.lines.map(function (l, i) { return i + 1 < n ? centre(i + 1) - centre(i) : centre(0) + P - centre(i); });
    var cds = pat.lines.map(function (l) { return l[1] - l[0]; });
    var range = function (v) { return Math.max.apply(null, v) - Math.min.apply(null, v); };
    return {
      ok: true, stages: stages, lines: pat.lines, cds: cds, spaces: spaces(pat), pitches: pitches,
      walk: range(pitches), cdRange: range(cds), nominal: P / Math.pow(2, p.spacers.length)
    };
  }

  var physics = {
    SCHEMES: SCHEMES, FLOOR: FLOOR, k1For: k1For, pitchAt: pitchAt, schemes: schemes, best: best,
    leWalk: leWalk, recipe: recipe, spacerFlow: spacerFlow
  };

  /* ---- the widget */

  var TOOL_IDS = ["arfi", "arf", "euv", "hna"];
  var DEF = { tool: "arfi", pitch: 36, k1: 0.28, cuts: 1, overlay: 0, show: "saqp", dw: 0, dt: 0, dt2: 0 };

  var meta = {
    title: "Multiple patterning arithmetic",
    needs: ["plots"],
    scenarios: [
      { id: "immersion-36", label: "36 nm on immersion", params: { tool: "arfi", pitch: 36, show: "saqp" },
        note: "One exposure would need k₁ 0.13 and LELE or SADP 0.25, below the practical 0.28; LE³, LE⁴ and SAQP reach 36 nm, and SAQP does it with the fewest masks." },
      { id: "euv-36", label: "36 nm on EUV", params: { tool: "euv", pitch: 36 },
        note: "At NA 0.33 one exposure needs k₁ 0.44, so it prints 36 nm alone. With one cut mask it ties SAQP on immersion at 2 masks; what EUV removes is the spacer steps and their pitch walk." },
      { id: "mandrel-wide", label: "Mandrel 2 nm wide", params: { tool: "arfi", pitch: 64, show: "sadp", dw: 2 },
        note: "SADP on a 128 nm mandrel pitch with the mandrel 2 nm too wide: every line stays 32 nm wide, but the pitch alternates 66 and 62 nm, a 4 nm walk, the engine's own test case." },
      { id: "saqp-errors", label: "SAQP errors", params: { tool: "arfi", pitch: 32, show: "saqp", dw: 2, dt: 1, dt2: -1 },
        note: "Mandrel 2 nm wide, first spacer 1 nm thick, second 1 nm thin: the four pitches become 29, 32, 32 and 35 nm, a 6 nm walk, as in the engine's SAQP test." },
      { id: "high-na-20", label: "High-NA at 20 nm", params: { tool: "hna", pitch: 20 },
        note: "At 20 nm pitch NA 0.55 prints in one exposure at k₁ 0.41; switch the scanner to EUV NA 0.33 and one exposure needs 0.24, below the floor, so LELE or SADP is needed." }
    ]
  };

  var DASH = { 1: null, 2: [7, 5], 3: [2, 4], 4: [10, 4, 2, 4] };
  var FACTOR_LABEL = { 1: "LE", 2: "LELE, SADP", 3: "LE³", 4: "LE⁴, SAQP" };

  function niceUp(v) {
    var e = Math.pow(10, Math.floor(Math.log10(v)));
    var m = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].filter(function (q) { return q * e >= v - 1e-9; })[0];
    return m * e;
  }

  function init(root, link, kit) {
    var box = kit.card(root, "Multiple patterning arithmetic (toy)");
    var update;
    var run = kit.updater(function () { update(); });
    var tool = kit.selectField({
      label: "Scanner", value: DEF.tool, onChange: run.touch,
      options: TOOL_IDS.map(function (id) { var t = kit.presetById(id); return [id, t.label + ", NA " + t.na]; })
    });
    var pitch = kit.rangeField({ label: "Target final pitch", unit: "nm", min: 10, max: 160, step: 1, value: DEF.pitch, onInput: run.touch });
    var k1 = kit.rangeField({ label: "Practical k₁ per exposure", min: 0.25, max: 0.6, step: 0.01, value: DEF.k1, onInput: run.touch,
      hint: "0.25 is the floor for any one exposure; production scanners are specified near 0.27–0.33" });
    var cuts = kit.rangeField({ label: "Cut or block masks", min: 0, max: 4, step: 1, value: DEF.cuts, onInput: run.touch,
      hint: "added to every scheme; a spacer scheme needs at least one" });
    var overlay = kit.rangeField({ label: "Overlay of one LE pass", unit: "nm", min: 0, max: 10, step: 0.5, value: DEF.overlay, onInput: run.touch,
      hint: "one litho-etch pass placed this far off the others" });
    var show = kit.selectField({ label: "Spacer scheme drawn", value: DEF.show, onChange: run.touch,
      options: [["sadp", "SADP (one spacer)"], ["saqp", "SAQP (two spacers)"]] });
    var dw = kit.rangeField({ label: "Mandrel CD error", unit: "nm", min: -10, max: 10, step: 0.5, value: DEF.dw, onInput: run.touch });
    var dt = kit.rangeField({ label: "First spacer error", unit: "nm", min: -5, max: 5, step: 0.5, value: DEF.dt, onInput: run.touch });
    var dt2 = kit.rangeField({ label: "Second spacer error", unit: "nm", min: -5, max: 5, step: 0.5, value: DEF.dt2, onInput: run.touch,
      hint: "SAQP only" });

    var out = kit.tiles([["single", "One exposure needs"], ["best", "Fewest masks"], ["walk", "Pitch walk, drawn scheme"], ["lines", "Final lines, drawn scheme"]]);
    var msg = kit.message();
    var speak = kit.announcer();
    var state = null;

    var k1Plot = kit.linePlot({
      root: root, label: "k₁ per exposure against final pitch", xLabel: "final pitch (nm)", panels: [{ yLabel: "k₁ per exposure" }],
      extras: function (ctx, geom, pal) {   // a key for the two k₁ levels, bottom right: every scheme line runs above it
        var x = geom.right - 6 * geom.k, y = geom.bottom[0] - 4 * geom.k;
        ctx.save();
        ctx.font = pal.font;
        ctx.fillStyle = pal.muted;
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText("flat dashed line: floor 0.25", x, y);
        ctx.fillText("flat solid line: practical k₁ " + kit.fixed(state.k1, 2), x, y - pal.fs * 1.35);
        ctx.restore();
      },
      readout: function (i) {
        return { title: "final pitch " + kit.fixed(state.x[i], 1) + " nm", rows: [1, 2, 3, 4].map(function (f) {
          return [f, f > 1, kit.fixed(state.k[f][i], 2), FACTOR_LABEL[f].replace(", ", " and ") + " k₁"];
        }) };
      }
    });
    var xsPanel = { yLabel: "process step", yTicks: [] };   // yTicks name the rows; set per scheme in update (read at draw time)
    var xsPlot = kit.linePlot({
      root: root, label: "Spacer cross-section", xLabel: "position (nm)", panels: [xsPanel], height: "16rem",
      readout: function (i) { return xsReadout(state.xs[i]); },
      extras: function (ctx, geom, pal) {
        ctx.save();
        ctx.font = pal.font;
        ctx.textAlign = "center";   // centre-to-centre pitches under the final lines: the walk, in numbers
        ctx.textBaseline = "top";
        ctx.fillStyle = pal.ink;
        state.marks.forEach(function (m) { ctx.fillText(m.text, geom.sx(m.x), geom.sy[0](0.62)); });
        ctx.restore();
      }
    });
    var table = kit.table("Every scheme at the target pitch", ["Scheme"]);
    var tableNote = kit.hint("");
    var k1Data = kit.dataTable("k₁ per exposure against final pitch", ["Final pitch (nm)", "LE", "LELE, SADP", "LE³", "LE⁴, SAQP"], "Show the k₁ chart as a table");
    var xsData = kit.dataTable("Final lines over one mandrel period", ["Line", "Left edge (nm)", "Right edge (nm)", "CD (nm)", "Space after (nm)", "Pitch to next (nm)"], "Show the cross-section as a table");

    kit.layout(box, {
      readouts: [out, msg, speak],
      main: [k1Plot, xsPlot, kit.hint("H" + kit.HINT.slice(1))],
      side: [kit.controls("Multiple patterning inputs", [
        kit.group("Scanner and target", [tool, pitch, k1]),
        kit.group("Masks and overlay", [cuts, overlay]),
        kit.group("Spacer cross-section", [show, dw, dt, dt2])
      ])],
      after: [tableNote, table, k1Data, xsData]
    });

    var pick = function (list) { return function (v) { return list.indexOf(v) >= 0 ? v : undefined; }; };
    run.write = kit.linkFields("multipatterning", link, {
      fields: [
        ["tool", tool, function () { return DEF.tool; }, pick(TOOL_IDS)],
        ["pitch", pitch, function () { return DEF.pitch; }],
        ["k1", k1, function () { return DEF.k1; }],
        ["cuts", cuts, function () { return DEF.cuts; }],
        ["overlay", overlay, function () { return DEF.overlay; }],
        ["show", show, function () { return DEF.show; }, pick(["sadp", "saqp"])],
        ["dw", dw, function () { return DEF.dw; }],
        ["dt", dt, function () { return DEF.dt; }],
        ["dt2", dt2, function () { return DEF.dt2; }]
      ]
    });

    function flowFor(id, target) {
      var r = recipe(id, target);
      var sp = [r.spacers[0] + dt.get()];
      if (id === "saqp") sp.push(r.spacers[1] + dt2.get());
      return { nominal: r, flow: spacerFlow({ pitch: r.pitch, cd: r.cd + dw.get(), spacers: sp }), ideal: spacerFlow(r) };
    }

    function failText(f, id) {
      if (f.reason === "cd") return "The mandrel CD, " + kit.nm(f.value, 1) + ", must lie between zero and the mandrel pitch.";
      if (f.reason === "spacer") return "Spacer " + f.step + " would be " + kit.nm(f.value, 1) + " thick: it must be thicker than zero.";
      return id.toUpperCase() + " fails at spacer step " + f.step + ": the narrowest space, " + kit.nm(f.space, 1) +
        ", is not wider than twice the spacer (" + kit.nm(2 * f.value, 1) + "), so neighbouring spacers merge. Narrow the mandrel or thin the spacer.";
    }

    /* Why a spacer flow has no final lines, in a few words (the table, the readout and the announcement). */
    function why(f) { return f.reason === "cd" ? "mandrel CD out of range" : f.reason === "spacer" ? "a spacer of zero thickness" : "spacers merge"; }

    function xsReadout(x) {
      var f = state.drawn.flow;
      var title = "position " + kit.fixed(x, 1) + " nm";
      if (!f.ok) return { title: title, rows: [[null, false, "no final lines", why(f) + ":"]] };
      var P = state.drawn.nominal.pitch, u = ((x % P) + P) % P, n = f.lines.length;
      for (var i = 0; i < n; i++) {
        var a = f.lines[i][0], b = f.lines[i][1];
        if ((u >= a && u <= b) || (u + P >= a && u + P <= b)) {
          return { title: title, rows: [[3, false, kit.nm(f.cds[i], 1), "final line " + (i + 1) + " of " + n + ", width"],
            [null, false, kit.nm(f.pitches[i], 1), "pitch to the next line"]] };
        }
      }
      for (i = 0; i < n; i++) {
        var end = f.lines[i][1], next = end + f.spaces[i];
        if ((u >= end && u <= next) || (u + P >= end && u + P <= next)) {
          return { title: title, rows: [[null, false, kit.nm(f.spaces[i], 1), "space after line " + (i + 1) + ", width"]] };
        }
      }
      return { title: title, rows: [] };
    }

    function rects(pat, x1, y, h, color, alpha, dashed) {
      var out = [];
      for (var k = -1; k <= 2; k++) {
        pat.lines.forEach(function (l) {
          var a = Math.max(0, l[0] + k * pat.period), b = Math.min(x1, l[1] + k * pat.period);
          if (b > a) out.push({ points: [[a, y - h], [b, y - h], [b, y + h], [a, y + h]], color: color, alpha: alpha, dashed: dashed });
        });
      }
      return out;
    }

    update = function () {
      var t = kit.presetById(tool.get());
      var T = pitch.get();
      var sadp = flowFor("sadp", T), saqp = flowFor("saqp", T);
      var p = { wavelength: t.wavelength, na: t.na, k1: k1.get(), pitch: T, cuts: cuts.get(), overlay: overlay.get(),
        walk: { sadp: sadp.flow.ok ? sadp.flow.walk : NaN, saqp: saqp.flow.ok ? saqp.flow.walk : NaN } };
      var failed = { sadp: sadp.flow.ok ? "" : why(sadp.flow), saqp: saqp.flow.ok ? "" : why(saqp.flow) };
      var rows = schemes(p);
      var win = best(rows);
      var id = show.get();
      var drawn = id === "sadp" ? sadp : saqp;
      var toolName = t.label + ", NA " + t.na;

      // k₁ chart: lines k₁ = f·(p/2)·NA/λ, clipped at the top of the panel.
      var xmax = niceUp(Math.max(1.25 * T, 1.15 * pitchAt(p)));
      var ymax = 1;
      var x = [], k = { 1: [], 2: [], 3: [], 4: [] }, ky = { 1: [], 2: [], 3: [], 4: [] };
      for (var i = 0; i <= 240; i++) x.push((xmax * i) / 240);
      [1, 2, 3, 4].forEach(function (f) {
        var over = false;
        x.forEach(function (xv) {
          var v = k1For({ pitch: f * xv, na: t.na, wavelength: t.wavelength });
          k[f].push(v);
          ky[f].push(v <= ymax ? v : over ? NaN : ymax);
          if (v > ymax) over = true;
        });
      });
      state = { x: x, k: k, k1: p.k1, drawn: drawn, xs: [], marks: [] };
      var le = rows[0];
      out.set.single("k₁ " + kit.fixed(le.k1, 2), le.aboveFloor ? (le.reaches ? "prints at k₁ " + kit.fixed(p.k1, 2) : "below your k₁ " + kit.fixed(p.k1, 2)) : "below the 0.25 floor");
      out.set.best(win ? win.short + ", " + win.masks + (win.masks === 1 ? " mask" : " masks") : "none",
        win ? win.litho + (win.litho === 1 ? " exposure" : " exposures") + " + " + win.cuts + (win.cuts === 1 ? " cut" : " cuts") : "no scheme here reaches " + kit.nm(T, 0));

      k1Plot.set({
        x: x, xmin: 0, xmax: xmax,
        panels: [{
          min: 0, max: ymax,
          series: [1, 2, 3, 4].map(function (f) { return { y: ky[f], color: f, dash: DASH[f], label: FACTOR_LABEL[f] }; }),
          refs: [{ y: p.k1, dashed: false }, { y: FLOOR }, { x: T, label: "target " + kit.nm(T, 0) }],
          points: [1, 2, 3, 4].map(function (f) { return { x: pitchAt(p) / f, y: p.k1, color: f, ring: true }; })
        }]
      });
      k1Plot.label("k₁ each exposure needs against final pitch on " + toolName + ": at the " + kit.nm(T, 0) + " target LE needs " +
        kit.fixed(rows[0].k1, 2) + ", LELE and SADP " + kit.fixed(rows[1].k1, 2) + ", LE³ " + kit.fixed(rows[2].k1, 2) + ", LE⁴ and SAQP " +
        kit.fixed(rows[3].k1, 2) + "; practical k₁ " + kit.fixed(p.k1, 2) + ", floor 0.25.");
      var dataRows = [];
      for (i = 0; i <= 240; i += 20) dataRows.push({ cells: [kit.fixed(x[i], 1)].concat([1, 2, 3, 4].map(function (f) { return kit.fixed(k[f][i], 3); })) });
      k1Data.rows(dataRows);

      // Scheme table.
      table.headers(["Scheme", "Pitch per exposure", "k₁ per exposure", "Smallest final pitch at k₁ " + kit.fixed(p.k1, 2), "Masks", "Reaches " + kit.nm(T, 0) + "?", "Pitch walk"]);
      table.caption("Every scheme at the " + kit.nm(T, 0) + " target on " + toolName + ", practical k₁ " + kit.fixed(p.k1, 2));
      tableNote.textContent = "Every scheme at the " + kit.nm(T, 0) + " target on " + toolName + ", practical k₁ " + kit.fixed(p.k1, 2) +
        (win ? "; the highlighted row reaches it with the fewest masks." : "; none of them reaches it.");
      table.rows(rows.map(function (r) {
        var walk = r.spacer ? (isFinite(r.walk) ? kit.nm(r.walk, 1) + " (spacer geometry)" : failed[r.id])
          : r.litho > 1 ? kit.nm(r.walk, 1) + " (2 × overlay)" : "none (one exposure)";
        return { current: win && r.id === win.id, cells: [r.label, kit.nm(r.lithoPitch, 0), kit.fixed(r.k1, 2), kit.nm(r.minPitch, 1),
          r.masks + " (" + r.litho + " + " + r.cuts + (r.cuts === 1 ? " cut" : " cuts") + (r.cutForced ? ", required" : "") + ")",
          r.reaches ? "yes" : r.aboveFloor ? "no: k₁ below " + kit.fixed(p.k1, 2) : "no: below the 0.25 floor", walk] };
      }));

      // Cross-section of the drawn spacer scheme over two mandrel periods.
      // Rows from the top: the printed mandrel, then each spacer step (the previous stage dashed, as it is pulled),
      // then the final lines with the walk-free positions dashed over them when an error is set.
      var f = drawn.flow, P = drawn.nominal.pitch, x1 = 2 * P, steps = drawn.nominal.spacers.length, nst = steps + 2, polys = [];
      var stages = f.stages || [];
      xsPanel.yTicks = (steps === 1 ? ["mandrel", "spacers"] : ["mandrel", "spacer 1", "spacer 2"]).concat(["lines"])
        .map(function (name, j) { return [nst - j, name]; });
      var stageColor = function (j) { return j === 0 ? 4 : j === steps ? 3 : 2; };
      if (stages[0]) polys = polys.concat(rects(stages[0], x1, nst, 0.3, 4, 0.45));
      for (var s = 1; s <= steps; s++) {
        if (stages[s - 1]) polys = polys.concat(rects(stages[s - 1], x1, nst - s, 0.3, stageColor(s - 1), 0, true));
        if (stages[s]) polys = polys.concat(rects(stages[s], x1, nst - s, 0.3, stageColor(s), 0.45));
      }
      if (f.ok) {
        polys = polys.concat(rects(f.stages[steps], x1, 1, 0.3, 3, 0.75));
        if (drawn.ideal.ok && (dw.get() || dt.get() || (steps === 2 && dt2.get()))) {
          polys = polys.concat(rects(drawn.ideal.stages[steps], x1, 1, 0.38, 1, 0, true));
        }
      }
      var centres = [];
      if (f.ok) for (var kk = -1; kk <= 2; kk++) f.lines.forEach(function (l) { centres.push((l[0] + l[1]) / 2 + kk * P); });
      centres.sort(function (a, b) { return a - b; });
      state.marks = [];
      for (i = 1; i < centres.length; i++) {
        if (centres[i - 1] >= 0 && centres[i] <= x1) state.marks.push({ x: (centres[i - 1] + centres[i]) / 2, text: kit.fixed(centres[i] - centres[i - 1], 1) });
      }
      var xs = [];
      for (i = 0; i <= 400; i++) xs.push((x1 * i) / 400);
      state.xs = xs;
      xsPlot.set({
        x: xs, xmin: 0, xmax: x1,
        panels: [{ min: 0, max: nst + 1, polygons: polys, series: [] }]
      });
      var nom = drawn.nominal;
      var recipeText = "mandrel pitch " + kit.nm(P, 0) + ", mandrel CD " + kit.nm(nom.cd + dw.get(), 1) + ", spacer " + kit.nm(nom.spacers[0] + dt.get(), 1) +
        (id === "saqp" ? " then " + kit.nm(nom.spacers[1] + dt2.get(), 1) : "");
      var problem = null;
      if (f.ok) {
        var pmin = Math.min.apply(null, f.pitches), pmax = Math.max.apply(null, f.pitches);
        var cmin = Math.min.apply(null, f.cds), cmax = Math.max.apply(null, f.cds);
        var smin = Math.min.apply(null, f.spaces), smax = Math.max.apply(null, f.spaces);
        out.set.walk(kit.nm(f.walk, 1), id.toUpperCase() + ": pitches " + (f.walk > 1e-9 ? kit.fixed(pmin, 1) + "–" + kit.nm(pmax, 1) : kit.nm(pmin, 1)));
        out.set.lines("CD " + (f.cdRange > 1e-9 ? kit.fixed(cmin, 1) + "–" + kit.nm(cmax, 1) : kit.nm(cmin, 1)),
          "spaces " + (smax - smin > 1e-9 ? kit.fixed(smin, 1) + "–" + kit.nm(smax, 1) : kit.nm(smin, 1)));
        xsPlot.label("Cross-section of " + id.toUpperCase() + " over two mandrel periods, " + recipeText + ": " + f.lines.length + " final lines per period, pitches " +
          f.pitches.map(function (v) { return kit.fixed(v, 1); }).join(", ") + " nm, pitch walk " + kit.nm(f.walk, 1) + ".");
        xsData.rows(f.lines.map(function (l, j) {
          return { cells: [String(j + 1), kit.fixed(l[0], 1), kit.fixed(l[1], 1), kit.fixed(f.cds[j], 1), kit.fixed(f.spaces[j], 1), kit.fixed(f.pitches[j], 1)] };
        }));
      } else {
        problem = failText(f, id);
        out.set.walk("—", id.toUpperCase() + ": no final lines");
        out.set.lines("—", "the flow fails");
        xsPlot.label("Cross-section of " + id.toUpperCase() + ", " + recipeText + ": " + problem);
        xsData.rows([]);
      }
      if (!win) problem = (problem ? problem + " " : "") + "No scheme here reaches " + kit.nm(T, 0) + " on " + toolName + " at k₁ " + kit.fixed(p.k1, 2) +
        ": even LE⁴ and SAQP stop at " + kit.nm(rows[3].minPitch, 1) + ".";
      msg.show(problem);
      speak.say(kit.nm(T, 0) + " on " + toolName + ": one exposure needs k₁ " + kit.fixed(le.k1, 2) + "; fewest masks: " +
        (win ? win.short + ", " + win.masks : "none") + ". " + id.toUpperCase() + " pitch walk " + (f.ok ? kit.nm(f.walk, 1) : "none, " + why(f)) + ".");
    };
    update();
    return kit.watch([k1Plot, xsPlot], update);
  }

  return { name: "multipatterning", physics: physics, meta: meta, init: init };
});
