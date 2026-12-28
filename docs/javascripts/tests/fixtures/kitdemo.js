/* tests/fixtures/kitdemo.js — a fixture explorer in the explorer module format (explore/README.md §1): it exercises every
 * part of the kit (groups, heatmap with contour, bands, polygons, refs, scatter with a toggle legend, data tables,
 * scenarios, deep links) for tests/kit.test.mjs and for browser checks. Not shipped: tests/ is excluded from the
 * site, and its "physics" is an arbitrary pattern, not lithography.
 * Exports: name, physics { field(p, x, y), profile(p, x) }, meta { title, needs, scenarios }, init(root, link, kit).
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  /* Pure functions of plain objects: no DOM. */
  var physics = {
    field: function (p, x, y) { var c = Math.cos(Math.PI * x / p.period); return c * c * Math.exp(-y / p.decay); },
    profile: function (p, x) { return physics.field(p, x, 0); }
  };

  var meta = {
    title: "Kit demo",
    needs: ["plots"],
    scenarios: [
      { id: "fine", label: "Fine period", note: "A shorter period packs more fringes into the same window.", params: { period: 80 } },
      { id: "shallow", label: "Shallow decay", note: "A short decay length confines the pattern to the top.", params: { decay: 40, level: 0.3 } }
    ]
  };

  var TOOLS = [
    { label: "Tool A", year: 1990, res: 500, kind: "dry" }, { label: "Tool B", year: 2000, res: 130, kind: "dry" },
    { label: "Tool C", year: 2008, res: 45, kind: "wet" }, { label: "Tool D", year: 2019, res: 13, kind: "euv" }
  ];

  function init(root, link, kit) {
    var box = kit.card(root, "Kit demo");
    var update;
    var run = kit.updater(function () { update(); });
    var period = kit.rangeField({ label: "Period", unit: "nm", min: 50, max: 400, step: 1, value: 200, onInput: run.touch });
    var decay = kit.rangeField({ label: "Decay length", unit: "nm", min: 20, max: 500, step: 1, value: 150, onInput: run.touch });
    var level = kit.rangeField({ label: "Contour level", min: 0.05, max: 0.95, step: 0.01, value: 0.5, onInput: run.touch, hint: "drawn on the map and the bar" });
    var band = kit.checkField({ label: "Show the band", value: true, onChange: run.touch });
    var out = kit.tiles([["peak", "Peak value"], ["fringes", "Fringes in view"]]);
    var speak = kit.announcer();
    var c1 = 1, c2 = 2, c3 = 3; // series slots: resolved at draw time, so a scheme change recolours the plots
    var state = null;

    var heat = kit.heatmap({
      root: root, label: "Pattern map", xLabel: "x (nm)", yLabel: "depth (nm)", zLabel: "intensity",
      readout: function (ix, iy) {
        return { title: "x " + kit.fixed(state.xs[ix], 0) + " nm, depth " + kit.fixed(state.ys[iy], 0) + " nm", rows: [[null, false, kit.fixed(state.z[iy * state.nx + ix], 3), "intensity"]] };
      }
    });
    var plot = kit.linePlot({
      root: root, label: "Surface profile", xLabel: "x (nm)", panels: [{ yLabel: "intensity", yTicks: [[0, "dark"], [0.5, "half"], [1, "full"]] }],
      legend: [{ key: "profile", label: "profile", color: c1 }, { key: "band", label: "±10 % band", color: c2, style: "square" }],
      readout: function (i) { return { title: "x " + kit.fixed(state.px[i], 0) + " nm", rows: [[c1, false, kit.fixed(state.py[i], 3), "profile", "profile"]] }; }
    });
    var scatter = kit.linePlot({
      root: root, label: "Four made-up tools", xLabel: "year", panels: [{ yLabel: "nm (log)", logY: true }],
      legend: [{ key: "dry", label: "dry", color: c1, style: "dot" }, { key: "wet", label: "wet", color: c2, style: "square" }, { key: "euv", label: "EUV", color: c3, style: "triangle" }],
      readoutPoint: function (pt, g) { return { title: pt.label + " (" + pt.x + ")", rows: [[g.color, false, kit.nm(pt.y), g.label]] }; }
    });
    var heatTable = kit.dataTable("Pattern map, sampled", ["depth \\ x"], "Show the map as a table");
    var lineTable = kit.dataTable("Surface profile", ["x (nm)", "intensity"], "Show the profile as a table");
    var toolTable = kit.dataTable("Four made-up tools", ["Tool", "Year", "Resolution (nm)", "Kind"], "Show the tools as a table");

    kit.layout(box, {
      readouts: [out, speak],
      main: [heat, plot, scatter, kit.hint(kit.HINT)],
      side: [kit.controls("Kit demo inputs", [kit.group("Pattern", [period, decay]), kit.group("Display", [level, band])])],
      after: [heatTable, lineTable, toolTable]
    });

    run.write = kit.linkFields("kitdemo", link, {
      fields: [
        ["period", period, function () { return 200; }],
        ["decay", decay, function () { return 150; }],
        ["level", level, function () { return 0.5; }],
        ["band", band, function () { return true; }, kit.flag]
      ]
    });

    update = function () {
      var p = { period: period.get(), decay: decay.get() };
      var nx = 120, ny = 80, xs = [], ys = [], z = new Array(nx * ny), px = [], py = [];
      for (var ix = 0; ix < nx; ix++) xs.push(-400 + (800 * (ix + 0.5)) / nx);
      for (var iy = 0; iy < ny; iy++) ys.push((500 * (iy + 0.5)) / ny);
      for (iy = 0; iy < ny; iy++) for (ix = 0; ix < nx; ix++) z[iy * nx + ix] = physics.field(p, xs[ix], ys[iy]);
      for (var i = 0; i <= 200; i++) { px.push(-400 + 4 * i); py.push(physics.profile(p, px[i])); }
      state = { nx: nx, xs: xs, ys: ys, z: z, px: px, py: py };
      out.set.peak(kit.fixed(1, 2), "at depth 0");
      out.set.fringes(kit.sig(800 / p.period, 3), "over 800 nm");
      speak.say("Period " + p.period + " nm, " + kit.sig(800 / p.period, 3) + " fringes in view.");
      heat.set({ nx: nx, ny: ny, z: z, xmin: -400, xmax: 400, ymin: 0, ymax: 500, zmin: 0, zmax: 1, contour: level.get(),
        refs: [{ y: p.decay, label: "decay length" }, { x: p.period / 2, label: "p/2", color: 2, dashed: false }],
        bands: [{ ymin: 380, ymax: 440, label: "scan range" }], points: [{ x: 0, y: 40, label: "peak" }] });
      heat.label("Pattern map, period " + p.period + " nm, decay " + p.decay + " nm, contour at " + kit.fixed(level.get(), 2) + ".");
      heat.table(heatTable, { cols: 5, rows: 6, x: function (v) { return kit.fixed(v, 0); }, y: function (v) { return kit.fixed(v, 0); }, z: function (v) { return kit.fixed(v, 2); } });
      plot.set({
        x: px, xmin: -400, xmax: 400,
        panels: [{
          min: 0, max: 1.15,
          series: [{ y: py, color: c1, key: "profile", label: "profile" }],
          bands: band.get() ? [{ key: "band", color: c2, lower: py.map(function (v) { return v * 0.9; }), upper: py.map(function (v) { return Math.min(1.15, v * 1.1); }) }] : [],
          polygons: [{ points: [[-100, 0.2], [100, 0.2], [60, 0.8], [-60, 0.8]], color: c3, label: "window", dashed: true }],
          refs: [{ y: level.get(), label: "contour level" }, { x: p.period / 2, label: "p/2" }]
        }]
      });
      lineTable.rows(px.filter(function (v, k) { return k % 25 === 0; }).map(function (v, k) { return { cells: [kit.fixed(v, 0), kit.fixed(py[k * 25], 3)] }; }));
      toolTable.rows(TOOLS.map(function (t) { return { cells: [t.label, String(t.year), String(t.res), t.kind] }; }));
      scatter.set({
        xmin: 1985, xmax: 2025,
        panels: [{
          min: 5, max: 1000,
          scatter: ["dry", "wet", "euv"].map(function (kind, k) {
            return { key: kind, label: kind, color: [c1, c2, c3][k], marker: ["circle", "square", "triangle"][k], labels: true,
              points: TOOLS.filter(function (t) { return t.kind === kind; }).map(function (t) { return { x: t.year, y: t.res, label: t.label }; }) };
          })
        }]
      });
    };
    update();
    return kit.watch([heat, plot, scatter], update);
  }

  return { name: "kitdemo", physics: physics, meta: meta, init: init };
});
