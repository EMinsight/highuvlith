/* explore/tools.js — Tool data explorer (owner: e10). A data chart of docs/figures/history/litho_tools.csv, not a
 * model: no physics, no engine, no grade. It is not the Rust engine and computes nothing the history pages do not
 * (λ/NA and k₁ = R·NA/λ, the indicator the tool-data page derives and qualifies).
 * Exports: name, physics (the pure data functions, named so by the kit's module convention; no physics inside):
 *   parseCSV(text) -> { header, rows }, toTools(table) -> { tools, columns, missing }, classOf(tool) -> class id,
 *   value(tool, q), quantities(columns), filter(tools, f), sort(tools, key, dir), format(q, v), slug(text),
 *   dataUrl(doc), CLASSES, QUANTITIES, COLUMNS; meta { title, needs, scenarios }; init(root, link, kit).
 * Data: fetched once per visit from <site root>/assets/data/litho_tools.csv (published by docs/hooks/data_assets.py
 *   from the one source file; no committed copy). The header is read, not assumed: a missing column disables the
 *   quantities that need it, and a missing required column stops the explorer with a message.
 * Deep link: ?calc=tools&y=res|na|lambda|lna|k1&wl=<class ids, comma-separated>|none&maker=<vendor slugs>|none
 *   &sort=<column key, "-" prefix for descending>  (class ids: g i krf arf f2 arfi euv unknown).
 * Pins (tests/explore-tools.test.mjs): 86 rows; NSR-1505G 1981 k₁ "0.83"; NXT:1980Di 2015 k₁ "0.27";
 *   NXE:3400B λ/NA "41"; every λ, NA, R and k₁ string equals the page's generated table (written by Python).
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var DATA_PATH = "assets/data/litho_tools.csv";
  var REQUIRED = ["year", "vendor", "model"];
  var COLUMNS = ["year", "vendor", "model", "wavelength_nm", "na", "resolution_nm", "optics", "year_note"];

  /* Wavelength classes: colour slot (tokens.SERIES) and marker shape, both by class, each shape used once. ArF
     immersion (square) and EUV (diamond) keep the shapes the static history charts give their optics classes. */
  var CLASSES = [
    { id: "g", label: "g-line 436 nm", slot: 7, marker: "circle" },
    { id: "i", label: "i-line 365 nm", slot: 1, marker: "triangle-down" },
    { id: "krf", label: "DUV 248–250 nm", slot: 6, marker: "triangle" },
    { id: "arf", label: "ArF dry 193 nm", slot: 2, marker: "hexagon" },
    { id: "f2", label: "157 nm prototype", slot: 5, marker: "star" },
    { id: "arfi", label: "ArF immersion 193 nm", slot: 8, marker: "square" },
    { id: "euv", label: "EUV 13.5 nm", slot: 3, marker: "diamond" },
    { id: "unknown", label: "λ not stated", slot: 4, marker: "plus" }
  ];

  /* y quantities: what each needs from the CSV, its axis and its words. */
  var QUANTITIES = [
    { id: "res", label: "Vendor-stated resolution R (nm)", axis: "R, vendor-stated (nm, log)", short: "R", unit: " nm", log: true, needs: ["resolution_nm"], best: "min", bestWord: "finest stated R" },
    { id: "na", label: "Numerical aperture NA", axis: "NA", short: "NA", unit: "", log: false, needs: ["na"], best: "max", bestWord: "highest NA" },
    { id: "lambda", label: "Wavelength λ (nm)", axis: "λ (nm, log)", short: "λ", unit: " nm", log: true, needs: ["wavelength_nm"], best: "min", bestWord: "shortest λ" },
    { id: "lna", label: "λ/NA (nm)", axis: "λ/NA (nm, log)", short: "λ/NA", unit: " nm", log: true, needs: ["wavelength_nm", "na"], best: "min", bestWord: "smallest λ/NA" },
    { id: "k1", label: "Implied k₁ = R·NA/λ (indicator)", axis: "k₁ = R·NA/λ", short: "k₁", unit: "", log: false, needs: ["resolution_nm", "na", "wavelength_nm"], best: "min", bestWord: "lowest k₁" }
  ];
  var SORTS = [["model", "Model"], ["year", "Year"], ["lambda", "λ (nm)"], ["na", "NA"], ["res", "R (nm)"], ["lna", "λ/NA (nm)"], ["k1", "k₁"], ["vendor", "Maker"]];

  function byId(list, id) { for (var i = 0; i < list.length; i++) if (list[i].id === id) return list[i]; return null; }

  /* ---- pure data functions */

  /* RFC 4180: quoted fields with commas, doubled quotes and newlines; CRLF; a leading BOM. */
  function parseCSV(text) {
    var s = String(text || "").replace(/^\uFEFF/, "");
    var rows = [], row = [], field = "", quoted = false, i = 0, c;
    while (i < s.length) {
      c = s.charAt(i);
      if (quoted) {
        if (c === '"' && s.charAt(i + 1) === '"') { field += '"'; i += 2; continue; }
        if (c === '"') quoted = false; else field += c;
      } else if (c === '"') quoted = true;
      else if (c === ",") { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && s.charAt(i + 1) === "\n") i++;
        row.push(field); field = "";
        if (row.length > 1 || row[0] !== "") rows.push(row);
        row = [];
      } else field += c;
      i++;
    }
    if (field !== "" || row.length) { row.push(field); if (row.length > 1 || row[0] !== "") rows.push(row); }
    return { header: (rows.shift() || []).map(function (h) { return h.trim(); }), rows: rows };
  }

  function num(v) {
    if (v === undefined || String(v).trim() === "") return null;
    var x = Number(v);
    return isFinite(x) ? x : null;
  }

  function classOf(t) {
    if (t.optics === "immersion") return "arfi";
    if (t.optics === "euv") return "euv";
    var l = t.wavelength_nm;
    if (l === null) return "unknown";
    if (l === 436) return "g";
    if (l === 365) return "i";
    if (l >= 245 && l <= 255) return "krf";
    if (l === 193) return "arf";
    if (l === 157) return "f2";
    if (l === 13.5) return "euv";
    return "unknown";
  }

  function slug(text) { return String(text).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, ""); }

  /* Rows -> tools sorted by (year, model), the order of the page's table. Unparseable years are dropped. */
  function toTools(table) {
    var idx = {};
    table.header.forEach(function (h, i) { idx[h] = i; });
    var missing = REQUIRED.filter(function (c) { return idx[c] === undefined; });
    var columns = COLUMNS.filter(function (c) { return idx[c] !== undefined; });
    if (missing.length) return { tools: [], columns: columns, missing: missing };
    function cell(r, c) { return idx[c] === undefined ? "" : (r[idx[c]] || "").trim(); }
    var tools = [];
    table.rows.forEach(function (r) {
      var year = num(cell(r, "year"));
      if (year === null) return;
      var t = {
        year: year, vendor: cell(r, "vendor"), model: cell(r, "model"),
        wavelength_nm: num(cell(r, "wavelength_nm")), na: num(cell(r, "na")), resolution_nm: num(cell(r, "resolution_nm")),
        optics: cell(r, "optics"), year_note: cell(r, "year_note")
      };
      t.cls = classOf(t);
      t.maker = slug(t.vendor);
      tools.push(t);
    });
    tools.sort(function (a, b) { return a.year - b.year || (a.model < b.model ? -1 : a.model > b.model ? 1 : 0); });
    return { tools: tools, columns: columns, missing: [] };
  }

  /* k₁ in the order history_data.py computes it (R × NA / λ), so the doubles round alike. */
  function value(t, q) {
    var l = t.wavelength_nm, na = t.na, r = t.resolution_nm;
    switch (q) {
      case "year": return t.year;
      case "res": return r;
      case "na": return na;
      case "lambda": return l;
      case "lna": return l !== null && na ? l / na : null;
      case "k1": return l && na !== null && r !== null ? r * na / l : null;
      case "model": return t.model;
      case "vendor": return t.vendor;
    }
    return null;
  }

  function quantities(columns) {
    return QUANTITIES.filter(function (q) { return q.needs.every(function (c) { return columns.indexOf(c) >= 0; }); });
  }

  /* f = { classes: { id: true }, makers: { slug: true } }: a tool shows when its class and its maker are on. */
  function filter(tools, f) {
    return tools.filter(function (t) { return f.classes[t.cls] && f.makers[t.maker]; });
  }

  /* Blank values sort last in both directions; ties keep (year, model) order. */
  function sort(tools, key, dir) {
    var sign = dir === "desc" ? -1 : 1;
    return tools.map(function (t, i) { return { t: t, i: i, v: value(t, key) }; }).sort(function (a, b) {
      if (a.v === null || b.v === null) return a.v === null ? (b.v === null ? a.i - b.i : 1) : -1;
      var c = typeof a.v === "string" ? (a.v.toLowerCase() < b.v.toLowerCase() ? -1 : a.v.toLowerCase() > b.v.toLowerCase() ? 1 : 0) : a.v - b.v;
      return c ? sign * c : a.i - b.i;
    }).map(function (o) { return o.t; });
  }

  /* The page table's formats (history_data.render_table): λ 13.5 or whole nm, NA to 3 significant digits, R whole
     nm, k₁ two decimals; λ/NA whole nm. Blank -> "–". */
  function format(q, v) {
    if (v === null || v === undefined || (typeof v === "number" && !isFinite(v))) return "–";
    if (typeof v === "string") return v;
    switch (q) {
      case "lambda": return v === Math.round(v) ? v.toFixed(0) : String(+v.toFixed(1));
      case "na": return String(+v.toPrecision(3));
      case "res": case "lna": return v.toFixed(0);
      case "k1": return v.toFixed(2);
      case "year": return String(v);
    }
    return String(v);
  }

  /* The CSV's URL when kit.siteRoot() has none: the directory above javascripts/explore-loader.js, else Material's
     #__config base (relative to the page). */
  function dataUrl(doc) {
    var s = doc && doc.querySelector ? doc.querySelector('script[src*="explore-loader.js"]') : null;
    var src = s ? s.src || s.getAttribute("src") : "";
    if (src) return src.replace(/javascripts\/explore-loader\.js(\?.*)?$/, "") + DATA_PATH;
    var cfg = doc && doc.getElementById ? doc.getElementById("__config") : null;
    try {
      var base = cfg ? JSON.parse(cfg.textContent).base : null;
      if (typeof base === "string") return base.replace(/\/?$/, "/") + DATA_PATH;
    } catch (e) { /* no config */ }
    return null;
  }

  var physics = {
    parseCSV: parseCSV, toTools: toTools, classOf: classOf, value: value, quantities: quantities, filter: filter,
    sort: sort, format: format, slug: slug, dataUrl: dataUrl, CLASSES: CLASSES, QUANTITIES: QUANTITIES, COLUMNS: COLUMNS
  };

  /* Scenario notes: every number is read back from the data in tests/explore-tools.test.mjs. */
  var meta = {
    title: "Tool data explorer",
    needs: ["plots"],
    scenarios: [
      { id: "k1", label: "k₁ over time", params: { y: "k1" },
        note: "Implied k₁ = R·NA/λ falls from 0.77–0.85 for the 1980s tools that state all three values to 0.27 for ArF immersion (and the 2020 dry NXT:1470). Vendors define R differently, so read it as a trend, not a measurement." },
      { id: "immersion", label: "Water lifts NA", params: { y: "na", wl: "arf,arfi" },
        note: "Dry ArF tools top out at NA 0.93; water immersion takes NA past 1 (1.07 in 2005) and to 1.35 from 2007 on." },
      { id: "euv", label: "EUV takes over", params: { y: "res", wl: "arfi,euv" },
        note: "Immersion tools state 38 nm from 2008 to 2023. EUV starts below that, at 27 nm (NXE:3100, 2010), and reaches 8 nm at NA 0.55 in 2023." },
      { id: "oldlines", label: "Old lines live on", params: { y: "res", wl: "i,krf" },
        note: "i-line and KrF models keep arriving decades after those wavelengths were new: since 2010 the data has i-line tools from 2016, 2023 and 2025 (350–400 nm) and KrF tools from 2012 and 2021 (90–110 nm)." }
    ]
  };

  var cache = {}; // url -> promise of the CSV text (one fetch per visit; a failure is forgotten)

  function load(win, url) {
    if (!cache[url]) {
      cache[url] = win.fetch(url).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.text();
      });
      cache[url].catch(function () { delete cache[url]; });
    }
    return cache[url];
  }

  function init(root, link, kit) {
    var doc = root.ownerDocument;
    var win = (doc && doc.defaultView) || (typeof window !== "undefined" ? window : null);
    var box = kit.card(root, "Tool data explorer");
    var el = kit.el;
    var update;
    var run = kit.updater(function () { update(); });
    /* Every control here is discrete (buttons, a select), so an edit updates at once instead of waiting for an
       animation frame: the click a key press makes must not depend on the next frame. (Headless Chrome driven over
       CDP produces no frame after a key press that types a character, Enter and Space included, until something
       forces one; with the kit's touch() the table, the tiles and aria-sort waited for that frame.) Resize and the
       first draw stay on run.schedule. */
    function now() { update(); if (run.write) run.write(); }
    var live = true;
    var data = null; // { tools, columns, makers: [{ id, label, count }] }
    var shown = []; // the filtered tools, sorted for the table
    var classOn = {}, makerOn = {}, pendingMakers = null;
    var sortKey = "year", sortDir = "asc";
    CLASSES.forEach(function (c) { classOn[c.id] = true; });

    var yField = kit.selectField({ label: "Plot against year", options: QUANTITIES.map(function (q) { return [q.id, q.label]; }), value: "res", onChange: now });
    var out = kit.tiles([["count", "Tools shown"], ["span", "Years"], ["extreme", "Extreme shown"]]);
    var msg = kit.message();
    var speak = kit.announcer();

    function toggle(label, pressed, keyItem, onClick) {
      var children = [];
      if (keyItem) children.push(el("span", { className: "huv-legend__key huv-legend__key--" + keyItem.marker, style: "--huv-key-color: var(--huv-series-" + keyItem.slot + ")" }));
      children.push(el("span", { text: label }));
      var b = el("button", { type: "button", className: "huv-legend__toggle", "aria-pressed": pressed ? "true" : "false" }, children);
      b.addEventListener("click", onClick);
      return b;
    }
    function setPressed(b, on) { b.setAttribute("aria-pressed", on ? "true" : "false"); }
    function allNone(onAll, onNone) { // named by their group's legend (fieldset)
      var a = el("button", { type: "button", className: "huv-btn", text: "Show all" });
      var n = el("button", { type: "button", className: "huv-btn", text: "Hide all" });
      a.addEventListener("click", onAll);
      n.addEventListener("click", onNone);
      return el("div", { className: "huv-toolbar" }, [a, n]); // toolbar class: hidden in print, like the kit toolbar
    }

    var classButtons = {};
    var classList = el("ul", { className: "huv-legend" }, CLASSES.map(function (c) {
      classButtons[c.id] = toggle(c.label, true, c, function () { classOn[c.id] = !classOn[c.id]; setPressed(classButtons[c.id], classOn[c.id]); now(); });
      return el("li", null, [classButtons[c.id]]);
    }));
    function setClasses(on) { CLASSES.forEach(function (c) { classOn[c.id] = on(c.id); setPressed(classButtons[c.id], classOn[c.id]); }); }
    var classGroup = kit.group("Wavelength class (colour and shape)", [el("div", null, [classList, allNone(function () { setClasses(function () { return true; }); now(); },
      function () { setClasses(function () { return false; }); now(); })])]);

    var makerButtons = {};
    var makerList = el("ul", { className: "huv-legend" });
    function setMakers(on) {
      if (!data) return;
      data.makers.forEach(function (m) { makerOn[m.id] = on(m.id); setPressed(makerButtons[m.id], makerOn[m.id]); });
    }
    var makerGroup = kit.group("Maker", [el("div", null, [makerList, allNone(function () { setMakers(function () { return true; }); now(); },
      function () { setMakers(function () { return false; }); now(); })])]);

    // The plot reads its panel options at every draw, so the y quantity switches the axis by editing this object.
    var axis = { yLabel: QUANTITIES[0].axis, logY: true };
    var plot = kit.linePlot({
      root: root, label: "Loading the tool data…", xLabel: "year", panels: [axis],
      probeLabel: "Read the tools one by one, in year order",
      readoutPoint: function (pt) { return readout(pt.tool); }
    });
    var caveat = el("p", { className: "huv-field__hint", text: "A data chart, not a model. Each year is the first year of that tool model (introduced, first shipped or announced; the readout says which), not of volume production. R is the resolution the vendor states, defined differently by each vendor, not a measured half-pitch; k₁ = R·NA/λ inherits that and is an indicator of the trend. Blank cells are not plotted." });

    // The sortable table (the plot's data-table alternative): real header buttons and aria-sort.
    var caption = el("caption", { className: "huv-sr-only", text: "Tools shown in the plot" });
    var headRow = el("tr");
    var sortButtons = {}, sortMarks = {};
    SORTS.forEach(function (s) {
      sortMarks[s[0]] = el("span", { "aria-hidden": "true", text: "" });
      var b = el("button", { type: "button" }, [el("span", { text: s[1] }), sortMarks[s[0]]]);
      b.addEventListener("click", function () {
        if (sortKey === s[0]) sortDir = sortDir === "asc" ? "desc" : "asc";
        else { sortKey = s[0]; sortDir = "asc"; }
        now();
      });
      sortButtons[s[0]] = b;
      headRow.appendChild(el("th", { scope: "col" }, [b]));
    });
    var tbody = el("tbody");
    var tableNode = el("table", { className: "huv-calc__table" }, [caption, el("thead", null, [headRow]), tbody]);
    var summary = el("summary", { text: "Show the tools as a sortable table" });
    var details = el("details", { className: "huv-calc__data" }, [summary, el("div", { className: "huv-calc__tablewrap" }, [tableNode])]);

    // The class toggles are the plot's key (colour and shape), so they sit right above it; y and makers are controls.
    var controls = kit.controls("Tool data inputs", [kit.group("Plot", [yField]), makerGroup]);
    kit.layout(box, {
      readouts: [out, msg, speak],
      main: [classGroup, plot, kit.hint("Hover or touch a point to read that tool; with the keyboard, Tab to the plot and use the arrow keys to step through the tools in year order (Escape hides the readout)."), caveat],
      side: [controls],
      after: [details]
    });

    function listParser(v) { return String(v); }
    var classField = {
      get: function () {
        var on = CLASSES.filter(function (c) { return classOn[c.id]; }).map(function (c) { return c.id; });
        return on.length === CLASSES.length ? "all" : on.length ? on.join(",") : "none";
      },
      set: function (v) {
        // Unknown ids are ignored; a list with no known id (a mistyped link) shows everything rather than nothing.
        var want = String(v).split(",").filter(function (id) { return byId(CLASSES, id); });
        var all = v === "all" || (v !== "none" && !want.length);
        setClasses(function (id) { return all || want.indexOf(id) >= 0; });
      }
    };
    var makerField = {
      get: function () {
        if (!data) return pendingMakers || "all";
        var on = data.makers.filter(function (m) { return makerOn[m.id]; }).map(function (m) { return m.id; });
        return on.length === data.makers.length ? "all" : on.length ? on.join(",") : "none";
      },
      set: function (v) {
        pendingMakers = String(v);
        if (data) applyMakers();
      }
    };
    function applyMakers() {
      var v = pendingMakers || "all";
      var want = v.split(",").filter(function (id) { return data.makers.some(function (m) { return m.id === id; }); });
      var all = v === "all" || (v !== "none" && !want.length); // as for the classes: a mistyped link shows every maker
      setMakers(function (id) { return all || want.indexOf(id) >= 0; });
      pendingMakers = null;
    }
    var sortField = {
      get: function () { return (sortDir === "desc" ? "-" : "") + sortKey; },
      set: function (v) {
        var d = String(v).charAt(0) === "-", k = String(v).replace(/^-/, "");
        if (SORTS.some(function (s) { return s[0] === k; })) { sortKey = k; sortDir = d ? "desc" : "asc"; }
      }
    };

    run.write = kit.linkFields("tools", link, {
      fields: [
        ["y", yField, function () { return "res"; }, listParser],
        ["wl", classField, function () { return "all"; }, listParser],
        ["maker", makerField, function () { return "all"; }, listParser],
        ["sort", sortField, function () { return "year"; }, listParser]
      ]
    });

    function readout(t) {
      var q = byId(QUANTITIES, yField.get()) || QUANTITIES[0];
      var c = byId(CLASSES, t.cls);
      var rows = [[c.slot, false, c.label, "class"]];
      [q.id].concat(["res", "na", "lambda", "k1"].filter(function (id) { return id !== q.id; })).forEach(function (id) {
        var qq = byId(QUANTITIES, id);
        var v = value(t, id);
        if (v !== null && qq) rows.push([c.slot, false, format(id, v) + qq.unit, qq.short]);
      });
      return { title: t.model + ", " + t.vendor + ", " + t.year + (t.year_note ? " — " + t.year_note : ""), rows: rows };
    }

    function yRange(q) {
      var vals = data.tools.map(function (t) { return value(t, q.id); }).filter(function (v) { return v !== null && (!q.log || v > 0); });
      if (!vals.length) return { min: q.log ? 1 : 0, max: q.log ? 10 : 1 };
      var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
      return q.log ? { min: lo / 1.6, max: hi * 1.6 } : { min: 0, max: hi * 1.1 };
    }

    function fill() {
      tbody.textContent = "";
      shown.forEach(function (t) {
        var cells = [["model", t.model], ["year", t.year], ["lambda", value(t, "lambda")], ["na", value(t, "na")],
          ["res", value(t, "res")], ["lna", value(t, "lna")], ["k1", value(t, "k1")], ["vendor", t.vendor]];
        tbody.appendChild(el("tr", null, cells.map(function (c, i) {
          return el(i === 0 ? "th" : "td", i === 0 ? { scope: "row", text: c[1] } : { text: format(c[0], c[1]) });
        })));
      });
      SORTS.forEach(function (s) {
        var th = sortButtons[s[0]].parentNode, on = s[0] === sortKey;
        if (on) th.setAttribute("aria-sort", sortDir === "asc" ? "ascending" : "descending"); else th.removeAttribute("aria-sort");
        sortMarks[s[0]].textContent = on ? (sortDir === "asc" ? " ▲" : " ▼") : "";
      });
      caption.textContent = "The " + shown.length + " tools shown, sorted by " + byId(SORTS.map(function (s) { return { id: s[0], label: s[1] }; }), sortKey).label + (sortDir === "asc" ? ", ascending" : ", descending") + ". Activate a column header to sort by it.";
      summary.textContent = "Show the " + shown.length + " tools as a sortable table";
    }

    update = function () {
      if (!live || !data) return;
      var q = byId(quantities(data.columns), yField.get()) || quantities(data.columns)[0];
      if (!q) { msg.show("The tool data has none of the columns this explorer plots."); return; }
      if (q.id !== yField.get()) yField.set(q.id);
      var picked = filter(data.tools, { classes: classOn, makers: makerOn });
      shown = sort(picked, sortKey, sortDir);
      var plotted = picked.filter(function (t) { var v = value(t, q.id); return v !== null && (!q.log || v > 0); });
      var total = data.tools.length;

      var years = picked.map(function (t) { return t.year; });
      out.set.count(picked.length + " of " + total, plotted.length + " plotted (" + (picked.length - plotted.length) + " without " + q.short + ")");
      out.set.span(years.length ? Math.min.apply(null, years) + "–" + Math.max.apply(null, years) : "—", "first year of each model");
      var best = null;
      plotted.forEach(function (t) {
        var v = value(t, q.id);
        if (!best || (q.best === "min" ? v < best.v : v > best.v)) best = { t: t, v: v };
      });
      var bestN = best ? plotted.filter(function (t) { return format(q.id, value(t, q.id)) === format(q.id, best.v); }).length : 0;
      out.set.extreme(best ? format(q.id, best.v) + q.unit : "—", best ? q.bestWord + ": " + best.t.model + ", " + best.t.year + (bestN > 1 ? " (first of " + bestN + ")" : "") : "nothing plotted");
      msg.show(picked.length ? null : "No tool matches these filters. Use Show all to bring every tool back.");

      var r = yRange(q);
      axis.yLabel = q.axis;
      axis.logY = q.log;
      var x0 = Math.min.apply(null, data.tools.map(function (t) { return t.year; })), x1 = Math.max.apply(null, data.tools.map(function (t) { return t.year; }));
      plot.set({
        xmin: 5 * Math.floor((x0 - 1) / 5), xmax: 5 * Math.ceil((x1 + 1) / 5),
        panels: [{
          min: r.min, max: r.max,
          scatter: CLASSES.filter(function (c) { return classOn[c.id]; }).map(function (c) {
            return { key: c.id, label: c.label, color: c.slot, marker: c.marker, labels: false,
              points: plotted.filter(function (t) { return t.cls === c.id; }).map(function (t) { return { x: t.year, y: value(t, q.id), label: t.model, tool: t }; }) };
          })
        }]
      });
      var desc = q.label.replace(/ \(.*\)$/, "") + " against year for " + plotted.length + " of " + total + " tools";
      if (best) {
        var worst = null;
        plotted.forEach(function (t) { var v = value(t, q.id); if (!worst || (q.best === "min" ? v > worst.v : v < worst.v)) worst = { t: t, v: v }; });
        desc += ", from " + format(q.id, worst.v) + q.unit + " (" + worst.t.model + ", " + worst.t.year + ") to " + format(q.id, best.v) + q.unit + " (" + best.t.model + ", " + best.t.year + ")";
      }
      plot.label(desc + ". Colour and marker shape show the wavelength class.");
      speak.say("Showing " + picked.length + " of " + total + " tools; " + plotted.length + " plotted by " + q.short + ".");
      fill();
    };

    function failed(reason) {
      if (!live) return;
      msg.show("The tool data could not be loaded (" + reason + "). The table further down this page holds the same data.");
      plot.node.hidden = true;
      controls.hidden = true;
      classGroup.hidden = true;
      details.hidden = true;
      caveat.hidden = true;
      plot.label("The tool data could not be loaded.");
    }

    var url = kit.siteRoot && kit.siteRoot() ? kit.siteRoot() + DATA_PATH : dataUrl(doc);
    if (!win || typeof win.fetch !== "function") failed("this browser cannot fetch it");
    else if (!url) failed("its address is unknown");
    else {
      load(win, url).then(function (text) {
        if (!live) return;
        var parsed = toTools(parseCSV(text));
        if (parsed.missing.length) { failed("the file has no " + parsed.missing.join(", ") + " column"); return; }
        if (!parsed.tools.length) { failed("the file has no rows"); return; }
        var makers = [];
        parsed.tools.forEach(function (t) {
          var m = byId(makers, t.maker);
          if (m) m.count++; else makers.push({ id: t.maker, label: t.vendor, count: 1 });
        });
        data = { tools: parsed.tools, columns: parsed.columns, makers: makers };
        makers.forEach(function (m) {
          makerOn[m.id] = true;
          makerButtons[m.id] = toggle(m.label + " (" + m.count + ")", true, null, function () { makerOn[m.id] = !makerOn[m.id]; setPressed(makerButtons[m.id], makerOn[m.id]); now(); });
          makerList.appendChild(el("li", null, [makerButtons[m.id]]));
        });
        applyMakers();
        var avail = quantities(data.columns);
        Array.prototype.slice.call(yField.input.querySelectorAll("option")).forEach(function (o) {
          if (!byId(avail, o.value)) o.disabled = true;
        });
        run.schedule();
      }, function (e) { failed(e && e.message ? e.message : "network error"); });
    }

    var stop = kit.watch([plot], function () { run.schedule(); });
    return function () { live = false; stop(); };
  }

  return { name: "tools", physics: physics, meta: meta, init: init };
});
