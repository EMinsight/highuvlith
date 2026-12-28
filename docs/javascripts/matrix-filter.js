/* matrix-filter.js — grade filter of docs/capability-matrix.md; runs only where table.huv-grid exists (page_kit.py).
 * Before the heading of the first table: div.huv-matrix-filter[role=group] > span.huv-matrix-filter__label + button
 * .huv-matrix-filter__all + 4 × button.huv-matrix-filter__chip.huv-chip.huv-chip--<grade>[aria-pressed][data-huv-grade],
 * each with a span.huv-matrix-filter__count, + span[role=status], which says how many rows a press left.
 * Pressed chips = OR filter (other rows hidden), "All" is pressed when none is; an all-hidden table, its wrapper and
 * h2 get data-huv-empty="true"; ?grade=a,b read on load, written with replaceState; Material's absolute same-page
 * links follow the new query (else a permalink click reloads the old filter).
 * Exports: GRADES, install(win), activate(doc, win), parseGrades(search), formatQuery(search, grades).
 */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else { root.HUVMatrixFilter = api; api.install(root); }
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var GRADES = [["implemented", "✅", "Implemented"], ["simplified", "🔶", "Simplified"], ["theoretical", "🧪", "Theoretical"], ["planned", "🗺️", "Planned"]];
  var G = "data-huv-grade";

  function list(nodes) { return Array.prototype.slice.call(nodes); }

  function parseGrades(search) {
    var m = /[?&]grade=([^&#]*)/.exec(search || "");
    return m ? decodeURIComponent(m[1]).split(",").filter(function (g) { return GRADES.some(function (x) { return x[0] === g; }); }) : [];
  }

  function formatQuery(search, grades) {
    var keep = (search || "").replace(/^\?/, "").split("&").filter(function (p) { return p && p.indexOf("grade=") !== 0; });
    if (grades.length) keep.push("grade=" + grades.join(","));
    return keep.length ? "?" + keep.join("&") : "";
  }

  function activate(doc, win) {
    var tables = list(doc.querySelectorAll("table.huv-grid"));
    if (!tables.length || doc.querySelector(".huv-matrix-filter")) return false;
    var rows = list(doc.querySelectorAll("table.huv-grid tr[" + G + "]"));
    function make(parent, tag, cls, text) {
      var n = doc.createElement(tag);
      n.className = cls;
      if (text) n.textContent = text;
      if (tag === "button") n.type = "button";
      return parent.appendChild(n);
    }
    function wrapper(table) { return table.closest(".md-typeset__scrollwrap") || table; }
    function heading(table) {
      var n = wrapper(table);
      while (n && n.tagName !== "H2") n = n.previousElementSibling;
      return n;
    }
    var bar = doc.createElement("div");
    bar.className = "huv-matrix-filter";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Filter by grade");
    make(bar, "span", "huv-matrix-filter__label", "Show").setAttribute("aria-hidden", "true");
    var all = make(bar, "button", "huv-matrix-filter__all", "All ");
    make(all, "span", "huv-matrix-filter__count", String(rows.length));
    var chips = GRADES.map(function (g) {
      var b = make(bar, "button", "huv-matrix-filter__chip huv-chip huv-chip--" + g[0]);
      b.setAttribute("aria-pressed", "false");
      b.setAttribute(G, g[0]);
      make(b, "span", "huv-chip__glyph", g[1]).setAttribute("aria-hidden", "true");
      b.appendChild(doc.createTextNode(g[2] + " "));
      make(b, "span", "huv-matrix-filter__count", String(rows.filter(function (r) { return r.getAttribute(G) === g[0]; }).length));
      return b;
    });
    var status = make(bar, "span", "huv-sr-only");
    status.setAttribute("role", "status");
    var first = heading(tables[0]) || wrapper(tables[0]);
    first.parentNode.insertBefore(bar, first);

    function apply(active, write) {
      chips.forEach(function (c) { c.setAttribute("aria-pressed", active.indexOf(c.getAttribute(G)) >= 0 ? "true" : "false"); });
      all.setAttribute("aria-pressed", active.length ? "false" : "true");
      rows.forEach(function (r) { r.hidden = active.length > 0 && active.indexOf(r.getAttribute(G)) < 0; });
      tables.forEach(function (t) {
        var empty = list(t.querySelectorAll("tr[" + G + "]")).every(function (r) { return r.hidden; });
        [t, wrapper(t), heading(t)].forEach(function (n) { if (n) { if (empty) n.setAttribute("data-huv-empty", "true"); else n.removeAttribute("data-huv-empty"); } });
      });
      var loc = win && win.location;
      if (!write || !loc) return;
      status.textContent = rows.filter(function (r) { return !r.hidden; }).length + " of " + rows.length + " rows shown";
      win.history.replaceState(null, "", loc.pathname + formatQuery(loc.search, active) + (loc.hash || ""));
      var here = (loc.origin || "") + loc.pathname;
      list(doc.querySelectorAll('a[href*="#"]')).forEach(function (a) {
        var h = a.getAttribute("href"), i = h.indexOf("#");
        if (h.slice(0, i).replace(/\?.*$/, "") === here) a.setAttribute("href", here + loc.search + h.slice(i));
      });
    }

    bar.addEventListener("click", function (e) {
      var chip = e.target.closest("button");
      if (!chip || !bar.contains(chip)) return;
      var g = chip.getAttribute(G);
      var active = g ? chips.filter(function (c) { return c.getAttribute("aria-pressed") === "true"; }).map(function (c) { return c.getAttribute(G); }) : [];
      if (g) active.indexOf(g) >= 0 ? active.splice(active.indexOf(g), 1) : active.push(g);
      apply(active, true);
    });
    apply(parseGrades(win && win.location ? win.location.search : ""), false);
    return true;
  }

  function install(win) {
    var run = function () { activate(win.document, win); };
    if (win.document$) win.document$.subscribe(run); else run();
  }

  return { GRADES: GRADES, install: install, activate: activate, parseGrades: parseGrades, formatQuery: formatQuery };
});
