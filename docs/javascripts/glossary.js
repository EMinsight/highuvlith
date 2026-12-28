/* glossary.js: type-to-filter for docs/reference/glossary.md; runs only where the page's
 * marker div[data-huv-glossary-filter] exists, and again after each Material instant navigation.
 * Builds, in the marker: label + input[type=search] + Clear button + p[role=status] (polite, debounced)
 * + an empty-state paragraph. Each glossary row (tr holding a[id] in its first cell) is matched on its
 * term, expansion and definition (the first two cells; the links cell is ignored); non-matching rows
 * get [hidden]; a letter with no visible row is hidden with its h2, its table, its link in
 * nav.huv-gloss-index (whose " · " separators are removed, so no orphan dot remains) and its line in the
 * table of contents. ?term= is read on load and written with replaceState (not ?q=: Material's search
 * opens its dialog for any ?q= in the URL and then deletes it). No key shortcuts are bound.
 * Without JavaScript the page is the full list.
 * Exports: PARAM, normalize(text), terms(query), matches(text, query), parseQuery(search), samePageFragment,
 * formatQuery(search, q), activate(doc, win), install(win).
 */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else { root.HUVGlossary = api; api.install(root); }
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var SUB = "₀₁₂₃₄₅₆₇₈₉", SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
  var DELAY = 500; /* ms of quiet before the live region speaks */
  var PARAM = "term";

  function list(nodes) { return Array.prototype.slice.call(nodes); }

  /* Lower case, accents dropped (étendue -> etendue), sub/superscript digits as digits (k₁ -> k1),
     typographic dashes as "-", runs of space collapsed. */
  function normalize(text) {
    var s = String(text || "").toLowerCase();
    if (s.normalize) s = s.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    s = s.replace(/[₀-₉⁰¹²³⁴-⁹]/g, function (c) {
      var i = SUB.indexOf(c);
      return String(i >= 0 ? i : SUP.indexOf(c));
    });
    s = s.replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"');  /* the pages set typographic quotes, readers type straight ones */
    return s.replace(/[\u2010-\u2015\u2212]/g, "-").replace(/\s+/g, " ").trim();
  }

  function terms(query) { return normalize(query).split(" ").filter(Boolean); }

  /* Every word of the query must occur somewhere in the text (AND, substring, order-free). */
  function matches(text, query) {
    var hay = normalize(text), words = terms(query);
    return words.every(function (w) { return hay.indexOf(w) >= 0; });
  }

  function parseQuery(search) {
    var m = new RegExp("[?&]" + PARAM + "=([^&#]*)").exec(search || "");
    if (!m) return "";
    try { return decodeURIComponent(m[1].replace(/\+/g, " ")).slice(0, 80); } catch (e) { return ""; }
  }

  function formatQuery(search, q) {
    var keep = (search || "").replace(/^\?/, "").split("&").filter(function (p) { return p && p.indexOf(PARAM + "=") !== 0; });
    q = String(q || "").trim();
    if (q) keep.push(PARAM + "=" + encodeURIComponent(q).replace(/%20/g, "+"));
    return keep.length ? "?" + keep.join("&") : "";
  }

  /* The fragment of a link to this page ("#x", or this page's absolute URL, query included, + "#x"). */
  function samePageFragment(href, win) {
    var i = String(href || "").indexOf("#");
    if (i < 0) return "";
    var path = href.slice(0, i).replace(/^[a-z]+:\/\/[^\/]+/i, "").replace(/\?.*$/, "");
    var here = win && win.location ? win.location.pathname : "";
    if (path && path !== here) return "";
    try { return decodeURIComponent(href.slice(i + 1)); } catch (e) { return ""; }
  }

  function activate(doc, win) {
    var mark = doc.querySelector("[data-huv-glossary-filter]");
    if (!mark || mark.getAttribute("data-huv-ready") === "true") return false;
    var page = mark.closest(".md-typeset") || doc.body;
    var rows = list(page.querySelectorAll("tr")).filter(function (r) {
      var c = r.querySelector("td");
      return c && c.querySelector("a[id]");
    });
    if (!rows.length) return false;
    mark.setAttribute("data-huv-ready", "true");
    page.setAttribute("data-huv-glossary", "");
    /* The letter index separates its links with " · " text for the no-JS and github.com page; with
       JS the separators go (CSS spaces the links), so a hidden letter leaves no orphan dot. */
    list(page.querySelectorAll(".huv-gloss-index")).forEach(function (nav) {
      list(nav.querySelectorAll("p")).concat([nav]).forEach(function (box) {
        list(box.childNodes).forEach(function (n) {
          if (n.nodeType === 3 && /^[\s\u00a0\u00b7]*$/.test(n.textContent)) box.removeChild(n);
        });
      });
      nav.setAttribute("data-huv-js", "");
    });
    var texts = rows.map(function (r) {
      var cells = r.querySelectorAll("td");
      return (cells[0] ? cells[0].textContent : "") + " " + (cells[1] ? cells[1].textContent : "");
    });
    var groups = list(page.querySelectorAll("h2")).map(function (h2) {
      var n = h2.nextElementSibling, wrap = null;
      while (n && n.tagName !== "H2" && !wrap) {
        if (n.tagName === "TABLE" || (n.querySelector && n.querySelector("table"))) wrap = n;
        else n = n.nextElementSibling;
      }
      /* Material's instant navigation rewrites hrefs to absolute URLs: match on the fragment. */
      var at = 'a[href$="#' + h2.id + '"]';
      var links = !h2.id ? [] : list(page.querySelectorAll(".huv-gloss-index " + at)).concat(
        list(doc.querySelectorAll(".md-nav--secondary " + at)).map(function (a) { return a.closest("li"); }));
      return wrap ? { rows: rows.filter(function (r) { return wrap.contains(r); }), parts: [h2, wrap].concat(links) } : null;
    }).filter(Boolean);

    function make(parent, tag, attrs, text) {
      var n = doc.createElement(tag);
      Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
      if (text) n.textContent = text;
      return parent.appendChild(n);
    }
    var box = make(mark, "div", { "class": "huv-gloss", role: "search", "aria-label": "Glossary" });
    make(box, "label", { "for": "huv-gloss-q" }, "Filter the glossary");
    var line = make(box, "div", { "class": "huv-gloss__line" });
    var input = make(line, "input", { id: "huv-gloss-q", type: "search", autocomplete: "off", spellcheck: "false",
      "aria-describedby": "huv-gloss-n", placeholder: "for example NILS, coherence or k1" });
    var clear = make(line, "button", { type: "button", "class": "huv-gloss__clear" }, "Clear");
    var status = make(line, "p", { id: "huv-gloss-n", "class": "huv-gloss__status", role: "status", "aria-live": "polite" });
    var empty = make(box, "p", { "class": "huv-gloss__empty" });
    empty.hidden = true;
    var timer = null;

    function count(q) {
      var shown = rows.filter(function (r) { return !r.hidden; }).length;
      return q ? shown + " of " + rows.length + " terms match" : "All " + rows.length + " terms";
    }

    function apply(q, write, speak) {
      rows.forEach(function (r, i) { r.hidden = !matches(texts[i], q); });
      groups.forEach(function (g) {
        var none = g.rows.every(function (r) { return r.hidden; });
        g.parts.forEach(function (n) { if (n) n.hidden = none; });
      });
      var shown = rows.some(function (r) { return !r.hidden; });
      empty.hidden = shown;
      empty.textContent = shown ? "" : "No glossary term matches \u201c" + q.trim() + "\u201d. Try a shorter word, or the site search at the top of the page.";
      clear.hidden = !q;
      if (win && win.clearTimeout && timer) win.clearTimeout(timer);
      if (speak && win && win.setTimeout) timer = win.setTimeout(function () { status.textContent = count(q); }, DELAY);
      else status.textContent = count(q);
      var loc = win && win.location;
      if (write && loc && win.history) {
        var search = formatQuery(loc.search, q);
        win.history.replaceState(null, "", loc.pathname + search + (loc.hash || ""));
        rebase(search);
      }
    }

    /* Material's instant navigation rewrites every href to an absolute URL that bakes in the query
       of the page load; a same-page link that kept an old ?term= would make it fetch the page
       again with the old filter. Keep those links on the current query. */
    function rebase(search) {
      var here = win.location.pathname;
      list(doc.querySelectorAll("a[href]")).forEach(function (a) {
        var href = a.getAttribute("href"), i = href.indexOf("#");
        var m = i < 0 ? null : /^([a-z]+:\/\/[^\/?#]+)([^?#]*)(\?[^#]*)?$/i.exec(href.slice(0, i));
        if (m && m[2] === here && (m[3] || "") !== search) a.setAttribute("href", m[1] + m[2] + search + href.slice(i));
      });
    }

    input.addEventListener("input", function () { apply(input.value, true, true); });
    clear.addEventListener("click", function () { input.value = ""; apply("", true, false); input.focus(); });
    /* A link to an entry the filter hides clears the filter first, so the jump lands. */
    page.addEventListener("click", function (e) {
      var a = e.target && e.target.closest ? e.target.closest("a[href]") : null;
      var t = a ? doc.getElementById(samePageFragment(a.getAttribute("href"), win)) : null;
      var row = t ? t.closest("tr") : null;
      if ((row && row.hidden) || (t && t.hidden)) { input.value = ""; apply("", true, false); }
    });
    input.value = parseQuery(win && win.location ? win.location.search : "");
    apply(input.value, false, false);
    return true;
  }

  function install(win) {
    var run = function () { activate(win.document, win); };
    if (win.document$) win.document$.subscribe(run); else run();
  }

  return { PARAM: PARAM, samePageFragment: samePageFragment, normalize: normalize, terms: terms, matches: matches, parseQuery: parseQuery, formatQuery: formatQuery, activate: activate, install: install };
});
