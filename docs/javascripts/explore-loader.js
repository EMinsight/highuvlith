/* explore-loader.js: the one explorer script on every page (≤ 5 KB; KIT.md §2). Exports (window.HUVExplore,
 * node): install(win, { base, load, manual }), scan(), scriptsFor(names), redirect(), CORE, PAGES. Loads the kit
 * and explorer scripts once, only on pages with [data-huv-calc]; an old ?calc= link goes to its explorer's page. */
(function (root, factory) {
  var api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else { root.HUVExplore = api; api.install(root); }
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var CORE = { rayleigh: 1, shotnoise: 1, aerial: 1 };
  var PAGES = { tools: "history/tool-data/" };
  ("rayleigh resolution shotnoise shot-noise aerial aerial-image window process-window psm phase-shift-masks thinfilm " +
    "thin-film multilayer euv-mirrors throughput throughput stochastics stochastic-failures talbot talbot-carpet " +
    "resistblur resist-blur multipatterning multipatterning").replace(/(\S+) (\S+)/g, function (m, n, slug) { PAGES[n] = "playground/" + slug + "/"; });
  var W, D, base = "", site = "", load, cache = {}, C = "data-huv-calc", F = "data-huv-load";

  function all(sel, r) { return Array.prototype.slice.call((r || D).querySelectorAll(sel)); }
  function note(r, cls, text) {
    var p = r.appendChild(D.createElement("p"));
    p.className = cls;
    p.textContent = text;
    return p;
  }

  function inject(url) {
    return new Promise(function (ok, no) {
      var s = D.head.appendChild(D.createElement("script"));
      s.onload = ok;
      s.onerror = function () { no(new Error("could not load " + url)); };
      s.src = url;
    });
  }

  function get(src) { // a failure is forgotten: the next page view retries
    if (!cache[src]) (cache[src] = load(base + src)).catch(function () { delete cache[src]; });
    return cache[src];
  }

  function scriptsFor(names) {
    return ["huv-physics.js", "playground.js"].concat(names.filter(function (n) { return !CORE[n]; }).map(function (n) { return "explore/" + n + ".js"; }));
  }

  function pending(name) {
    return all("[" + C + "]:not([data-huv-mounted])").filter(function (r) { return !name || r.getAttribute(C) === name; });
  }

  function fail(name, error) {
    pending(name).forEach(function (r) {
      if (r.getAttribute(F)) return;
      r.setAttribute(F, "failed");
      all(".huv-calc__loading", r).forEach(function (n) { n.parentNode.removeChild(n); });
      note(r, "huv-calc__message", "This explorer could not be loaded (" + error.message + "). Reload the page to retry.").setAttribute("role", "status");
    });
    if (W.console) W.console.error(error);
  }

  function redirect() {
    var m = /(?:^|[?&])calc=([^&#]*)/.exec(W.location.search || "");
    var name = m ? decodeURIComponent(m[1]) : "";
    if (!PAGES.hasOwnProperty(name) || D.querySelector("[" + C + '="' + name + '"]') || (site + PAGES[name]).replace(/^\w+:\/\/[^/]+/, "") === W.location.pathname) return false;
    W.location.replace(site + PAGES[name] + W.location.search + (W.location.hash || ""));
    return true;
  }

  function needs(n) { return ((W.HUVPlayground.META[n] || {}).needs || []).indexOf("plots") >= 0; }

  function scan() {
    if (W.HUVPlayground) W.HUVPlayground.mountAll(); // cleans up the last page's widgets
    if (redirect()) return Promise.resolve(false);
    var names = [];
    pending().forEach(function (r) {
      var n = r.getAttribute(C);
      if (names.indexOf(n) < 0) names.push(n);
      if (!r.querySelector(".huv-calc__loading") && !r.getAttribute(F)) note(r, "huv-calc__loading", "Loading the explorer…");
    });
    if (!names.length) return Promise.resolve(true);
    return get("huv-physics.js").then(function () { return get("playground.js"); }).then(function () {
      return Promise.all(scriptsFor(names).slice(2).map(function (src) {
        return get(src).catch(function (e) { fail(src.slice(8, -3), e); });
      }));
    }).then(function () {
      var want = names.filter(needs);
      return want.length && get("explore/kit-plots.js").catch(function (e) { want.forEach(function (n) { fail(n, e); }); });
    }).then(function () {
      W.HUVPlayground.mountAll();
      pending().forEach(function (r) { fail(r.getAttribute(C), new Error("not registered: " + r.getAttribute(C))); });
      return true;
    }, function (e) {
      fail(null, e);
      return false;
    });
  }

  function install(win, opts) {
    W = win;
    D = win.document;
    opts = opts || {};
    var me = D.currentScript || all('script[src*="explore-loader.js"]')[0] || { src: "" };
    base = opts.base !== undefined ? opts.base : me.src.replace(/explore-loader\.js(\?.*)?$/, "");
    site = base.replace(/javascripts\/$/, "");
    load = opts.load || inject;
    cache = {};
    if (opts.manual) return;
    if (win.document$) win.document$.subscribe(scan);
    else if (D.readyState === "loading") D.addEventListener("DOMContentLoaded", scan);
    else scan();
  }

  return { install: install, scan: scan, scriptsFor: scriptsFor, redirect: redirect, CORE: CORE, PAGES: PAGES };
});
