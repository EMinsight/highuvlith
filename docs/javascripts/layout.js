/* layout.js: window.HUVLayout, window.huvMarkOverflow; node: api.install(win).
 *  huvMarkOverflow(root?) -> n  marks OVERFLOW_SELECTOR blocks wider than their box: data-huv-overflow="true",
 *    tabindex 0 (kept: Material drops it from code on touch layouts), role group + aria-label "<kind> (scrolls
 *    sideways)"; data-huv-scrolled after the first scroll. Runs again when a web font arrives.
 *  Lightbox (GLightbox): the open viewer is a named modal with focus inside, each slide takes its figure's alt and,
 *    while paused, its still; closing returns focus to the figure link. Closing search returns it to where search was opened from.
 *  A page that the theme swaps in without loading it (instant navigation): its title is read out by a live region, and
 *    the next Tab starts at the top of the page or at the target of the link, as after a load.
 *  huvMotion()  button.huv-motion toggles html[data-huv-motion="paused"] (localStorage "huv-motion"); paused,
 *    reduced motion or print show each img.huv-anim's data-huv-still (src kept in data-huv-anim).
 *  huvStillUrl(src, still)  pure: still + the "#gh-*-mode-only" fragment of src.
 *  Print is light: data-md-color-scheme is "default" from beforeprint to afterprint, then restored.
 *  huvRosetta(root?) -> n  div.huv-rosetta (<p><strong>Python|CLI|TOML|GUI</strong></p> + blocks) becomes
 *    tabs (.huv-rosetta__tab, .huv-rosetta__panel); localStorage "huv-rosetta"; arrows/Home/End; print shows all.
 *  huvRosettaGroups(div)  pure -> [{label, slug, nodes}].
 *  Small windows: button[data-huv-opens="__drawer|__search"] opens the sections or the search; the focus goes into
 *    the drawer, from level to level and back to the button, Escape closes it, and the page behind is inert.
 *  Escape also hides an open tooltip (WCAG 1.4.13), which the theme leaves to the pointer and the focus.
 *  Shortcuts (WCAG 2.1.4): button.huv-shortcuts (aria-pressed, localStorage "huv-keys") switches Material's
 *    single-character shortcuts off: a capture keydown on window stops unmodified printable keys outside fields. */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else { root.HUVLayout = api; api.install(root); }
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var OVERFLOW_SELECTOR = "div.arithmatex, .huv-diagram, .md-typeset__scrollwrap, .huv-calc__tablewrap, .md-typeset pre > code";
  var LABELS = ["Python", "CLI", "TOML", "GUI"];
  var REDUCE = "(prefers-reduced-motion: reduce)", NARROW = "(max-width: 76.234375em)", SIDE = ".md-sidebar--primary ";
  var TIP = "md-tooltip2--active", TAB = ".huv-rosetta__tab", PANEL = ".huv-rosetta__panel", KEY = "data-huv-tab", BUILT = "div.huv-rosetta[data-huv-rosetta]";
  var W, D, observer, keeper, printing = false, uid = 0, saved = null, opener = null, searcher = null, voice = null, hash = "";

  function all(sel, root) { return Array.prototype.slice.call((root || D).querySelectorAll(sel)); }
  function attr(node, map) { Object.keys(map).forEach(function (k) { node.setAttribute(k, map[k]); }); return node; }
  function el(tag, map) { return attr(D.createElement(tag), map); }
  function store(key, value) {
    try { return value === undefined ? W.localStorage.getItem(key) : W.localStorage.setItem(key, value); } catch (e) { return null; }
  }

  function onScroll(e) { if (e.currentTarget.scrollLeft > 0) e.currentTarget.setAttribute("data-huv-scrolled", "true"); }

  function mark(node) {
    var marked = node.getAttribute("data-huv-overflow") === "true", c = node.classList;
    if (marked) node.removeAttribute("data-huv-overflow");  // its styles add room inside a code block: measure without it
    var over = node.scrollWidth > node.clientWidth + 1;
    if (over && marked) {
      node.setAttribute("data-huv-overflow", "true");
    } else if (over) {
      var kind = c.contains("arithmatex") ? "Equation" : c.contains("huv-diagram") ? "Diagram" : node.tagName === "CODE" ? "Code" : "Table";
      attr(node, { "data-huv-overflow": "true", tabindex: "0", role: "group", "aria-label": kind + " (scrolls sideways)" });
      node.addEventListener("scroll", onScroll, { passive: true });
      if (keeper) keeper.observe(node, { attributeFilter: ["tabindex"] });
    } else if (marked) {
      ["data-huv-scrolled", "tabindex", "role", "aria-label"].forEach(function (a) { node.removeAttribute(a); });
      node.removeEventListener("scroll", onScroll);
    }
    return over;
  }

  function huvMarkOverflow(root) {
    if (!D) return 0;
    var scope = root && root.querySelectorAll ? root : D;
    var nodes = (scope.matches && scope.matches(OVERFLOW_SELECTOR) ? [scope] : []).concat(all(OVERFLOW_SELECTOR, scope));
    if (!observer && typeof W.ResizeObserver === "function") {
      observer = new W.ResizeObserver(function (entries) { entries.forEach(function (e) { mark(e.target); }); });
    }
    return nodes.filter(function (node) {
      if (observer) observer.observe(node);
      return mark(node);
    }).length;
  }

  function huvStillUrl(src, still) {
    var i = String(src).indexOf("#");
    return i < 0 ? still : String(still).split("#")[0] + src.slice(i);
  }

  function paused() { return D.documentElement.getAttribute("data-huv-motion") === "paused"; }

  function applyMotion() {
    var toStill = printing || paused() || !!(W.matchMedia && W.matchMedia(REDUCE).matches);
    all("img.huv-anim[data-huv-still]").forEach(function (img) {
      var src = img.getAttribute("src") || "", anim = img.getAttribute("data-huv-anim");
      if (toStill) {
        if (anim === null) img.setAttribute("data-huv-anim", anim = src);
        var still = huvStillUrl(anim, img.getAttribute("data-huv-still"));
        if (src !== still) img.setAttribute("src", still);
      } else if (anim !== null && src !== anim) img.setAttribute("src", anim);
    });
    all("button.huv-motion").forEach(function (b) { b.setAttribute("aria-pressed", paused() ? "true" : "false"); });
  }

  function setPaused(flag) {
    if (flag) D.documentElement.setAttribute("data-huv-motion", "paused");
    else D.documentElement.removeAttribute("data-huv-motion");
    store("huv-motion", flag ? "paused" : "playing");
    applyMotion();
  }

  function huvMotion() {
    if (store("huv-motion") === "paused") D.documentElement.setAttribute("data-huv-motion", "paused");
    applyMotion();
  }

  function huvRosettaGroups(div) {
    var groups = [];
    Array.prototype.forEach.call(div.childNodes, function (n) {
      var s = n.nodeType === 1 && n.tagName === "P" && n.children.length === 1 ? n.children[0] : null;
      var text = s && s.tagName === "STRONG" ? n.textContent.trim() : "";
      if (text && LABELS.indexOf(text) >= 0 && s.textContent.trim() === text) groups.push({ label: text, slug: text.toLowerCase(), nodes: [n] });
      else if (groups.length) groups[groups.length - 1].nodes.push(n);
    });
    return groups;
  }

  function selectTab(div, slug) {
    var tabs = all(TAB, div);
    if (!tabs.some(function (t) { return t.getAttribute(KEY) === slug; })) slug = tabs[0].getAttribute(KEY);
    tabs.forEach(function (t) {
      var on = t.getAttribute(KEY) === slug;
      attr(t, { "aria-selected": on ? "true" : "false", tabindex: on ? "0" : "-1" });
    });
    all(PANEL, div).forEach(function (p) { p.hidden = !printing && p.getAttribute(KEY) !== slug; });
  }

  function choose(slug, focusIn) {
    if (focusIn !== undefined) store("huv-rosetta", slug);
    all(BUILT).forEach(function (d) {
      selectTab(d, slug);
      if (focusIn === d) all(TAB + '[' + KEY + '="' + slug + '"]', d)[0].focus();
    });
  }

  function build(div) {
    var groups = huvRosettaGroups(div);
    if (groups.length < 2) return false;
    var id = "huv-rosetta-" + (++uid);
    var tabs = el("div", { "class": "huv-rosetta__tabs", role: "tablist", "aria-label": "Front ends" });
    var panels = groups.map(function (g) {
      var tab = el("button", { type: "button", "class": "huv-rosetta__tab", role: "tab", id: id + "-tab-" + g.slug, "aria-controls": id + "-panel-" + g.slug });
      tab.setAttribute(KEY, g.slug);
      tab.textContent = g.label;
      tabs.appendChild(tab);
      var panel = el("div", { "class": "huv-rosetta__panel", role: "tabpanel", id: id + "-panel-" + g.slug, "aria-labelledby": tab.id });
      panel.setAttribute(KEY, g.slug);
      g.nodes[0].classList.add("huv-rosetta__label");
      g.nodes[0].hidden = true;
      g.nodes.forEach(function (n) { panel.appendChild(n); });
      return panel;
    });
    div.appendChild(tabs);
    panels.forEach(function (p) { div.appendChild(p); });
    div.setAttribute("data-huv-rosetta", "tabs");
    div.addEventListener("click", function (e) {
      var tab = e.target.closest(TAB);
      if (tab) choose(tab.getAttribute(KEY), null);
    });
    div.addEventListener("keydown", function (e) {
      var tab = e.target.closest(TAB), items = all(TAB, div), i = items.indexOf(tab), n = items.length;
      var next = !tab ? -1 : e.key === "ArrowRight" ? (i + 1) % n : e.key === "ArrowLeft" ? (i + n - 1) % n : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : -1;
      if (next < 0) return;
      e.preventDefault();
      choose(items[next].getAttribute(KEY), div);
    });
    return true;
  }

  function huvRosetta(root) {
    var chosen = store("huv-rosetta") || "python";
    return all("div.huv-rosetta:not([data-huv-rosetta])", root).filter(function (div) {
      if (!build(div)) return false;
      selectTab(div, chosen);
      return true;
    }).length;
  }

  function keysOff() { return store("huv-keys") === "off"; }

  function huvKeys() {
    all("button.huv-shortcuts").forEach(function (b) {
      b.setAttribute("aria-pressed", keysOff() ? "false" : "true");
      all("span", b).forEach(function (s) { s.textContent = keysOff() ? ": off" : ": on"; });
    });
  }

  function onKey(e) {
    var t = e.target, tag = t && t.tagName;
    if (!keysOff() || !e.key || e.key.length !== 1 || e.key === " " || e.ctrlKey || e.metaKey || e.altKey) return;
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (t && t.isContentEditable)) return;
    e.stopImmediatePropagation();
  }

  // box: a checkbox of Material's, __drawer, __search, __toc or a level of the sections; what it hides, chrome.css hides
  function onToggle(box) {
    var open = box.checked, drawer = box.id === "__drawer", narrow = !!W.matchMedia && W.matchMedia(NARROW).matches;
    var button = D.querySelector('button[data-huv-opens="' + box.id + '"]'), to;
    if (button) button.setAttribute("aria-expanded", open ? "true" : "false");
    if (drawer) all(".md-skip, .md-header, .md-content, .md-footer, .md-top").forEach(function (n) { n.inert = open && narrow; });
    if (!narrow || box.id === "__search") return;  // its label moves the focus into the search field
    var level = drawer ? all(SIDE + ".md-nav__toggle").filter(function (t) { return t.checked; }).pop() : box;  // the innermost open one
    if (!open) to = drawer ? button : D.querySelector(SIDE + 'label.md-nav__link[for="' + box.id + '"]');
    else to = level ? level.parentNode.querySelector(".md-nav > .md-nav__title") : D.querySelector(SIDE + "a[href]");
    if (to) to.focus({ preventScroll: true });
  }

  function init() {
    if (observer) observer.disconnect();
    all(SIDE + "label.md-nav__title:not([for=__drawer]), " + SIDE + "label[for=__toc]").forEach(function (l) { l.setAttribute("tabindex", "0"); });
    huvMarkOverflow();
    huvMotion();
    huvRosetta();
    huvKeys();
    all("nav.md-code__nav").forEach(function (bar) { bar.setAttribute("role", "none"); });  // copy buttons, not a landmark
    // Material's tooltip takes the title away while the button has the focus, and the title is its only name
    all(".md-code__button[title]").forEach(function (b) { b.setAttribute("aria-label", b.title); });
  }

  function onPage() {
    init();
    if (!voice) { voice = D.body.appendChild(el("p", { "class": "huv-sr-only", role: "status" })); return; }  // a loaded page
    voice.textContent = D.title;
    opener = searcher = null;
    var at = (hash && D.getElementById(hash.slice(1))) || D.body, had = at.hasAttribute("tabindex");
    if (!had) at.setAttribute("tabindex", "-1");
    at.focus({ preventScroll: true });
    if (!had) at.removeAttribute("tabindex");
  }

  function onPrint(flag) {
    var b = D.body, K = "data-md-color-scheme";
    if (flag && saved === null) { saved = b.getAttribute(K) || ""; b.setAttribute(K, "default"); }
    printing = flag;
    applyMotion();
    choose(store("huv-rosetta") || "python");
    if (!flag && saved !== null) { if (saved) b.setAttribute(K, saved); else b.removeAttribute(K); saved = null; }
  }

  function slides(box) {
    var figures = all('a.glightbox[data-gallery="' + (opener && opener.getAttribute("data-gallery")) + '"] img');
    all(".gslide", box).forEach(function (s, i) {
      var img = s.querySelector("img"), from = figures[i];
      if (!img || !from) return;
      if (!img.getAttribute("alt")) img.setAttribute("alt", from.getAttribute("alt") || "");
      var src = from.getAttribute("src");
      if (from.hasAttribute("data-huv-anim") && img.getAttribute("src") !== src) img.setAttribute("src", src);
    });
  }

  function onLightbox() {
    var box = D.querySelector(".glightbox-container");
    if (box && !box.hasAttribute("aria-modal")) {
      attr(box, { "aria-modal": "true", "aria-label": "Figure viewer" });
      new W.MutationObserver(function () { slides(box); }).observe(box, { childList: true, subtree: true });
      slides(box);
      var close = box.querySelector(".gclose");
      if (close) { close.classList.add("focused"); close.focus(); }  // "focused" engages GLightbox's Tab trap
    } else if (!box && opener) { opener.focus(); opener = null; }
  }

  function install(win) {
    W = win;
    D = win.document;
    win.huvMarkOverflow = huvMarkOverflow;
    win.addEventListener("keydown", onKey, true);
    if (typeof W.MutationObserver === "function") {
      keeper = new W.MutationObserver(function (list) {
        list.forEach(function (m) { if (m.target.getAttribute("data-huv-overflow") === "true" && !m.target.hasAttribute("tabindex")) m.target.setAttribute("tabindex", "0"); });
      });
      new W.MutationObserver(onLightbox).observe(D.body, { childList: true });
    }
    D.addEventListener("click", function (e) {
      var t = e.target, opens = t && t.closest && t.closest("button[data-huv-opens]");
      if (opens) D.querySelector('label.md-header__button[for="' + opens.getAttribute("data-huv-opens") + '"]').click();  // Material listens there
      if (t && t.closest && t.closest("button.huv-motion")) setPaused(!paused());
      if (t && t.closest && t.closest("button.huv-shortcuts")) { store("huv-keys", keysOff() ? "on" : "off"); huvKeys(); }
    });
    D.addEventListener("click", function (e) {  // capture: before GLightbox opens
      var a = e.target && e.target.closest && e.target.closest("a.glightbox");
      if (a) opener = a;
    }, true);
    D.addEventListener("input", function (e) {  // k₁ and F₂ are in the search index with plain digits (search_text.py)
      var t = e.target;
      if (t.matches(".md-search__input") && /[₀-₉]/.test(t.value)) t.value = t.value.replace(/[₀-₉]/g, function (c) { return c.charCodeAt(0) - 8320; });
    });
    D.addEventListener("focusin", function (e) {
      var from = e.relatedTarget;
      if (from && e.target.matches(".md-search__input") && !from.closest(".md-search")) searcher = from;  // from nowhere: Material focused the field anew
    });
    D.addEventListener("keydown", function (e) {
      if (e.key !== "Escape") return;
      var drawer = D.getElementById("__drawer");
      if (drawer && drawer.checked) drawer.click();
      all("." + TIP).forEach(function (tip) { tip.classList.remove(TIP); });  // the theme shows it again at the next visit
    });
    D.addEventListener("change", function (e) {  // when search closes, Material drops the focus or leaves it on a hidden result
      var back = searcher;
      if (e.target.matches(".md-toggle")) onToggle(e.target);
      if (e.target.id !== "__search" || e.target.checked) return;
      searcher = null;
      if (!back) return;
      setTimeout(function () { var at = D.activeElement; if (at === D.body || at.closest(".md-search")) back.focus({ preventScroll: true }); }, 0);
    });
    // A late font widens the text but not its box, so the ResizeObserver stays silent.
    if (D.fonts && D.fonts.addEventListener) D.fonts.addEventListener("loadingdone", function () { huvMarkOverflow(); });
    win.addEventListener("beforeprint", function () { onPrint(true); });
    win.addEventListener("afterprint", function () { onPrint(false); });
    if (win.matchMedia) {
      win.matchMedia(REDUCE).addEventListener("change", applyMotion);
      win.matchMedia(NARROW).addEventListener("change", function () { var d = D.getElementById("__drawer"); if (d && d.checked) d.click(); });
    }
    // where the theme goes; the address bar names the section last seen, not the one asked for (navigation.tracking)
    if (win.location$) win.location$.subscribe(function (url) { hash = url.hash; });
    if (win.document$) win.document$.subscribe(onPage); else init();
  }

  return { OVERFLOW_SELECTOR: OVERFLOW_SELECTOR, install: install, init: init, huvMarkOverflow: huvMarkOverflow,
    huvMotion: huvMotion, huvKeys: huvKeys, huvStillUrl: huvStillUrl, huvRosetta: huvRosetta, huvRosettaGroups: huvRosettaGroups };
});
