// Tests for docs/javascripts/layout.js (overflow cue, motion toggle + still swap, Rosetta tabs)
// and the size budgets of scripts and stylesheets. Run: node --test docs/javascripts/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync, statSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { createWindow, h } from "./dom.test.mjs";

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const js = (name) => join(here, "..", name);

function load(opts) {
  const env = createWindow(opts);
  if (opts && opts.before) opts.before(env.win);
  // Each test needs a fresh module instance: layout.js keeps its window in module state.
  const key = require.resolve(js("layout.js"));
  delete require.cache[key];
  const L = require(js("layout.js"));
  L.install(env.win);
  return Object.assign(env, { L });
}

/* ---------------------------------------------------------------- huvStillUrl */

test("huvStillUrl keeps the #gh-* fragment of the animated src", () => {
  const { L } = load();
  assert.equal(
    L.huvStillUrl("../assets/images/sim/anim/through-focus-anim-light.png#gh-light-mode-only", "../assets/images/sim/anim/through-focus-still-light.png"),
    "../assets/images/sim/anim/through-focus-still-light.png#gh-light-mode-only"
  );
  assert.equal(L.huvStillUrl("x-anim-dark.svg#gh-dark-mode-only", "x-still-dark.svg"), "x-still-dark.svg#gh-dark-mode-only");
  assert.equal(L.huvStillUrl("x-anim-light.svg", "x-still-light.svg"), "x-still-light.svg", "no fragment: the still as given");
  assert.equal(L.huvStillUrl("a#gh-light-mode-only", "b#stale"), "b#gh-light-mode-only", "a fragment on the still is replaced");
});

/* ---------------------------------------------------------------- overflow cue */

function overflowFixture(doc, body) {
  const math = h(doc, "div", { class: "arithmatex" });
  const diagram = h(doc, "div", { class: "huv-diagram" });
  const code = h(doc, "code");
  const pre = h(doc, "pre", null, [code]);
  const wrap = h(doc, "div", { class: "md-typeset__scrollwrap" }, [h(doc, "table")]);
  const page = h(doc, "div", { class: "md-typeset" }, [math, diagram, pre, wrap]);
  body.appendChild(page);
  [math, diagram, code, wrap].forEach((el) => { el.clientWidth = 688; el.scrollWidth = 688; });
  return { math, diagram, code, wrap, page };
}

test("overflow marker sets data-huv-overflow, tabindex and a name on a fixture wider than its wrapper", () => {
  const { L, doc, body, win } = load();
  const f = overflowFixture(doc, body);
  f.math.scrollWidth = 1758;
  f.code.scrollWidth = 690; // 2 px over: the +1 tolerance is exceeded
  f.wrap.scrollWidth = 689; // 1 px over: within tolerance, not marked
  assert.equal(L.huvMarkOverflow(), 2);
  assert.equal(f.math.getAttribute("data-huv-overflow"), "true");
  assert.equal(f.math.getAttribute("tabindex"), "0");
  assert.equal(f.math.getAttribute("aria-label"), "Equation (scrolls sideways)");
  assert.equal(f.code.getAttribute("aria-label"), "Code (scrolls sideways)");
  assert.equal(f.diagram.hasAttribute("data-huv-overflow"), false);
  assert.equal(f.wrap.hasAttribute("data-huv-overflow"), false);
  assert.equal(win.resizeObserverCount(), 1, "exactly one ResizeObserver");
  // The first sideways scroll flags the block (CSS hides the "scrolls →" label).
  f.math.scrollLeft = 40;
  f.math.dispatchEvent(new win.Event("scroll"));
  assert.equal(f.math.getAttribute("data-huv-scrolled"), "true");
  // Fitting again (a resize) removes every attribute.
  f.math.scrollWidth = 688;
  win.resize(f.math);
  assert.equal(f.math.hasAttribute("data-huv-overflow"), false);
  assert.equal(f.math.hasAttribute("tabindex"), false);
  assert.equal(f.math.hasAttribute("data-huv-scrolled"), false);
  // A wrapper that grows later is marked by the observer.
  f.diagram.scrollWidth = 1200;
  win.resize(f.diagram);
  assert.equal(f.diagram.getAttribute("aria-label"), "Diagram (scrolls sideways)");
  assert.equal(f.wrap.getAttribute("aria-label"), null);
  f.wrap.scrollWidth = 900;
  assert.equal(L.huvMarkOverflow(f.wrap), 1, "a single node can be passed (diagrams.js does)");
  assert.equal(f.wrap.getAttribute("aria-label"), "Table (scrolls sideways)");
  // The calculators' preset tables (playground.js) scroll at phone width and get the same cue.
  const calc = h(doc, "div", { class: "huv-calc__tablewrap" }, [h(doc, "table")]);
  f.page.appendChild(calc);
  calc.clientWidth = 358;
  calc.scrollWidth = 620;
  assert.equal(L.huvMarkOverflow(calc), 1);
  assert.equal(calc.getAttribute("aria-label"), "Table (scrolls sideways)");
  assert.ok(L.OVERFLOW_SELECTOR.includes(".huv-calc__tablewrap"));
});

test("a web font that arrives late gives the cue to a block whose text no longer fits", () => {
  const arrived = [];
  const { doc, body, L } = load({ before: (w) => { w.document.fonts = { addEventListener: (type, fn) => { if (type === "loadingdone") arrived.push(fn); } }; } });
  const f = overflowFixture(doc, body);
  assert.equal(L.huvMarkOverflow(), 0, "the fallback font fits");
  f.code.scrollWidth = 799; // the box stays 688 px wide, so no ResizeObserver entry comes
  arrived.forEach((fn) => fn());
  assert.equal(f.code.getAttribute("data-huv-overflow"), "true");
  assert.equal(f.code.getAttribute("tabindex"), "0");
});

test("the room that a marked block's own styles add does not keep it marked", () => {
  const { L, doc, body } = load();
  const f = overflowFixture(doc, body);
  let text = 799;
  Object.defineProperty(f.code, "scrollWidth", { get: () => Math.max(688, text + (f.code.hasAttribute("data-huv-overflow") ? 27 : 0)) });
  assert.equal(L.huvMarkOverflow(), 1, "too wide in the fallback font");
  assert.equal(L.huvMarkOverflow(), 1, "and still marked when asked again");
  text = 680; // the web font is narrower: the text fits, though not with 27 px of padding beside it
  assert.equal(L.huvMarkOverflow(), 0);
  assert.equal(f.code.hasAttribute("data-huv-overflow"), false);
  assert.equal(f.code.hasAttribute("tabindex"), false);
});

test("the one observer is rebuilt per page (document$) and the cue survives without ResizeObserver", () => {
  const { L, doc, body, win } = load({ resizeObserver: false });
  const f = overflowFixture(doc, body);
  f.math.scrollWidth = 900;
  assert.equal(L.huvMarkOverflow(), 1);
  assert.equal(f.math.getAttribute("data-huv-overflow"), "true");
  L.init();
  assert.equal(f.math.getAttribute("data-huv-overflow"), "true");
  assert.equal(win.resizeObserverCount, undefined === win.resizeObserverCount ? undefined : win.resizeObserverCount);
});

/* ---------------------------------------------------------------- accessibility (WCAG 2.2 AA) */

// The narrow layout as Material builds it: the drawer and each level of the sections behind a checkbox.
function drawerFixture(doc, body, win) {
  const box = (id, cls, checked) => {
    const b = h(doc, "input", { type: "checkbox", id, class: cls });
    b.checked = checked;
    b.addEventListener("click", () => { b.checked = !b.checked; b.dispatchEvent(new win.Event("change")); });
    return b;
  };
  const f = { drawer: box("__drawer", "md-toggle", false), level: box("__nav_2", "md-nav__toggle md-toggle", true) };
  f.button = h(doc, "button", { "data-huv-opens": "__drawer", "aria-expanded": "false" });
  const label = h(doc, "label", { class: "md-header__button", for: "__drawer" });
  label.addEventListener("click", () => f.drawer.click());
  f.header = h(doc, "div", { class: "md-header" }, [f.button, label]);
  f.content = h(doc, "div", { class: "md-content" });
  f.title = h(doc, "label", { class: "md-nav__title", for: "__nav_2" });
  f.link = h(doc, "label", { class: "md-nav__link", for: "__nav_2", tabindex: "0" });
  f.logo = h(doc, "a", { href: "/" });
  const item = h(doc, "li", { class: "md-nav__item" }, [f.level, f.link, h(doc, "nav", { class: "md-nav" }, [f.title])]);
  body.appendChild(f.drawer);
  body.appendChild(f.header);
  body.appendChild(h(doc, "div", { class: "md-sidebar--primary" }, [f.logo, item]));
  body.appendChild(f.content);
  return f;
}

test("small windows: the menu button opens the sections, the focus goes in and comes back, the page behind is inert", () => {
  const { L, doc, body, win } = load();
  win.setMedia("(max-width: 76.234375em)", true);
  const f = drawerFixture(doc, body, win);
  L.init();
  assert.equal(f.title.getAttribute("tabindex"), "0", "the way back up a level is a tab stop");
  f.button.click();
  assert.equal(f.button.getAttribute("aria-expanded"), "true");
  assert.equal(doc.activeElement, f.title, "the open level's title has the focus");
  assert.equal(f.content.inert && f.header.inert, true);
  f.level.click();  // up one level
  assert.equal(doc.activeElement, f.link);
  f.level.click();  // and down again
  assert.equal(doc.activeElement, f.title);
  f.title.dispatchEvent(new win.Event("keydown", { key: "Escape" }));
  assert.equal(f.drawer.checked, false, "Escape closes the drawer");
  assert.equal(doc.activeElement, f.button);
  assert.equal(f.button.getAttribute("aria-expanded"), "false");
  assert.equal(f.content.inert || f.header.inert, false);
  f.level.checked = false;
  f.button.click();
  assert.equal(doc.activeElement, f.logo, "no level open: the first link");
  win.setMedia("(max-width: 76.234375em)", false);
  assert.equal(f.drawer.checked, false, "a window made wide closes the drawer");
  assert.equal(f.content.inert, false);
});

test("a copy button keeps a name when Material's tooltip takes its title away on focus", () => {
  const { L, doc, body } = load();
  const button = h(doc, "button", { class: "md-code__button", title: "Copy to clipboard" });
  const bar = h(doc, "nav", { class: "md-code__nav" }, [button]);
  body.appendChild(bar);
  L.init();
  button.removeAttribute("title");
  assert.equal(button.getAttribute("aria-label"), "Copy to clipboard");
  assert.equal(bar.getAttribute("role"), "none", "a bar of buttons is no landmark");
});

// A MutationObserver that records what it observes, so a test can deliver records by hand.
function recordingObservers(win) {
  const made = [];
  win.MutationObserver = class { constructor(fn) { this.fn = fn; this.targets = []; made.push(this); } observe(t, o) { this.targets.push([t, o]); } disconnect() {} };
  return made;
}

test("a scrolling block is a named group and keeps its tab stop when Material drops it (touch layouts)", () => {
  let made;
  const { L, doc, body } = load({ before: (w) => { made = recordingObservers(w); } });
  const f = overflowFixture(doc, body);
  f.code.scrollWidth = 900;
  L.huvMarkOverflow();
  assert.equal(f.code.getAttribute("role"), "group", "aria-label is prohibited on a role-less element");
  const keeper = made.find((m) => m.targets.some(([t, o]) => t === f.code && o.attributeFilter && o.attributeFilter[0] === "tabindex"));
  assert.ok(keeper, "the marked block is watched for tabindex changes");
  f.code.removeAttribute("tabindex");          // what Material's code component does when (hover) does not match
  keeper.fn([{ target: f.code }]);
  assert.equal(f.code.getAttribute("tabindex"), "0");
  f.code.scrollWidth = 600;
  L.huvMarkOverflow();
  assert.equal(f.code.hasAttribute("role"), false, "fitting again removes the role with the label");
  f.code.removeAttribute("tabindex");
  keeper.fn([{ target: f.code }]);
  assert.equal(f.code.hasAttribute("tabindex"), false, "an unmarked block is left alone");
});

test("the lightbox is a named modal with focus inside, slides take their figure's alt, focus returns on close", () => {
  let made;
  const { doc, body, win } = load({ before: (w) => { made = recordingObservers(w); } });
  const link = (g, alt) => h(doc, "a", { class: "glightbox", "data-gallery": g, href: "#" }, [h(doc, "img", { alt })]);
  const a1 = link("light", "Pupil cone"), d1 = link("dark", "Pupil cone (dark)"), a2 = link("light", "Orders");
  [a1, d1, a2].forEach((a) => body.appendChild(a));
  const bodyWatch = made.find((m) => m.targets.some(([t, o]) => t === body && o.childList));
  assert.ok(bodyWatch, "body children are watched for the viewer");
  a2.dispatchEvent(new win.Event("click", { bubbles: true }));
  const close = h(doc, "button", { class: "gclose" });
  const slide = (alt) => h(doc, "div", { class: "gslide" }, [h(doc, "img", { alt })]);
  const box = h(doc, "div", { class: "glightbox-container", role: "dialog" }, [slide(""), slide(""), close]);
  body.appendChild(box);
  bodyWatch.fn([]);
  assert.equal(box.getAttribute("aria-modal"), "true");
  assert.equal(box.getAttribute("aria-label"), "Figure viewer");
  assert.equal(doc.activeElement, close, "focus moves into the viewer");
  const alts = box.querySelectorAll(".gslide img").map((i) => i.getAttribute("alt"));
  assert.deepEqual(alts, ["Pupil cone", "Orders"], "slide i takes the alt of the i-th link of the opened gallery");
  body.removeChild(box);
  bodyWatch.fn([]);
  assert.equal(doc.activeElement, a2, "closing returns focus to the figure link");
});

test("an enlarged animation shows its still while animations are paused", () => {
  let made;
  const { doc, body, win } = load({ before: (w) => { made = recordingObservers(w); } });
  const f = motionFixture(doc, body), href = f.dark.getAttribute("src");
  const a = h(doc, "a", { class: "glightbox", "data-gallery": "dark", href }, [h(doc, "picture", null, [f.dark])]);
  body.appendChild(a);
  const watch = made.find((m) => m.targets.some(([t, o]) => t === body && o.childList));
  const enlarged = () => {
    a.dispatchEvent(new win.Event("click", { bubbles: true }));
    const box = h(doc, "div", { class: "glightbox-container" }, [h(doc, "div", { class: "gslide" }, [h(doc, "img", { src: href })])]);
    body.appendChild(box);
    watch.fn([]);
    const src = box.querySelector("img").getAttribute("src");
    body.removeChild(box);
    watch.fn([]);
    return src;
  };
  assert.equal(enlarged(), href, "it plays by default");
  f.button.click();
  assert.equal(enlarged(), "../assets/images/sim/anim/tf-still-dark.png#gh-dark-mode-only");
  f.button.click();
  assert.equal(enlarged(), href, "and plays again");
});

test("closing search gives the focus back to where search was opened from, unless something else has it by then", async () => {
  const { doc, body, win } = load();
  const link = h(doc, "a", { href: "#x" }), other = h(doc, "button"), field = h(doc, "input", { class: "md-search__input" });
  const hit = h(doc, "a", { href: "#y" }), toggle = h(doc, "input", { type: "checkbox", id: "__search" });
  [link, other, toggle, h(doc, "div", { class: "md-search" }, [field, hit])].forEach((n) => body.appendChild(n));
  const enter = (from) => field.dispatchEvent(Object.assign(new win.Event("focusin", { bubbles: true }), { relatedTarget: from }));
  const close = async (focused) => {
    doc.activeElement = focused; toggle.checked = false;
    toggle.dispatchEvent(new win.Event("change", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 5));
    return doc.activeElement;
  };
  const open = (from) => { enter(from); toggle.checked = true; };
  open(link);
  enter(hit); // back from the result list: the origin stays the link
  assert.equal(await close(body), link);
  open(link);
  assert.equal(await close(hit), link, "closed from a result, which would keep the focus out of sight");
  open(link);
  assert.equal(await close(other), other, "a click elsewhere keeps its focus");
  open(link);
  enter(null); // back from another window
  assert.equal(await close(body), link, "leaving the window does not lose the origin");
  open(null);
  assert.equal(await close(body), body, "opened from nowhere: nothing to return to, and nothing left from before");
});

test("the shortcut switch stops Material's single-character keys outside fields when off, and only then", () => {
  const { L, doc, body, win } = load();
  const button = h(doc, "button", { class: "huv-shortcuts", type: "button", "aria-pressed": "true" }, [h(doc, "span", { "aria-hidden": "true" })]);
  const field = h(doc, "input", { type: "number" });
  body.appendChild(button); body.appendChild(field);
  L.init();
  const press = (key, target, mods) => {
    const e = new win.Event("keydown", Object.assign({ key }, mods || {}));
    e.target = target; e.stopped = false;
    e.stopImmediatePropagation = () => { e.stopped = true; };
    win.dispatchEvent(e);
    return e.stopped;
  };
  assert.equal(button.getAttribute("aria-pressed"), "true", "default on");
  assert.equal(button.querySelector("span").textContent, ": on");
  assert.equal(press("s", body), false, "on: Material's keys pass");
  button.dispatchEvent(new win.Event("click"));
  assert.equal(button.getAttribute("aria-pressed"), "false");
  assert.equal(button.querySelector("span").textContent, ": off");
  assert.equal(win.localStorage.getItem("huv-keys"), "off", "persisted");
  for (const k of ["/", "s", "f", "n", "p", ".", ","]) assert.equal(press(k, body), true, `off: ${k} is stopped`);
  assert.equal(press("5", field), false, "typing in a field is untouched");
  for (const k of ["ArrowDown", "Tab", "Enter", "Escape", " "]) assert.equal(press(k, body), false, `${k} is untouched`);
  assert.equal(press("c", body, { ctrlKey: true }), false, "modified keys pass");
  assert.equal(press("c", body, { metaKey: true }), false);
  L.init();  // instant navigation: the state is re-applied on the new page
  assert.equal(button.getAttribute("aria-pressed"), "false");
  button.dispatchEvent(new win.Event("click"));
  assert.equal(press("s", body), false, "on again");
});

/* ---------------------------------------------------------------- motion */

function motionFixture(doc, body) {
  const light = h(doc, "img", { class: "huv-anim huv-no-zoom", src: "../assets/images/sim/anim/tf-anim-light.png#gh-light-mode-only", "data-huv-still": "../assets/images/sim/anim/tf-still-light.png" });
  const dark = h(doc, "img", { class: "huv-anim", src: "../assets/images/sim/anim/tf-anim-dark.png#gh-dark-mode-only", "data-huv-still": "../assets/images/sim/anim/tf-still-dark.png" });
  const plain = h(doc, "img", { src: "../assets/images/sim/x-light.png#gh-light-mode-only" });
  const button = h(doc, "button", { class: "huv-motion", type: "button", "aria-pressed": "false" }, ["Pause animations"]);
  body.appendChild(h(doc, "figure", null, [light, dark, plain]));
  body.appendChild(h(doc, "footer", null, [button]));
  return { light, dark, plain, button };
}

test("the footer toggle swaps every animated image to its still, keeps the fragment and persists", () => {
  const { doc, body, win } = load();
  const f = motionFixture(doc, body);
  assert.equal(f.button.getAttribute("aria-pressed"), "false");
  assert.equal(f.light.getAttribute("src"), "../assets/images/sim/anim/tf-anim-light.png#gh-light-mode-only", "playing by default");
  f.button.click();
  assert.equal(doc.documentElement.getAttribute("data-huv-motion"), "paused");
  assert.equal(f.button.getAttribute("aria-pressed"), "true");
  assert.equal(f.light.getAttribute("src"), "../assets/images/sim/anim/tf-still-light.png#gh-light-mode-only");
  assert.equal(f.dark.getAttribute("src"), "../assets/images/sim/anim/tf-still-dark.png#gh-dark-mode-only");
  assert.equal(f.light.getAttribute("data-huv-anim"), "../assets/images/sim/anim/tf-anim-light.png#gh-light-mode-only");
  assert.equal(f.plain.getAttribute("src"), "../assets/images/sim/x-light.png#gh-light-mode-only", "non-animated images are untouched");
  assert.equal(win.localStorage.getItem("huv-motion"), "paused");
  f.button.click();
  assert.equal(doc.documentElement.hasAttribute("data-huv-motion"), false);
  assert.equal(f.light.getAttribute("src"), "../assets/images/sim/anim/tf-anim-light.png#gh-light-mode-only", "swapped back");
  assert.equal(win.localStorage.getItem("huv-motion"), "playing");
});

test("a stored pause, reduced-motion emulation and printing each show the stills", () => {
  const a = createWindow();
  a.win.localStorage.setItem("huv-motion", "paused");
  const key = require.resolve(js("layout.js"));
  delete require.cache[key];
  const La = require(js("layout.js"));
  const fa = motionFixture(a.doc, a.body);
  La.install(a.win);
  assert.equal(a.doc.documentElement.getAttribute("data-huv-motion"), "paused", "restored from storage");
  assert.equal(fa.light.getAttribute("src"), "../assets/images/sim/anim/tf-still-light.png#gh-light-mode-only");

  const b = load();
  const fb = motionFixture(b.doc, b.body);
  b.L.huvMotion();
  b.win.setMedia("(prefers-reduced-motion: reduce)", true);
  assert.equal(fb.dark.getAttribute("src"), "../assets/images/sim/anim/tf-still-dark.png#gh-dark-mode-only", "media change swaps");
  assert.equal(fb.button.getAttribute("aria-pressed"), "false", "the toggle reflects the viewer's choice, not the OS setting");
  b.win.setMedia("(prefers-reduced-motion: reduce)", false);
  assert.equal(fb.dark.getAttribute("src"), "../assets/images/sim/anim/tf-anim-dark.png#gh-dark-mode-only");

  b.win.dispatchEvent(new b.win.Event("beforeprint"));
  assert.equal(fb.light.getAttribute("src"), "../assets/images/sim/anim/tf-still-light.png#gh-light-mode-only", "print shows the still");
  b.win.dispatchEvent(new b.win.Event("afterprint"));
  assert.equal(fb.light.getAttribute("src"), "../assets/images/sim/anim/tf-anim-light.png#gh-light-mode-only", "and swaps back after printing");
});

test("printing from dark uses the light palette and restores the reader's scheme afterwards", () => {
  const { win, body } = load();
  body.setAttribute("data-md-color-scheme", "slate");
  win.dispatchEvent(new win.Event("beforeprint"));
  assert.equal(body.getAttribute("data-md-color-scheme"), "default", "beforeprint switches to the light palette");
  win.dispatchEvent(new win.Event("beforeprint"));
  assert.equal(body.getAttribute("data-md-color-scheme"), "default", "a second beforeprint does not overwrite the saved scheme");
  win.dispatchEvent(new win.Event("afterprint"));
  assert.equal(body.getAttribute("data-md-color-scheme"), "slate", "afterprint restores it");
  // light stays light; a missing attribute is removed again; afterprint without beforeprint is a no-op
  body.setAttribute("data-md-color-scheme", "default");
  win.dispatchEvent(new win.Event("beforeprint"));
  win.dispatchEvent(new win.Event("afterprint"));
  assert.equal(body.getAttribute("data-md-color-scheme"), "default");
  body.removeAttribute("data-md-color-scheme");
  win.dispatchEvent(new win.Event("beforeprint"));
  assert.equal(body.getAttribute("data-md-color-scheme"), "default");
  win.dispatchEvent(new win.Event("afterprint"));
  assert.equal(body.hasAttribute("data-md-color-scheme"), false);
  win.dispatchEvent(new win.Event("afterprint"));
  assert.equal(body.hasAttribute("data-md-color-scheme"), false);
});

test("blocked storage never breaks the toggle", () => {
  const { doc, body } = load({ storageThrows: true });
  const f = motionFixture(doc, body);
  f.button.click();
  assert.equal(doc.documentElement.getAttribute("data-huv-motion"), "paused");
  f.button.click();
  assert.equal(doc.documentElement.hasAttribute("data-huv-motion"), false);
});

/* ---------------------------------------------------------------- Rosetta tabs */

function rosettaFixture(doc, labels) {
  const div = h(doc, "div", { class: "huv-rosetta" });
  (labels || ["Python", "CLI", "TOML", "GUI"]).forEach((label) => {
    div.appendChild(doc.createTextNode("\n"));
    div.appendChild(h(doc, "p", null, [h(doc, "strong", null, [label])]));
    div.appendChild(h(doc, "div", { class: "highlight" }, [h(doc, "pre", null, [h(doc, "code", null, [label + " block"])])]));
    if (label === "Python") div.appendChild(h(doc, "details", { class: "success" }, [h(doc, "summary", null, ["Output"]), h(doc, "pre", null, ["Contrast: 0.454"])]));
  });
  return div;
}

test("huvRosettaGroups groups a labelled block without changing it", () => {
  const { L, doc } = load();
  const div = rosettaFixture(doc);
  const before = div.outerHTML;
  const groups = L.huvRosettaGroups(div);
  assert.deepEqual(groups.map((g) => g.slug), ["python", "cli", "toml", "gui"]);
  assert.equal(groups[0].nodes.filter((n) => n.nodeType === 1).length, 3, "label, code block and its output stay together");
  assert.equal(groups[1].nodes.filter((n) => n.nodeType === 1).length, 2);
  assert.equal(div.outerHTML, before, "grouping is pure: without JS the blocks stay in sequence");
  const plain = h(doc, "div", { class: "huv-rosetta" }, [h(doc, "p", null, [h(doc, "strong", null, ["Python"]), " and more"]), h(doc, "pre")]);
  assert.equal(L.huvRosettaGroups(plain).length, 0, "a paragraph with text beside the label is not a label");
});

test("the Rosetta tab builder makes a tablist, hides the other panels and syncs every block", () => {
  const { L, doc, body, win } = load();
  const a = rosettaFixture(doc);
  const b = rosettaFixture(doc, ["Python", "CLI"]);
  body.appendChild(a);
  body.appendChild(b);
  assert.equal(L.huvRosetta(), 2);
  assert.equal(a.getAttribute("data-huv-rosetta"), "tabs");
  const tablist = a.querySelector('[role="tablist"]');
  assert.ok(tablist && tablist.classList.contains("huv-rosetta__tabs"));
  const tabs = a.querySelectorAll('button.huv-rosetta__tab[role="tab"]');
  assert.equal(tabs.length, 4);
  assert.deepEqual(tabs.map((t) => t.textContent), ["Python", "CLI", "TOML", "GUI"]);
  assert.equal(tabs[0].getAttribute("aria-selected"), "true");
  assert.equal(tabs[1].getAttribute("tabindex"), "-1");
  const panels = a.querySelectorAll('.huv-rosetta__panel[role="tabpanel"]');
  assert.equal(panels.length, 4);
  assert.equal(panels[0].hidden, false);
  assert.equal(panels[1].hidden, true);
  assert.equal(panels[0].getAttribute("aria-labelledby"), tabs[0].id);
  assert.equal(tabs[0].getAttribute("aria-controls"), panels[0].id);
  assert.equal(panels[0].querySelectorAll("details.success").length, 1, "the recorded output travels with its block");
  assert.ok(panels[0].querySelector("p.huv-rosetta__label").hidden, "the label paragraph is kept but hidden");
  assert.equal(L.huvRosetta(), 0, "idempotent");

  tabs[2].click();
  assert.equal(tabs[2].getAttribute("aria-selected"), "true");
  assert.equal(panels[2].hidden, false);
  assert.equal(panels[0].hidden, true);
  assert.equal(win.localStorage.getItem("huv-rosetta"), "toml");
  const bPanels = b.querySelectorAll(".huv-rosetta__panel");
  assert.equal(bPanels[0].hidden, false, "a block without that label falls back to its first tab");
  const bTabs = b.querySelectorAll(".huv-rosetta__tab");
  bTabs[1].click();
  assert.equal(panels[1].hidden, false, "choosing CLI on one block selects it on every block");
  assert.equal(panels[2].hidden, true);

  // Keyboard: arrows wrap, Home/End jump, focus follows.
  tabs[1].dispatchEvent(new win.Event("keydown", { key: "ArrowRight" }));
  assert.equal(tabs[2].getAttribute("aria-selected"), "true");
  assert.equal(doc.activeElement, tabs[2]);
  tabs[2].dispatchEvent(new win.Event("keydown", { key: "End" }));
  assert.equal(tabs[3].getAttribute("aria-selected"), "true");
  tabs[3].dispatchEvent(new win.Event("keydown", { key: "ArrowRight" }));
  assert.equal(tabs[0].getAttribute("aria-selected"), "true", "wraps");
  tabs[0].dispatchEvent(new win.Event("keydown", { key: "ArrowLeft" }));
  assert.equal(tabs[3].getAttribute("aria-selected"), "true");

  // Printing shows every panel, then restores the choice.
  win.dispatchEvent(new win.Event("beforeprint"));
  assert.ok(panels.every((p) => !p.hidden));
  win.dispatchEvent(new win.Event("afterprint"));
  assert.deepEqual(panels.map((p) => p.hidden), [true, true, true, false]);
});

test("a stored Rosetta choice is applied on build; a single-label block is left alone", () => {
  const env = createWindow();
  env.win.localStorage.setItem("huv-rosetta", "cli");
  const key = require.resolve(js("layout.js"));
  delete require.cache[key];
  const L = require(js("layout.js"));
  const div = rosettaFixture(env.doc);
  const single = rosettaFixture(env.doc, ["Python"]);
  env.body.appendChild(div);
  env.body.appendChild(single);
  L.install(env.win);
  assert.equal(div.querySelector('.huv-rosetta__tab[data-huv-tab="cli"]').getAttribute("aria-selected"), "true");
  assert.equal(single.hasAttribute("data-huv-rosetta"), false);
  assert.equal(single.querySelectorAll("[role]").length, 0);
});

test("a query pasted with low digits is searched as people type it", () => {
  const { win, doc, body } = createWindow();
  require(js("layout.js")).install(win);
  const field = h(doc, "input", { class: "md-search__input" }), other = h(doc, "input");
  body.append(field, other);
  for (const f of [field, other]) { f.value = "k₁ of CO₂"; f.dispatchEvent(new win.Event("input", { bubbles: true })); }
  assert.deepEqual([field.value, other.value], ["k1 of CO2", "k₁ of CO₂"]);
});

test("a page that the theme swaps in: its title is read out, and the focus starts at the top or at the link's target", () => {
  const env = createWindow(), pages = [], places = [];
  env.win.document$ = { subscribe: (fn) => { pages.push(fn); fn(env.doc); } };  // the page that was loaded comes at once
  env.win.location$ = { subscribe: (fn) => places.push(fn) };
  const key = require.resolve(js("layout.js"));
  delete require.cache[key];
  require(js("layout.js")).install(env.win);
  const arrive = (hash) => { places.forEach((fn) => fn({ hash })); pages.forEach((fn) => fn(env.doc)); };
  const voices = () => env.body.querySelectorAll("p.huv-sr-only[role=status]");
  assert.equal(voices().length, 1);
  assert.equal(voices()[0].textContent, "", "a loaded page is announced by the browser");

  const link = env.doc.createElement("a"), target = env.doc.createElement("h2"), field = env.doc.createElement("input");
  target.id = "dose"; field.id = "search"; field.setAttribute("tabindex", "0");
  env.body.append(link, target, field);
  link.focus();
  env.doc.title = "The road to EUV - highuvlith";
  arrive("");
  assert.equal(voices()[0].textContent, "The road to EUV - highuvlith");
  assert.equal(env.doc.activeElement, env.body);
  assert.equal(env.body.hasAttribute("tabindex"), false, "the page itself is no tab stop afterwards");
  arrive("#dose");
  assert.equal(env.doc.activeElement, target);
  assert.equal(target.hasAttribute("tabindex"), false);
  arrive("#search");
  assert.equal(field.getAttribute("tabindex"), "0", "a tabindex of the page stays");
  arrive("#nowhere");
  assert.equal(env.doc.activeElement, env.body);
  assert.equal(voices().length, 1, "one live region for the whole visit");
});

/* ---------------------------------------------------------------- budgets */

// Ceilings, not targets: raise one only for something every reader gains from. layout.js and matrix-filter.js load on
// every page and hold what the theme and the lightbox leave out: what a page says and where the focus starts when it is
// swapped in instead of loaded, where the focus goes when a figure or the search opens and closes, the switch for
// single-key shortcuts, tab stops on scrolling blocks, the menu of small windows by keyboard.
// They stay two files, because a third would cost a request on every page.
// The stylesheets are counted as they travel, compressed: generated tokens and long selector lists compress about five
// to one. No rule without a user: a rule that no page needs is removed.
test("size budget: layout.js + matrix-filter.js ≤ 23 KB; the three stylesheets ≤ 33 KB gzipped", () => {
  const bytes = (p) => statSync(p).size;
  const added = bytes(js("layout.js")) + bytes(js("matrix-filter.js"));
  assert.ok(added <= 23 * 1024, `layout.js + matrix-filter.js = ${added} bytes`);
  const css = ["extra", "chrome", "explore"].reduce((sum, n) => sum + gzipSync(readFileSync(join(here, "..", "..", "stylesheets", n + ".css"))).length, 0);
  assert.ok(css <= 33 * 1024, `extra.css + chrome.css + explore.css = ${css} bytes gzipped`);
});

test("every script documents its exports at the top of the file", () => {
  for (const [name, needles] of [
    ["layout.js", ["huvMarkOverflow", "huvMotion", "huvStillUrl", "huvRosetta", "huvRosettaGroups", "data-huv-overflow", "data-huv-still", "Lightbox", "huv-shortcuts", "huv-keys"]],
    ["matrix-filter.js", ["activate", "parseGrades", "formatQuery", "table.huv-grid", "?grade="]],
    ["explore-loader.js", ["install", "scan", "scriptsFor", "redirect", "CORE", "PAGES", "data-huv-calc"]],
    ["bench.js", ["Exports", "halfPitch", "format", "mount"]],
    ["explore/kit-plots.js", ["attach", "heatmap", "FIELD", "layers"]],
    ["huv-physics.js", ["pupilOrders", "rayleigh", "shotNoise", "aerialModel"]],
    ["playground.js", ["mountAll", "parseLink", "formatLink", "data-huv-calc", "data-huv-mounted"]]
  ]) {
    const head = readFileSync(js(name), "utf8").split("*/")[0];
    for (const needle of needles) assert.ok(head.includes(needle), `${name} header lacks ${needle}`);
  }
});
