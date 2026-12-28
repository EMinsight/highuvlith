// Tests for docs/javascripts/mathjax.js: MathJax (pinned) is requested only on pages with .arithmatex,
// at most once, and every later page with math is typeset exactly once (instant navigation).
// Run: node --test docs/javascripts/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, "..", "mathjax.js"), "utf8");
const SCRIPT = "https://example.org/highuvlith/javascripts/mathjax.js";
const PINNED = "https://example.org/highuvlith/assets/vendor/mathjax-3.2.2/tex-mml-chtml.js";

/* A page stub: `math` says whether the current page holds .arithmatex; document$ replays like Material's. */
function load({ math = false, documentStream = true, readyState = "complete", narrow = false, boxes = [] } = {}) {
  const appended = [];
  const subscribers = [];
  const listeners = {};
  const page = { math, root: [], styles: [], kept: [] };
  const document = {
    readyState,
    currentScript: { src: SCRIPT },
    head: { appendChild: (el) => appended.push(el), querySelectorAll: () => page.styles.slice() },
    body: { appendChild: (el) => { page.styles.splice(page.styles.indexOf(el), 1); page.kept.push(el); } },
    documentElement: { classList: { add: (name) => page.root.push(name) } },
    createElement: (tag) => ({ tagName: tag.toUpperCase() }),
    querySelector: (sel) => (sel === ".arithmatex" && page.math ? {} : null),
    querySelectorAll: (sel) => (sel === "div.arithmatex[data-huv-narrow]" ? boxes : []),
    addEventListener: (type, fn) => { listeners[type] = fn; },
  };
  const window = { addEventListener() {}, setTimeout, clearTimeout, getComputedStyle: () => ({}), matchMedia: () => ({ matches: narrow }) };
  const ctx = { window, document, console, URL };
  if (documentStream) ctx.document$ = { subscribe: (fn) => { subscribers.push(fn); fn(document); } };
  vm.createContext(ctx);
  vm.runInContext(SRC, ctx);
  const navigate = (hasMath) => { page.math = hasMath; subscribers.forEach((fn) => fn(document)); };
  return { ctx, window, appended, navigate, listeners, page };
}

/* What MathJax leaves on window.MathJax once its startup has run. */
function mathJaxReady(window) {
  const calls = { typeset: 0, clear: 0 };
  Object.assign(window.MathJax, {
    startup: Object.assign(window.MathJax.startup, { output: { clearCache() { calls.clear++; } } }),
    typesetClear() {},
    texReset() {},
    typesetPromise() { calls.typeset++; return { then() {} }; },
  });
  return calls;
}

test("the configuration keeps the arithmatex recipe", () => {
  const { window } = load();
  assert.equal(JSON.stringify(window.MathJax.tex.inlineMath), JSON.stringify([["\\(", "\\)"]])); // cross-realm arrays
  assert.equal(JSON.stringify(window.MathJax.tex.displayMath), JSON.stringify([["\\[", "\\]"]]));
  assert.equal(window.MathJax.options.processHtmlClass, "arithmatex");
  assert.equal(typeof window.MathJax.startup.pageReady, "function");
});

test("the site serves the file it asks for", () => {
  assert.ok(existsSync(join(here, "..", "..", new URL(PINNED).pathname.replace("/highuvlith/", ""))));
});

test("a page without math requests nothing", () => {
  const { appended } = load({ math: false });
  assert.equal(appended.length, 0);
});

test("a page with math requests the pinned MathJax once, asynchronously", () => {
  const { appended, navigate } = load({ math: true });
  assert.equal(appended.length, 1);
  assert.equal(appended[0].tagName, "SCRIPT");
  assert.equal(appended[0].src, PINNED);
  assert.equal(appended[0].async, true);
  navigate(true); // instant navigation while MathJax is still loading: its startup typesets the current page
  assert.equal(appended.length, 1, "never a second request");
});

test("a MathJax that cannot be loaded is reported, so that the source of the formulas shows at once", () => {
  const { appended, page } = load({ math: true });
  assert.deepEqual(page.root, []);
  appended[0].onerror();
  assert.deepEqual(page.root, ["huv-no-mathjax"]);
  const css = readFileSync(join(here, "..", "..", "stylesheets", "extra.css"), "utf8");
  assert.equal(css.match(/html:not\(\.huv-no-mathjax\) \.md-typeset (?:span|div)\.arithmatex:not\(:has\(mjx-container, mjx-test\)\) \{ animation: huv-wait-/g).length, 2);
});

test("on a narrow screen a wide formula is typeset from its form in lines", () => {
  const box = (set) => ({ textContent: "\\[a\\]", getAttribute: () => "b", querySelector: () => (set ? {} : null) });
  const wide = [box(false)], phone = [box(false), box(true)];
  load({ math: true, boxes: wide });
  load({ math: true, boxes: phone, narrow: true });
  assert.deepEqual([...wide, ...phone].map((b) => b.textContent), ["\\[a\\]", "\\[b\\]", "\\[a\\]"], "one already set stays");
});

test("instant navigation: no math, then math, requests MathJax on the second page", () => {
  const { appended, navigate } = load({ math: false });
  navigate(false);
  assert.equal(appended.length, 0);
  navigate(true);
  assert.equal(appended.length, 1);
  assert.equal(appended[0].src, PINNED);
});

test("once MathJax runs, each later page with math is typeset exactly once and pages without are skipped", () => {
  const { window, appended, navigate } = load({ math: true });
  const calls = mathJaxReady(window);
  navigate(true);
  assert.equal(calls.typeset, 1);
  assert.equal(calls.clear, 1);
  navigate(false);
  assert.equal(calls.typeset, 1, "no typeset on a page without math");
  navigate(true);
  assert.equal(calls.typeset, 2);
  assert.equal(appended.length, 1);
});

test("without Material's document$ the loader still runs (DOMContentLoaded or at once)", () => {
  const late = load({ math: true, documentStream: false, readyState: "loading" });
  assert.equal(late.appended.length, 0);
  late.listeners.DOMContentLoaded();
  assert.equal(late.appended.length, 1);
  const now = load({ math: true, documentStream: false, readyState: "complete" });
  assert.equal(now.appended.length, 1);
});

test("the styles of the formula menu move to the body, where a swap of pages leaves them", async () => {
  const { window, page } = load({ math: true });
  const sheet = (text) => ({ textContent: text });
  const own = sheet("\nmjx-container { }"), menu = sheet(".CtxtMenu_Menu {  position:absolute; }"), info = sheet("\n.CtxtMenu_InfoClose {  top:.2em; }");
  page.styles.push(own, menu, info);
  window.MathJax.startup.defaultPageReady = () => Promise.resolve();
  await window.MathJax.startup.pageReady();
  assert.deepEqual(page.kept, [menu, info]);
  assert.deepEqual(page.styles, [own], "MathJax renews the styles of the formulas itself");
});
