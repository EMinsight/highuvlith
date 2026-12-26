// Tests for docs/javascripts/mathjax.js: MathJax (pinned) is requested only on pages with .arithmatex,
// at most once, and every later page with math is typeset exactly once (instant navigation).
// Run: node --test docs/javascripts/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, "..", "mathjax.js"), "utf8");
const PINNED = "https://unpkg.com/mathjax@3.2.2/es5/tex-mml-chtml.js";

/* A page stub: `math` says whether the current page holds .arithmatex; document$ replays like Material's. */
function load({ math = false, documentStream = true, readyState = "complete" } = {}) {
  const appended = [];
  const subscribers = [];
  const listeners = {};
  const page = { math };
  const document = {
    readyState,
    head: { appendChild: (el) => appended.push(el) },
    createElement: (tag) => ({ tagName: tag.toUpperCase() }),
    querySelector: (sel) => (sel === ".arithmatex" && page.math ? {} : null),
    querySelectorAll: () => [],
    addEventListener: (type, fn) => { listeners[type] = fn; },
  };
  const window = { addEventListener() {}, setTimeout, clearTimeout, getComputedStyle: () => ({}) };
  const ctx = { window, document, console };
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
