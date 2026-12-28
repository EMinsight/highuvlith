// Tests for docs/javascripts/diagrams.js: the mermaid stand-in. The drawing itself is checked in the browser
// (scripts/qa_site.mjs). Run: node --test docs/javascripts/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, "..", "diagrams.js"), "utf8");
const FILE = "assets/vendor/mermaid-11.17.2/mermaid.min.js";

function load(mermaid) {
  const appended = [];
  const page = { sources: [], listeners: [] };
  const document = {
    readyState: "complete", currentScript: { src: "https://example.org/highuvlith/javascripts/diagrams.js" },
    head: { appendChild: (el) => appended.push(el) }, createElement: () => ({}),
    querySelector: () => null, body: { querySelectorAll: () => [] }, documentElement: {},
    querySelectorAll: () => page.sources, contains: (el) => page.sources.includes(el),
    addEventListener: (type, fn) => page.listeners.push([type, fn]),
    removeEventListener: (type, fn) => { page.listeners = page.listeners.filter((l) => l[1] !== fn); },
  };
  const getComputedStyle = () => ({ fontSize: "20px" });
  const window = { mermaid };
  const ctx = vm.createContext({ window, document, getComputedStyle, URL, Promise, Error, MutationObserver: class { observe() {} disconnect() {} } });
  vm.runInContext(SRC, ctx);
  /* a diagram in <details>; `open` as the reader leaves it */
  const fold = (text) => { const pre = { textContent: text, open: false, closest: () => (pre.open ? null : {}) }; page.sources.push(pre); return pre; };
  const toggle = async () => { page.listeners.filter((l) => l[0] === "toggle").forEach((l) => l[1]()); await null; await null; };
  return { window, appended, page, fold, toggle };
}

test("nothing is requested before a diagram is rendered, then the vendored file once", async () => {
  const { window, appended } = load();
  const calls = [];
  window.mermaid.initialize({ theme: "base", themeCSS: ".node{}" });
  assert.equal(appended.length, 0);
  const both = Promise.all([window.mermaid.render("a", "graph LR"), window.mermaid.render("b", "graph TD")]);
  await null;
  assert.equal(appended.length, 1);
  assert.equal(appended[0].src, "https://example.org/highuvlith/" + FILE);
  assert.ok(existsSync(join(here, "..", "..", FILE)), "the site serves the file it asks for");
  window.mermaid = { initialize: (o) => calls.push(o), render: async (id) => ({ svg: id }) }; // what the library does on load
  appended[0].onload();
  assert.deepEqual((await both).map((r) => r.svg), ["a", "b"]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].theme, "base", "Material's configuration reaches the library");
  assert.match(calls[0].themeCSS, /^\.node\{\}.*\.labelBkg\{/, "with this site's additions after Material's styles");
  assert.equal(calls[0].themeVariables.fontSize, "14px", "its words are the size of a caption");
  assert.ok(calls[0].flowchart.rankSpacing < 50, "and its boxes stand closer than mermaid's own 50 px");
});

test("a failed download rejects, so the source text stays on the page", async () => {
  const { window, appended } = load();
  const drawing = window.mermaid.render("a", "graph LR");
  await null;
  appended[0].onerror();
  await assert.rejects(drawing, /did not load/);
});

test("a mermaid that is already there is left alone", () => {
  const own = { render() {} };
  assert.equal(load(own).window.mermaid, own);
});

test("a flowchart in a closed <details> waits for the reader, and the library with it", async () => {
  const { window, appended, page, fold, toggle } = load();
  const first = fold("graph LR"), second = fold("graph TD");
  window.mermaid.initialize({});
  window.mermaid.render("a", "graph LR");
  const drawing = window.mermaid.render("b", "graph TD");
  await toggle(); // another <details> of the page
  assert.equal(appended.length, 0, "nothing is fetched for what nobody looks at");
  second.open = true;
  await toggle();
  assert.equal(appended.length, 1);
  window.mermaid = { initialize() {}, render: async (id) => ({ svg: id }) };
  appended[0].onload();
  assert.equal((await drawing).svg, "b");
  page.sources = []; // instant navigation has left the page: the first one is forgotten
  first.open = true;
  await toggle();
  assert.equal(page.listeners.length, 0);
});
