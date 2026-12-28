// Tests for docs/javascripts/explore-loader.js: which scripts a page loads (none without a placeholder), once-only
// loading across page views, kit-plots.js only for explorers that need it, the failure path (message, fallback
// figure kept), and the redirect of old ?calc= deep links (with a fake location).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { createWindow, h } from "./dom.test.mjs";
import { js, Physics } from "./harness.mjs";

const require = createRequire(import.meta.url);
const BASE = "/highuvlith/javascripts/";

function fresh(name) {
  delete require.cache[require.resolve(js(name))];
  return require(js(name));
}

/* A page with placeholders, a loader whose load(url) records the URL and evaluates the matching module. */
function setup({ calcs = [], search = "", pathname = "/highuvlith/playground/", missing = [], modules = {} } = {}) {
  const env = createWindow({ search, pathname });
  const { win, doc, body } = env;
  const roots = calcs.map((name) => {
    const fig = h(doc, "figure");
    const root = h(doc, "div", { class: "huv-calc", "data-huv-calc": name });
    body.append(fig, root);
    return { name, root, fig };
  });
  const loaded = [];
  const replaced = [];
  win.location.replace = (url) => replaced.push(url);
  const L = fresh("explore-loader.js");
  win.HUVExplore = L;
  function load(url) {
    loaded.push(url);
    const src = url.slice(BASE.length);
    if (missing.includes(src)) return Promise.reject(new Error("could not load " + url));
    if (src === "huv-physics.js") win.HUVPhysics = Physics;
    else if (src === "playground.js") { win.HUVPlayground = fresh("playground.js"); win.HUVPlayground.install(win); }
    else if (src === "explore/kit-plots.js") require(js("explore/kit-plots.js")).attach(win.HUVPlayground);
    else if (modules[src]) { const m = modules[src]; win.HUVPlayground.register(m.name, m.init, m.meta); }
    return Promise.resolve();
  }
  L.install(win, { base: BASE, load, manual: true });
  return Object.assign(env, { L, roots, loaded, replaced });
}

const demo = () => fresh("tests/fixtures/kitdemo.js");
const plain = (name) => ({ name, meta: { title: name }, init: (root, link, kit) => { kit.card(root, name); } });

test("scriptsFor: physics and the kit, then one script per explorer that is not a core widget", () => {
  const L = fresh("explore-loader.js");
  assert.deepEqual(L.scriptsFor(["rayleigh", "talbot", "aerial"]), ["huv-physics.js", "playground.js", "explore/talbot.js"]);
  assert.deepEqual(Object.keys(L.CORE), ["rayleigh", "shotnoise", "aerial"]);
  assert.equal(L.PAGES.thinfilm, "playground/thin-film/");
  assert.equal(L.PAGES.tools, "history/tool-data/");
  assert.equal(Object.keys(L.PAGES).length, 13, "one page for every explorer");
});

test("a page without a placeholder loads nothing", async () => {
  const env = setup();
  assert.equal(await env.L.scan(), true);
  assert.deepEqual(env.loaded, []);
});

test("a page with core widgets loads physics then playground.js, mounts, and never loads twice", async () => {
  const env = setup({ calcs: ["rayleigh", "shotnoise"] });
  await env.L.scan();
  assert.deepEqual(env.loaded, [BASE + "huv-physics.js", BASE + "playground.js"]);
  assert.equal(env.doc.querySelectorAll("[data-huv-mounted]").length, 2);
  assert.equal(env.doc.querySelectorAll(".huv-calc__loading").length, 0, "the loading line is removed on mount");
  assert.equal(env.roots[0].fig.hidden, true);
  // An instant-navigation page swap to a page with another widget:
  env.roots.forEach((r) => { r.root.remove(); r.fig.remove(); });
  env.body.append(h(env.doc, "div", { "data-huv-calc": "aerial" }));
  await env.L.scan();
  assert.equal(env.loaded.length, 2, "nothing new to load");
  assert.equal(env.doc.querySelectorAll("[data-huv-mounted]").length, 1);
});

test("explorer scripts load once each; kit-plots.js only when an explorer declares needs: plots", async () => {
  const env = setup({ calcs: ["window", "kitdemo", "window"], modules: { "explore/window.js": plain("window"), "explore/kitdemo.js": demo() } });
  await env.L.scan();
  assert.deepEqual(env.loaded.map((u) => u.slice(BASE.length)), ["huv-physics.js", "playground.js", "explore/window.js", "explore/kitdemo.js", "explore/kit-plots.js"]);
  assert.equal(env.doc.querySelectorAll("[data-huv-mounted]").length, 3);
  const env2 = setup({ calcs: ["window"], modules: { "explore/window.js": plain("window") } });
  await env2.L.scan();
  assert.ok(!env2.loaded.some((u) => u.includes("kit-plots")), "no kit-plots.js for an explorer that does not need it");
});

test("a failed explorer script: a message in its placeholder, its figure stays; the other widgets still mount", async () => {
  const env = setup({ calcs: ["talbot", "rayleigh"], missing: ["explore/talbot.js"] });
  await env.L.scan();
  const [talbot, rayleigh] = env.roots;
  assert.equal(talbot.root.getAttribute("data-huv-load"), "failed");
  assert.equal(talbot.root.hasAttribute("data-huv-mounted"), false);
  assert.match(talbot.root.querySelector(".huv-calc__message").textContent, /could not be loaded \(could not load \/highuvlith\/javascripts\/explore\/talbot\.js\)/);
  assert.equal(talbot.root.querySelector(".huv-calc__message").getAttribute("role"), "status");
  assert.equal(talbot.root.querySelectorAll(".huv-calc__loading").length, 0);
  assert.equal(talbot.fig.hidden, false, "the fallback figure stays visible");
  assert.equal(rayleigh.root.getAttribute("data-huv-mounted"), "true");
  // The next page view retries the failed script.
  await env.L.scan();
  assert.equal(env.loaded.filter((u) => u.endsWith("talbot.js")).length, 2);
  assert.equal(talbot.root.querySelectorAll(".huv-calc__message").length, 1, "one message, not one per attempt");
});

test("a failed kit load fails every placeholder; a script that registers nothing fails its own", async () => {
  const env = setup({ calcs: ["rayleigh", "aerial"], missing: ["playground.js"] });
  assert.equal(await env.L.scan(), false);
  assert.equal(env.doc.querySelectorAll('[data-huv-load="failed"]').length, 2);
  const env2 = setup({ calcs: ["psm"], modules: {} });
  await env2.L.scan();
  assert.match(env2.roots[0].root.querySelector(".huv-calc__message").textContent, /not registered: psm/);
});

test("old deep links: ?calc=<name> without its placeholder goes to the explorer's page with the same query and hash", async () => {
  const env = setup({ search: "?calc=window&dose=30", pathname: "/highuvlith/playground/" });
  env.win.location.hash = "#try";
  assert.equal(await env.L.scan(), false);
  assert.deepEqual(env.replaced, ["/highuvlith/playground/process-window/?calc=window&dose=30#try"]);
  assert.deepEqual(env.loaded, [], "no script loaded before leaving");
  const tools = setup({ search: "?calc=tools", pathname: "/highuvlith/playground/" });
  await tools.L.scan();
  assert.deepEqual(tools.replaced, ["/highuvlith/history/tool-data/?calc=tools"]);
  const core = setup({ search: "?calc=rayleigh&preset=euv", pathname: "/highuvlith/playground/" });
  await core.L.scan();
  assert.deepEqual(core.replaced, ["/highuvlith/playground/resolution/?calc=rayleigh&preset=euv"]);
});

test("no redirect when the placeholder is on the page, for unknown names, or onto the page itself", async () => {
  const here = setup({ calcs: ["rayleigh"], search: "?calc=rayleigh" });
  await here.L.scan();
  assert.deepEqual(here.replaced, []);
  const unknown = setup({ search: "?calc=nope" });
  await unknown.L.scan();
  assert.deepEqual(unknown.replaced, []);
  const proto = setup({ search: "?calc=constructor" });
  await proto.L.scan();
  assert.deepEqual(proto.replaced, []);
  const self = setup({ search: "?calc=window", pathname: "/highuvlith/playground/process-window/" });
  await self.L.scan();
  assert.deepEqual(self.replaced, [], "a page that lost its placeholder does not loop");
});

test("install(): base from the loader's own script src; scans on document$ for every page view", () => {
  const { win, doc } = createWindow();
  const s = doc.createElement("script");
  s.setAttribute("src", "https://example.test/highuvlith/javascripts/explore-loader.js");
  doc.head.appendChild(s);
  const subs = [];
  win.document$ = { subscribe: (fn) => subs.push(fn) };
  const L = fresh("explore-loader.js");
  const urls = [];
  L.install(win, { load: (u) => { urls.push(u); return Promise.reject(new Error("x")); } });
  assert.equal(subs.length, 1);
  doc.body.appendChild(h(doc, "div", { "data-huv-calc": "rayleigh" }));
  subs[0]();
  assert.equal(urls[0], "https://example.test/highuvlith/javascripts/huv-physics.js");
});

test("a failed explorer is not held back: its message shows, and the static picture shows at once", () => {
  const css = readFileSync(js("../stylesheets/explore.css"), "utf8");
  const held = css.split("\n").filter((l) => l.includes(":not([data-huv-mounted]") && /display: none|animation/.test(l));
  assert.equal(held.length, 2, "the box and the picture before it");
  for (const rule of held) assert.ok(rule.includes(".huv-calc:not([data-huv-mounted], [data-huv-load])"), rule);
});
