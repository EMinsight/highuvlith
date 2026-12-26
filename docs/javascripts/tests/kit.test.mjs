// Tests for the explorer kit v2 in playground.js and explore/kit-plots.js: registration and mounting, the toolbar
// (reset, copy link, scenarios), fields, the plot readout, linePlot layers, the heat map, cleanup across mounts,
// and the size budgets of the explorer scripts. The fixture explorer is tests/fixtures/kitdemo.js.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readdirSync, statSync } from "node:fs";
import { h } from "./dom.test.mjs";
import { change, click, field, freshKit, input, js, key, mountExplorer, tiles } from "./harness.mjs";

const require = createRequire(import.meta.url);
const DEMO = js("tests/fixtures/kitdemo.js");

function placeholder(env, name, withFigure) {
  const fig = withFigure ? h(env.doc, "figure") : null;
  const root = h(env.doc, "div", { class: "huv-calc", "data-huv-calc": name });
  if (fig) env.body.appendChild(fig);
  env.body.appendChild(root);
  return { root, fig };
}

/* ---------------------------------------------------------------- registration and mounting */

test("kit exposes every building block of the brief", () => {
  const { PG } = freshKit();
  for (const name of ["el", "rangeField", "selectField", "checkField", "tiles", "message", "table", "controls", "card", "hint", "legend",
    "linePlot", "announcer", "scheduler", "updater", "linkFields", "presetDefault", "presetById", "presetOptions", "seriesColor", "palette",
    "watch", "fixed", "sig", "sci", "percent", "nm", "minus", "group", "dataTable", "layout", "flag", "ticks", "logTicks"]) {
    assert.equal(typeof PG.kit[name], "function", name);
  }
  assert.equal(PG.kit.heatmap, undefined, "the heat map arrives with explore/kit-plots.js");
  require(js("explore/kit-plots.js")).attach(PG);
  assert.equal(typeof PG.kit.heatmap, "function");
  assert.deepEqual(Object.keys(PG.WIDGETS).sort(), ["aerial", "rayleigh", "shotnoise"], "the core widgets register themselves");
});

test("register(): init(root, link, kit) runs once per placeholder; its cleanup runs when the root leaves the page", () => {
  const env = freshKit();
  const { PG, win, doc } = env;
  const a = placeholder(env, "custom", true);
  PG.install(win);
  const calls = [];
  let cleaned = 0;
  PG.register("custom", (root, link, kit) => {
    calls.push([root, link.calc, kit === PG.kit]);
    kit.card(root, "Custom");
    return () => { cleaned++; };
  }, { title: "Custom" });
  assert.equal(calls.length, 1, "register after install mounts at once");
  assert.deepEqual(calls[0], [a.root, null, true]);
  assert.equal(a.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(a.fig.hidden, true, "fallback hidden");
  assert.ok(a.root.querySelector(".huv-toolbar button"), "every explorer gets a toolbar");
  PG.mountAll();
  assert.equal(calls.length, 1, "mountAll is idempotent");
  assert.equal(cleaned, 0);
  a.root.remove(); // an instant-navigation page swap
  const b = placeholder(env, "custom");
  PG.mountAll();
  assert.equal(cleaned, 1, "the old widget was cleaned up");
  assert.equal(calls.length, 2);
  assert.equal(calls[1][0], b.root);
  assert.equal(doc.querySelectorAll("[data-huv-mounted]").length, 1);
});

test("a widget that needs kit-plots waits for it; a widget that throws shows a message and its figure again", () => {
  const env = freshKit();
  const { PG, win } = env;
  const p = placeholder(env, "needy", true);
  const bad = placeholder(env, "broken", true);
  PG.install(win);
  let ran = 0;
  PG.register("needy", (root, link, kit) => { ran++; kit.heatmap({ root, label: "x", xLabel: "x", yLabel: "y" }); }, { needs: ["plots"] });
  assert.equal(ran, 0);
  assert.equal(p.root.hasAttribute("data-huv-mounted"), false, "not mounted before kit-plots.js");
  require(js("explore/kit-plots.js")).attach(PG);
  PG.mountAll();
  assert.equal(ran, 1);
  PG.register("broken", () => { throw new Error("boom"); });
  assert.match(bad.root.querySelector(".huv-calc__message").textContent, /failed to start: boom/);
  assert.equal(bad.fig.hidden, false, "fallback figure shown again");
  assert.equal(bad.fig.getAttribute("data-huv-fallback"), "failed");
  win.dispatchEvent(new win.Event("afterprint"));
  assert.equal(bad.fig.hidden, false, "printing does not hide a failed widget's figure");
});

test("cleanup across two mounts: resize observers are disconnected, nothing is mounted twice", () => {
  const env = freshKit();
  const { PG, win, doc } = env;
  const first = ["rayleigh", "shotnoise"].map((n) => placeholder(env, n).root);
  PG.install(win);
  win.flushFrames();
  assert.equal(win.resizeObserverCount(), 2);
  first.forEach((r) => r.remove());
  placeholder(env, "aerial");
  PG.mountAll();
  win.flushFrames();
  assert.equal(win.resizeObserverCount(), 1, "only the new page's widget observes");
  assert.equal(doc.querySelectorAll("canvas").length, 1, "no stale canvases");
});

/* ---------------------------------------------------------------- toolbar */

test("toolbar: Reset returns to the opening state and clears the link; scenarios apply and become deep links", () => {
  const env = freshKit({ pathname: "/highuvlith/playground/resolution/" });
  const { PG, win } = env;
  const { root } = placeholder(env, "rayleigh");
  PG.install(win);
  win.flushFrames();
  const k1 = field(root, "Process factor");
  input(env, k1, "0.4");
  win.flushFrames();
  assert.equal(tiles(root)["Half-pitch R = k₁λ/NA"], "83 nm");
  assert.match(win.history.entries.at(-1), /calc=rayleigh&preset=arf&k1=0\.4/);
  const buttons = root.querySelectorAll(".huv-toolbar button");
  assert.deepEqual(buttons.map((b) => b.textContent), ["Shorter wavelength", "Open the aperture", "The index wall", "Immersion's depth of focus", "Below the floor", "Reset", "Copy link"]);
  const scenarioGroup = root.querySelector(".huv-toolbar__scenarios");
  assert.equal(scenarioGroup.getAttribute("role"), "group");
  assert.equal(scenarioGroup.getAttribute("aria-label"), "Guided scenarios");
  // Scenario
  click(env, buttons[0]);
  assert.equal(tiles(root)["Half-pitch R = k₁λ/NA"], "12.3 nm");
  assert.equal(field(root, "Process factor").value, "0.3", "a scenario starts from the opening state");
  assert.equal(root.querySelector(".huv-scenario-note").hidden, false);
  assert.equal(buttons[0].getAttribute("aria-current"), "true");
  assert.equal(win.history.entries.at(-1), "/highuvlith/playground/resolution/?calc=rayleigh&scenario=wavelength");
  assert.equal(root.querySelector(".huv-toolbar"), buttons[0].closest(".huv-toolbar"), "the toolbar survives a restart");
  assert.equal(root.querySelectorAll("fieldset.huv-calc__fieldset").length, 1);
  assert.equal(root.querySelectorAll("canvas").length, 1, "the old plot is gone");
  // An edit after a scenario keeps the note but releases the button and writes explicit values.
  input(env, field(root, "Process factor"), "0.35");
  win.flushFrames();
  assert.equal(buttons[0].hasAttribute("aria-current"), false);
  assert.match(win.history.entries.at(-1), /calc=rayleigh&preset=euv&k1=0\.35/);
  // Reset
  click(env, buttons[5]);
  assert.equal(tiles(root)["Half-pitch R = k₁λ/NA"], "62.3 nm");
  assert.equal(root.querySelector(".huv-scenario-note").hidden, true);
  assert.equal(win.history.entries.at(-1), "/highuvlith/playground/resolution/", "the query is cleared");
  assert.equal(win.resizeObserverCount(), 1, "restarts disconnect the old observers");
});

test("toolbar: Copy link copies the current state and announces it; without a clipboard it selects a text field", async () => {
  const env = freshKit({ pathname: "/highuvlith/playground/shot-noise/" });
  const { PG, win } = env;
  const { root } = placeholder(env, "shotnoise");
  win.location.origin = "https://example.test";
  PG.install(win);
  win.flushFrames();
  const copy = root.querySelectorAll(".huv-toolbar button").find((b) => b.textContent === "Copy link");
  const url = root.querySelector(".huv-toolbar__url");
  // No clipboard: the fallback field shows the link of the opening state.
  click(env, copy);
  assert.equal(url.hidden, false);
  assert.equal(url.value, "https://example.test/highuvlith/playground/shot-noise/?calc=shotnoise");
  assert.equal(env.doc.activeElement, url);
  // With a clipboard, after an edit:
  const copied = [];
  win.navigator = { clipboard: { writeText: (t) => { copied.push(t); return Promise.resolve(); } } };
  input(env, field(root, "Dose"), "60");
  win.flushFrames();
  copy.dispatchEvent(new win.Event("click"));
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(copied[0], "https://example.test/highuvlith/playground/shot-noise/?calc=shotnoise&preset=euv&dose=60");
  const status = root.querySelector(".huv-toolbar__status");
  assert.equal(status.getAttribute("role"), "status");
  assert.equal(status.textContent, "Link copied");
  assert.equal(url.hidden, true);
  // A scenario link is copied as a scenario link.
  click(env, root.querySelector(".huv-btn--scenario"));
  copy.dispatchEvent(new win.Event("click"));
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(copied[1], "https://example.test/highuvlith/playground/shot-noise/?calc=shotnoise&scenario=wavelength");
});

test("a scenario deep link plus explicit parameters: the explicit values win, the note shows", () => {
  const env = mountExplorer(DEMO, { search: "?calc=kitdemo&scenario=shallow&level=0.7" });
  assert.equal(field(env.root, "Decay length").value, "40");
  assert.equal(field(env.root, "Contour level").value, "0.7");
  assert.match(env.root.querySelector(".huv-scenario-note").textContent, /^Shallow decay: /);
});

/* ---------------------------------------------------------------- fields */

test("fields: sliders speak their unit; a bad number is described in words, then clamped", () => {
  const env = mountExplorer(DEMO);
  const range = field(env.root, "Period");
  assert.equal(range.getAttribute("aria-valuetext"), "200 nm");
  input(env, range, "250");
  assert.equal(range.getAttribute("aria-valuetext"), "250 nm");
  const number = range.parentNode.querySelector("input[type='number']");
  input(env, number, "9999");
  const error = range.closest(".huv-field").querySelector(".huv-field__error");
  assert.equal(number.getAttribute("aria-invalid"), "true");
  assert.equal(error.textContent, "Enter a number from 50 to 400 nm.");
  assert.ok(number.getAttribute("aria-describedby").split(" ").includes(error.id));
  assert.equal(error.getAttribute("aria-live"), "polite");
  change(env, number);
  assert.equal(number.value, "400");
  assert.equal(number.hasAttribute("aria-invalid"), false);
  assert.equal(error.textContent, "");
  const groups = env.root.querySelectorAll("form.huv-calc__controls > fieldset.huv-group");
  assert.deepEqual(groups.map((g) => g.querySelector("legend").textContent), ["Pattern", "Display"]);
});

/* ---------------------------------------------------------------- plots */

test("the plot readout is a focusable range input: valuetext follows the crosshair, Escape hides the readout", () => {
  const env = freshKit();
  const { PG, win } = env;
  const { root } = placeholder(env, "rayleigh");
  PG.install(win);
  win.flushFrames();
  const probe = root.querySelector(".huv-plot__probe");
  const tooltip = root.querySelector(".huv-tooltip");
  assert.equal(probe.getAttribute("type"), "range");
  assert.equal(probe.getAttribute("aria-label"), "Read values along numerical aperture NA");
  assert.equal(probe.getAttribute("max"), "100");
  assert.equal(root.querySelector(".huv-plot canvas").hasAttribute("tabindex"), false, "the canvas is not a tab stop");
  probe.focus();
  assert.equal(tooltip.hidden, false);
  input(env, probe, "0");
  assert.match(probe.getAttribute("aria-valuetext"), /^NA = 0\.05 at λ = 193 nm: half-pitch R 1,158 nm/);
  key(env, probe, "ArrowRight", { shiftKey: true });
  assert.equal(probe.value, "5", "Shift+arrow moves 5 % of the axis");
  key(env, probe, "Escape");
  assert.equal(tooltip.hidden, true);
  // Pointer: the nearest sample to the pointer (the shim's canvas is 480 px wide).
  const canvas = root.querySelector(".huv-plot canvas");
  canvas.dispatchEvent(new win.Event("pointermove", { clientX: 470, clientY: 100 }));
  assert.equal(tooltip.hidden, false);
  assert.match(tooltip.textContent, /^NA = 1\.70/);
  canvas.dispatchEvent(new win.Event("pointerleave", { pointerType: "mouse" }));
  assert.equal(tooltip.hidden, true);
});

test("linePlot layers: bands, polygons, labelled refs, direct labels, scatter markers; a toggle legend hides a series", () => {
  const env = mountExplorer(DEMO);
  const plots = env.root.querySelectorAll(".huv-plot:not(.huv-plot--heat)");
  const calls = plots[0].querySelector("canvas").getContext("2d").calls;
  const texts = calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
  for (const t of ["window", "contour level", "p/2", "profile"]) assert.ok(texts.includes(t), "draws " + t);
  assert.ok(calls.some((c) => c[0] === "strokeText" && c[1] === "profile"), "direct labels get a halo");
  assert.ok(calls.filter((c) => c[0] === "fill").length >= 2, "band and polygon filled");
  const toggles = plots[0].querySelectorAll(".huv-legend--toggle button");
  assert.deepEqual(toggles.map((b) => [b.textContent, b.getAttribute("aria-pressed")]), [["profile", "true"], ["±10 % band", "true"]]);
  const probe = plots[0].querySelector(".huv-plot__probe");
  probe.focus();
  assert.match(probe.getAttribute("aria-valuetext"), /profile/);
  click(env, toggles[0]);
  assert.equal(toggles[0].getAttribute("aria-pressed"), "false");
  probe.focus();
  assert.doesNotMatch(probe.getAttribute("aria-valuetext"), /profile/, "a hidden series leaves the readout");
  // Scatter (no data.x): the probe walks the points sorted by x; toggling a group re-counts them.
  const scatter = plots[1];
  const sp = scatter.querySelector(".huv-plot__probe");
  assert.equal(sp.getAttribute("max"), "3");
  input(env, sp, "0");
  assert.equal(sp.getAttribute("aria-valuetext"), "Tool A (1990): dry 500 nm");
  input(env, sp, "3");
  assert.equal(sp.getAttribute("aria-valuetext"), "Tool D (2019): euv 13 nm");
  const sCalls = scatter.querySelector("canvas").getContext("2d").calls;
  assert.ok(sCalls.some((c) => c[0] === "fillText" && c[1] === "Tool C"), "point labels drawn");
  click(env, scatter.querySelectorAll(".huv-legend--toggle button")[1]);
  assert.equal(sp.getAttribute("max"), "2", "the wet group is hidden");
  // Nearest point in 2-D by pointer.
  const canvas = scatter.querySelector("canvas");
  sCalls.length = 0;
  env.PG.mountAll();
  input(env, sp, "0");
  const ring = sCalls.filter((c) => c[0] === "arc").at(-1);
  canvas.dispatchEvent(new env.win.Event("pointermove", { clientX: ring[1] + 3, clientY: ring[2] - 2 }));
  assert.match(scatter.querySelector(".huv-tooltip").textContent, /^Tool A/);
});

test("bands, polygons or scatter without kit-plots.js fail loudly (declare meta.needs)", () => {
  const env = freshKit();
  const { PG, win } = env;
  const { root } = placeholder(env, "nofit");
  PG.install(win);
  PG.register("nofit", (r, link, kit) => {
    const plot = kit.linePlot({ root: r, label: "x", xLabel: "x", panels: [{ yLabel: "y" }], readout: () => ({ title: "", rows: [] }) });
    r.appendChild(plot.node);
    plot.set({ x: [0, 1], xmin: 0, xmax: 1, panels: [{ min: 0, max: 1, series: [], bands: [{ lower: [0, 0], upper: [1, 1] }] }] });
  });
  assert.match(root.querySelector(".huv-calc__message").textContent, /meta\.needs = \["plots"\]/);
});

test("heatmap: one ImageData through drawImage, viridis ends, transparent gaps, contour, colour bar, two probes, table", () => {
  const env = mountExplorer(DEMO);
  const heat = env.root.querySelector(".huv-plot--heat");
  const canvas = heat.querySelector("canvas");
  assert.equal(canvas.getAttribute("role"), "img");
  assert.match(canvas.getAttribute("aria-label"), /^Pattern map, period 200 nm/);
  const calls = canvas.getContext("2d").calls;
  assert.equal(calls.filter((c) => c[0] === "drawImage").length >= 1, true);
  // Paint a tiny field directly to check the pixels.
  const kit = env.kit;
  const root = env.doc.createElement("div");
  const hm = kit.heatmap({ root, label: "t", xLabel: "x", yLabel: "y", zLabel: "z" });
  hm.set({ nx: 3, ny: 2, z: [0, 0.5, 1, NaN, 1, 0], xmin: 0, xmax: 3, ymin: 0, ymax: 2, zmin: 0, zmax: 1, contour: 0.5 });
  const draws = hm.canvas.getContext("2d").calls;
  const off = draws.find((c) => c[0] === "drawImage")[1];
  const img = off.getContext("2d").image;
  const px = (ix, iyFromTop) => Array.from(img.data.slice((iyFromTop * 3 + ix) * 4, (iyFromTop * 3 + ix) * 4 + 4));
  // Row iy = 0 (ymin) is the bottom row of the image.
  assert.deepEqual(px(0, 1), [0x44, 0x01, 0x54, 255], "z = zmin is viridis' first stop");
  assert.deepEqual(px(2, 1), [0xfd, 0xe7, 0x25, 255], "z = zmax is viridis' last stop");
  assert.equal(px(0, 0)[3], 0, "NaN is transparent");
  assert.ok(draws.some((c) => c[0] === "fillRect"), "colour bar painted");
  assert.ok(draws.filter((c) => c[0] === "stroke").length >= 2, "contour: halo and line");
  const [xp, yp] = hm.probes;
  assert.equal(xp.getAttribute("aria-label"), "Read values along x");
  assert.equal(yp.getAttribute("aria-label"), "Read values along y");
  assert.equal(xp.getAttribute("max"), "2");
  input(env, xp, "2");
  input(env, yp, "0");
  assert.equal(yp.getAttribute("aria-valuetext"), "x 2.5, y 0.5: z 1", "default readout: cell centre and z");
  // The fixture's data table.
  const details = env.root.querySelectorAll("details.huv-calc__data");
  assert.deepEqual(details.map((d) => d.querySelector("summary").textContent), ["Show the map as a table", "Show the profile as a table", "Show the tools as a table"]);
  const rows = details[0].querySelectorAll("tbody tr");
  assert.equal(rows.length, 6);
  assert.equal(details[0].querySelectorAll("thead th").length, 6, "corner + 5 sampled x");
});

/* ---------------------------------------------------------------- the fixture as a whole + budgets */

test("the fixture explorer mounts like a real one: deep link round trip, no failure, fallback hidden", () => {
  const env = mountExplorer(DEMO, { search: "?calc=kitdemo&period=120&band=0" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  assert.equal(env.root.querySelectorAll(".huv-calc__message:not([hidden])").length, 0);
  assert.equal(field(env.root, "Show the band").checked, false);
  assert.equal(tiles(env.root)["Fringes in view"], "6.67");
  input(env, field(env.root, "Period"), "100");
  env.win.flushFrames();
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=kitdemo&period=100&band=0");
  assert.equal(env.mod.physics.profile({ period: 200, decay: 1 }, 0), 1, "the physics is importable without a DOM");
});

test("size budgets: explore-loader.js ≤ 5 KB; every explore/*.js ≤ 36 KB", () => {
  const loader = statSync(js("explore-loader.js")).size;
  assert.ok(loader <= 5 * 1024, `explore-loader.js = ${loader} bytes`);
  for (const f of readdirSync(js("explore")).filter((n) => n.endsWith(".js"))) {
    const size = statSync(js("explore/" + f)).size;
    assert.ok(size <= 36 * 1024, `explore/${f} = ${size} bytes`);
  }
});

test("the kit's own scripts document their exports at the top of the file (the layout.test.mjs convention)", async () => {
  const { readFileSync } = await import("node:fs");
  for (const [name, needles] of [
    ["explore-loader.js", ["Exports", "install", "scan", "scriptsFor", "redirect", "PAGES", "data-huv-calc"]],
    ["explore/kit-plots.js", ["Exports", "attach", "heatmap", "layers", "VIRIDIS"]],
    ["playground.js", ["register", "kit", "META", "scenarios", "needs"]],
    ["tests/fixtures/kitdemo.js", ["Exports", "name", "physics", "meta", "init"]]
  ]) {
    const head = readFileSync(js(name), "utf8").split("*/")[0];
    for (const needle of needles) assert.ok(head.includes(needle), `${name} header lacks ${needle}`);
  }
});

/* Every explorer module in explore/ (the builders' files) keeps the module contract of KIT.md §1. */
test("explorer modules: header, Node export shape, scenarios, and a clean mount on the shim", async () => {
  const { readFileSync } = await import("node:fs");
  const files = readdirSync(js("explore")).filter((n) => n.endsWith(".js") && n !== "kit-plots.js");
  for (const f of files.concat(["../tests/fixtures/kitdemo.js"])) {
    const path = js("explore/" + f);
    const head = readFileSync(path, "utf8").split("*/")[0];
    for (const needle of ["Exports", "physics", "init"]) assert.ok(head.includes(needle), `${f} header lacks ${needle}`);
    const mod = require(path);
    if (f.startsWith("..")) assert.equal(mod.name, "kitdemo");
    else assert.equal(mod.name, f.replace(/\.js$/, ""), `${f}: name equals the file name (and data-huv-calc)`);
    assert.equal(typeof mod.init, "function", f);
    assert.equal(typeof mod.physics, "object", f);
    assert.equal(typeof (mod.meta && mod.meta.title), "string", `${f}: meta.title`);
    for (const s of mod.meta.scenarios || []) {
      assert.ok(s.id && /^[a-z0-9-]+$/.test(s.id) && s.label && s.note && s.params && typeof s.params === "object", `${f}: scenario ${s.id} has id, label, note, params`);
    }
    const env = mountExplorer(path);
    assert.equal(env.root.getAttribute("data-huv-mounted"), "true", `${f} mounts`);
    assert.equal(env.root.querySelectorAll(".huv-calc__message:not([hidden])").filter((m) => /failed to start/.test(m.textContent)).length, 0, `${f} starts`);
    for (const c of env.root.querySelectorAll(".huv-plot canvas")) assert.ok(c.getAttribute("aria-label"), `${f}: every plot has an accessible name`);
    const plots = env.root.querySelectorAll(".huv-plot").length;
    assert.ok(env.root.querySelectorAll("details.huv-calc__data").length >= plots, `${f}: a data table for each of its ${plots} plot(s)`);
  }
});

/* 2026-12-25 additions (KIT.md changelog): marker shapes, legend keys for every marker, siteRoot(). */
test("markers: kit-plots adds triangle-down, plus, hexagon, star; triangle and diamond also work without it; every marker has a legend key", async () => {
  const { readFileSync } = await import("node:fs");
  const draw = (PG, shape) => {
    const env = { calls: [] };
    const ctx = { beginPath() {}, closePath() { env.calls.push("close"); }, rect() { env.calls.push("rect"); }, arc() { env.calls.push("arc"); },
      moveTo() { env.calls.push("move"); }, lineTo() { env.calls.push("line"); }, fill() {}, stroke() {} };
    PG.kit.parts.marker(ctx, shape, 10, 10, 4, "#000", "#fff");
    return env.calls;
  };
  const bare = freshKit();
  bare.PG.install(bare.win);
  assert.equal(draw(bare.PG, "triangle").filter((c) => c === "line").length, 2, "triangle without kit-plots (KIT.md as merged)");
  assert.equal(draw(bare.PG, "diamond").filter((c) => c === "line").length, 3);
  assert.deepEqual(draw(bare.PG, "star"), ["arc"], "an unknown name falls back to a circle");
  require(js("explore/kit-plots.js")).attach(bare.PG);
  const sides = { "triangle-down": 3, plus: 12, hexagon: 6, star: 10, triangle: 3, diamond: 4 };
  assert.deepEqual(bare.PG.kit.MARKERS, ["circle", "square", "triangle", "triangle-down", "diamond", "plus", "hexagon", "star"]);
  for (const [shape, n] of Object.entries(sides)) assert.equal(draw(bare.PG, shape).filter((c) => c === "line").length, n - 1, shape);
  assert.deepEqual(draw(bare.PG, "square"), ["rect"]);
  const css = readFileSync(js("../stylesheets/explore.css"), "utf8");
  for (const m of bare.PG.kit.MARKERS) assert.ok(css.includes(".huv-legend__key--" + m), "legend key style for " + m);
});

test("kit.siteRoot(): the site root from the loader's script src", () => {
  const env = freshKit();
  const s = env.doc.createElement("script");
  s.setAttribute("src", "https://example.test/highuvlith/javascripts/explore-loader.js");
  env.doc.head.appendChild(s);
  env.PG.install(env.win);
  assert.equal(env.PG.kit.siteRoot(), "https://example.test/highuvlith/");
  s.remove();
  assert.equal(env.PG.kit.siteRoot(), "");
});

/* 2026-12-25 additions, second batch: heat-map refs and bands (e7), categorical y ticks (e9). */
test("heatmap refs, bands and points are drawn for the colour scale: light core in a dark outline, dark label chips", () => {
  const env = mountExplorer(DEMO);
  const calls = env.root.querySelector(".huv-plot--heat canvas").getContext("2d").calls;
  const filled = calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
  for (const t of ["decay length", "p/2", "scan range"]) assert.ok(filled.includes(t), "label " + t);
  assert.ok(calls.some((c) => c[0] === "clip"), "the band's hatching is clipped to its strip");
  const kit = env.kit;
  const KP = require(js("explore/kit-plots.js"));
  // Two close vertical refs, an off-range ref, a point: chips never overlap, the off-range ref is skipped.
  const hm = kit.heatmap({ root: env.doc.createElement("div"), label: "t", xLabel: "x", yLabel: "y" });
  hm.set({ nx: 2, ny: 2, z: [0, 1, 1, 0], xmin: 0, xmax: 1, ymin: 0, ymax: 1,
    refs: [{ y: 5, label: "outside" }, { x: 0.40, label: "first ref" }, { x: 0.42, label: "second ref" }, { y: 0.5, label: "half" }],
    bands: [{ xmin: 0.2, xmax: 0.3 }], points: [{ x: 0.7, y: 0.3, label: "you are here" }] });
  const c2 = hm.canvas.getContext("2d").calls;
  const texts = c2.filter((c) => c[0] === "fillText").map((c) => c[1]);
  assert.ok(!texts.includes("outside") && ["first ref", "second ref", "half", "you are here"].every((t) => texts.includes(t)));
  assert.ok(c2.some((c) => c[0] === "arc"), "the point is a ring");
  // Chips: the fillRect calls drawn with the dark outline colour just before each label.
  const chips = [];
  c2.forEach((c, i) => { if (c[0] === "fillText" && texts.includes(c[1]) && c2[i - 1] && c2[i - 1][0] === "fillRect") chips.push(c2[i - 1].slice(1)); });
  assert.equal(chips.length, 4);
  for (let i = 0; i < chips.length; i++) for (let j = i + 1; j < chips.length; j++) {
    const [a, b] = [chips[i], chips[j]];
    assert.ok(!(a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]), "label chips do not overlap");
  }
  // The pair holds 3:1 against every viridis stop (one of its two strokes does), and chip text is ≥ 7:1.
  const lum = (h) => { const c = [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16) / 255).map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
  const cr = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
  for (const stop of KP.VIRIDIS) assert.ok(Math.max(cr(KP.SCALE_LIGHT, stop), cr(KP.SCALE_DARK, stop)) >= 3, stop);
  assert.ok(cr(KP.SCALE_LIGHT, KP.VIRIDIS[0]) >= 3 && cr(KP.SCALE_DARK, KP.VIRIDIS[8]) >= 3, "light core on the dark end, dark outline on the bright end");
  assert.ok(cr(KP.SCALE_LIGHT, KP.SCALE_DARK) >= 7, "chip text");
});

test("linePlot panels[].yTicks: exactly those ticks and labels (categorical axis); [] draws none", () => {
  const env = mountExplorer(DEMO);
  const calls = env.root.querySelectorAll(".huv-plot:not(.huv-plot--heat) canvas")[0].getContext("2d").calls;
  const texts = calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
  for (const t of ["dark", "half", "full"]) assert.ok(texts.includes(t), t);
  assert.ok(!texts.includes("0.2") && !texts.includes("1.0"), "no automatic numeric y ticks");
  const plot = env.kit.linePlot({ root: env.root, label: "x", xLabel: "x", panels: [{ yLabel: "y", yTicks: [] }], readout: () => ({ title: "", rows: [] }) });
  const labels = () => plot.canvas.getContext("2d").calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
  plot.set({ x: [10, 20], xmin: 10, xmax: 20, panels: [{ min: 0, max: 1, series: [{ y: [0, 1], color: 1 }] }] });
  assert.deepEqual(labels().filter((t) => t.includes(".")), [], "no y tick labels (x labels are integers here)");
  const auto = env.kit.linePlot({ root: env.root, label: "x", xLabel: "x", panels: [{ yLabel: "y" }], readout: () => ({ title: "", rows: [] }) });
  auto.set({ x: [10, 20], xmin: 10, xmax: 20, panels: [{ min: 0, max: 1, series: [{ y: [0, 1], color: 1 }] }] });
  assert.ok(auto.canvas.getContext("2d").calls.some((c) => c[0] === "fillText" && c[1] === "0.4"), "without yTicks the automatic ticks stay");
});

/* 2026-12-25, third batch: tick digits from the step (e4), per-set y labels (e4), staggered x-ref labels (e8), [hidden] fields (e5). */
test("linear tick labels take their digits from the step; data.panels[i].yLabel overrides; close x-ref labels stack", async () => {
  const env = freshKit();
  env.PG.install(env.win);
  const root = env.doc.createElement("div");
  const texts = (plot) => plot.canvas.getContext("2d").calls.filter((c) => c[0] === "fillText");
  const plot = env.PG.kit.linePlot({ root, label: "t", xLabel: "x", panels: [{ yLabel: "fixed label" }], readout: () => ({ title: "", rows: [] }) });
  plot.set({ x: [10, 20], xmin: 10, xmax: 20, panels: [{ min: 0, max: 0.03, yLabel: "per-set label", series: [{ y: [0, 0.03], color: 1 }],
    refs: [{ x: 14, label: "first" }, { x: 14.3, label: "second" }] }] });
  const t = texts(plot).map((c) => c[1]);
  for (const v of ["0.000", "0.005", "0.010", "0.015", "0.020", "0.025", "0.030"]) assert.ok(t.includes(v), v + " (was 0.01, 0.01 … before)");
  assert.ok(t.includes("per-set label") && !t.includes("fixed label"));
  const first = texts(plot).find((c) => c[1] === "first"), second = texts(plot).find((c) => c[1] === "second");
  assert.ok(second[3] > first[3], "the second label moves down a row instead of overlapping");
  const tiny = env.PG.kit.linePlot({ root, label: "t", xLabel: "x", panels: [{ yLabel: "y" }], readout: () => ({ title: "", rows: [] }) });
  tiny.set({ x: [10, 20], xmin: 10, xmax: 20, panels: [{ min: 0, max: 3e-4, series: [{ y: [0, 3e-4], color: 1 }] }] });
  assert.ok(texts(tiny).map((c) => c[1]).includes("0.00005"));
  // The core widgets' axes keep their labels (steps ≥ 0.01 format as before).
  assert.deepEqual(env.PG.ticks(0, 1.08, 5).values.length, 6);
  const { readFileSync } = await import("node:fs");
  assert.match(readFileSync(js("../stylesheets/explore.css"), "utf8"), /:is\(\.huv-field, \.huv-check, \.huv-group, \.huv-plot, \.huv-tiles > li\)\[hidden\] \{ display: none !important; \}/);
});

/* Supported contract (README §4.3): display options are live. Three explorers rely on it: one switches a panel's
   yLabel/logY when the reader picks another quantity, one renames a panel's yLabel per update, one replaces a
   panel's yTicks per scheme; all edit the objects they passed to linePlot and then call set(). */
test("linePlot display options are live: xLabel, logX and panels[i].yLabel/logY/yTicks are read at every draw", () => {
  const env = freshKit();
  env.PG.install(env.win);
  const root = env.doc.createElement("div");
  const axis = { yLabel: "R (nm, log)", logY: true };
  const opts = { root, label: "t", xLabel: "year", panels: [axis], readout: () => ({ title: "", rows: [] }) };
  const plot = env.PG.kit.linePlot(opts);
  const texts = () => { const c = plot.canvas.getContext("2d").calls; const t = c.filter((x) => x[0] === "fillText").map((x) => x[1]); c.length = 0; return t; };
  const data = (lo, hi) => ({ x: [10, 20], xmin: 10, xmax: 20, panels: [{ min: lo, max: hi, series: [{ y: [lo, hi], color: 1 }] }] });
  plot.set(data(1, 1000));
  let t = texts();
  assert.ok(t.includes("R (nm, log)") && t.includes("100") && t.includes("year"), "log axis: decade ticks");
  axis.yLabel = "NA";
  axis.logY = false;
  opts.xLabel = "year of release";
  plot.set(data(0, 1));
  t = texts();
  assert.ok(t.includes("NA") && !t.includes("R (nm, log)") && t.includes("0.2") && t.includes("year of release"), "edited options apply at the next set()");
  axis.yTicks = [[0, "mandrel"], [1, "lines"]];
  plot.redraw();
  t = texts();
  assert.ok(t.includes("mandrel") && t.includes("lines") && !t.includes("0.2"), "yTicks replaced, read at redraw()");
  axis.yTicks = [[0, "mandrel"], [0.5, "spacers"], [1, "lines"]];
  plot.set(data(0, 1));
  assert.ok(texts().includes("spacers"), "yTicks replaced again per update");
  plot.set(Object.assign(data(0, 1), { panels: [{ min: 0, max: 1, yLabel: "per-draw label", series: [] }] }));
  assert.ok(texts().includes("per-draw label"), "data.panels[i].yLabel overrides the option");
});
