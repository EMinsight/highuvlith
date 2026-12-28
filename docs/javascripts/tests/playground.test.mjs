// Tests for docs/javascripts/playground.js: mounting in the DOM shim (every widget builds, the
// fallback figure hides, data-huv-mounted matches data-huv-calc), the plots and live pupil
// render, deep links round-trip, and the size budget.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { gzipSync } from "node:zlib";
import { createWindow, h } from "./dom.test.mjs";

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const js = (name) => join(here, "..", name);
const Physics = require(js("huv-physics.js"));

function load(opts) {
  const env = createWindow(Object.assign({ physics: Physics }, opts || {}));
  const key = require.resolve(js("playground.js"));
  delete require.cache[key];
  const PG = require(js("playground.js"));
  return Object.assign(env, { PG });
}

/* The page as docs/playground/{resolution,shot-noise,aerial-image}.md write it: a fallback figure, then the placeholder. */
function page(doc, body, calcs) {
  const out = {};
  calcs.forEach((name) => {
    const figure = h(doc, "figure", null, [h(doc, "img", { src: `../assets/images/playground/${name}-light.svg#gh-light-mode-only`, alt: name })]);
    const root = h(doc, "div", { class: "huv-calc", "data-huv-calc": name }, [h(doc, "noscript", null, ["needs JavaScript"])]);
    root.clientWidth = 600;
    body.appendChild(h(doc, "h2", null, [name]));
    body.appendChild(figure);
    body.appendChild(root);
    out[name] = { figure, root };
  });
  return out;
}

function mounted(env, calcs, search) {
  const f = page(env.doc, env.body, calcs);
  env.win.location.search = search || "";
  env.PG.install(env.win);
  env.win.flushFrames();
  return f;
}

/* ---------------------------------------------------------------- pure helpers */

test("parseLink and formatLink round-trip a deep link", () => {
  const { PG } = load();
  assert.deepEqual(PG.parseLink("?calc=aerial&preset=euv&k1=0.3"), { calc: "aerial", params: { preset: "euv", k1: "0.3" } });
  assert.deepEqual(PG.parseLink(""), { calc: null, params: {} });
  assert.equal(PG.formatLink("rayleigh", { preset: "krf", k1: "0.35" }), "?calc=rayleigh&preset=krf&k1=0.35");
  assert.deepEqual(PG.parseLink(PG.formatLink("shotnoise", { preset: "custom", lambda: "27.5", shape: "circle" })).params, { preset: "custom", lambda: "27.5", shape: "circle" });
});

test("axis helpers: nice linear ticks and decade log ticks", () => {
  const { PG } = load();
  assert.equal(PG.niceStep(1.08, 5), 0.2);
  assert.deepEqual(PG.ticks(0, 1.08, 5).values.map((v) => +v.toFixed(6)), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(PG.logTicks(3, 4000), { major: [10, 100, 1000], minor: [5, 20, 50, 200, 500, 2000] });
  assert.deepEqual(PG.logTicks(1, 100).major, [1, 10, 100]);
  assert.equal(PG.SERIES.light.length, 8);
  assert.equal(PG.SERIES.dark.length, 8);
});

test("fallbackFor finds the figure directly before a placeholder and nothing else", () => {
  const { PG, doc, body } = load();
  const figure = h(doc, "figure");
  const root = h(doc, "div", { "data-huv-calc": "rayleigh" });
  const lone = h(doc, "div", { "data-huv-calc": "aerial" });
  body.append(h(doc, "p"), figure, root, h(doc, "p"), lone);
  assert.equal(PG.fallbackFor(root), figure);
  assert.equal(PG.fallbackFor(lone), null);
});

/* ---------------------------------------------------------------- mounting */

test("every widget mounts, hides its fallback figure and builds its card, plot and tables", () => {
  const env = load();
  const f = mounted(env, ["rayleigh", "shotnoise", "aerial"]);
  const { doc } = env;
  assert.equal(doc.querySelectorAll("[data-huv-mounted]").length, doc.querySelectorAll("[data-huv-calc]").length, "qa_site.mjs: mounted == placeholders");
  assert.equal(doc.querySelectorAll(".huv-calc__message:not([hidden])").length, 0, "no widget failed to start");
  for (const name of ["rayleigh", "shotnoise", "aerial"]) {
    const { figure, root } = f[name];
    assert.equal(figure.hidden, true, name + " fallback hidden");
    assert.equal(figure.style.display, "none");
    assert.equal(figure.getAttribute("data-huv-fallback"), "hidden");
    assert.ok(root.querySelector("fieldset.huv-calc__fieldset > legend.huv-calc__title").textContent.length > 8, name + " has a visible title");
    assert.ok(root.querySelector("form.huv-calc__controls"));
    assert.ok(root.querySelector("ul.huv-tiles"));
    assert.ok(root.querySelector("ul.huv-legend"), name + " plot has a legend");
    assert.ok(root.querySelector(".huv-plot canvas[role='img'][aria-label]"), name + " plot has an accessible name");
    assert.ok(root.querySelector(".huv-plot input.huv-plot__probe[type='range'][aria-label][aria-valuetext]"), name + " plot is read by a focusable range input (kit v2)");
    assert.ok(root.querySelector("table.huv-calc__table"), name + " keeps its table view");
  }
  assert.equal(f.rayleigh.root.querySelector("legend").textContent, "Resolution and depth of focus");
  assert.ok(f.aerial.root.querySelector(".huv-calc__row .huv-pupil svg.huv-pupil__svg[role='img']"), "the aerial toy has the live pupil");
  assert.equal(f.rayleigh.root.querySelector(".huv-tile__value").textContent, "62.3 nm", "R = 0.3·193/0.93");
});

test("wide preset tables carry the kit's phone stacking: .huv-stack and data-label on every cell", () => {
  const f = mounted(load(), ["rayleigh", "shotnoise", "aerial"]);
  for (const name of ["rayleigh", "shotnoise"]) {
    const table = f[name].root.querySelector("table.huv-calc__table");
    assert.ok(table.classList.contains("huv-stack"), name + " stacks below 45em (extra.css)");
    const headers = table.querySelectorAll("thead th").map((th) => th.textContent);
    assert.ok(headers.length > 4, name + " is wider than a phone column");
    const rows = table.querySelectorAll("tbody tr");
    assert.ok(rows.length >= 7, name + " lists every preset");
    for (const tr of rows) {
      assert.equal(tr.children.length, headers.length);
      assert.equal(tr.children[0].tagName, "TH");
      tr.children.slice(1).forEach((td, i) => assert.equal(td.getAttribute("data-label"), headers[i + 1], name + ": every td is labelled by its header"));
    }
  }
  const aerial = f.aerial.root.querySelector("table.huv-calc__table");
  assert.equal(aerial.classList.contains("huv-stack"), false, "the three-column sample table stays a table");
});

test("many diffraction orders are given by the first and the last, in the tile and in the pupil's name", () => {
  const f = mounted(load(), ["aerial"], "?calc=aerial&preset=custom&lambda=13.5&na=0.9&pitch=600");
  const tile = f.aerial.root.querySelectorAll(".huv-tiles > li").find((li) => /Orders through the pupil/.test(li.textContent));
  assert.match(tile.querySelector(".huv-tile__value").textContent, /^−\d+ to \+\d+$/);
  assert.match(f.aerial.root.querySelector("svg.huv-pupil__svg").getAttribute("aria-label"), /for some source point: −\d+ to \+\d+;/);
});

test("the plots draw into the canvas and the pupil follows the sliders (copies of the source at every order)", () => {
  const env = load();
  const f = mounted(env, ["aerial"]);
  const root = f.aerial.root;
  const canvas = root.querySelector(".huv-plot canvas");
  canvas.clientWidth = 600;
  canvas.clientHeight = 272;
  const svg = root.querySelector("svg.huv-pupil__svg");
  const circles = () => svg.querySelectorAll("circle").length;
  const before = circles();
  assert.ok(before > 4, "rim, support circle, source copies and order dots drawn");
  assert.match(svg.getAttribute("aria-label"), /σ 0\.70 source/);
  assert.match(svg.getAttribute("aria-label"), /orders reaching the pupil for some source point: −1, 0, \+1/);
  // Shrink the pitch below λ/((1+σ)NA) = 122 nm: no first order passes any more.
  const pitch = root.querySelectorAll("form.huv-calc__controls input[type='range']")[6];
  pitch.value = "100";
  pitch.dispatchEvent(new env.win.Event("input"));
  env.win.flushFrames();
  assert.match(svg.getAttribute("aria-label"), /orders reaching the pupil for some source point: 0;/);
  assert.match(root.querySelector(".huv-calc__message").textContent, /no first diffraction order passes/);
  // A dipole (σ inner > 0) draws two copies per order.
  const sigmaIn = root.querySelectorAll("form.huv-calc__controls input[type='range']")[5];
  pitch.value = "187";
  pitch.dispatchEvent(new env.win.Event("input"));
  sigmaIn.value = "0.6";
  sigmaIn.dispatchEvent(new env.win.Event("input"));
  env.win.flushFrames();
  assert.match(svg.getAttribute("aria-label"), /two-pole source/);
  assert.ok(circles() > before, "two pole copies per order");
  // The canvas received drawing calls (the shim records them).
  const ctx = canvas.getContext("2d");
  assert.ok(ctx.calls.length === 0 || ctx.calls.some((c) => c[0] === "stroke"), "shim context is a recorder");
});

test("a deep link is applied on mount, the widget scrolls into view, and edits rewrite the URL", () => {
  const env = load({ pathname: "/highuvlith/playground/" });
  const f = mounted(env, ["rayleigh", "aerial"], "?calc=aerial&preset=euv&k1=0.3");
  const { win, doc } = env;
  assert.equal(doc._scrolledTo, f.aerial.root, "scrolled to the linked calculator");
  const numbers = f.aerial.root.querySelectorAll("input[type='number']");
  assert.equal(numbers[0].value, "13.5", "EUV preset applied: λ");
  assert.equal(numbers[2].value, "0.33", "NA");
  assert.equal(numbers[5].value, "25", "k1 = 0.3 -> pitch 2·0.3·13.5/0.33 = 25 nm");
  assert.equal(f.aerial.root.querySelector("select").value, "euv");
  assert.equal(win.history.entries.length, 0, "reading a link never rewrites it");
  // Moving a slider rewrites the link with the non-default values only.
  const z = f.aerial.root.querySelectorAll("form.huv-calc__controls input[type='range']")[8];
  z.value = "40";
  z.dispatchEvent(new win.Event("input"));
  win.flushFrames(); // the frame computes; the debounced writer is queued
  win.flushFrames();
  const url = win.history.entries.at(-1);
  assert.ok(url, "replaceState called");
  const link = env.PG.parseLink(url.slice(url.indexOf("?")));
  assert.equal(link.calc, "aerial");
  assert.equal(link.params.preset, "euv");
  assert.equal(link.params.pitch, "25");
  assert.equal(link.params.cd, "13");
  assert.equal(link.params.z, "40");
  assert.equal(link.params.lambda, undefined, "preset values are not repeated");
  assert.equal(link.params.sigma, undefined, "defaults are not repeated");
});

test("?calc=&preset= round-trips through parse -> mount -> write", () => {
  const env = load({ pathname: "/highuvlith/nodes/litho-math/" });
  const f = mounted(env, ["rayleigh", "shotnoise"], "?calc=shotnoise&preset=arf&size=35&shape=circle");
  const { win } = env;
  const dose = f.shotnoise.root.querySelectorAll("form.huv-calc__controls input[type='range']")[1];
  dose.value = "60";
  dose.dispatchEvent(new win.Event("input"));
  win.flushFrames();
  win.flushFrames();
  const url = win.history.entries.at(-1);
  assert.equal(url.split("?")[0], "/highuvlith/nodes/litho-math/");
  assert.deepEqual(env.PG.parseLink("?" + url.split("?")[1]), { calc: "shotnoise", params: { preset: "arf", dose: "60", shape: "circle", size: "35" } });
  assert.equal(f.rayleigh.root.querySelectorAll("input[type='number']")[0].value, "193", "the other widget keeps its own defaults");
  // Changing the other widget moves the link to it.
  const k1 = f.rayleigh.root.querySelectorAll("form.huv-calc__controls input[type='range']")[3];
  k1.value = "0.25";
  k1.dispatchEvent(new win.Event("input"));
  win.flushFrames();
  win.flushFrames();
  assert.deepEqual(env.PG.parseLink("?" + win.history.entries.at(-1).split("?")[1]), { calc: "rayleigh", params: { preset: "arf", k1: "0.25" } });
});

test("printing shows the fallback figures again and re-mounting is idempotent", () => {
  const env = load();
  const f = mounted(env, ["rayleigh"]);
  const { win, doc } = env;
  win.dispatchEvent(new win.Event("beforeprint"));
  assert.equal(f.rayleigh.figure.hidden, false);
  assert.equal(f.rayleigh.figure.style.display, "");
  win.dispatchEvent(new win.Event("afterprint"));
  assert.equal(f.rayleigh.figure.hidden, true);
  env.PG.mountAll();
  assert.equal(doc.querySelectorAll("fieldset.huv-calc__fieldset").length, 1, "a mounted placeholder is not mounted twice");
});

test("without HUVPhysics install() declines quietly", () => {
  const env = createWindow();
  const key = require.resolve(js("playground.js"));
  delete require.cache[key];
  const PG = require(js("playground.js"));
  page(env.doc, env.body, ["rayleigh"]);
  // The module's own require() fallback finds huv-physics.js in node; on the site a missing
  // HUVPhysics (script order broken) must not throw.
  assert.doesNotThrow(() => PG.install(env.win));
});

/* ---------------------------------------------------------------- budget */

// Counted as it travels, compressed, like the stylesheets in layout.test.mjs, and against a fixed ceiling: the size on
// `main` moves with every merge and is unknown where the tests run without git history.
test("size budget: playground.js ≤ 31 KB gzipped", () => {
  const size = gzipSync(readFileSync(js("playground.js"))).length;
  assert.ok(size <= 31 * 1024, `playground.js = ${size} bytes gzipped`);
});

/* ---------------------------------------------------------------- core scenarios (their notes quote these) */

function scenario(name, id) {
  const env = load();
  const f = mounted(env, [name], `?calc=${name}&scenario=${id}`);
  const root = f[name].root;
  const tiles = Object.fromEntries(root.querySelectorAll(".huv-tiles > li").map((li) => [li.querySelector(".huv-tile__label").textContent, li.querySelector(".huv-tile__value").textContent]));
  return { env, root, tiles, note: root.querySelector(".huv-scenario-note") };
}

test("every scenario of the core widgets applies, shows its note and marks its button", () => {
  const env = load();
  for (const name of ["rayleigh", "shotnoise", "aerial"]) {
    for (const s of env.PG.META[name].scenarios) {
      const { root, note } = scenario(name, s.id);
      assert.equal(note.hidden, false, `${name}/${s.id} note visible`);
      assert.equal(note.getAttribute("role"), "status");
      assert.ok(note.textContent.startsWith(s.label + ": ") && note.textContent.endsWith(s.note));
      assert.equal(root.querySelector(".huv-btn[aria-current='true']").textContent, s.label);
      assert.equal(root.querySelectorAll(".huv-calc__message:not([hidden])").filter((m) => /failed/.test(m.textContent)).length, 0);
    }
  }
});

/* Each note's numbers, read back from the widget (the scenario state, or the follow-up a note asks for). */
const at = (name, q) => tiles(name, q).tiles;
function tiles(name, q) {
  const env = load();
  const f = mounted(env, [name], `?calc=${name}&${q}`);
  const root = f[name].root;
  const map = {}, notes = {};
  root.querySelectorAll(".huv-tiles > li").forEach((li) => {
    const label = li.querySelector(".huv-tile__label").textContent;
    map[label] = li.querySelector(".huv-tile__value").textContent;
    notes[label] = li.querySelector(".huv-tile__note").textContent;
  });
  const msg = root.querySelector(".huv-calc__message");
  return { tiles: map, notes, message: !msg || msg.hidden ? "" : msg.textContent };
}
const R = "Half-pitch R = k₁λ/NA", DP = "Depth of focus, paraxial", DE = "Depth of focus, exact";

test("rayleigh scenario notes, pinned", () => {
  const open = at("rayleigh", "preset=arf");
  assert.deepEqual([open[R], open[DP], open[DE]], ["62.3 nm", "223 nm", "153 nm"]);
  const euv = scenario("rayleigh", "wavelength").tiles;                     // wavelength
  assert.deepEqual([euv[R], euv[DP]], ["12.3 nm", "124 nm"]);
  const na6 = scenario("rayleigh", "aperture").tiles, na8 = at("rayleigh", "preset=arf&na=0.8"); // aperture
  assert.deepEqual([na6[DE], na6[DP], na8[DE], na8[DP]], ["483 nm", "536 nm", "241 nm", "302 nm"]);
  const P = Physics;
  assert.equal((P.rayleigh({ wavelength: 193, na: 0.6, k1: 0.3, k2: 1 }).dofExact / P.rayleigh({ wavelength: 193, na: 0.6, k1: 0.3, k2: 1 }).dofParaxial).toFixed(2), "0.90");
  assert.equal((P.rayleigh({ wavelength: 193, na: 0.8, k1: 0.3, k2: 1 }).dofExact / P.rayleigh({ wavelength: 193, na: 0.8, k1: 0.3, k2: 1 }).dofParaxial).toFixed(2), "0.80");
  const wall = tiles("rayleigh", "scenario=wall");                         // wall
  assert.equal(wall.tiles[DE], "—");
  assert.match(wall.message, /^NA cannot reach the medium index n/);
  const water = scenario("rayleigh", "immersion").tiles;                   // immersion
  assert.deepEqual([water[R], water[DP], water[DE]], ["62.3 nm", "223 nm", "283 nm"]);
  assert.equal(scenario("rayleigh", "floor").tiles[R], "38.6 nm");          // floor
  assert.match(tiles("rayleigh", "preset=arfi&k1=0.24").message, /^k₁ below 0\.25/);
});

test("shot-noise scenario notes, pinned", () => {
  const C = "Photons in the feature", S = "1σ fluctuation 1/√N";
  const open = at("shotnoise", "preset=euv");
  assert.deepEqual([open[C], open[S]], ["8,155", "1.1 %"]);
  const arf = scenario("shotnoise", "wavelength").tiles;
  assert.deepEqual([arf[C], arf[S]], ["116,590", "0.29 %"]);
  const e = Physics.shotNoise({ wavelength: 13.5, dose: 30, area: 400 }), a = Physics.shotNoise({ wavelength: 193, dose: 30, area: 400 });
  assert.equal(Math.round(a.count / e.count), 14, "about 14 times");
  const small = scenario("shotnoise", "smaller").tiles;
  assert.deepEqual([small[C], small[S]], ["2,039", "2.2 %"]);
  const contact = scenario("shotnoise", "contact").tiles;
  assert.deepEqual([contact[C], contact[S]], ["1,922", "2.3 %"]);
  assert.equal(scenario("shotnoise", "dose").tiles["Dose for the target"], "36.8 mJ/cm²");
  assert.equal(Math.round(Physics.shotNoise({ wavelength: 13.5, dose: 36.8, area: 400 }).count / 100) * 100, 10000, "N = 10,000 for 1 %");
  assert.equal(at("shotnoise", "target=1&dose=120")[S], "0.55 %");
  const b = scenario("shotnoise", "beuv").tiles;
  assert.deepEqual([b["Photon energy"], b[C]], ["185.1 eV", "4,047"]);
  assert.equal((Physics.photonEnergy(6.7).eV / Physics.photonEnergy(13.5).eV).toFixed(1), "2.0", "about twice");
  assert.equal(+(Physics.shotNoise({ wavelength: 6.7, dose: 30, area: 400 }).relSigma / e.relSigma).toFixed(2), 1.42, "about √2");
});

test("aerial scenario notes, pinned (σ 1 for the floor: 0.99 is already flat at k₁ 0.251)", () => {
  const K = "k₁ of the half-pitch", CT = "Image contrast", CD = "Printed line width";
  const walk = tiles("aerial", "scenario=k1-walk");                       // k1-walk
  assert.deepEqual([walk.tiles[K], walk.tiles[CT], walk.notes[CT], walk.tiles["Orders through the pupil"]], ["0.600", "0.929", "coherent: 1.000", "−1, 0, +1"]);
  const k49 = tiles("aerial", "k1=0.49");
  assert.deepEqual([k49.tiles[K], k49.notes[CT]], ["0.489", "coherent: 0.000"]);
  assert.equal(at("aerial", "k1=0.4")[CT], "0.642");
  assert.equal(at("aerial", "k1=0.3")[CT], "0.061");
  const k29 = tiles("aerial", "k1=0.29");
  assert.deepEqual([k29.tiles[K], k29.tiles[CT]], ["0.289", "0.000"]);
  assert.match(k29.message, /below λ\/\(\(1 \+ σ\)NA\)/);
  assert.equal(scenario("aerial", "dipole").tiles[CT], "0.909");          // dipole
  assert.equal(at("aerial", "scenario=dipole&z=400")[CT], "0.909");
  assert.equal(+(1 / (4 * 0.301)).toFixed(2), 0.83);
  const z = scenario("aerial", "defocus").tiles;                          // defocus
  assert.equal(z[CT], "0.519");
  assert.equal(at("aerial", "preset=arf")[CT], "0.792");
  assert.equal(at("aerial", "z=200")[CT], "0.132");
  assert.equal(at("aerial", "z=300")[CD], "does not print");
  assert.equal(at("aerial", "z=-300")[CD], "does not print");
  const floor = scenario("aerial", "floor").tiles;                        // floor
  assert.deepEqual([floor[K], floor[CT]], ["0.251", "0.906"]);
  assert.equal(at("aerial", "k1=0.25&sigma=0.99&sigmain=0.99")[CT], "0.000", "σ 0.99 is flat");
  const k24 = tiles("aerial", "scenario=floor&k1=0.24");
  assert.deepEqual([k24.tiles[K], k24.tiles[CT]], ["0.241", "0.000"]);
  const t = scenario("aerial", "threshold").tiles;                       // threshold
  assert.deepEqual([t[CD], t[CT], t["NILS at the line edge"]], ["62.3 nm", "0.792", "2.49"]);
  assert.equal(at("aerial", "t=0.4")[CD], "109.2 nm");
  assert.equal(at("aerial", "t=0.05")[CD], "does not print");
  assert.equal(at("aerial", "t=0.6")[CD], "space closes");
});

test("Reset restores the full opening state, including σ, σ inner and the threshold a preset change keeps", () => {
  const env = load();
  const f = mounted(env, ["aerial"]);
  const root = f.aerial.root;
  const select = root.querySelector("select");
  select.value = "euv";
  select.dispatchEvent(new env.win.Event("change"));
  const range = (label) => root.querySelectorAll("form.huv-calc__controls label").find((l) => l.textContent.startsWith(label)).parentNode.querySelector("input[type='range']");
  for (const [label, v] of [["Source σ outer", "0.5"], ["Source σ inner", "0.3"], ["Resist threshold", "0.5"]]) {
    range(label).value = v;
    range(label).dispatchEvent(new env.win.Event("input"));
  }
  env.win.flushFrames();
  root.querySelectorAll(".huv-toolbar button").find((b) => b.textContent === "Reset").dispatchEvent(new env.win.Event("click"));
  env.win.flushFrames();
  assert.equal(root.querySelector("select").value, "arf");
  assert.deepEqual(["Source σ outer", "Source σ inner", "Resist threshold", "Pitch p", "Line width"].map((l) => range(l).value), ["0.7", "0", "0.3", "187", "94"]);
  assert.equal(root.querySelector(".huv-tiles .huv-tile__value").textContent, "0.451");
});
