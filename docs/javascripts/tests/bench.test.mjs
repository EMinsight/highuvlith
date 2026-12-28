// Tests for the home page's bench (docs/javascripts/bench.js).  node --test docs/javascripts/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { createWindow, h } from "./dom.test.mjs";
import { js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const bench = require(js("bench.js"));
const tools = readFileSync(js("../figures/history/litho_tools.csv"), "utf8").trim().split("\n").map((l) => l.split(","));

test("half-pitches at k₁ = 0.35 are the ones docs/index.md prints", () => {
  const at = (nm, na) => bench.format(bench.halfPitch(0.35, nm, na));
  assert.deepEqual([at(436, 0.28), at(365, 0.63), at(248, 0.8), at(193, 0.93), at(193, 1.35), at(13.5, 0.33), at(13.5, 0.55)],
    ["545 nm", "203 nm", "109 nm", "73 nm", "50 nm", "14 nm", "8.6 nm"]);
});

test("every 'like a …' comparison holds for the tools in litho_tools.csv", () => {
  const words = (keep) => new Set(tools.filter((r) => r[4] && r[5] && keep(r)).map((r) => bench.say((Number(r[5]) * Number(r[4])) / Number(r[3]))));
  assert.deepEqual([...words((r) => Number(r[0]) < 1990)], ["like a 1980s stepper"]);
  assert.deepEqual([...words((r) => Number(r[0]) >= 1992 && Number(r[0]) < 1998)], ["like a 1990s stepper"]);
  assert.deepEqual([...words((r) => Number(r[4]) === 1.35)], ["like an immersion scanner"]);
  assert.deepEqual([...words((r) => r[3] === "13.5" && Number(r[0]) >= 2017)], ["like an EUV scanner"]);
  assert.deepEqual([...words((r) => r[3] === "248" && Number(r[0]) >= 1999 && Number(r[0]) !== 2012)], ["like a KrF scanner"]);
  assert.equal(bench.say(0.25), "the floor for one exposure");
});

test("mount adds a labelled slider that rewrites the half-pitches and the pattern; twice is once", () => {
  const { win, doc, body } = createWindow();
  const row = (...cells) => h(doc, "tr", null, cells.map((c) => h(doc, "td", null, [c])));
  const frame = h(doc, "div", { "data-huv-bench": "" }, [h(doc, "table", null, [
    h(doc, "thead", null, [h(doc, "tr", null, ["Light", "λ (nm)", "NA", "Half-pitch at k₁ = 0.35"].map((c) => h(doc, "th", null, [c])))]),
    h(doc, "tbody", null, [row("KrF laser", "248", "0.80", "109 nm"), row("High-NA EUV", "13.5", "0.55", "8.6 nm")]),
  ])]);
  body.appendChild(frame);
  bench.mount(doc);
  bench.mount(doc);
  const inputs = frame.querySelectorAll("input");
  assert.equal(inputs.length, 1);
  const slider = inputs[0], label = frame.querySelector("label");
  assert.equal(label.htmlFor || label.getAttribute("for"), slider.id);
  slider.value = "0.25";
  slider.dispatchEvent(new win.Event("input", { bubbles: true }));
  const last = () => frame.querySelectorAll("tbody tr").map((r) => r.children[3].textContent);
  assert.deepEqual(last(), ["78 nm", "6.1 nm"]);
  assert.equal(frame.querySelectorAll("th")[3].textContent, "Half-pitch at k₁ = 0.25");
  assert.equal(frame.querySelector("table").style.getPropertyValue("--huv-k1"), "0.25");
  assert.equal(slider.getAttribute("aria-valuetext"), "0.25, the floor for one exposure");
});
