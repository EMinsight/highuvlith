// Tests for explore/throughput.js. The expected values of the physics pins are the Rust engine's own
// output (SourceConfig.wafer_throughput, printed by the page's verify-example and by a separate
// run of the same call); the first set is also worked by hand below. None comes from the function under test.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { mountExplorer, input, change, click, field, tiles, js, Physics } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics, meta } = require(js("explore/throughput.js"));
const close = (got, want, rel = 1e-9, msg = "") => assert.ok(Math.abs(got - want) <= rel * Math.abs(want), `${msg} ${got} vs ${want}`);

const EUV = { power: 250, dose: 30, optics: "mirrors", mirrors: 10, refl: 0.7, trans: 0.3, mask: 0.65, fw: 26, fh: 33, slit: 2, tField: 0.1, tWafer: 10, vmax: null, rep: 50 };

test("field count: 84 fields of 26 × 33 mm on 300 mm (engine test_field_count_300mm), 170 half fields, 0 for no wafer", () => {
  assert.equal(physics.countFields(300, 26, 33), 84);
  assert.equal(physics.countFields(300, 26, 16.5), 170); // engine: wafer_throughput(field_height_mm=16.5)["fields_per_wafer"]
  assert.equal(physics.countFields(0, 26, 33), 0);
  assert.ok(physics.countFields(300, 13, 16.5) > 320);
});

test("Sn LPP 250 W at 30 mJ/cm² equals the engine (and the hand calculation)", () => {
  const r = physics.throughput(EUV);
  // By hand: 250 × 0.7^10 × 0.65 = 4.5902 W; v = 4.5902 / (3e-4 J/mm² × 26 mm) = 588.49 mm/s;
  // 84 × 35 mm / v = 4.9958 s; + 84 × 0.1 + 10 = 23.3958 s; 3600 / 23.3958 = 153.87 wph; 50 kHz × 2 mm / v = 169.9.
  close(r.powerAtWafer, 250 * Math.pow(0.7, 10) * 0.65, 1e-12);
  close(r.powerAtWafer, 4.590222796249997, 1e-12, "engine power_at_wafer_w");
  close(r.v, 588.490102083333, 1e-12, "engine scan_speed_mm_s");
  close(r.exposure, 4.995835936053997, 1e-12, "engine exposure_time_per_wafer_s");
  close(r.total, 23.395835936054, 1e-12, "engine total_time_per_wafer_s");
  close(r.wph, 153.87353586508289, 1e-12, "engine wafers_per_hour");
  close(r.pulses, 169.926392382789, 1e-12, "engine pulses_per_point");
  close(r.exposedAreaCm2, 720.72, 1e-12);
  assert.equal(r.fields, 84);
  assert.equal(r.stageLimited, false);
  close(r.ceiling, 3600 / 18.4, 1e-12);
});

test("three more engine parameter sets: Gd through La/B, ArF refractive, a stage-limited half-field custom set", () => {
  const gd = physics.throughput(Object.assign({}, EUV, { power: 13.565891472868218, refl: 0.641, mask: 0.641, rep: 10 }));
  close(gd.powerAtWafer, 0.1018325603111191, 1e-12, "gd power_at_wafer_w");
  close(gd.wph, 14.778737737794975, 1e-12, "gd wafers_per_hour");
  close(gd.pulses, 1531.9265225522013, 1e-12, "gd pulses_per_point");
  close(gd.tColumn, Math.pow(0.641, 11), 1e-12);
  const arf = physics.throughput(Object.assign({}, EUV, { power: 90, optics: "lens", trans: 0.3, mask: 0.9, slit: 8, rep: 6 }));
  close(arf.powerAtWafer, 24.3, 1e-12);
  close(arf.wph, 184.56350351658034, 1e-12, "arf wafers_per_hour");
  close(arf.pulses, 15.407407407407407, 1e-12, "arf pulses_per_point");
  const custom = physics.throughput(Object.assign({}, EUV, { power: 500, dose: 20, mirrors: 11, refl: 0.68, mask: 0.7, fh: 16.5, vmax: 500, tField: 0.05, tWafer: 8 }));
  assert.equal(custom.fields, 170);
  assert.equal(custom.stageLimited, true);
  close(custom.vDose, 967.5262138411857, 1e-12, "custom dose_limited_scan_speed_mm_s");
  assert.equal(custom.v, 500);
  close(custom.powerAtWafer, 5.0311363119741666, 1e-12);
  close(custom.exposure, 6.29, 1e-12);
  close(custom.wph, 157.96401930671348, 1e-12, "custom wafers_per_hour");
  close(custom.pulses, 200, 1e-12);
});

test("limits: overhead-limited at low dose, dose-limited at high dose; power and dose enter only as P/D", () => {
  const at = (o) => physics.throughput(Object.assign({}, EUV, o));
  const ceiling = 3600 / (84 * 0.1 + 10);
  assert.ok(at({ dose: 1e-6 }).wph < ceiling && at({ dose: 1e-6 }).wph > 0.999999 * ceiling);
  assert.ok(at({ power: 1e7 }).wph > 0.9999 * ceiling);
  // Dose-limited: wph × D → 3600 P_w / (N (H + h) W × 1e-5) as D grows.
  const asym = 3600 * at({}).powerAtWafer / (84 * 35 * 26 * 1e-5);
  close(at({ dose: 1e9 }).wph * 1e9, asym, 1e-6);
  close(at({ power: 500, dose: 60 }).wph, at({}).wph, 1e-12);
  assert.ok(at({ power: 2 }).wph / at({ power: 1 }).wph > 1.9);
  // The knee: exposure equals overheads there, so wph is half the ceiling.
  const knee = at({}).knee;
  close(at({ power: knee }).wph, ceiling / 2, 1e-12);
  close(knee, 250 * 4.995835936053997 / 18.4, 1e-12);
  // No light: zero throughput, no pulses, no NaN.
  const dark = at({ power: 0 });
  assert.equal(dark.wph, 0);
  assert.equal(dark.pulses, null);
  assert.equal(at({ rep: 0 }).pulses, null);
});

test("powerFor inverts throughput: the engine's 153.87 wph needs 250 W; 330 wph is above the ceiling; a stage cap can forbid a target", () => {
  close(physics.powerFor(EUV, 153.87353586508289).power, 250, 1e-12);
  const p150 = physics.powerFor(EUV, 150).power;
  close(physics.throughput(Object.assign({}, EUV, { power: p150 })).wph, 150, 1e-12);
  assert.equal(physics.powerFor(EUV, 330).reason, "ceiling");
  assert.equal(physics.powerFor(EUV, 3600 / 18.4).reason, "ceiling");
  assert.equal(physics.powerFor(Object.assign({}, EUV, { vmax: 300 }), 150).reason, "stage"); // needs 84 × 35 mm / 5.6 s = 525 mm/s
  assert.equal(physics.powerFor(Object.assign({}, EUV, { vmax: 300 }), 120).reason, null); // the cap allows 3600 / 28.2 s = 127.7
});

test("the page's comparison with the NXE:3400C two-point line: 0.55 vs 0.167 s per mJ/cm², 1.4 W, an 18 % cost of doubling", () => {
  const r = physics.throughput(EUV);
  const slopeFit = (3600 / 135 - 3600 / 170) / (30 - 20); // the stochastic-frontier page's line through ≥ 170 @ 20 and ≥ 135 @ 30
  assert.equal(slopeFit.toFixed(2), "0.55");
  assert.equal((r.exposure / 30).toFixed(3), "0.167"); // the model's scan time per mJ/cm² at 250 W
  assert.equal((r.powerAtWafer * (r.exposure / 30) / slopeFit).toFixed(1), "1.4"); // wafer power the line would need
  // The slope alone does not reproduce the line; its intercept (dose-independent time) must match as well.
  // By hand: 3600 / 170 = 21.18 s at 20 mJ/cm², minus 20 × 0.549 s = 10.2 s, against the model's 84 × 0.1 + 10 = 18.4 s.
  assert.equal((3600 / 170 - 20 * slopeFit).toFixed(1), "10.2");
  assert.equal(r.overheads.toFixed(1), "18.4");
  const matched = physics.throughput(Object.assign({}, EUV, { power: 250 * (r.exposure / 30) / slopeFit, tField: 0, tWafer: 3600 / 170 - 20 * slopeFit }));
  assert.equal(matched.wph.toFixed(0), "135"); // with both changed, the model passes through the line: 135 at 30 mJ/cm²...
  const m20 = physics.throughput(Object.assign({}, EUV, { dose: 20, power: 250 * (r.exposure / 30) / slopeFit, tField: 0, tWafer: 3600 / 170 - 20 * slopeFit }));
  assert.equal(m20.wph.toFixed(0), "170"); // ...and 170 at 20 mJ/cm²
  const slopeOnly = physics.throughput(Object.assign({}, EUV, { dose: 20, power: 250 * (r.exposure / 30) / slopeFit }));
  assert.ok(slopeOnly.wph < 125, "the slope fix alone gives " + slopeOnly.wph); // ...and with the slope alone it does not
  assert.equal(Math.round(100 * (1 - physics.throughput(Object.assign({}, EUV, { dose: 60 })).wph / r.wph)), 18);
  assert.equal(Math.round(100 * (1 - (3600 / (3600 / 170 + slopeFit * 40)) / (3600 / (3600 / 170 + slopeFit * 10)))), 38); // the line: 30 → 60
  assert.equal(Math.round(r.knee), 68);
  assert.equal(physics.throughput(Object.assign({}, EUV, { power: 67.88 })).wph.toFixed(1), "97.8"); // the Verify table
  assert.equal(physics.throughput(Object.assign({}, EUV, { power: 500, dose: 60 })).wph.toPrecision(3), "154");
  assert.equal(Math.round(100 * (physics.throughput(Object.assign({}, EUV, { power: 1000 })).wph / r.wph - 1)), 19); // "about a fifth"
  assert.equal((100 * Math.pow(0.641, 11)).toFixed(2), "0.75");
  assert.equal(Math.round(193.368 / 13.5), 14);
  assert.equal((3600 / (84 * 0.1 + 10) / 2).toFixed(1), "97.8");
});

test("photons: core P.shotNoise equals the engine's photons_per_cd_square for a 20 nm square", () => {
  close(Physics.shotNoise({ wavelength: 13.5, dose: 30, area: 400 }).count, 8155.269196797074, 1e-12);
  close(Physics.shotNoise({ wavelength: 193.368, dose: 30, area: 400 }).count, 116812.45141083382, 1e-12);
  close(Physics.shotNoise({ wavelength: 6.7, dose: 30, area: 400 }).count, 4047.4298976696596, 1e-12);
});

test("presets carry the engine's source values", () => {
  const p = Object.fromEntries(physics.PRESETS.map((s) => [s.id, s]));
  assert.deepEqual([p.sn250.power, p.sn250.rep, p.sn250.lambda], [250, 50, "13.5"]);
  assert.deepEqual([p.sn500.power, p.gd.power, p.arf.power, p.krf.power], [500, 13.565891472868218, 90, 40]);
  assert.deepEqual([p.gd.rep, p.arf.rep, p.krf.rep], [10, 6, 4]);
  assert.deepEqual([p.arf.lambda, p.krf.lambda, p.gd.lambda], ["193.368", "248.3", "6.7"]);
});

test("mounts with the opening state, reads out, links and toggles the optics column", () => {
  const env = mountExplorer("explore/throughput.js");
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);
  const t = tiles(env.root);
  assert.equal(t["Power at the wafer"], "4.59 W");
  assert.equal(t["Scan speed"], "588 mm/s");
  assert.equal(t["Exposure time per field"], "0.0595 s");
  assert.equal(t["Exposure time per wafer"], "5.00 s");
  assert.equal(t["Wafers per hour"], "154");
  assert.equal(t["Wafers per day"], "3,693");
  assert.equal(t["Pulses per exposure point"], "170");
  assert.equal(t["Photons in a 20 nm square"], "8,155");
  assert.equal(t["Source power for the target"], "223 W");
  assert.ok(env.root.querySelectorAll(".huv-tile__note").some((n) => n.textContent === "T × mask = 1.8 % of 250 W"));
  assert.equal(env.root.querySelectorAll(".huv-plot").length, 2);
  assert.equal(env.root.querySelector("a[href^='../shot-noise/']").getAttribute("href"), "../shot-noise/?calc=shotnoise&preset=euv&dose=30");
  const probe = env.root.querySelectorAll(".huv-plot__probe")[0];
  input(env, probe, "0"); // the probe walks 0–100 % of the samples; the first is 1 mJ/cm²
  const first = physics.throughput(Object.assign({}, EUV, { dose: 1 })).wph; // 3600 / (0.1665 s + 18.4 s) = 193.9
  assert.equal(first.toPrecision(3), "194");
  assert.match(probe.getAttribute("aria-valuetext"), /^dose 1\.0 mJ\/cm²: at 125 W .* at 250 W 194 wph, /);
  // A user edit of a preset-owned field marks the preset custom and writes every owned value.
  input(env, field(env.root, "Source power"), "300");
  assert.equal(field(env.root, "Source preset").value, "custom");
  assert.match(env.win.history.entries.at(-1), /preset=custom&power=300&rep=50&lambda=13\.5&optics=mirrors/);
  // The optics column: lenses hide the mirror fields and show the transmission.
  change(env, field(env.root, "Optics column"), "lens");
  const node = (label) => env.root.querySelectorAll("form.huv-calc__controls label").find((l) => l.textContent.startsWith(label)).parentNode;
  assert.equal(node("Mirrors N").hidden, true);
  assert.equal(node("Optics transmission").hidden, false);
  assert.equal(tiles(env.root)["Power at the wafer"], "58.5 W"); // 300 × 0.30 × 0.65
  // Stage cap: shows the speed field and the message.
  assert.equal(node("Stage speed limit").hidden, true);
  change(env, field(env.root, "Cap the stage"), true);
  assert.equal(node("Stage speed limit").hidden, false);
  assert.match(tiles(env.root)["Scan speed"], /^500 mm\/s$/);
  assert.match(env.root.querySelector(".huv-calc__message").textContent, /stage speed limit of 500 mm\/s/);
  const capped = physics.throughput(Object.assign({}, EUV, { vmax: 500 }));
  assert.equal(Math.round(capped.stagePower), 212); // the page: "above 212 W the power plot goes flat"
  assert.equal(Math.round(capped.vDose), 588);
});

test("deep link round trip: an explicit link is applied and the same values are written back", () => {
  const search = "?calc=throughput&preset=gd&dose=45&fh=16.5&stage=1&vmax=800";
  const env = mountExplorer("explore/throughput.js", { search });
  assert.equal(field(env.root, "Source preset").value, "gd");
  assert.equal(field(env.root, "Dose").value, "45");
  assert.equal(tiles(env.root)["Exposure time per wafer"].endsWith(" s"), true);
  assert.match(tiles(env.root)["Exposure time per wafer"], /^\d/);
  input(env, field(env.root, "Dose"), "46");
  input(env, field(env.root, "Dose"), "45");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/" + search);
});

test("every scenario applies, shows its note and marks its button", () => {
  const env = mountExplorer("explore/throughput.js");
  for (const s of meta.scenarios) {
    const button = env.root.querySelectorAll(".huv-btn--scenario").find((b) => b.getAttribute("data-scenario") === s.id);
    click(env, button);
    const note = env.root.querySelector(".huv-scenario-note");
    assert.equal(note.hidden, false, s.id);
    assert.ok(note.textContent.startsWith(s.label + ": ") && note.textContent.endsWith(s.note), s.id);
    assert.equal(env.root.querySelector(".huv-btn[aria-current='true']").textContent, s.label);
  }
});

const scenario = (id) => {
  const env = mountExplorer("explore/throughput.js", { search: "?calc=throughput&scenario=" + id });
  return { env, t: tiles(env.root) };
};

test("scenario notes: every quoted number is what the widget then shows", () => {
  const base = tiles(mountExplorer("explore/throughput.js").root);
  const note = (id) => meta.scenarios.find((s) => s.id === id).note;
  // double-dose: 154 → 127 wph, 5.00 s → 9.99 s scanning, 18.4 s overheads, 1σ 0.78 % (1.11 % / √2).
  const dd = scenario("double-dose").t;
  assert.equal(base["Wafers per hour"], "154");
  assert.equal(dd["Wafers per hour"], "127");
  assert.equal(base["Exposure time per wafer"], "5.00 s");
  assert.equal(dd["Exposure time per wafer"], "9.99 s");
  const ddNote = scenario("double-dose").env.root.querySelectorAll(".huv-tile__note").map((n) => n.textContent);
  assert.ok(ddNote.some((n) => n.includes("+ 18.4 s overheads")));
  assert.ok(ddNote.some((n) => n.startsWith("1σ 0.78 %")));
  // sn500: 172 vs 154, ceiling near 196.
  const s5 = scenario("sn500");
  assert.equal(s5.t["Wafers per hour"], "172");
  assert.ok(s5.env.root.querySelectorAll(".huv-tile__note").some((n) => n.textContent === "ceiling 196 at unlimited power"));
  // The same source with the stage capped: the tile, the message and the plots name the rate the stage allows, not 196.
  const cap = mountExplorer("explore/throughput.js", { search: "?calc=throughput&power=2000&stage=1&vmax=500" }).root;
  const most = physics.throughput(Object.assign({}, EUV, { power: Infinity, vmax: 500 })).wph;
  assert.equal(tiles(cap)["Wafers per hour"], most.toPrecision(3));
  assert.ok(cap.querySelectorAll(".huv-tile__note").some((n) => n.textContent === `ceiling ${most.toPrecision(3)} at unlimited power`));
  assert.match(cap.querySelector(".huv-calc__message").textContent, /more source power no longer shortens the scan/);
  // kilowatt: 1.25 s of scanning, 183 wph, overheads 94 % of the wafer time.
  const kw = scenario("kilowatt");
  assert.equal(kw.t["Exposure time per wafer"], "1.25 s");
  assert.equal(kw.t["Wafers per hour"], "183");
  const r = physics.throughput(Object.assign({}, EUV, { power: 1000 }));
  assert.equal(Math.round(100 * (1 - r.exposureShare)), 94);
  assert.equal(field(kw.env.root, "Source preset").value, "custom");
  // gd: 0.102 W on the wafer, 14.8 wph; eleven reflections at 0.641.
  const gd = scenario("gd");
  assert.equal(gd.t["Power at the wafer"], "0.102 W");
  assert.equal(gd.t["Wafers per hour"], "14.8");
  assert.equal(field(gd.env.root, "Mirrors N").value, "10"); // ten mirrors + the mask = eleven reflections
  // arf: 24.3 W, five times 4.59 W, 185 wph, 15.4 pulses per point, 14 times the photons.
  const arf = scenario("arf");
  assert.equal(arf.t["Power at the wafer"], "24.3 W");
  assert.equal(base["Power at the wafer"], "4.59 W");
  assert.equal(Math.floor(24.3 / 4.590222796249997), 5); // "more than five times"
  assert.equal(arf.t["Wafers per hour"], "185");
  assert.equal(arf.t["Pulses per exposure point"], "15.4");
  assert.equal(Math.round(116812.45141083382 / 8155.269196797074), 14);
  assert.equal(arf.t["Photons in a 20 nm square"], "116,812");
  // The numbers each note quotes, as a cross-check that nothing else crept in.
  const quoted = (id) => (note(id).match(/\d[\d,.]*/g) || []).map((s) => s.replace(/[.,]$/, ""));
  assert.deepEqual(quoted("double-dose"), ["250", "60", "30", "154", "127", "5.00", "9.99", "18.4", "1", "20", "2", "0.78"]);
  assert.deepEqual(quoted("arf"), ["90", "0.30", "0.90", "24.3", "4.59", "250", "185", "15.4", "14", "193"]);
});

test("file budget: ≤ 36 KB", () => {
  assert.ok(readFileSync(js("explore/throughput.js")).length <= 36 * 1024);
});

test("the power plot's accessible name follows the stage cap and the no-overhead case", () => {
  const label = (search) => {
    const env = mountExplorer("explore/throughput.js", { search });
    return env.root.querySelectorAll("canvas")[1].getAttribute("aria-label");
  };
  // Opening state: the overhead ceiling 3600 / 18.4 s = 195.7.
  assert.match(label("?calc=throughput"), /nearly proportional to power well below the knee at 67\.9 W, .* flattening towards 196 above it; 154 at 250 W\.$/);
  // Stage cap 500 mm/s: binds above 500 × 3e-4 × 26 / 0.018361 = 212 W; the plateau is 3600 / (84 × 35 / 500 + 18.4) = 148.3, not 196.
  const capped = label("?calc=throughput&stage=1");
  assert.match(capped, /level at 148 above 212 W, where the stage cap binds; 148 at 250 W\.$/);
  assert.doesNotMatch(capped, /196/);
  // No overheads: no knee and no ceiling, and no dash or NaN in the sentence.
  const free = label("?calc=throughput&tfield=0&twafer=0");
  assert.match(free, /proportional to power, since there are no overheads, without a ceiling; 721 at 250 W\.$/);
  assert.doesNotMatch(free, /—|NaN|Infinity/);
});

test("the power plot's key sits under the power plot, not between the plots where the dashed 125 W dose curve matches it", () => {
  const env = mountExplorer("explore/throughput.js", { search: "?calc=throughput" });
  const main = env.root.querySelector(".huv-calc__main");
  const kids = [...main.children];
  const canvases = kids.filter((k) => k.querySelector && k.querySelector("canvas"));
  const legend = kids.find((k) => /scan time only/.test(k.textContent) && !(k.querySelector && k.querySelector("canvas")));
  assert.ok(legend, "legend found");
  assert.ok(kids.indexOf(legend) > kids.indexOf(canvases[1]), "legend after the power plot");
  assert.match(legend.textContent, /power plot: model/);
});
