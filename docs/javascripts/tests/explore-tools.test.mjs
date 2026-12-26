// Tests for explore/tools.js (the tool data explorer on history/tool-data.md). The expected values come from
// docs/figures/history/litho_tools.csv itself and from the table on docs/history/tool-data.md, which Python
// (docs/figures/history/history_data.py, render_table) writes from the same CSV: an independent implementation of
// the parsing, the k₁ arithmetic and the number formats.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { freshKit, input, change, click, key, tiles, js } from "./harness.mjs";
import { h } from "./dom.test.mjs";

const require = createRequire(import.meta.url);
const mod = require(js("explore/tools.js"));
const { physics } = mod;
const DOCS = join(js(""), "..");
const CSV = readFileSync(join(DOCS, "figures/history/litho_tools.csv"), "utf8");
const PAGE = readFileSync(join(DOCS, "history/tool-data.md"), "utf8");
const parsed = physics.toTools(physics.parseCSV(CSV));
const tools = parsed.tools;
const find = (model) => tools.find((t) => t.model === model);

/* The page's generated table, between the tool-table markers: [year, vendor, model, λ, NA, R, k₁]. */
function pageRows() {
  const block = PAGE.split("<!-- tool-table:start -->")[1].split("<!-- tool-table:end -->")[0];
  return block.split("\n").filter((l) => /^\| \d{4} \|/.test(l)).map((l) => l.split("|").slice(1, -1).map((c) => c.trim()));
}

/* Mount like harness.mountExplorer, with a fetch stub on a window the explorer can reach (doc.defaultView). */
async function mount(opts = {}) {
  const env = freshKit(opts);
  const { doc, body, win } = env;
  doc.defaultView = win;
  win.fetched = [];
  if (opts.fetch !== false) {
    win.fetch = (url) => {
      win.fetched.push(url);
      return opts.fail ? Promise.reject(new Error("offline")) : Promise.resolve({ ok: opts.status === undefined, status: opts.status || 200, text: () => Promise.resolve(opts.csv || CSV) });
    };
  }
  doc.head.appendChild(h(doc, "script", { src: "https://example.test/highuvlith/javascripts/explore-loader.js" }));
  delete require.cache[require.resolve(js("explore/tools.js"))];
  const m = require(js("explore/tools.js"));
  require(js("explore/kit-plots.js")).attach(env.PG);
  const root = h(doc, "div", { class: "huv-calc", "data-huv-calc": "tools" }, [h(doc, "noscript", null, ["needs JavaScript"])]);
  root.clientWidth = opts.width || 900;
  body.appendChild(h(doc, "p", null, ["intro"]));
  body.appendChild(root);
  win.location.search = opts.search || "";
  win.location.pathname = "/highuvlith/history/tool-data/";
  env.PG.install(win);
  env.PG.register(m.name, m.init, m.meta);
  await settle(env);
  return Object.assign(env, { root, mod: m });
}

async function settle(env) {
  for (let i = 0; i < 4; i++) {
    await new Promise((r) => setImmediate(r));
    env.win.flushFrames();
  }
}

const tableRows = (root) => root.querySelectorAll("details.huv-calc__data tbody tr").map((tr) => tr.children.map((c) => c.textContent));
const pressed = (root, group) => root.querySelectorAll("fieldset.huv-group").find((f) => f.querySelector("legend").textContent.startsWith(group))
  .querySelectorAll("button.huv-legend__toggle").map((b) => [b.textContent, b.getAttribute("aria-pressed")]);
const toggleButton = (root, label) => root.querySelectorAll("button.huv-legend__toggle").find((b) => b.textContent.startsWith(label));
const ySelect = (root) => root.querySelector("form.huv-calc__controls select");
const groupButton = (root, group, text) => root.querySelectorAll("fieldset.huv-group").find((f) => f.querySelector("legend").textContent.startsWith(group))
  .querySelectorAll("button.huv-btn").find((b) => b.textContent === text);
const header = (root, label) => root.querySelectorAll("thead th").find((th) => th.textContent.startsWith(label));

test("data: the CSV header is read, every row parses, three spot rows", () => {
  const table = physics.parseCSV(CSV);
  assert.deepEqual(table.header, ["year", "vendor", "model", "wavelength_nm", "na", "resolution_nm", "optics", "year_note", "sources"]);
  assert.equal(CSV.trim().split("\n").length - 1, 86); // data lines in the file (one quoted note holds commas, none a newline)
  assert.equal(tools.length, 86);
  assert.deepEqual(parsed.missing, []);
  const g = find("NSR-1505G");
  assert.deepEqual([g.year, g.vendor, g.wavelength_nm, g.na, g.resolution_nm, g.optics], [1981, "Nikon", 436, 0.3, 1200, "dry"]);
  assert.equal(physics.format("k1", physics.value(g, "k1")), "0.83");
  const di = find("TWINSCAN NXT:1980Di");
  assert.deepEqual([di.year, di.wavelength_nm, di.na, di.resolution_nm, di.cls], [2015, 193, 1.35, 38, "arfi"]);
  assert.equal(physics.format("k1", physics.value(di, "k1")), "0.27");
  assert.match(di.year_note, /^first shipped \(38 nm with dipole; 40 nm with C-quad\)$/);
  const pas = find("PAS 5500/900"); // the quoted note with commas and a blank NA
  assert.equal(pas.na, null);
  assert.equal(pas.resolution_nm, 130);
  assert.match(pas.year_note, /^developed \(ASML's first ArF step-and-scan\); NA left blank because sources disagree: .*130 nm is in both$/);
  assert.equal(physics.value(pas, "k1"), null);
  const b = find("TWINSCAN NXE:3400B");
  assert.equal(physics.format("lna", physics.value(b, "lna")), "41"); // 13.5 / 0.33 = 40.9
  assert.equal(physics.format("lambda", b.wavelength_nm), "13.5");
});

test("data: every λ, NA, R and k₁ equals the Python-generated page table, in the same order", () => {
  const rows = pageRows();
  assert.equal(rows.length, tools.length);
  rows.forEach((r, i) => {
    const t = tools[i];
    const mine = [String(t.year), t.vendor, t.model, physics.format("lambda", t.wavelength_nm), physics.format("na", t.na),
      physics.format("res", t.resolution_nm), physics.format("k1", physics.value(t, "k1"))];
    assert.deepEqual(mine, r.slice(0, 7), `row ${i + 1}`);
  });
});

test("data: classes, quantities, filters and sorting", () => {
  const count = (id) => tools.filter((t) => t.cls === id).length;
  assert.deepEqual(physics.CLASSES.map((c) => c.id), ["g", "i", "krf", "arf", "f2", "arfi", "euv", "unknown"]);
  assert.equal(tools.filter((t) => !physics.CLASSES.some((c) => c.id === t.cls)).length, 0);
  // colour and shape both by class: eight slots and eight marker shapes, each used once, all known to the kit
  const kitMarkers = (() => { const e = freshKit(); require(js("explore/kit-plots.js")).attach(e.PG); return e.PG.kit.MARKERS; })();
  assert.equal(new Set(physics.CLASSES.map((c) => c.marker)).size, 8);
  assert.equal(new Set(physics.CLASSES.map((c) => c.slot)).size, 8);
  physics.CLASSES.forEach((c) => assert.ok(kitMarkers.includes(c.marker), c.marker));
  assert.equal(count("f2"), 1);
  assert.equal(count("unknown"), 1); // the 1973 Micralign, no wavelength in the CSV
  assert.equal(find("Micrascan I").cls, "krf"); // 250 nm lamp DUV shares the 248–250 nm class
  assert.equal(count("g") + count("i") + count("krf") + count("arf") + count("f2") + count("arfi") + count("euv") + count("unknown"), 86);
  // a CSV without the na column: the quantities needing NA are dropped; one without model stops
  const noNa = physics.toTools(physics.parseCSV("year,vendor,model,wavelength_nm,resolution_nm\n2000,X,A,193,100\n"));
  assert.deepEqual(physics.quantities(noNa.columns).map((q) => q.id), ["res", "lambda"]);
  assert.deepEqual(physics.toTools(physics.parseCSV("year,vendor\n2000,X\n")).missing, ["model"]);
  // quoting
  assert.deepEqual(physics.parseCSV('a,b\r\n"x, ""y""",2\r\n').rows, [['x, "y"', "2"]]);
  // filter by class and maker
  const all = Object.fromEntries(physics.CLASSES.map((c) => [c.id, true]));
  const makers = Object.fromEntries(tools.map((t) => [t.maker, true]));
  assert.equal(physics.filter(tools, { classes: all, makers }).length, 86);
  assert.equal(physics.filter(tools, { classes: { euv: true }, makers }).length, 10);
  assert.equal(physics.filter(tools, { classes: all, makers: { canon: true } }).length, tools.filter((t) => t.vendor === "Canon").length);
  // sort: blanks last in both directions; ties keep (year, model)
  const asc = physics.sort(tools, "res", "asc"), desc = physics.sort(tools, "res", "desc");
  assert.equal(asc[0].model, "TWINSCAN EXE:5000");
  assert.equal(asc[1].model, "TWINSCAN EXE:5200B");
  assert.equal(desc[0].model, "NSR-1505G");
  assert.equal(asc.at(-1).resolution_nm, null);
  assert.equal(desc.at(-1).resolution_nm, null);
  assert.deepEqual(physics.sort(tools, "year", "asc").map((t) => t.model), tools.map((t) => t.model));
});

test("data URL: the site root above javascripts/, else Material's config base", () => {
  const { doc } = freshKit();
  assert.equal(physics.dataUrl(doc), null);
  doc.body.appendChild(h(doc, "script", { id: "__config", type: "application/json" }, ['{"base": "../.."}']));
  assert.equal(physics.dataUrl(doc), "../../assets/data/litho_tools.csv");
  doc.head.appendChild(h(doc, "script", { src: "https://x.test/highuvlith/javascripts/explore-loader.js" }));
  assert.equal(physics.dataUrl(doc), "https://x.test/highuvlith/assets/data/litho_tools.csv");
});

test("mounts: fetches the published CSV once, plots, counts, tabulates", async () => {
  const env = await mount();
  const { root, win } = env;
  assert.deepEqual(win.fetched, ["https://example.test/highuvlith/assets/data/litho_tools.csv"]);
  assert.equal(root.getAttribute("data-huv-mounted"), "true");
  const t = tiles(root);
  assert.equal(t["Tools shown"], "86 of 86");
  assert.equal(t["Years"], "1973–2025");
  assert.equal(t["Extreme shown"], "8 nm");
  const notes = root.querySelectorAll(".huv-tile__note").map((n) => n.textContent);
  assert.equal(notes[0], `${tools.filter((x) => x.resolution_nm !== null).length} plotted (${tools.filter((x) => x.resolution_nm === null).length} without R)`);
  assert.equal(notes[2], "finest stated R: TWINSCAN EXE:5000, 2023 (first of 2)");
  const canvas = root.querySelector(".huv-plot canvas");
  assert.match(canvas.getAttribute("aria-label"), /^Vendor-stated resolution R against year for 75 of 86 tools, from 1200 nm \(NSR-1505G, 1981\) to 8 nm \(TWINSCAN EXE:5000, 2023\)\. Colour and marker shape/);
  assert.equal(tools.filter((x) => x.resolution_nm !== null).length, 75); // Python csv count of the CSV
  const rows = tableRows(root);
  assert.equal(rows.length, 86);
  assert.deepEqual(rows[0], ["Micralign", "1973", "–", "0.167", "–", "–", "–", "Perkin-Elmer"]);
  assert.deepEqual(rows.find((r) => r[0] === "TWINSCAN NXE:3400B"), ["TWINSCAN NXE:3400B", "2017", "13.5", "0.33", "13", "41", "0.32", "ASML"]);
  assert.equal(header(root, "Year").getAttribute("aria-sort"), "ascending");
  assert.equal(root.querySelectorAll("thead th[aria-sort]").length, 1);
  assert.equal(root.querySelectorAll("thead th button").length, 8);
  // the class toggles are the key: their swatch has the class's marker shape
  assert.equal(toggleButton(root, "ArF dry 193 nm").querySelector(".huv-legend__key").className, "huv-legend__key huv-legend__key--hexagon");
  assert.equal(root.querySelector(".huv-sr-only[aria-live]").textContent, "Showing 86 of 86 tools; 75 plotted by R.");
  // the caveats sit next to the plot
  assert.match(root.querySelector(".huv-calc__main").textContent, /first year of that tool model.*not of volume production.*R is the resolution the vendor states.*indicator of the trend/);
  // no grade badge, no model claim
  assert.doesNotMatch(root.textContent, /[✅🔶🧪🗺️]/u);
});

test("keyboard and pointer readout of a tool", async () => {
  const { root, win } = await mount();
  const probe = root.querySelector(".huv-plot__probe");
  assert.equal(probe.getAttribute("aria-label"), "Read the tools one by one, in year order");
  assert.equal(probe.getAttribute("max"), "74"); // 75 plotted points, walked in year order
  input({ win }, probe, "0");
  assert.equal(probe.getAttribute("aria-valuetext"), "NSR-1010G, Nikon, 1980 — introduced: class g-line 436 nm, R 1000 nm, λ 436 nm");
  input({ win }, probe, "74"); // the last point: 2025, the largest R that year
  assert.equal(probe.getAttribute("aria-valuetext"), "TWINSCAN XT:260, ASML, 2025 — first shipped (packaging tool; 2:1 reduction): class i-line 365 nm, R 400 nm, NA 0.35, λ 365 nm, k₁ 0.38");
  key({ win }, probe, "Escape");
  assert.equal(root.querySelector(".huv-tooltip").hidden, true);
  // pointer: the canvas maps year/value to pixels; a move near the first point reads it out
  const canvas = root.querySelector(".huv-plot canvas");
  canvas.dispatchEvent(new win.Event("pointermove", { clientX: 2000, clientY: 2000 }));
  win.flushFrames();
  assert.equal(root.querySelector(".huv-tooltip").hidden, true); // nothing within reach
});

test("filters: class and maker toggles, All / None, the polite count, deep link", async () => {
  const env = await mount();
  const { root, win } = env;
  click(env, toggleButton(root, "EUV 13.5 nm"));
  await settle(env);
  assert.equal(tiles(root)["Tools shown"], "76 of 86"); // 10 EUV rows
  assert.equal(toggleButton(root, "EUV 13.5 nm").getAttribute("aria-pressed"), "false");
  assert.equal(win.history.entries.at(-1), "/highuvlith/history/tool-data/?calc=tools&wl=" + encodeURIComponent("g,i,krf,arf,f2,arfi,unknown"));
  click(env, groupButton(root, "Wavelength", "Hide all"));
  await settle(env);
  assert.equal(tiles(root)["Tools shown"], "0 of 86");
  assert.match(root.querySelector(".huv-calc__message").textContent, /^No tool matches these filters/);
  assert.equal(root.querySelector(".huv-calc__message").hidden, false);
  assert.equal(win.history.entries.at(-1), "/highuvlith/history/tool-data/?calc=tools&wl=none");
  click(env, groupButton(root, "Wavelength", "Show all"));
  click(env, toggleButton(root, "Nikon"));
  await settle(env);
  const nikon = tools.filter((t) => t.vendor === "Nikon").length;
  assert.equal(tiles(root)["Tools shown"], `${86 - nikon} of 86`);
  assert.equal(toggleButton(root, "Nikon").textContent, `Nikon (${nikon})`);
  assert.equal(root.querySelector(".huv-sr-only[aria-live]").textContent, `Showing ${86 - nikon} of 86 tools; ${tools.filter((t) => t.vendor !== "Nikon" && t.resolution_nm !== null).length} plotted by R.`);
  assert.match(win.history.entries.at(-1), /&maker=perkin-elmer%2Cgca%2Ccanon%2Casml%2Csvg-lithography%2Csvg-lithography-asml$/);
  assert.equal(tableRows(root).filter((r) => r[7] === "Nikon").length, 0);
});

test("deep link applies y, classes, makers and sort (makers once the data has arrived)", async () => {
  const env = await mount({ search: "?calc=tools&y=k1&wl=arfi,euv&maker=asml&sort=-k1" });
  const { root } = env;
  assert.equal(ySelect(root).value, "k1");
  const picked = tools.filter((t) => (t.cls === "arfi" || t.cls === "euv") && t.vendor === "ASML");
  assert.equal(tiles(root)["Tools shown"], `${picked.length} of 86`);
  assert.deepEqual(pressed(root, "Maker").filter((p) => p[1] === "true").map((p) => p[0]), [`ASML (${tools.filter((t) => t.vendor === "ASML").length})`]);
  assert.equal(header(root, "k₁").getAttribute("aria-sort"), "descending");
  const rows = tableRows(root);
  assert.equal(rows[0][0], "TWINSCAN NXE:3300B"); // k₁ 0.54, the largest among them
  assert.equal(rows[0][6], "0.54");
  assert.match(root.querySelector(".huv-plot canvas").getAttribute("aria-label"), /^Implied k₁ = R·NA\/λ against year/);
});

test("sorting by header buttons toggles direction and aria-sort; the URL keeps it", async () => {
  const env = await mount();
  const { root, win } = env;
  click(env, header(root, "NA").querySelector("button"));
  await settle(env);
  assert.equal(header(root, "NA").getAttribute("aria-sort"), "ascending");
  assert.equal(header(root, "Year").hasAttribute("aria-sort"), false);
  assert.equal(tableRows(root)[0][0], "Micralign"); // NA 0.167
  click(env, header(root, "NA").querySelector("button"));
  await settle(env);
  assert.equal(header(root, "NA").getAttribute("aria-sort"), "descending");
  assert.equal(tableRows(root)[0][3], "1.35");
  assert.equal(tableRows(root).at(-1)[3], "–"); // blanks last
  assert.equal(win.history.entries.at(-1), "/highuvlith/history/tool-data/?calc=tools&sort=-na");
  assert.match(root.querySelector("details.huv-calc__data caption").textContent, /sorted by NA, descending/);
});

test("switching y: axis scale follows, tiles and the table stay", async () => {
  const env = await mount();
  const { root, win } = env;
  change(env, ySelect(root), "na");
  await settle(env);
  assert.equal(tiles(root)["Extreme shown"], "1.35");
  assert.match(root.querySelectorAll(".huv-tile__note")[2].textContent, /^highest NA: TWINSCAN XT:1900i, 2007 \(first of \d+\)$/);
  const calls = root.querySelector(".huv-plot canvas").getContext("2d").calls;
  assert.ok(calls.some((c) => c[0] === "fillText" && c[1] === "NA"), "the y axis is relabelled");
  assert.equal(win.history.entries.at(-1), "/highuvlith/history/tool-data/?calc=tools&y=na");
  change(env, ySelect(root), "lna");
  await settle(env);
  assert.equal(tiles(root)["Extreme shown"], "25 nm"); // 13.5 / 0.55
});

test("failure: a failed fetch shows a message and hides the plot; no fetch at all likewise", async () => {
  const env = await mount({ fail: true });
  const msg = env.root.querySelector(".huv-calc__message");
  assert.equal(msg.hidden, false);
  assert.match(msg.textContent, /^The tool data could not be loaded \(offline\)\. The table further down this page holds the same data\.$/);
  assert.equal(env.root.querySelector(".huv-plot").hidden, true);
  const env404 = await mount({ status: 404 });
  assert.match(env404.root.querySelector(".huv-calc__message").textContent, /\(HTTP 404\)/);
  const bare = await mount({ fetch: false });
  assert.match(bare.root.querySelector(".huv-calc__message").textContent, /could not be loaded \(this browser cannot fetch it\)/);
  const bad = await mount({ csv: "year,vendor\n2000,X\n" });
  assert.match(bad.root.querySelector(".huv-calc__message").textContent, /the file has no model column/);
});

test("cleanup: a late fetch after the page swap does nothing; Reset refetches nothing", async () => {
  const env = await mount();
  const { root, win } = env;
  click(env, root.querySelectorAll(".huv-toolbar button").find((b) => b.textContent === "Reset"));
  await settle(env);
  assert.equal(win.fetched.length, 1, "the CSV is fetched once per visit");
  assert.equal(tiles(root)["Tools shown"], "86 of 86");
  root.parentNode.removeChild(root);
  env.PG.mountAll();
  assert.equal(win.resizeObserverCount(), 0);
});

/* Every scenario applies, and every number in its note is read back from the data. */
test("scenarios: each applies and its note is true of the data", async () => {
  const byId = Object.fromEntries(mod.meta.scenarios.map((s) => [s.id, s]));
  assert.ok(mod.meta.scenarios.length >= 3 && mod.meta.scenarios.length <= 5);
  const k1 = (t) => physics.value(t, "k1");
  const fmt = (q, v) => physics.format(q, v);

  // k1: 1980s tools with all three values span 0.77–0.85; the minimum is 0.27, held by immersion and the dry NXT:1470
  const eighties = tools.filter((t) => t.year >= 1980 && t.year < 1990 && k1(t) !== null).map((t) => fmt("k1", k1(t)));
  assert.equal(eighties.sort()[0], "0.77");
  assert.equal(eighties.sort().at(-1), "0.85");
  assert.match(byId.k1.note, /0\.77–0\.85 for the 1980s tools that state all three values to 0\.27 for ArF immersion \(and the 2020 dry NXT:1470\)/);
  const minK1 = Math.min(...tools.filter((t) => k1(t) !== null).map(k1));
  assert.equal(fmt("k1", minK1), "0.27");
  const at027 = tools.filter((t) => k1(t) !== null && fmt("k1", k1(t)) === "0.27");
  assert.deepEqual([...new Set(at027.map((t) => t.cls))].sort(), ["arf", "arfi"]);
  assert.deepEqual(at027.filter((t) => t.cls === "arf").map((t) => [t.model, t.year]), [["TWINSCAN NXT:1470", 2020]]);

  // immersion: dry ArF max NA 0.93; first immersion NA > 1 is 1.07 in 2005; NA 1.35 from 2007 on
  assert.equal(Math.max(...tools.filter((t) => t.cls === "arf" && t.na !== null).map((t) => t.na)), 0.93);
  const wet = tools.filter((t) => t.cls === "arfi");
  const past1 = wet.filter((t) => t.na > 1).sort((a, b) => a.year - b.year)[0];
  assert.deepEqual([past1.na, past1.year], [1.07, 2005]);
  assert.equal(Math.min(...wet.filter((t) => t.na === 1.35).map((t) => t.year)), 2007);
  assert.match(byId.immersion.note, /top out at NA 0\.93; water immersion takes NA past 1 \(1\.07 in 2005\) and to 1\.35 from 2007 on/);

  // euv: immersion tools at 38 nm from 2008 to 2023 (and none finer); EUV 27 nm NXE:3100 2010; 8 nm at NA 0.55 in 2023
  const at38 = wet.filter((t) => t.resolution_nm === 38).map((t) => t.year);
  assert.deepEqual([Math.min(...at38), Math.max(...at38)], [2008, 2023]);
  assert.equal(Math.min(...wet.filter((t) => t.resolution_nm !== null).map((t) => t.resolution_nm)), 38);
  const euv = tools.filter((t) => t.cls === "euv" && t.resolution_nm !== null).sort((a, b) => a.year - b.year);
  assert.deepEqual([euv[0].model, euv[0].year, euv[0].resolution_nm], ["TWINSCAN NXE:3100", 2010, 27]);
  const finest = euv.filter((t) => t.resolution_nm === Math.min(...euv.map((e) => e.resolution_nm)))[0];
  assert.deepEqual([finest.resolution_nm, finest.na, finest.year], [8, 0.55, 2023]);
  assert.match(byId.euv.note, /38 nm from 2008 to 2023\. EUV starts below that, at 27 nm \(NXE:3100, 2010\), and reaches 8 nm at NA 0\.55 in 2023/);

  // oldlines: since 2010, i-line tools from 2016, 2023, 2025 (350–400 nm) and KrF tools from 2012, 2021 (90–110 nm)
  const late = (cls) => tools.filter((t) => t.cls === cls && t.year >= 2010);
  const span = (list) => [Math.min(...list.map((t) => t.resolution_nm)), Math.max(...list.map((t) => t.resolution_nm))];
  assert.deepEqual(late("i").map((t) => t.year), [2016, 2023, 2025]);
  assert.deepEqual(span(late("i")), [350, 400]);
  assert.deepEqual(late("krf").map((t) => t.year), [2012, 2021]);
  assert.deepEqual(span(late("krf")), [90, 110]);
  const first = (cls) => Math.min(...tools.filter((t) => t.cls === cls).map((t) => t.year));
  assert.ok(2016 - first("i") >= 20 && 2012 - first("krf") >= 20, "decades after the first tool of each wavelength");
  assert.match(byId.oldlines.note, /since 2010 the data has i-line tools from 2016, 2023 and 2025 \(350–400 nm\) and KrF tools from 2012 and 2021 \(90–110 nm\)/);

  // each scenario applies in the widget
  const env = await mount();
  const { root } = env;
  const expectY = { k1: "k1", immersion: "na", euv: "res", oldlines: "res" };
  for (const s of mod.meta.scenarios) {
    click(env, root.querySelectorAll(".huv-btn--scenario").find((b) => b.textContent === s.label));
    await settle(env);
    assert.equal(ySelect(root).value, expectY[s.id], s.id);
    assert.equal(root.querySelector(".huv-scenario-note").textContent, s.label + ": " + s.note);
    const on = pressed(root, "Wavelength").filter((p) => p[1] === "true").length;
    assert.equal(on, s.params.wl ? s.params.wl.split(",").length : 8, s.id);
  }
});

test("review r3: a mistyped class or maker list in a link shows every tool, 'none' still shows none, a partly known list keeps its known ids", async () => {
  const bad = await mount({ search: "?calc=tools&wl=bar&maker=foo" });
  assert.equal(tiles(bad.root)["Tools shown"], "86 of 86");
  const none = await mount({ search: "?calc=tools&wl=none" });
  assert.equal(tiles(none.root)["Tools shown"], "0 of 86");
  const part = await mount({ search: "?calc=tools&wl=euv,bar&maker=asml,foo" });
  const want = tools.filter((t) => t.cls === "euv" && t.vendor === "ASML").length; // 10 EUV rows, all ASML (Python csv)
  assert.equal(want, 10);
  assert.equal(tiles(part.root)["Tools shown"], "10 of 86");
});

/* The browser turns Enter or Space on a focused button into a click event with detail 0. Headless Chrome then
   produced no animation frame, so a control that waited for one never updated (found with real key presses).
   Here no frame is flushed between the click and the asserts: every control must update synchronously. */
test("keyboard activation: a header button sorts, and a toggle and the select update, with no animation frame", async () => {
  const env = await mount();
  const { root, win, doc } = env;
  const press = (el) => { el.focus(); el.dispatchEvent(new win.Event("click", { detail: 0 })); }; // no flushFrames()
  const na = header(root, "NA").querySelector("button");
  press(na);
  assert.equal(header(root, "NA").getAttribute("aria-sort"), "ascending");
  assert.equal(header(root, "Year").hasAttribute("aria-sort"), false);
  assert.equal(tableRows(root)[0][0], "Micralign");
  assert.equal(doc.activeElement, na, "focus stays on the same header button after the table re-renders");
  assert.equal(na.isConnected === undefined ? root.contains(na) : na.isConnected, true);
  press(na);
  assert.equal(header(root, "NA").getAttribute("aria-sort"), "descending");
  assert.equal(doc.activeElement, na);
  assert.match(na.textContent, /^NA ▼$/);
  press(toggleButton(root, "EUV 13.5 nm"));
  assert.equal(tiles(root)["Tools shown"], "76 of 86");
  const sel = ySelect(root);
  sel.value = "k1";
  sel.dispatchEvent(new win.Event("change"));
  assert.equal(tiles(root)["Extreme shown"], "0.27");
  win.flushFrames(); // the debounced URL writer is a timer
  assert.equal(win.history.entries.at(-1), "/highuvlith/history/tool-data/?calc=tools&y=k1&wl=" + encodeURIComponent("g,i,krf,arf,f2,arfi,unknown") + "&sort=-na");
});
