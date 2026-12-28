#!/usr/bin/env node
/* keyboard_walk.mjs — the checks of docs/reference/accessibility.md that no rule engine makes, with real key presses
   in headless Chrome:

     node scripts/keyboard_walk.mjs --site http://127.0.0.1:8000/highuvlith [--phone] [--out DIR] [/page/ …]

   On every page: the skip link comes first; each of the first 120 tab stops has a name and a visible focus mark and
   is not covered; "/" opens search, the arrow keys reach a result and Esc closes it; the scheme and motion switches
   answer keys; at phone width the menu and the search open by keyboard, keep the focus and give it back; a figure
   opens in the viewer, which keeps the focus and gives it back; nothing scrolls sideways at
   640 and 320 px (200 % and 400 % zoom); under reduced motion nothing moves. With --out it also saves how the page
   looks in forced colours and with more contrast. On a page with an explorer: its scenarios, Reset, read-outs, legend,
   sliders and data table by keyboard. Prints what it found and exits 1 on a problem. About a minute for the default pages. */
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { launch } from "./cdp/driver.mjs";

const PAGES = ["/", "/history/euv/", "/sources/lpp/", "/processes/liga-deep-xray/", "/capability-matrix/", "/cli/", "/404.html",
  "/playground/", "/playground/resolution/", "/playground/shot-noise/", "/playground/aerial-image/", "/playground/talbot-carpet/", "/history/tool-data/"];
const args = process.argv.slice(2);
const option = (name) => { const i = args.indexOf(name); return i < 0 ? null : args.splice(i, 2)[1]; };
const site = (option("--site") || "").replace(/\/$/, ""), out = option("--out");
const phone = args.includes("--phone");
const pages = args.filter((a) => a.startsWith("/"));
if (!site) { console.error("usage: node scripts/keyboard_walk.mjs --site URL [--phone] [--out DIR] [/page/ …]"); process.exit(2); }
if (out) mkdirSync(out, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const problems = [], notes = [];

/* What has the focus: its name, whether a focus mark shows (on it, its parent, its label or its first child, or drawn
   by ::before or ::after), and whether something else lies on top of it. */
const FOCUS = `(() => {
  const e = document.activeElement;
  if (!e || e === document.body) return null;
  const marks = (x, pseudo) => { const s = x && getComputedStyle(x, pseudo); return !!s && (!pseudo || s.content !== "none") &&
    ((s.outlineStyle !== "none" && parseFloat(s.outlineWidth) > 0) || s.boxShadow !== "none"); };
  const label = e.id && document.querySelector('label[for="' + CSS.escape(e.id) + '"]');
  const byId = (e.getAttribute("aria-labelledby") || "").split(" ").map((i) => (document.getElementById(i) || {}).textContent || "").join(" ").trim();
  const inner = [...e.querySelectorAll("img[alt], svg title")].map((i) => i.alt || i.textContent).join(" ");
  const name = (e.getAttribute("aria-label") || byId || e.innerText || [...(e.labels || [])].map((l) => l.textContent).join(" ") || e.title || inner || "").trim().replace(/\\s+/g, " ").slice(0, 60);
  const box = e.getClientRects()[0] || e.getBoundingClientRect();  // the middle of what the window shows of it
  const middle = (from, to, end) => Math.min(Math.max((Math.max(from, 0) + Math.min(to, end)) / 2, 0), end - 1);
  const x = middle(box.left, box.right, innerWidth), y = middle(box.top, box.bottom, innerHeight);
  const top = document.elementFromPoint(x, y), near = [e, e.parentElement, label].filter(Boolean);
  return { what: e.tagName.toLowerCase() + (typeof e.className === "string" && e.className ? "." + e.className.trim().split(/\\s+/)[0] : ""), name,
    marked: [e, e.parentElement, label, e.querySelector("*")].some((n) => n && marks(n)) || marks(e, "::after") || marks(e, "::before"),
    covered: box.width > 1 && !(top && near.some((n) => n.contains(top) || top.contains(n))),
    outside: box.bottom < 0 || box.top > innerHeight || box.right < 0 || box.left > innerWidth };
})()`;
/** The first visible element that matches, given the focus and scrolled to the middle; false when there is none. */
const focusOn = (selector) => `(() => { const e = [...document.querySelectorAll(${JSON.stringify(selector)})].find((x) => x.offsetParent || x.matches(".huv-sr-only"));
  if (!e) return false; e.scrollIntoView({ block: "center" }); e.focus(); return true; })()`;

async function walk(path) {
  const page = await launch({ width: phone ? 390 : 1280, height: phone ? 800 : 900, mobile: phone, dark: true });
  const bad = (what) => problems.push(`${path}  ${what}`);
  const open = async () => { await page.navigate(site + path); await page.settle({ extra: 250 }); };
  const key = async (k, mods) => { await page.key(k, mods); await sleep(60); };
  const frames = async (ms) => { for (let t = 0; t < ms; t += 200) { await sleep(200); await page.screenshot("/dev/null"); } };  // animations end only when frames are drawn
  const focus = () => page.evaluate(FOCUS);
  const get = (js) => page.evaluate(js);
  const fresh = async () => { await get("localStorage.clear()"); await open(); };

  try {
    await open();
    await key("Tab");
    const first = await focus();
    if (!first || !/skip/i.test(first.name)) bad(`the first tab stop is not the skip link but ${first && first.what} "${first && first.name}"`);
    else if (first.outside || first.covered) bad("the skip link does not show when it has the focus");

    let stops = 1;
    for (; stops < 120; stops++) {
      await page.key("Tab", 0, { frame: stops % 8 === 0 });
      await sleep(25);
      let at = await focus();
      if (!at) break;
      if (at.covered || at.outside) { await frames(400); at = (await focus()) || at; }
      const where = `stop ${stops + 1}, ${at.what} "${at.name}"`;
      if (!at.name) bad(`${where}: no name`);
      if (!at.marked) bad(`${where}: no visible focus`);
      if (at.outside) bad(`${where}: outside the window`);
      if (at.covered) bad(`${where}: covered`);
    }
    notes.push(`${path}  ${stops} tab stops walked`);

    await fresh();
    if (!phone) {
      const from = await get(focusOn("main a[href]"));
      await key("/");
      await sleep(400);
      if (!(await get(`document.activeElement.matches(".md-search__input")`))) bad('"/" does not open search');
      await get(`new MutationObserver(() => { window.huvListed = Date.now(); }).observe(document.querySelector(".md-search-result__list"), { childList: true })`);
      for (const c of "defocus") await page.key(c);
      for (let i = 0; i < 75 && !(await get(`Date.now() - window.huvListed > 1000`)); i++) await sleep(200);  // until a list has stood for a second: the index loads with the first search, and each letter brings a new list
      await key("ArrowDown");
      if (!(await get(`document.activeElement.matches(".md-search-result__link")`))) bad("the arrow keys do not reach a search result");
      await key("Escape");
      await sleep(400);
      if (await get(`document.querySelector("#__search").checked`)) bad("Esc does not close search");
      if (from && !(await get(`!!document.activeElement.closest("main")`))) bad("the focus does not return from search");
    }

    if (phone) {
      const inside = `!!document.activeElement.closest(".md-sidebar--primary")`, visible = `document.activeElement.checkVisibility({ visibilityProperty: true, opacityProperty: true })`;
      await get(`document.querySelector('button[data-huv-opens="__drawer"]').focus()`);
      await key("Enter");
      await frames(400);
      if (!(await get(inside)) || !(await get(visible))) bad("the menu button does not take the focus into the sections");
      for (let i = 0; i < 30; i++) {
        await key("Tab");
        const at = await focus();
        if (at && ((!(await get(inside))) || at.covered || !(await get(visible)))) { bad(`the open menu lets the focus out, to ${at.what} "${at.name}"`); break; }
      }
      await key("Escape");
      await frames(400);
      if (!(await get(`document.activeElement.matches('button[data-huv-opens="__drawer"][aria-expanded="false"]')`))) bad("Esc does not close the menu and give the focus back");
      await get(`document.querySelector('button[data-huv-opens="__search"]').focus()`);
      await key("Space");
      await frames(400);
      if (!(await get(`document.activeElement.matches(".md-search__input")`))) bad("the search button does not open search");
      await key("Escape");
      await frames(400);
      if (!(await get(`document.activeElement.matches('button[data-huv-opens="__search"][aria-expanded="false"]')`))) bad("Esc does not close search and give the focus back");
    }

    const scheme = `document.body.getAttribute("data-md-color-scheme")`;
    const before = await get(`document.querySelector("[data-md-component=palette] input:checked").focus(), ${scheme}`);
    await key("ArrowRight");
    await sleep(300);
    if ((await get(scheme)) === before) bad("the scheme switch does not answer the arrow keys");
    if (!(await get(`!!document.activeElement.closest("[data-md-component=palette]")`))) bad("the focus leaves the scheme switch");
    await fresh();

    if (await get(focusOn("button.huv-motion"))) {
      await key("Enter");
      await sleep(250);
      const moving = await get(`[document.activeElement.getAttribute("aria-pressed"), [...document.querySelectorAll("main img")].filter((i) => i.offsetParent && /-anim-/.test(i.currentSrc)).length]`);
      if (moving[0] !== "true" || moving[1]) bad(`"Pause animations" leaves ${moving[1]} running (pressed: ${moving[0]})`);
      await fresh();
    }

    if (await get(focusOn("figure a.glightbox"))) {
      await get("window.huvOpener = document.activeElement, 1");
      await key("Enter");
      await frames(1200);
      const viewer = await get(`(() => { const v = document.querySelector(".glightbox-container"); if (!v) return null; const i = v.querySelector(".gslide.current img");
        return { modal: v.getAttribute("aria-modal"), name: v.getAttribute("aria-label"), inside: v.contains(document.activeElement), alt: i ? i.alt.length : 0 }; })()`);
      if (!viewer) bad("Enter on a figure opens nothing");
      else {
        if (viewer.modal !== "true" || !viewer.name || !viewer.inside || viewer.alt < 10) bad(`the figure viewer: ${JSON.stringify(viewer)}`);
        for (let i = 0; i < 4; i++) await key("Tab");
        if (!(await get(`document.querySelector(".glightbox-container").contains(document.activeElement)`))) bad("Tab leaves the figure viewer");
        await key("Escape");
        await frames(1200);
        if (await get(`!!document.querySelector(".glightbox-container")`)) bad("Esc does not close the figure viewer");
        else if (!(await get("document.activeElement === window.huvOpener"))) bad("the focus does not return to the figure");
      }
    }

    if (await get(`!!document.querySelector(".huv-calc .huv-plot__probe")`)) await explorer({ bad, key, get, fresh });

    for (const width of [640, 320]) {
      await page.setViewport({ width, height: 512, mobile: false });
      await sleep(300);
      const over = await get("document.scrollingElement.scrollWidth - innerWidth");
      if (over > 1) bad(`${width} px: ${over} px of sideways scroll`);
    }
    await page.setViewport({ width: phone ? 390 : 1280, height: phone ? 800 : 900, mobile: phone });

    const media = (name, value) => page.send("Emulation.setEmulatedMedia", { media: "", features: [{ name: "prefers-color-scheme", value: "dark" }, { name, value }] });
    if (out) {
      const slug = path.replace(/\W+/g, "-").replace(/^-|-$/g, "") || "home";
      for (const [name, value] of [["forced-colors", "active"], ["prefers-contrast", "more"]]) {
        await media(name, value);
        await open();
        await page.screenshot(join(out, `${name}-${slug}${phone ? "-phone" : ""}.png`));
      }
    }
    await media("prefers-reduced-motion", "reduce");
    await open();
    const still = await get(`[[...document.querySelectorAll("main img")].filter((i) => i.offsetParent && /-anim-/.test(i.currentSrc)).length,
      document.getAnimations().filter((a) => a.playState === "running" && (a.effect.getTiming().iterations === Infinity || a.effect.getTiming().duration > 400)).length]`);
    if (still[0] || still[1]) bad(`reduced motion: ${still[0]} animated pictures, ${still[1]} running animations`);

    const errors = page.log.filter((line) => !/status of 404/.test(line));
    if (errors.length) bad(`console: ${errors.slice(0, 3).join(" | ")}`);
  } catch (e) {
    bad(`stopped: ${e.message.slice(0, 200)}`);
  } finally {
    await page.close();
  }
}

/** The keys of one explorer: every row of "The Playground explorers" in the statement. */
async function explorer({ bad, key, get, fresh }) {
  const url = "location.href", value = `document.activeElement.getAttribute("aria-valuetext")`;
  const changes = async (what, keyName, expression, mods) => {
    const was = await get(expression);
    await key(keyName, mods);
    for (let i = 0; i < 12 && (await get(expression)) === was; i++) await sleep(100);  // the address follows after a moment
    if ((await get(expression)) === was) bad(`explorer: ${keyName} on ${what} changes nothing`);
  };
  await get(focusOn(".huv-btn--scenario:nth-of-type(2), .huv-btn--scenario"));
  await changes("a scenario", "Enter", url);
  if (!(await get(`!!document.querySelector('.huv-btn--scenario[aria-current="true"]')`))) bad("explorer: the chosen scenario is not marked");
  await get(`(() => { const b = [...document.querySelectorAll(".huv-calc .huv-btn")].find((x) => x.textContent.trim() === "Reset"); b.focus(); })()`);
  await changes("Reset", "Space", url);

  const plots = await get(`document.querySelectorAll(".huv-calc .huv-plot__probe").length`);
  for (let i = 0; i < plots; i++) {
    await get(`(() => { const e = document.querySelectorAll(".huv-calc .huv-plot__probe")[${i}]; e.closest(".huv-calc").querySelector(".huv-plot__probe") && e.parentElement.scrollIntoView({ block: "center" }); e.focus(); })()`);
    await key("Home");
    const name = await get(`document.activeElement.getAttribute("aria-label")`);
    for (const k of ["ArrowRight", "End", "ArrowLeft", "Home"]) await changes(`"${name}"`, k, value);
    if (!(await get(value))) bad(`explorer: "${name}" announces nothing`);
    if (!(await get(`[...document.querySelectorAll(".huv-tooltip")].some((t) => t.offsetParent && getComputedStyle(t).visibility !== "hidden" && t.textContent.trim())`))) bad(`explorer: "${name}" shows no tooltip`);
    await key("Escape");
    if (await get(`[...document.querySelectorAll(".huv-tooltip")].some((t) => t.offsetParent && getComputedStyle(t).visibility !== "hidden")`)) bad(`explorer: Esc leaves the tooltip of "${name}"`);
    if (!(await get(`document.activeElement.matches(".huv-plot__probe")`))) bad(`explorer: Esc takes the focus from "${name}"`);
  }

  if (await get(focusOn(".huv-calc .huv-legend__toggle"))) {
    await changes("a legend button", "Enter", `document.activeElement.getAttribute("aria-pressed")`);
    await changes("a legend button", "Space", `document.activeElement.getAttribute("aria-pressed")`);
  }
  await fresh();
  if (await get(focusOn(".huv-calc .huv-field input[type=range], .huv-calc__side input[type=range]"))) await changes("a slider", "ArrowRight", url);
  await get(focusOn(".huv-calc details summary"));
  await changes("the data table's summary", "Enter", "document.activeElement.parentElement.open");
  if (await get(focusOn(".huv-calc th button"))) await changes("a column header", "Enter", `document.activeElement.closest("table").querySelector("tbody tr").textContent + document.activeElement.closest("th").getAttribute("aria-sort")`);
}

const queue = pages.length ? pages : [...PAGES], started = Date.now();
await Promise.all(Array.from({ length: 4 }, async () => { while (queue.length) await walk(queue.shift()); }));
console.log(notes.sort().join("\n"));
console.log(problems.length ? `\n${problems.length} problem(s)\n${problems.sort().join("\n")}` : "\nno problem found");
console.log(`${Math.round((Date.now() - started) / 1000)} s, ${phone ? "390" : "1280"} px`);
process.exit(problems.length ? 1 : 0);
