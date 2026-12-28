#!/usr/bin/env node
/* swap_check.mjs — pages as readers meet them. Only the first page of a visit is loaded. After that Material fetches the
   page behind a link and swaps it in (navigation.instant). A script that runs once, or that looks for its files beside
   the page now shown, fails there, and a check that loads its pages never sees it.

     node scripts/swap_check.mjs --site http://127.0.0.1:8000/highuvlith [--all] [--phone] [/page/ …]

   Every page is loaded in one window and reached by a link in another. Both must show the same: title, text, height, the
   current entries of the menu, and the number of every component of the site, of the formulas and of the drawings. After
   the swap the title has been given to screen readers, the next Tab reaches the skip link or, after a link into a page,
   its target, a figure opens in the viewer, and the first slider of an explorer moves. A visit that begins on the
   not-found page gets its next page whole as well.
   Material swaps only between addresses that sitemap.xml lists: serve the site with scripts/serve_site.py, which names
   itself there. Exit status 1: something differs; 2: no page was swapped. Ten seconds, with --all about two minutes. */
import { launch } from "./cdp/driver.mjs";
import { sitemapPaths } from "./cdp/qa_lib.mjs";

const PAGES = ["/", "/history/euv/", "/history/tool-data/", "/sources/lpp/", "/processes/talbot/", "/optics/", "/materials/",
  "/capability-matrix/", "/reference/glossary/", "/cli/", "/playground/", "/playground/resolution/", "/playground/shot-noise/"];
const WINDOWS = 3;  // pairs of windows side by side
const args = process.argv.slice(2);
const site = (args.includes("--site") ? args.splice(args.indexOf("--site"), 2)[1] : "").replace(/\/$/, "");
const all = args.includes("--all"), phone = args.includes("--phone");
if (!site) { console.error("usage: node scripts/swap_check.mjs --site URL [--all] [--phone] [/page/ …]"); process.exit(2); }

const named = args.filter((a) => a.startsWith("/"));
const listed = sitemapPaths(await (await fetch(`${site}/sitemap.xml`)).text());
const pages = named.length ? named : all ? listed : PAGES.filter((p) => listed.includes(p));
const queue = [...pages], problems = [], sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let swaps = 0;

/* What a page shows. What explorers say to screen readers is left out: it follows a moment after the drawing. */
const STATE = `(() => {
  const all = (s) => [...document.querySelectorAll(s)], n = {}, words = (e) => e.innerText.replace(/\\s+/g, " ").trim();
  for (const e of all("body *")) for (const c of e.classList) if (/^(huv-|MathJax|mermaid|arithmatex|glightbox|md-clipboard|md-code|md-annotation)/.test(c)) n["." + c] = (n["." + c] || 0) + 1;
  for (const s of ["img", "canvas", "article svg", "article button", "article input", "details", "[data-huv-mounted]", "[data-huv-overflow]", "[data-huv-load=failed]"]) n[s] = all(s).length;
  n["formulas not set"] = all(".arithmatex").filter((e) => !e.querySelector("mjx-container")).length;
  n.title = document.title;
  n["current entries"] = all(".md-nav__link--active, .md-tabs__item--active").map((e) => e.textContent.trim().replace(/\\s+/g, " ")).join(" | ");
  const live = all(".md-container :is([aria-live], [role=status])");
  live.forEach((e) => { e.style.display = "none"; });
  n.text = words(document.querySelector(".md-container"));
  live.forEach((e) => { e.style.display = ""; });
  n.height = document.documentElement.scrollHeight;
  return n;
})()`;

/* A link as an author writes it, followed from the page now shown. */
const follow = (url) => `(async () => {
  const shown = () => document.querySelector("[data-md-component=container]"), old = shown(), a = document.createElement("a");
  a.href = ${JSON.stringify(url)}; a.textContent = "a link"; document.querySelector("article").append(a); a.focus({ preventScroll: true }); a.click();
  for (let i = 0; i < 400; i++) { await new Promise((r) => setTimeout(r, 25)); if (shown() !== old) return true; }
  return false; })()`;

const AFTER = `(() => { const v = document.querySelector("body > p.huv-sr-only[role=status]"); return { said: v && v.textContent, at: document.activeElement.tagName }; })()`;
const FOCUS = `(() => { const e = document.activeElement; return { skip: e.matches(".md-skip"), name: (e.getAttribute("aria-label") || e.textContent || e.tagName).trim().slice(0, 40) }; })()`;
const FIGURE = `(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms)), a = [...document.querySelectorAll("a.glightbox")].find((x) => x.getBoundingClientRect().width > 40);
  if (!a) return "none";
  a.click();
  for (let i = 0; i < 40; i++) { await wait(100); const im = document.querySelector(".gslide.current img"); if (im && im.naturalWidth) { document.querySelector(".gclose").click(); await wait(600); return "opened"; } }
  return a.getAttribute("href") + " did not open"; })()`;
const SLIDER = `(async () => {
  const s = document.querySelector("[data-huv-mounted] input[type=range]"); if (!s) return "none";
  const say = () => s.closest("[data-huv-mounted]").innerText + s.getAttribute("aria-valuetext"), before = say();
  s.value = +s.value > +s.min ? s.min : s.max; for (const k of ["input", "change"]) s.dispatchEvent(new Event(k, { bubbles: true }));
  for (let i = 0; i < 30; i++) { await new Promise((r) => setTimeout(r, 100)); if (say() !== before) return "answered"; }
  return "the first slider changes nothing"; })()`;

function differences(want, got) {
  const found = [];
  for (const key of new Set([...Object.keys(want), ...Object.keys(got)])) {
    const x = want[key] ?? 0, y = got[key] ?? 0;
    if (key === "height" ? Math.abs(x - y) <= 2 : x === y) continue;
    if (key !== "text") { found.push(`${key}: ${x} when loaded, ${y} when swapped in`); continue; }
    const a = x.split(" "), b = y.split(" "); let i = 0; while (a[i] === b[i]) i++;
    found.push(`text: "${a.slice(i, i + 12).join(" ")}" when loaded, "${b.slice(i, i + 12).join(" ")}" when swapped in`);
  }
  return found;
}

async function compare(loaded, swapped, path) {
  const bad = (what) => problems.push(`${path}  ${what}`), settled = { extra: 300, folds: true };
  await loaded.navigate(site + path); await loaded.settle(settled);
  const want = await loaded.evaluate(STATE);
  swapped.resetLog();
  if (!(await swapped.evaluate(follow(site + path)).catch(() => false))) { bad("was not swapped in"); await swapped.navigate(site + "/"); return; }
  swaps++;
  await swapped.settle(settled);
  const after = await swapped.evaluate(AFTER);
  if (after.said !== want.title) bad(`the title is not read out: "${after.said}"`);
  let found = differences(want, await swapped.evaluate(STATE));
  if (found.length) {  // on a busy machine a font may still be on its way: only what lasts counts
    await sleep(2000);
    found = differences(await loaded.evaluate(STATE), await swapped.evaluate(STATE));
  }
  found.forEach(bad);
  await swapped.key("Tab");
  const first = await swapped.evaluate(FOCUS);
  if (!first.skip) bad(`the first Tab reaches "${first.name}", not the skip link`);
  const figure = await swapped.evaluate(FIGURE), slider = await swapped.evaluate(SLIDER);
  if (!/^(none|opened)$/.test(figure)) bad(figure);
  if (!/^(none|answered)$/.test(slider)) bad(slider);
  for (const line of swapped.log) bad(line);
}

/* A link into a page: its target is on the screen, and the next Tab goes on from there. */
async function target(page) {
  const path = "/capability-matrix/", id = "cm-flare";
  if (!listed.includes(path)) return;
  if (!(await page.evaluate(follow(`${site}${path}#${id}`)))) { problems.push(`${path}#${id}  was not swapped in`); return; }
  await page.settle({ extra: 500 });
  await page.key("Tab");
  const at = await page.evaluate(`(() => { const t = document.getElementById("${id}"), y = t ? t.getBoundingClientRect().top : -1; return { seen: y >= 0 && y < innerHeight, in: !!t && t.contains(document.activeElement) }; })()`);
  if (!at.seen) problems.push(`${path}#${id}  the target of the link is not on the screen`);
  if (!at.in) problems.push(`${path}#${id}  the first Tab does not go on from the target of the link`);
}

/* A visit that begins on the not-found page, which the plugin of the figure viewer knows nothing of. */
async function fromNotFound(page) {
  const path = "/history/euv/";
  if (!listed.includes(path)) return;
  await page.navigate(`${site}/404.html`);
  await page.settle({ extra: 200 });
  await page.evaluate(follow(site + path)).catch(() => false);  // the page is loaded, which ends the evaluation
  for (let i = 0; i < 100; i++) {
    if (await page.evaluate(`location.href === ${JSON.stringify(site + path)} && document.readyState === "complete"`).catch(() => false)) break;
    await sleep(100);
  }
  await page.settle({ extra: 300 });
  const figure = await page.evaluate(FIGURE).catch((e) => e.message);
  if (figure !== "opened") problems.push(`${path} after /404.html  figure: ${figure}`);
}

async function work(number) {
  const size = { width: phone ? 390 : 1280, height: phone ? 800 : 900, mobile: phone, dark: true };
  const [loaded, swapped] = await Promise.all([launch(size), launch(size)]);
  // Every visit starts on the home page: no other page lies as deep, so an address taken from the wrong place is wrong.
  const start = async () => { await swapped.navigate(site + "/"); await swapped.settle({ extra: 200 }); };
  try {
    for (const w of [loaded, swapped]) await w.setMedia({ reducedMotion: true });
    await start();
    while (queue.length) {
      const path = queue.shift();
      try { await compare(loaded, swapped, path); } catch (e) { problems.push(`${path}  ${e.message}`); await start(); }
    }
    if (number === 0 && swaps) { await target(swapped); await fromNotFound(loaded); }
  } finally { await Promise.all([loaded.close(), swapped.close()]); }
}

await Promise.all(Array.from({ length: Math.min(WINDOWS, pages.length) }, (_, i) => work(i)));
if (!swaps) { console.error(`no page was swapped in: ${site}/sitemap.xml has to list the pages under this address, port included (scripts/serve_site.py sees to that)`); process.exit(2); }
console.log(`${swaps} of ${pages.length} page(s) reached by a link${phone ? " on a phone" : ""}, ${problems.length} problem(s)`);
for (const p of problems.sort()) console.log("  " + p.slice(0, 400));
process.exit(problems.length ? 1 : 0);
