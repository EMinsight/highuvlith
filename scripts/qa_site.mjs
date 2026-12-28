#!/usr/bin/env node
// Headless QA of the built documentation site, plus a github.com preview of Markdown files.
//
//   node scripts/qa_site.mjs --site http://127.0.0.1:8793/highuvlith --modes light,dark,print,phone --sample --out <dir>
//   node scripts/qa_site.mjs --site <url> --all --github-preview --out <dir>        # nightly
//   node scripts/qa_site.mjs --github-preview README.md CONTRIBUTING.md docs/future/index.md   # no server
//   node scripts/qa_site.mjs --self-test                                            # fixtures prove the asserts fire
// Modes: light, dark, print, phone, phone-dark, print-dark (slate + print emulation: the CSS fallback alone). The
// print mode also runs the print-dark checks, and the dark mode opens one lightbox per page.
//   --a11y        also run axe-core (WCAG 2.2 A/AA + best practice) in every screen mode: critical/serious = error,
//                 moderate/minor = advisory warning (--strict never promotes it); raw results in <out>/a11y-raw.json
//   --a11y-only   run only the axe pass (no structural or page-form probe): the full-site accessibility scan
//
// Two classes of assert:
//   STRUCTURAL — errors in every mode: html.scrollWidth <= clientWidth; mjx-merror = 0; no broken image, and
//     none that is taller or lower than the place the page keeps for it;
//     exactly one visible <img> per #gh-*/#only-* pair (normal, reduced-motion, motion-toggle-on and print
//     emulation) and the hidden variant in another lightbox gallery; no visible a.glightbox without a data-gallery
//     or sharing its gallery with a hidden anchor (the gallery a reader opens holds only what they can see); no
//     rendered focusable element in <article> with a 0x0 box; no clipped div.arithmatex / .huv-diagram /
//     .md-typeset__scrollwrap / pre > code (cut-off content is always an error; a scrollable block without the
//     data-huv-overflow cue is an error once layout.js is loaded); every python fence has its marker comment;
//     [data-huv-mounted] = [data-huv-calc]; no details element whose text (outside pre/code) holds |---, ]( or ![;
//     no request to another host (fonts, MathJax and Mermaid are served by the site).
//   PAGE-FORM — warnings unless HUV_QA_STRICT=1 or --strict (--tolerant forces warnings): a chip in every
//     p.huv-status; the hero figure within 900 px at 1280 px / two screens at 390 px; loading="lazy" after the
//     first figure; data-huv-section per path; image bytes and animated weight within BUDGETS (qa_lib.mjs); <= 1 autoplaying
//     raster; every -anim- image has a resolvable data-huv-still and shows its still under reduced motion; every
//     figure image is in the lightbox (a.glightbox, .huv-no-zoom opts out); no reveal effect leaves a figure at
//     opacity 0 on the first screen, under reduced motion or in print. DARK SCHEME — errors: printing from the dark
//     scheme shows exactly one variant per pair and it is the light one, and --huv-implemented prints #17703a
//     (print-dark); the open lightbox shows the figure on a transparent background (lightbox-bg). Pairs inside figure[data-huv-fallback]
//     (calculator fallbacks hidden on mount) and closed <details> are skipped.
// The github.com preview (markdown-it 14.1.0 GFM, vendored under scripts/cdp/vendor/) checks that no rule
// paragraph leaks site-only Markdown, the collapsed-block form, <picture> structure and the verify-example output rule; see qa_lib.mjs.
// Output: a Markdown report (<out>/qa-report.md, plus qa-report.json) listing errors and warnings separately,
// full-page screenshots per page x mode (--all/--shots always, --sample on failure). Exit 1 on any error,
// 2 on a usage or driver problem.

import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { basename, extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { launch } from "./cdp/driver.mjs";
import {
  A11Y_ALLOW, A11Y_SCOPED, AXE_TAGS, BUDGETS, connectionFailure, needsRetry, GITHUB_PREVIEW_SAMPLE, MODES, axeExpression, axeFindings, SAMPLE_PAGES, findingsFromProbe, githubPreview, lightboxBgFindings, lightboxFindings,
  lightboxOpenExpression, lightboxStateExpression, pageSlug, pairFindings, pairsExpression, printDarkFindings, probeExpression,
  sitemapPaths, thirdPartyFindings, wrapPreviewHtml,
} from "./cdp/qa_lib.mjs";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function usage(code = 0) {
  const text = readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").filter((l) => l.startsWith("//")).slice(0, 36).map((l) => l.slice(3)).join("\n");
  (code ? console.error : console.log)(text);
  process.exit(code);
}

function parseArgs(args) {
  const o = { modes: ["light", "dark", "print", "phone"], pages: [], files: [], sample: false, all: false, preview: false, shots: false, strict: null, settle: 300, out: null, site: null, root: process.cwd(), chrome: null, selfTest: false, quiet: false, a11y: false, a11yOnly: false };
  for (let i = 0; i < args.length; i++) {
    const a = args[i], next = () => { if (i + 1 >= args.length) usage(2); return args[++i]; };
    if (a === "--site") o.site = next().replace(/\/+$/, "");
    else if (a === "--modes") o.modes = next().split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--sample") o.sample = true;
    else if (a === "--all") o.all = true;
    else if (a === "--pages") o.pages.push(...next().split(",").map((s) => s.trim()).filter(Boolean));
    else if (a === "--github-preview") o.preview = true;
    else if (a === "--out") o.out = next();
    else if (a === "--root") o.root = next();
    else if (a === "--shots") o.shots = true;
    else if (a === "--strict") o.strict = true;
    else if (a === "--tolerant") o.strict = false;
    else if (a === "--settle") o.settle = Number(next()) || 0;
    else if (a === "--chrome") o.chrome = next();
    else if (a === "--self-test") o.selfTest = true;
    else if (a === "--a11y") o.a11y = true;
    else if (a === "--a11y-only") { o.a11y = true; o.a11yOnly = true; }
    else if (a === "--quiet" || a === "-q") o.quiet = true;
    else if (a === "-h" || a === "--help") usage(0);
    else if (a.startsWith("--")) { console.error(`unknown option ${a}`); usage(2); }
    else o.files.push(a);
  }
  for (const m of o.modes) if (!MODES[m]) { console.error(`unknown mode "${m}" (${Object.keys(MODES).join(", ")})`); process.exit(2); }
  if (o.strict === null) o.strict = process.env.HUV_QA_STRICT === "1";
  if (!o.site && !o.preview && !o.selfTest) usage(2);
  if (!o.sample && !o.all && !o.pages.length) o.sample = true;
  return o;
}

// ------------------------------------------------------------------------------------------ site QA

async function fetchSitemap(site) {
  const url = `${site}/sitemap.xml`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return sitemapPaths(await r.text());
}

async function runSite(o, report) {
  let paths;
  try { paths = await fetchSitemap(o.site); } catch (e) { console.error(`cannot read the sitemap: ${e.message}`); process.exit(2); }
  let selected;
  if (o.pages.length) selected = o.pages.map((p) => (p.startsWith("/") ? p : "/" + p)).map((p) => (p.endsWith("/") || /\.[a-z0-9]+$/i.test(p) ? p : p + "/"));
  else if (o.all) selected = paths;
  else {
    selected = SAMPLE_PAGES.filter((p) => paths.includes(p));
    for (const p of SAMPLE_PAGES) if (!paths.includes(p)) report.notes.push(`sample page ${p} is not in the sitemap (skipped)`);
  }
  report.pages = selected.length;
  const page = await launch({ ...MODES[o.modes[0]], chrome: o.chrome });
  try {
    for (const mode of o.modes) {
      const m = MODES[mode];
      await page.setViewport({ width: m.width, height: m.height, mobile: m.mobile });
      await page.setMedia({ dark: m.dark, media: m.media, reducedMotion: false });
      for (const path of selected) {
        const url = `${o.site}${path}`;
        const row = { page: path, mode, errors: [], warnings: [], info: [], screenshot: null };
        const t0 = Date.now();
        try {
          // A connection-level failure (the local server dropped a socket under load) reloads the page once and the
          // page is judged by the reload alone; HTTP 4xx/5xx are never retried, and a failure that repeats stays.
          for (let attempt = 0; attempt < 2; attempt++) {
            page.resetLog();
            await page.navigate(url);
            await page.settle({ extra: o.settle, folds: true });
            // The site is dark by default and its palette ignores the OS preference, so the
            // emulated prefers-color-scheme no longer picks the scheme: set Material's scheme
            // attribute for the mode explicitly (light/print/phone = default, dark = slate).
            await page.evaluate(`document.body.setAttribute("data-md-color-scheme", ${m.dark ? '"slate"' : '"default"'}); true`);
            await page.settle({ extra: 150 });
            if (attempt > 0 || !needsRetry(page.log)) break;
            const n = page.log.filter(connectionFailure).length;
            row.info.push(`reloaded once after ${n} connection-level failure(s)`);
            report.retries = (report.retries || 0) + 1;
          }
          if (!o.a11yOnly) {
            const probe = await page.evaluate(probeExpression({ path, mode }));
            const f = findingsFromProbe(probe, { path, mode, strict: o.strict });
            row.errors.push(...f.errors); row.warnings.push(...f.warnings); row.info.push(...f.info);
          }
          if (o.a11y && !m.media) await a11yPass(page, row, report, { path, mode });
          if (!o.a11yOnly && mode === "light") await extraPasses(page, row, o);
          if (!o.a11yOnly && (mode === "print" || mode === "print-dark")) await printDarkPass(page, row, mode);
        } catch (e) {
          row.errors.push({ rule: "driver", msg: `probe failed: ${e.message.slice(0, 200)}` });
        }
        for (const line of page.log) {
          if (/^EXCEPTION/.test(line)) row.warnings.push({ rule: "console", msg: line.slice(0, 200) });
          else if (/^log\.error/.test(line)) row.warnings.push({ rule: "console", msg: line.slice(0, 200) });
        }
        row.errors.push(...thirdPartyFindings(page.requests, o.site));
        promote(o, row);
        if (o.shots || (!o.a11yOnly && (o.all || row.errors.length))) {
          const file = join(o.out, `${pageSlug(path)}-${mode}.png`);
          try { await page.screenshot(file, { full: true }); row.screenshot = file; } catch (e) { row.warnings.push({ rule: "screenshot", msg: e.message.slice(0, 120) }); }
        }
        if (!o.a11yOnly && mode === "dark") await lightboxPass(page, row);
        row.ms = Date.now() - t0;
        report.rows.push(row);
        if (!o.quiet) console.log(`${(row.errors.length ? "FAIL" : row.warnings.length ? "warn" : "ok  ")} ${mode.padEnd(5)} ${path.padEnd(34)} e=${row.errors.length} w=${row.warnings.length} ${row.info[0] || ""} (${row.ms} ms)`);
      }
    }
  } finally {
    await page.close();
  }
}

/** --strict promotes page-form warnings to errors; the advisory axe findings (moderate/minor) stay warnings. */
function promote(o, row) {
  if (!o.strict) return;
  const keep = row.warnings.filter((w) => w.advisory);
  row.errors.push(...row.warnings.filter((w) => !w.advisory).map((w) => ({ ...w, promoted: true })));
  row.warnings = keep;
}

let AXE_SOURCE = null;
/** axe-core in the current page (injected once per navigation), its findings on the row and its raw result in the report. */
async function a11yPass(page, row, report, ctx) {
  if (AXE_SOURCE === null) AXE_SOURCE = readFileSync(join(HERE, "cdp", "vendor", "axe.min.js"), "utf8");
  let r;
  try { r = await page.evaluate(axeExpression(AXE_SOURCE)); } catch (e) { r = { error: e.message.slice(0, 200) }; }
  const f = axeFindings(r, { mode: ctx.mode });
  row.errors.push(...f.errors); row.warnings.push(...f.warnings); row.info.push(...f.info);
  report.a11y.push({ page: ctx.path, mode: ctx.mode, ...(r || {}) });
}

/** Light mode only: the pair rule under reduced-motion emulation, with the motion toggle pressed, and in print emulation. */
async function extraPasses(page, row, o) {
  const label = (s) => s;
  await page.setMedia({ reducedMotion: true });
  await sleep(400);
  let p = await page.evaluate(pairsExpression());
  row.errors.push(...pairFindings(p.pairs, label("reduced-motion")), ...lightboxFindings(p.anchors, "reduced-motion"));
  for (const a of p.anim) if (a.visible && !a.currentIsStill) row.warnings.push({ rule: "anim-still-swap", msg: `reduced-motion: ${a.src} still shows its animated source (expected the -still- swap)` });
  for (const f of p.faded || []) row.warnings.push({ rule: "effect-hidden", msg: `reduced-motion: figure "${f.text}" at opacity ${f.opacity} (the reveal effect must be disabled under prefers-reduced-motion)` });
  if (p.motionToggle) {
    await page.evaluate(`document.querySelector("button.huv-motion").click()`);
    await sleep(300);
    const t = await page.evaluate(pairsExpression());
    row.errors.push(...pairFindings(t.pairs, "toggle-on"), ...lightboxFindings(t.anchors, "toggle-on"));
    if (!t.motionPaused) row.warnings.push({ rule: "motion-toggle", msg: "pressing button.huv-motion did not set html[data-huv-motion=paused]" });
    for (const a of t.anim) if (a.visible && !a.currentIsStill) row.warnings.push({ rule: "anim-still-swap", msg: `toggle-on: ${a.src} still shows its animated source` });
    await page.evaluate(`document.querySelector("button.huv-motion").click()`);
    await sleep(100);
  } else {
    row.info.push("no motion toggle on this page (button.huv-motion absent)");
  }
  await page.setMedia({ reducedMotion: false, media: "print" });
  await sleep(400);
  p = await page.evaluate(pairsExpression());
  row.errors.push(...pairFindings(p.pairs, "print"), ...lightboxFindings(p.anchors, "print"));
  for (const f of p.faded || []) row.warnings.push({ rule: "effect-hidden", msg: `print: figure "${f.text}" at opacity ${f.opacity} (every figure prints)` });
  await page.setMedia({ media: "" });
  await sleep(100);
}

/** Printing from dark: slate attribute + print emulation, then the pair, lightbox and grade-token checks.
 *  The print mode runs it as a sub-pass and restores the light scheme afterwards. */
async function printDarkPass(page, row, mode) {
  if (mode === "print") {
    await page.evaluate(`document.body.setAttribute("data-md-color-scheme", "slate"); true`);
    await sleep(150);
  }
  try {
    const p = await page.evaluate(pairsExpression());
    p.implemented = await page.evaluate(`getComputedStyle(document.body).getPropertyValue("--huv-implemented").trim()`);
    row.errors.push(...printDarkFindings(p));
  } finally {
    if (mode === "print") await page.evaluate(`document.body.setAttribute("data-md-color-scheme", "default"); true`);
  }
}

/** Dark mode: open the first visible lightbox anchor and require a transparent image background; then close it. */
async function lightboxPass(page, row) {
  try {
    const href = await page.evaluate(lightboxOpenExpression());
    if (!href) return;
    let state = null;
    for (let i = 0; i < 10 && !state; i++) { await sleep(150); state = await page.evaluate(lightboxStateExpression()); }
    if (!state) { row.warnings.push({ rule: "lightbox-open", msg: `dark: clicking ${href} opened no .gslide.current img within 1.5 s` }); return; }
    row.errors.push(...lightboxBgFindings(state, "dark", href));
    row.info.push(`lightbox ${href}: img ${state.bg}, media ${state.media}`);
  } finally {
    await page.evaluate(`(() => { const c = document.querySelector(".gclose"); if (c) c.click(); return true; })()`);
    await sleep(450);
  }
}

// ------------------------------------------------------------------------------------------ github preview

function listDocs(root) {
  const skip = new Set(["figures", "includes", "hooks", "overrides", "javascripts", "stylesheets", "assets", "__pycache__"]);
  const out = [];
  const walk = (dir) => {
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      const st = statSync(p);
      if (st.isDirectory()) { if (!skip.has(name)) walk(p); }
      else if (name.endsWith(".md")) out.push(p);
    }
  };
  walk(join(root, "docs"));
  return out.sort();
}

function runPreview(o, report) {
  const files = o.files.length ? o.files.map((f) => resolve(o.root, f)) : (o.all ? listDocs(o.root) : GITHUB_PREVIEW_SAMPLE.map((f) => resolve(o.root, f)));
  const dir = join(o.out, "github-preview");
  mkdirSync(dir, { recursive: true });
  for (const file of files) {
    const rel = relative(o.root, file) || basename(file);
    const row = { page: rel, mode: "github", errors: [], warnings: [], info: [], screenshot: null };
    if (!existsSync(file)) { row.errors.push({ rule: "missing", msg: `${rel}: no such file` }); report.rows.push(row); continue; }
    const kind = /^(README|CONTRIBUTING)\.md$/i.test(basename(file)) ? "readme" : "docs";
    const text = readFileSync(file, "utf8");
    const r = githubPreview(text, { path: rel, kind });
    row.errors.push(...r.errors); row.warnings.push(...r.warnings);
    const html = join(dir, rel.replace(/^docs\//, "").replace(/[\/\\]/g, "-").replace(/\.md$/, "") + ".html");
    writeFileSync(html, wrapPreviewHtml(rel, r.html));
    row.screenshot = html;
    row.info.push(`kind=${kind} rendered=${html}`);
    promote(o, row);
    report.rows.push(row);
    if (!o.quiet) console.log(`${(row.errors.length ? "FAIL" : row.warnings.length ? "warn" : "ok  ")} gh    ${rel.padEnd(34)} e=${row.errors.length} w=${row.warnings.length}`);
  }
}

// ------------------------------------------------------------------------------------------ report

function writeReport(o, report) {
  const errors = report.rows.reduce((n, r) => n + r.errors.length, 0);
  const warnings = report.rows.reduce((n, r) => n + r.warnings.length, 0);
  const lines = [];
  lines.push("# qa_site report", "");
  lines.push(`- date: ${new Date().toISOString()}`);
  if (o.site) lines.push(`- site: ${o.site} · modes: ${o.modes.join(", ")} · pages: ${report.pages}`);
  if (o.preview) lines.push(`- github preview: ${report.rows.filter((r) => r.mode === "github").length} file(s)`);
  lines.push(`- mode: ${o.strict ? "STRICT (page-form findings are errors)" : "tolerant (page-form findings are warnings)"}`);
  lines.push(`- result: **${errors} error(s), ${warnings} warning(s)**`, "");
  if (report.retries) lines.push(`- reloads after a connection-level failure: ${report.retries} (the page was judged by the reload)`);
  for (const n of report.notes) lines.push(`- note: ${n}`);
  if (report.notes.length) lines.push("");
  lines.push("| page | mode | errors | warnings | info | artefact |", "|---|---|---|---|---|---|");
  for (const r of report.rows) lines.push(`| \`${r.page}\` | ${r.mode} | ${r.errors.length} | ${r.warnings.length} | ${(r.info[0] || "").replace(/\|/g, "/")} | ${r.screenshot ? "`" + basename(r.screenshot) + "`" : ""} |`);
  lines.push("", `## Errors (${errors})`, "");
  for (const r of report.rows) for (const e of r.errors) lines.push(`- **${r.page}** [${r.mode}] \`${e.rule}\`${e.promoted ? " (page-form, strict)" : ""} — ${e.msg}`);
  lines.push("", `## Warnings (${warnings})`, "");
  for (const r of report.rows) for (const w of r.warnings) lines.push(`- **${r.page}** [${r.mode}] \`${w.rule}\` — ${w.msg}`);
  const byRule = {};
  for (const r of report.rows) for (const f of [...r.errors, ...r.warnings]) byRule[f.rule] = (byRule[f.rule] || 0) + 1;
  lines.push("", "## Findings by rule", "", "| rule | count |", "|---|---|");
  for (const [k, v] of Object.entries(byRule).sort((a, b) => b[1] - a[1])) lines.push(`| \`${k}\` | ${v} |`);
  if (report.a11y.length) lines.push("", ...a11ySummary(report.a11y));
  lines.push("");
  mkdirSync(o.out, { recursive: true });
  if (report.a11y.length) writeFileSync(join(o.out, "a11y-raw.json"), JSON.stringify({ axeTags: AXE_TAGS, scoped: A11Y_SCOPED, allow: A11Y_ALLOW.map((a) => ({ rule: a.rule, target: String(a.target), summary: a.summary ? String(a.summary) : undefined, why: a.why })), results: report.a11y }, null, 1));
  writeFileSync(join(o.out, "qa-report.md"), lines.join("\n"));
  writeFileSync(join(o.out, "qa-report.json"), JSON.stringify({ ...report, strict: o.strict, errors, warnings }, null, 1));
  return { errors, warnings, byRule };
}

/** The accessibility section of the report: axe violations by rule × impact (nodes and page × mode runs). */
function a11ySummary(results) {
  const by = {};
  for (const r of results) for (const v of r.violations || []) {
    const k = `${v.id}|${v.impact}`;
    const b = (by[k] = by[k] || { id: v.id, impact: v.impact, nodes: 0, scoped: 0, runs: 0, help: v.help });
    b.runs++;
    for (const n of v.nodes) { if (n.scoped) b.scoped++; else b.nodes++; }
  }
  const rank = { critical: 0, serious: 1, moderate: 2, minor: 3 };
  const rows = Object.values(by).sort((a, b) => (rank[a.impact] - rank[b.impact]) || (b.nodes - a.nodes));
  const out = [`## Accessibility (axe-core ${results.find((r) => r.axe)?.axe || "?"}, ${results.length} page × mode runs)`, "", "| rule | impact | nodes | nodes in scoped regions | runs | help |", "|---|---|---|---|---|---|"];
  for (const b of rows) out.push(`| \`${b.id}\` | ${b.impact} | ${b.nodes} | ${b.scoped} | ${b.runs} | ${b.help.replace(/\|/g, "/")} |`);
  if (!rows.length) out.push("| (none) | | 0 | 0 | 0 | |");
  return out;
}

// ------------------------------------------------------------------------------------------ self-test

const PNG_1x1 = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");

function serveDir(dir, hook) {
  const types = { ".html": "text/html; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml", ".xml": "application/xml", ".js": "text/javascript", ".css": "text/css" };
  const server = createServer((req, res) => {
    if (hook && hook(req, res)) return;
    let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
    if (p.endsWith("/")) p += "index.html";
    const file = join(dir, p);
    if (!file.startsWith(dir) || !existsSync(file) || statSync(file).isDirectory()) { res.writeHead(404); res.end("not found"); return; }
    res.writeHead(200, { "content-type": types[extname(file)] || "application/octet-stream" });
    res.end(req.method === "HEAD" ? "" : readFileSync(file));
  });
  return new Promise((r) => server.listen(0, "127.0.0.1", () => r({ server, port: server.address().port })));
}

async function selfTest(o) {
  const dir = mkdtempSync(join(tmpdir(), "huv-qa-selftest-"));
  const img = (name) => writeFileSync(join(dir, name), PNG_1x1);
  img("x-light.png"); img("x-dark.png"); img("y-light.png"); img("y-dark.png"); img("n.png");
  const head = (extra = "") => `<!doctype html><html><head><meta charset="utf-8"><title>fixture</title><style>body{margin:0;width:100%}img[src$="#gh-dark-mode-only"]{display:none}a.glightbox:has(> img[src$="#gh-dark-mode-only"]){display:none}${extra}</style></head><body data-md-color-scheme="default"><div class="md-content"><div class="md-content__inner md-typeset">`;
  const tail = `</div></div></body></html>`;
  mkdirSync(join(dir, "good"), { recursive: true });
  mkdirSync(join(dir, "bad"), { recursive: true });
  mkdirSync(join(dir, "a11y-good"), { recursive: true });
  mkdirSync(join(dir, "a11y-bad"), { recursive: true });
  mkdirSync(join(dir, "keys"), { recursive: true });
  writeFileSync(join(dir, "good", "index.html"), head() + `
<p class="huv-status huv-status--implemented"><strong>Status:</strong> <span class="huv-chip huv-chip--implemented">✅ Implemented</span></p>
<span class="huv-section" data-huv-section="simulator" hidden></span>
<figure><a class="glightbox" data-gallery="light" href="../x-light.png"><img src="../x-light.png#gh-light-mode-only" alt="x"></a><a class="glightbox" data-gallery="dark" href="../x-dark.png"><img src="../x-dark.png#gh-dark-mode-only" alt="x" loading="lazy"></a></figure>
<figure><a class="glightbox" data-gallery="any" href="../n.png"><img src="../n.png" alt="neutral" loading="lazy"></a></figure>
<figure data-huv-fallback="hidden" style="display:none"><img src="../y-light.png#gh-light-mode-only" alt="y" loading="lazy"><img src="../y-dark.png#gh-dark-mode-only" alt="y" loading="lazy"></figure>
<div class="arithmatex" style="overflow:auto"><mjx-container>E = mc²</mjx-container></div>
<!-- verify-example -->
<div class="language-python highlight"><pre><code>print(1)</code></pre></div>
<details class="success"><summary>Output</summary><pre><code>| raw | inside code is fine |</code></pre></details>
<div class="admonition example"><p class="admonition-title">Try it</p><p>prose</p><p><!-- example-skip: fixture --></p><div class="language-python highlight"><pre><code>print(3)</code></pre></div></div>
<div class="admonition example"><p class="admonition-title">Try it</p><p><!-- verify-example -->
<div class="language-python highlight"><pre><code>print(4)</code></pre></div></div>
<details><summary>Validation</summary><table><tr><th>Claim</th></tr><tr><td><a href="x">link</a></td></tr></table></details>
<div class="huv-calc" data-huv-calc="rayleigh" data-huv-mounted="true"></div>
<style>.labelled::before{content:"Default";position:absolute;left:0}</style><p class="labelled" style="position:relative;padding-left:5em">required</p>
<h2 style="font-size:40px;line-height:1">Two lines<br>set tight</h2><p style="position:relative">shown<span style="position:absolute;left:0;opacity:0">not shown</span><span style="position:absolute;left:0;clip-path:inset(50%)">for screen readers</span></p>
` + tail);
  writeFileSync(join(dir, "bad", "index.html"), head(`img[src$="#gh-dark-mode-only"]{display:inline}`) + `
<script src="../javascripts/layout.js"></script>
<p class="huv-status huv-status--implemented"><strong>Status:</strong> ✅ Implemented</p>
<div style="width:2000px;height:4px;background:#ccc"></div>
<figure><img src="../x-light.png#gh-light-mode-only" alt="x"><img src="../x-dark.png#gh-dark-mode-only" alt="x"></figure>
<figure><a class="glightbox" href="../n.png"><img src="../n.png" alt="neutral"></a><a class="glightbox" data-gallery="dark" href="../y-dark.png" style="display:block;width:fit-content"><img src="../y-dark.png#gh-dark-mode-only" alt="hidden" style="display:none"></a></figure>
<p><a href="#zero" style="display:block;width:0;height:0"></a></p>
<img src="../missing.png" alt="missing">
<img src="../n.png" alt="a square in the place of a strip" width="100" height="20" style="height:auto">
<figure style="opacity:0"><img src="../y-light.png#gh-light-mode-only" alt="y"><img src="../y-dark.png#gh-dark-mode-only" alt="y"></figure>
<div class="arithmatex" style="overflow:hidden;width:200px"><mjx-container><span style="display:inline-block;width:900px">wide math</span></mjx-container></div>
<div class="arithmatex" style="overflow:auto;width:200px"><mjx-container><span style="display:inline-block;width:900px">wide math</span></mjx-container></div>
<mjx-merror>bad</mjx-merror>
<div class="language-python highlight"><pre><code>print(2)</code></pre></div>
<details><summary>Validation — 3 tests</summary>
| Claim | Test | Tolerance |
|---|---|---|
| a | [t](x) | 1e-9 |
</details>
<div class="huv-calc" data-huv-calc="rayleigh"></div>
<p style="position:relative">under<span style="position:absolute;left:0">over</span></p>
<div style="font:12px/20px Arial"><details><summary>Show one table</summary></details><details style="margin-top:-14px"><summary>Show another table</summary></details></div>
<style>.labelled::before{content:"Default";position:absolute;left:0}</style><p class="labelled" style="position:relative">required</p>
` + tail);
  writeFileSync(join(dir, "sitemap.xml"), `<urlset><url><loc>http://x/</loc></url><url><loc>http://x/good/</loc></url><url><loc>http://x/bad/</loc></url></urlset>`);
  // the connection-flake fixture: /flaky.js drops its socket while `dropping` is set (Chrome retries a reset once on
  // its own, so one drop is not enough); /gone.js is always a 404
  let dropping = true;
  const { server, port } = await serveDir(dir, (req) => {
    if (req.url.startsWith("/flaky.js") && dropping) { req.socket.destroy(); return true; }
    return false;
  });
  writeFileSync(join(dir, "flaky.js"), "window.__flaky = true;");
  mkdirSync(join(dir, "flake"), { recursive: true });
  writeFileSync(join(dir, "flake", "index.html"), `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>flake</title><script src="../flaky.js"></script><script src="../gone.js"></script></head><body><main><h1>flake</h1></main></body></html>`);
  const page = await launch({ ...MODES.light, chrome: o.chrome });
  let failed = 0;
  const expect = (cond, what) => { console.log(`${cond ? "PASS" : "FAIL"}  ${what}`); if (!cond) failed++; };
  try {
    for (const which of ["good", "bad"]) {
      await page.navigate(`http://127.0.0.1:${port}/${which}/`);
      await page.settle({ extra: 100 });
      const probe = await page.evaluate(probeExpression({ path: `/${which}/`, mode: "light" }));
      const f = findingsFromProbe(probe, { path: `/${which}/`, mode: "light", strict: false });
      const rules = new Set(f.errors.map((e) => e.rule));
      if (which === "good") {
        expect(f.errors.length === 0, `good fixture: 0 structural errors (${f.errors.map((e) => e.rule).join(",") || "none"}) — the hidden figure[data-huv-fallback] pair is skipped, the <p>-wrapped markers inside admonitions count, the hidden dark anchor is no tab stop and the "any" gallery holds no hidden image`);
        expect(probe.fences.length === 3 && probe.fences.every((x) => x.ok), `good fixture: 3 python fences all carry a marker (${probe.fences.map((x) => x.marker).join(" | ")})`);
        expect(f.warnings.length === 0, `good fixture: 0 page-form warnings (${f.warnings.map((w) => w.rule).join(",") || "none"})`);
      } else {
        for (const rule of ["overflow-x", "pair-visible", "lightbox-gallery", "focus-zero", "broken-image", "image-jump", "overflow-clipped", "overflow-cue", "text-overlap", "mathjax-error", "fence-marker", "details-leak", "calc-mounted"]) {
          expect(rules.has(rule), `bad fixture: ${rule} fires`);
        }
        expect(f.errors.filter((e) => e.rule === "text-overlap").length === 3, `bad fixture: text over text, two rows a few pixels apart, and a ::before label over its value (${f.errors.filter((e) => e.rule === "text-overlap").map((e) => e.msg).join("; ")})`);
        expect(f.warnings.some((w) => w.rule === "status-chip"), "bad fixture: status-chip is a page-form warning");
        expect(f.warnings.some((w) => w.rule === "lightbox"), "bad fixture: a figure image outside a.glightbox is a page-form warning (lightbox)");
        expect(f.warnings.some((w) => w.rule === "effect-hidden"), "bad fixture: a first-screen figure at opacity 0 is a page-form warning (effect-hidden)");
        expect(!f.errors.some((e) => /pair y-\*/.test(e.msg)), "bad fixture: the faded pair is still exactly one visible variant (opacity is not visibility)");
        expect(f.errors.some((e) => e.rule === "focus-zero" && /a\.glightbox/.test(e.msg)), "bad fixture: a rendered 0x0 a.glightbox around a hidden image is an invisible tab stop (focus-zero)");
        expect(f.errors.some((e) => e.rule === "lightbox-gallery" && /no data-gallery/.test(e.msg)), "bad fixture: a visible anchor without data-gallery pages through the hidden image (lightbox-gallery)");
        const strict = findingsFromProbe(probe, { path: "/bad/", mode: "light", strict: true });
        expect(strict.warnings.length === 0 && strict.errors.some((e) => e.rule === "status-chip"), "strict mode promotes page-form findings to errors");
      }
    }
    // --a11y: axe on two fixtures — a clean page, and one with a defect per class of finding
    const a11yHead = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>a11y fixture</title></head><body><header><a href="#m">Skip</a></header><main id="m"><h1>Fixture</h1>`;
    writeFileSync(join(dir, "a11y-good", "index.html"), a11yHead + `<p>Text with <a href="../good/">a link that is underlined</a>.</p><figure><img src="../n.png" alt="a dot" width="10" height="10"><figcaption>A caption.</figcaption></figure><button type="button">Pause animations</button></main></body></html>`);
    writeFileSync(join(dir, "a11y-bad", "index.html"), a11yHead + `
<img src="../n.png" width="10" height="10">
<p style="color:#999;background:#fff">Grey text at 2.8:1.</p>
<button type="button" style="width:40px;height:40px"></button>
<p><a href="../good/" style="display:inline-block;width:30px;height:30px"><img src="../n.png" alt=""></a></p>
<h4>Skipped from h1 to h4</h4>
<div class="huv-calc"><button type="button" style="width:40px;height:40px"></button></div>
</main></body></html>`);
    const AXE = readFileSync(join(HERE, "cdp", "vendor", "axe.min.js"), "utf8");
    for (const which of ["a11y-good", "a11y-bad"]) {
      await page.navigate(`http://127.0.0.1:${port}/${which}/`);
      await page.settle({ extra: 50 });
      const r = await page.evaluate(axeExpression(AXE, { scoped: [{ selector: ".huv-calc" }] }));  // proves the scoping mechanism (A11Y_SCOPED itself is empty)
      const f = axeFindings(r, { mode: "light" });
      if (which === "a11y-good") {
        expect(f.errors.length === 0 && f.warnings.length === 0, `a11y-good: axe ${r.axe} finds nothing (${[...f.errors, ...f.warnings].map((x) => x.rule).join(",") || "none"})`);
      } else {
        const rules = new Set(f.errors.map((e) => e.rule));
        for (const rule of ["axe/image-alt", "axe/color-contrast", "axe/button-name", "axe/link-name"]) expect(rules.has(rule), `a11y-bad: ${rule} is an error (critical/serious)`);
        expect(f.warnings.some((w) => w.rule === "axe/heading-order" && w.advisory), "a11y-bad: a moderate finding (heading-order) is an advisory warning");
        expect(f.warnings.some((w) => w.rule === "axe-scoped/button-name" && w.advisory) && f.errors.find((e) => e.rule === "axe/button-name").msg.includes("1 node(s)"), "a11y-bad: the unnamed button inside .huv-calc is scoped out (advisory), the one outside stays an error");
        const strictRow = { errors: [], warnings: [...f.warnings] };
        promote({ strict: true }, strictRow);
        expect(strictRow.warnings.length === f.warnings.length && strictRow.errors.length === 0, "a11y-bad: --strict never promotes the advisory axe warnings");
        const allowed = axeFindings(r, { mode: "light" }, [{ rule: "image-alt", target: /img/, why: "fixture" }]);
        expect(!allowed.errors.some((e) => e.rule === "axe/image-alt") && allowed.info.some((i) => /allow-listed/.test(i)), "a11y-bad: an allow-list entry drops its nodes to info");
      }
    }
    // driver.key(): real key presses — Enter and Space activate a focused button, Tab moves focus, characters type
    writeFileSync(join(dir, "keys", "index.html"), `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>keys</title></head><body><main><button id="b" type="button">Go</button><input id="t" type="text"><button id="c" type="button">Next</button></main><button id="r" type="button">Later</button><script>window.__clicks = 0; window.__raf = 0; document.getElementById("b").addEventListener("click", () => window.__clicks++); document.getElementById("r").addEventListener("click", () => requestAnimationFrame(() => window.__raf++));</script></body></html>`);
    await page.navigate(`http://127.0.0.1:${port}/keys/`); await page.settle({ extra: 50 });
    await page.evaluate(`document.getElementById("b").focus()`);
    await page.key("Enter"); await sleep(50);
    expect(await page.evaluate("window.__clicks") === 1, "driver.key: Enter activates a focused button");
    await page.key(" "); await sleep(50);
    expect(await page.evaluate("window.__clicks") === 2, "driver.key: Space activates a focused button");
    await page.key("Tab"); await page.key("s"); await page.key("/"); await page.key("4"); await page.key("Tab"); await sleep(50);
    expect(await page.evaluate(`document.getElementById("t").value === "s/4" && document.activeElement.id === "c"`), "driver.key: Tab moves focus and printable characters type into a field");
    await page.key("Tab", 8); await sleep(50);
    expect(await page.evaluate(`document.activeElement.id === "t"`), "driver.key: Shift+Tab moves focus back");
    await page.evaluate(`document.getElementById("r").focus()`);
    await page.key("Enter"); await sleep(50);
    await page.key(" "); await sleep(50);
    expect(await page.evaluate("window.__raf") === 2, "driver.key: a handler that updates inside requestAnimationFrame runs after Enter and after Space (the key step forces a frame)");
    // connection-level failure: reloaded once and judged by the reload; an HTTP 404 is never a reason to retry
    await page.navigate(`http://127.0.0.1:${port}/flake/`); await page.settle({ extra: 100 });
    const first = page.log.slice(), firstRan = await page.evaluate("!!window.__flaky");
    page.resetLog();
    dropping = false;
    await page.navigate(`http://127.0.0.1:${port}/flake/`); await page.settle({ extra: 100 });
    const second = page.log.slice(), secondRan = await page.evaluate("!!window.__flaky");
    page.resetLog();
    expect(needsRetry(first) && !firstRan, `flake: the dropped socket is a connection-level failure (${first.filter(connectionFailure).map((l) => (l.match(/net::ERR_\w+/) || [l])[0]).join(", ") || "none seen"})`);
    expect(!needsRetry(second) && secondRan, "flake: the reload is clean and the script ran");
    const gone = [...first, ...second].filter((l) => /gone\.js/.test(l));
    expect(gone.length >= 2 && gone.every((l) => !connectionFailure(l)), `flake: the 404 is logged on both loads and never classified as a connection failure (${(gone[0] || "not logged").slice(0, 90)})`);
  } finally {
    await page.close();
    server.close();
  }
  // github preview fixtures
  const bareDetails = `# T\n\n<details>\n<summary>The ladder as a table</summary>\n| a | b |\n|---|---|\n| 1 | [x](y) |\n</details>\n`;
  let r = githubPreview(bareDetails, { path: "f.md", kind: "docs" });
  expect(r.errors.some((e) => e.rule === "details-form"), "preview: bare <details> on a docs page is an error");
  expect(r.errors.some((e) => e.rule === "details-leak"), "preview: a table inside a details block without a blank line leaks on github.com");
  const goodDetails = `# T\n\n<details markdown="1">\n<summary>The ladder as a table</summary>\n\n| a | b |\n|---|---|\n| 1 | [x](y) |\n\n</details>\n`;
  r = githubPreview(goodDetails, { path: "g.md", kind: "docs" });
  expect(r.errors.length === 0, `preview: <details markdown="1"> + blank line renders its table (${r.errors.map((e) => e.rule).join(",") || "no errors"})`);
  r = githubPreview(`# T\n\n??? info "Data"\n\n    body\n`, { path: "h.md", kind: "docs" });
  expect(r.errors.some((e) => e.rule === "admonition-leak"), "preview: a ??? line other than success \"Output\" is a leak");
  r = githubPreview(`# T\n\n<!-- verify-example -->\n\`\`\`python\nprint(1)\n\`\`\`\n\nA sentence.\n\n???+ success "Output"\n\n    \`\`\`text\n    1\n    \`\`\`\n`, { path: "i.md", kind: "docs" });
  expect(r.errors.some((e) => e.rule === "output-unchecked"), "preview: an output block separated from its fence is silently unchecked (error)");
  r = githubPreview(`# T\n\n<!-- verify-example -->\n\`\`\`python\nprint(1)\n\`\`\`\n\n\`\`\`text\n1\n\`\`\`\n`, { path: "r.md", kind: "readme" });
  expect(r.errors.length === 0 && r.warnings.length === 0, "preview: the README bare text-fence idiom passes clean");
  r = githubPreview(`# T\n\nYou must never use this.\n\n!!! note "x"\n\n    body\n`, { path: "k.md", kind: "readme" });
  expect(r.errors.some((e) => e.rule === "admonition-leak"), "preview: !!! in a GitHub-only file is a leak");
  console.log(failed ? `self-test: ${failed} FAILED` : "self-test: all expectations hold");
  process.exit(failed ? 1 : 0);
}

// ------------------------------------------------------------------------------------------ main

const o = parseArgs(process.argv.slice(2));
if (o.selfTest) await selfTest(o);
if (!o.out) o.out = mkdtempSync(join(tmpdir(), "huv-qa-"));
mkdirSync(o.out, { recursive: true });
const report = { rows: [], notes: [], pages: 0, a11y: [] };
if (o.site) await runSite(o, report);
if (o.preview) runPreview(o, report);
const { errors, warnings, byRule } = writeReport(o, report);
const top = Object.entries(byRule).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, v]) => `${k}=${v}`).join(" ");
console.log(`report: ${join(o.out, "qa-report.md")}`);
console.log(`qa_site: ${errors} error(s), ${warnings} warning(s) [${o.strict ? "strict" : "tolerant"}]${top ? " — " + top : ""}`);
process.exit(errors ? 1 : 0);
