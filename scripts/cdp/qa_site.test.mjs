// node --test scripts/cdp/qa_site.test.mjs — the pure helpers of qa_lib.mjs (no Chrome needed).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import {
  CONNECTION_ERRORS, connectionFailure, needsRetry, thirdPartyFindings, A11Y_ALLOW, A11Y_SCOPED, AXE_BLOCKING, AXE_TAGS, axeExpression, axeFindings, MODES, PRINT_IMPLEMENTED, checkUrls, SAMPLE_PAGES, expectedSection, findingsFromProbe, githubPreview, lightboxBgFindings, lightboxFindings,
  lightboxOpenExpression, lightboxStateExpression, pageSlug, pairFindings, pairKey, pairsExpression, printDarkFindings,
  probeExpression, renderGfm, sitemapPaths, stripFrontMatter,
} from "./qa_lib.mjs";

test("sitemapPaths strips the site_url prefix and keeps the root first", () => {
  const xml = `<urlset><url><loc>https://sonoransun.github.io/highuvlith/</loc></url>
    <url><loc>https://sonoransun.github.io/highuvlith/history/euv/</loc></url>
    <url><loc>https://sonoransun.github.io/highuvlith/pipeline/</loc></url></urlset>`;
  assert.deepEqual(sitemapPaths(xml), ["/", "/history/euv/", "/pipeline/"]);
  assert.deepEqual(sitemapPaths(""), []);
});

test("pageSlug and expectedSection", () => {
  assert.equal(pageSlug("/"), "home");
  assert.equal(pageSlug("/history/euv/"), "history-euv");
  assert.equal(expectedSection("/"), "home");
  assert.equal(expectedSection("/history/euv/"), "history");
  assert.equal(expectedSection("/nodes/litho-math/"), "nodes");
  assert.equal(expectedSection("/future/"), "future");
  assert.equal(expectedSection("/playground/"), "simulator");
  assert.equal(expectedSection("/sources/lpp/"), "simulator");
  assert.equal(expectedSection("/capability-matrix/"), "reference");
  assert.equal(expectedSection("/roadmap/"), "reference");
  assert.equal(expectedSection("/python-api-modules/"), "reference");
  assert.equal(expectedSection("/_kit/"), null);
  assert.equal(SAMPLE_PAGES.length, 16);
  for (const p of ["/playground/", "/playground/aerial-image/", "/playground/talbot-carpet/", "/history/tool-data/"]) assert.ok(SAMPLE_PAGES.includes(p), p);
});

test("pairKey groups light/dark variants, both fragment conventions, stills and cache-busts", () => {
  assert.deepEqual(pairKey("../assets/images/sim/x-light.png#gh-light-mode-only"), { key: "../assets/images/sim/x-*.png", variant: "light", fragment: "gh-light-mode-only" });
  assert.equal(pairKey("../a/x-dark.svg#only-dark").key, "../a/x-*.svg");
  assert.equal(pairKey("a/x-anim-light.svg?v=2#gh-light-mode-only").key, pairKey("a/x-still-dark.svg#gh-dark-mode-only").key);
  assert.equal(pairKey("a/x-light.png"), null);
  assert.equal(pairKey("a/x.png#gh-light-mode-only"), null);
});

test("pairFindings: exactly one visible variant, closed details ignored, gallery must differ", () => {
  const ok = { "a-*.png": [{ variant: "light", visible: true, closed: false, gallery: "light" }, { variant: "dark", visible: false, closed: false, gallery: "dark" }] };
  assert.deepEqual(pairFindings(ok, "normal"), []);
  const both = { "a-*.png": [{ variant: "light", visible: true, closed: false }, { variant: "dark", visible: true, closed: false }] };
  assert.equal(pairFindings(both, "normal")[0].rule, "pair-visible");
  const none = { "a-*.png": [{ variant: "light", visible: false, closed: false }, { variant: "dark", visible: false, closed: false }] };
  assert.equal(pairFindings(none, "print")[0].rule, "pair-visible");
  const closed = { "a-*.png": [{ variant: "light", visible: false, closed: true }, { variant: "dark", visible: false, closed: true }] };
  assert.deepEqual(pairFindings(closed, "normal"), []);   // closed <details> or figure[data-huv-fallback]: hidden by design
  const gallery = { "a-*.png": [{ variant: "light", visible: true, closed: false, gallery: "g" }, { variant: "dark", visible: false, closed: false, gallery: "g" }] };
  assert.equal(pairFindings(gallery, "normal")[0].rule, "pair-gallery");
});

test("lightboxFindings: a visible anchor never shares its gallery (or the page-wide set) with a hidden image", () => {
  const paired = [{ src: "x-light.png", gallery: "light", visible: true, closed: false }, { src: "x-dark.png", gallery: "dark", visible: false, closed: false }];
  assert.deepEqual(lightboxFindings(paired, "normal"), []);
  // the GUI captures before the fix: no data-gallery → GLightbox opens the page-wide list, hidden dark variants included
  const bare = paired.concat([{ src: "gui-aerial-euv.png", gallery: "", visible: true, closed: false }]);
  const f = lightboxFindings(bare, "normal");
  assert.equal(f.length, 1);
  assert.equal(f[0].rule, "lightbox-gallery");
  assert.match(f[0].msg, /^normal: visible gui-aerial-euv\.png has no data-gallery.*1 hidden image\(s\) \(x-dark\.png\)/);
  // the hook's data-gallery="any": only scheme-neutral (always visible) images share it
  const any = paired.concat([{ src: "a.png", gallery: "any", visible: true, closed: false }, { src: "b.png", gallery: "any", visible: true, closed: false }]);
  assert.deepEqual(lightboxFindings(any, "normal"), []);
  // a hidden anchor in the visible one's gallery; one finding per gallery, not per anchor
  const shared = [{ src: "a.png", gallery: "g", visible: true, closed: false }, { src: "b.png", gallery: "g", visible: true, closed: false }, { src: "h.png", gallery: "g", visible: false, closed: false }];
  const g = lightboxFindings(shared, "print");
  assert.equal(g.length, 1);
  assert.match(g[0].msg, /^print: visible a\.png shares lightbox gallery "g" with 1 hidden image\(s\) \(h\.png\)/);
  // closed <details> / fallback figures are hidden by design; a page with no hidden anchor at all is clean
  assert.deepEqual(lightboxFindings([{ src: "a.png", gallery: "", visible: true, closed: false }, { src: "c.png", gallery: "", visible: false, closed: true }], "normal"), []);
  assert.deepEqual(lightboxFindings([{ src: "a.png", gallery: "", visible: true, closed: false }], "normal"), []);
  assert.deepEqual(lightboxFindings(undefined, "normal"), []);
});

test("printDarkFindings: one visible variant per pair, the light one, and light grade tokens on paper", () => {
  assert.deepEqual(MODES["print-dark"], { width: 1280, height: 900, dark: true, mobile: false, media: "print" });
  const light = { "a-*.png": [{ variant: "light", visible: true, closed: false, gallery: "light" }, { variant: "dark", visible: false, closed: false, gallery: "dark" }] };
  assert.deepEqual(printDarkFindings({ pairs: light, anchors: [], implemented: PRINT_IMPLEMENTED }), []);
  assert.deepEqual(printDarkFindings({ pairs: light, implemented: " #17703A " }), [], "computed values are trimmed and case-folded");
  // what the rule catches: the dark member prints (slate hides the light anchor, and Material's own hide is for screens only)
  const dark = { "a-*.png": [{ variant: "light", visible: false, closed: false }, { variant: "dark", visible: true, closed: false }] };
  const f = printDarkFindings({ pairs: dark, implemented: PRINT_IMPLEMENTED });
  assert.equal(f.length, 1);
  assert.equal(f[0].rule, "print-dark");
  assert.match(f[0].msg, /prints its dark variant/);
  // both members printing is the pair rule; a closed <details> pair is skipped
  const both = { "a-*.png": [{ variant: "light", visible: true, closed: false }, { variant: "dark", visible: true, closed: false }] };
  assert.deepEqual(printDarkFindings({ pairs: both, implemented: PRINT_IMPLEMENTED }).map((e) => e.rule), ["pair-visible"]);
  const closed = { "a-*.png": [{ variant: "light", visible: false, closed: true }, { variant: "dark", visible: true, closed: true }] };
  assert.deepEqual(printDarkFindings({ pairs: closed, implemented: PRINT_IMPLEMENTED }), []);
  // the dark grade value (or none) on paper
  const g = printDarkFindings({ pairs: {}, implemented: "#56c79c" });
  assert.equal(g.length, 1);
  assert.match(g[0].msg, /--huv-implemented computes to "#56c79c", expected #17703a/);
  assert.match(printDarkFindings({ pairs: {} })[0].msg, /\(unset\)/);
});

test("lightboxBgFindings: the open slide's image must keep a transparent background", () => {
  assert.deepEqual(lightboxBgFindings(null, "dark"), [], "no lightbox opened: nothing to judge");
  assert.deepEqual(lightboxBgFindings({ bg: "rgba(0, 0, 0, 0)" }, "dark"), []);
  assert.deepEqual(lightboxBgFindings({ bg: "transparent" }, "dark"), []);
  const white = lightboxBgFindings({ bg: "rgb(255, 255, 255)", media: "rgb(32, 30, 41)" }, "dark", "sim/x-dark.png");
  assert.equal(white.length, 1);
  assert.equal(white[0].rule, "lightbox-bg");
  assert.match(white[0].msg, /^dark: the lightbox image sim\/x-dark\.png has background rgb\(255, 255, 255\)/);
  assert.equal(lightboxBgFindings({ bg: "rgba(255, 255, 255, 0.5)" }, "dark").length, 1, "a translucent fill still tints the figure");
  for (const expr of [lightboxOpenExpression(), lightboxStateExpression()]) assert.doesNotThrow(() => new Function(`return ${expr}`));
  assert.ok(lightboxStateExpression().includes(".gslide.current img"));
});

const cleanProbe = () => ({
  ox: 0, mjx: 3, mjxErr: 0, broken: [], jumps: [], pairs: {}, overflow: [], cueMachinery: true, fences: [{ ok: true }], calc: 1, mounted: 1,
  detailsLeaks: [], status: { chip: true }, section: "simulator", hero: { top: 400 }, viewport: { w: 1280, h: 900 }, lazyMissing: [],
  bytesVisible: 100, anim: [], mermaidPending: 0, arithUntypeset: 0, figYs: [400],
});

test("findingsFromProbe: a clean probe yields no findings", () => {
  const f = findingsFromProbe(cleanProbe(), { path: "/pipeline/", mode: "light", strict: false });
  assert.deepEqual(f.errors, []);
  assert.deepEqual(f.warnings, []);
});

test("findingsFromProbe: structural rules are errors in tolerant mode", () => {
  const p = { ...cleanProbe(), ox: 12, mjxErr: 1, broken: ["x.png (404)"], jumps: ["a.svg: the page keeps 160 px for it and it is 489 px tall"], calc: 2, mounted: 1, fences: [{ ok: false, head: "import x" }],
    detailsLeaks: [{ summary: "Validation", hits: ["|---"] }],
    anchors: [{ src: "n.png", gallery: "", visible: true, closed: false }, { src: "x-dark.png", gallery: "dark", visible: false, closed: false }],
    focusZero: ["a.glightbox sim/x-dark.png"],
    overflow: [{ sel: "div.arithmatex", scrollWidth: 900, clientWidth: 600, overflowX: "hidden", scrollable: false, cue: false, text: "" },
               { sel: ".huv-diagram", scrollWidth: 900, clientWidth: 600, overflowX: "auto", scrollable: true, cue: false, text: "" }] };
  const f = findingsFromProbe(p, { path: "/x/", mode: "light", strict: false });
  const rules = f.errors.map((e) => e.rule).sort();
  assert.deepEqual(rules, ["broken-image", "calc-mounted", "details-leak", "fence-marker", "focus-zero", "image-jump", "lightbox-gallery", "mathjax-error", "overflow-clipped", "overflow-cue", "overflow-x"]);
});

test("findingsFromProbe: a scrollable block without a cue is only a warning while layout.js is absent", () => {
  const p = { ...cleanProbe(), cueMachinery: false, overflow: [{ sel: "div.arithmatex", scrollWidth: 760, clientWidth: 688, overflowX: "auto", scrollable: true, cue: false, text: "TCC" }] };
  const f = findingsFromProbe(p, { path: "/pipeline/", mode: "light", strict: false });
  assert.deepEqual(f.errors, []);
  assert.equal(f.warnings[0].rule, "overflow-cue");
  const g = findingsFromProbe({ ...p, cueMachinery: true }, { path: "/pipeline/", mode: "light", strict: false });
  assert.equal(g.errors[0].rule, "overflow-cue");
  const h = findingsFromProbe({ ...p, overflow: [{ ...p.overflow[0], cue: true }] }, { path: "/pipeline/", mode: "light", strict: false });
  assert.deepEqual(h.warnings, []);
});

test("findingsFromProbe: page-form rules warn, then become errors under strict", () => {
  const p = { ...cleanProbe(), status: { chip: false }, section: null, hero: { top: 1400 }, lazyMissing: ["a.png"], bytesVisible: 3 * 1024 * 1024,
    anim: [{ src: "a-anim-light.png", still: null, stillOk: null, hasClass: false, visible: true, raster: true, svg: false, bytes: 1.2e6, currentIsStill: false },
           { src: "b-anim-light.png", still: "b-still-light.png", stillOk: false, hasClass: true, visible: true, raster: true, svg: false, bytes: 10, currentIsStill: false }] };
  const f = findingsFromProbe(p, { path: "/x/", mode: "light", strict: false });
  assert.deepEqual(f.errors, []);
  const rules = new Set(f.warnings.map((w) => w.rule));
  for (const r of ["status-chip", "section-marker", "hero-fold", "lazy-loading", "image-bytes", "anim-autoplay", "anim-weight", "anim-still", "anim-class"]) assert.ok(rules.has(r), r);
  const s = findingsFromProbe(p, { path: "/x/", mode: "light", strict: true });
  assert.equal(s.warnings.length, 0);
  assert.ok(s.errors.every((e) => e.promoted));
  // the wide-page budget and the phone hero limit
  const wide = findingsFromProbe({ ...cleanProbe(), section: "reference", bytesVisible: 3 * 1024 * 1024 }, { path: "/python-api/", mode: "light", strict: false });
  assert.deepEqual(wide.warnings, []);
  const phone = findingsFromProbe({ ...cleanProbe(), hero: { top: 1500 }, viewport: { w: 390, h: 844 } }, { path: "/x/", mode: "phone", strict: false });
  assert.deepEqual(phone.warnings, []);
});

test("findingsFromProbe: the effect rules (lightbox, effect-hidden) are page-form", () => {
  const p = { ...cleanProbe(), lightboxMissing: ["sim/a-light.png#gh-light-mode-only"], faded: [{ text: "Figure 1.", opacity: 0 }] };
  const f = findingsFromProbe(p, { path: "/x/", mode: "light", strict: false });
  assert.deepEqual(f.errors, []);
  assert.deepEqual(f.warnings.map((w) => w.rule).sort(), ["effect-hidden", "lightbox"]);
  const s = findingsFromProbe(p, { path: "/x/", mode: "light", strict: true });
  assert.equal(s.warnings.length, 0);
  assert.equal(s.errors.length, 2);
});

test("findingsFromProbe: text printed over other text is an error in every mode", () => {
  for (const mode of ["light", "phone", "print"]) {
    const f = findingsFromProbe({ ...cleanProbe(), textOver: [{ a: "Short", b: "-c", y: 1200 }] }, { path: "/x/", mode, strict: false });
    assert.deepEqual(f.errors.map((e) => e.rule), ["text-overlap"]);
    assert.match(f.errors[0].msg, /"Short" and "-c"/);
  }
});

test("probeExpression is a self-contained expression", () => {
  const src = probeExpression({ path: "/x/", mode: "light" });
  assert.ok(src.startsWith("(function probeInPage"));
  assert.ok(src.includes(`)({"path":"/x/","mode":"light"}, function checkUrls(`), "ctx, then the serialised HEAD pool");
  assert.doesNotThrow(() => new Function(`return ${src}`));
  for (const expr of [src, pairsExpression()]) {
    assert.ok(expr.includes('q("a.glightbox")') && expr.includes("anchors"), "both probes collect the lightbox anchors");
  }
  assert.doesNotThrow(() => new Function(`return ${pairsExpression()}`));
});

test("checkUrls: a pool of 6, one retry on a reset connection, and a 404 that stays a 404", async () => {
  let inFlight = 0, peak = 0, resets = 0;
  const hits = {};
  const server = createServer((req, res) => {
    hits[req.url] = (hits[req.url] || 0) + 1;
    if (req.url === "/reset" && hits[req.url] === 1) { resets++; req.socket.destroy(); return; }  // the first connection is reset
    inFlight++; peak = Math.max(peak, inFlight);
    setTimeout(() => {
      inFlight--;
      res.writeHead(req.url === "/missing" ? 404 : 200, { connection: "close" });
      res.end();
    }, 25);
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const urls = ["/reset", "/missing"].concat(Array.from({ length: 30 }, (_, i) => `/img${i}.png`)).map((u) => base + u);
    const res = await checkUrls(urls, { delay: 20 });
    assert.equal(res.length, urls.length);
    assert.deepEqual(res[0], { url: base + "/reset", ok: true, status: 200 }, "a reset connection is retried once and then passes");
    assert.equal(resets, 1);
    assert.deepEqual(res[1], { url: base + "/missing", ok: false, status: 404 }, "a real 404 still fails");
    assert.equal(hits["/missing"], 1, "an HTTP status is never retried");
    assert.ok(res.slice(2).every((r) => r.ok), "the rest pass");
    assert.ok(peak <= 6, `at most 6 HEADs in flight (peak ${peak})`);
    // a dead host fails after exactly one retry, with status 0 ("fetch failed")
    let calls = 0;
    const dead = await checkUrls(["http://x/a"], { delay: 1, fetch: () => { calls++; return Promise.reject(new Error("ECONNRESET")); } });
    assert.deepEqual(dead, [{ url: "http://x/a", ok: false, status: 0 }]);
    assert.equal(calls, 2);
    assert.deepEqual(await checkUrls([]), []);
  } finally {
    server.close();
  }
});

test("renderGfm renders tables and passes raw HTML through; front matter is stripped", () => {
  const html = renderGfm("---\ndescription: x\n---\n# T\n\n| a |\n|---|\n| 1 |\n\n<details markdown=\"1\">\n<summary>S</summary>\n\n**bold**\n\n</details>\n");
  assert.ok(html.includes("<table>"));
  assert.ok(html.includes("<strong>bold</strong>"));
  assert.ok(!html.includes("description"));
  assert.equal(stripFrontMatter("---\na: 1\n---\nbody"), "body");
});

test("githubPreview: the docs-page rules", () => {
  const leak = githubPreview("# T\n\nThis value must never be assumed. !!! warning\n\n??? info \"Data\"\n\n    x\n\n=== \"Tab\"\n", { path: "d.md", kind: "docs" });
  const rules = new Set(leak.errors.map((e) => e.rule));
  assert.ok(rules.has("rule-leak") && rules.has("admonition-leak") && rules.has("tab-leak"));
  const ok = githubPreview("# T\n\n!!! note \"What highuvlith models here\"\n\n    body\n\n<!-- verify-example -->\n```python\nprint(1)\n```\n\n???+ success \"Output\"\n\n    ```text\n    1\n    ```\n", { path: "e.md", kind: "docs" });
  assert.deepEqual(ok.errors, []);
  assert.deepEqual(ok.warnings, []);
  const leadIn = githubPreview("# T\n\n<!-- verify-example -->\n```python\nprint(1)\n```\n\nOutput:\n\n```text\n1\n```\n", { path: "f.md", kind: "docs" });
  assert.deepEqual(leadIn.errors, []);
  assert.equal(leadIn.warnings[0].rule, "output-leadin");
  const noOut = githubPreview("# T\n\n<!-- verify-example -->\n```python\nprint(1)\n```\n\nProse.\n", { path: "g.md", kind: "docs" });
  assert.deepEqual(noOut.errors, []);
  assert.equal(noOut.warnings[0].rule, "output-missing");
  const noMarker = githubPreview("# T\n\n```python\nprint(1)\n```\n", { path: "h.md", kind: "docs" });
  assert.equal(noMarker.errors[0].rule, "fence-marker");
  const attr = githubPreview("# T\n\n![a](x.png){ width=\"700\" }\n", { path: "i.md", kind: "docs" });
  assert.equal(attr.warnings[0].rule, "attr-list");
});

test("githubPreview: the README rules", () => {
  const good = githubPreview(`# R\n\n<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="d.png">\n  <img alt="a" width="800" src="l.png">\n</picture>\n\n<details>\n<summary>2. Immersion</summary>\n\n<!-- verify-example -->\n\`\`\`python\nprint(1)\n\`\`\`\n\n\`\`\`text\n1\n\`\`\`\n\n</details>\n`, { path: "README.md", kind: "readme" });
  assert.deepEqual(good.errors, []);
  assert.deepEqual(good.warnings, []);
  const bad = githubPreview(`# R\n\n<picture>\n  <img src="l.png">\n</picture>\n\n<details><summary>x</summary>\n| a |\n|---|\n| 1 |\n</details>\n\n<!-- verify-example -->\n\`\`\`python\nprint(1)\n\`\`\`\n\n???+ success "Output"\n\n    \`\`\`text\n    1\n    \`\`\`\n`, { path: "README.md", kind: "readme" });
  const rules = new Set(bad.errors.map((e) => e.rule));
  assert.ok(rules.has("picture-form"), "picture without source/alt");
  assert.ok(rules.has("details-form"), "summary not followed by a blank line");
  assert.ok(rules.has("details-leak"), "table leaked inside details");
  assert.ok(rules.has("admonition-leak"), "??? in the README");
  const leadIn = githubPreview("# R\n\n<!-- verify-example -->\n```python\nprint(1)\n```\n\nOutput:\n\n```text\n1\n```\n", { path: "README.md", kind: "readme" });
  assert.equal(leadIn.warnings[0].rule, "output-leadin");
});

// ------------------------------------------------------------------------------------------ --a11y (axe-core)

const axeResult = (violations) => ({ axe: "4.14.1", url: "/x/", violations, incomplete: [] });
const node = (target, extra = {}) => ({ target, html: "<x>", summary: "Fix it", scoped: null, contrast: null, ...extra });

test("axeFindings: critical and serious are errors, moderate and minor advisory warnings", () => {
  const f = axeFindings(axeResult([
    { id: "image-alt", impact: "critical", help: "Images must have alternate text", nodes: [node("img")] },
    { id: "color-contrast", impact: "serious", help: "Contrast", nodes: [node("p", { contrast: { fg: "#999", bg: "#fff", ratio: 2.85, expected: "4.5:1" } })] },
    { id: "heading-order", impact: "moderate", help: "Heading levels", nodes: [node("h4")] },
    { id: "empty-table-header", impact: "minor", help: "Header text", nodes: [node("th")] },
  ]), { mode: "dark" });
  assert.deepEqual(f.errors.map((e) => e.rule), ["axe/image-alt", "axe/color-contrast"]);
  assert.match(f.errors[1].msg, /^dark: serious · Contrast — 1 node\(s\): p \(2\.85:1 #999 on #fff, needs 4\.5:1\)/);
  assert.deepEqual(f.warnings.map((w) => [w.rule, w.advisory]), [["axe/heading-order", true], ["axe/empty-table-header", true]]);
  assert.deepEqual(AXE_BLOCKING, ["critical", "serious"]);
  assert.ok(AXE_TAGS.includes("wcag22aa") && AXE_TAGS.includes("wcag2a") && AXE_TAGS.includes("best-practice"));
});

test("axeFindings: scoped nodes are advisory, allow-listed nodes are info, a failed run is an error", () => {
  const f = axeFindings(axeResult([
    { id: "button-name", impact: "critical", help: "Buttons must have discernible text", nodes: [node("#a"), node(".huv-calc button", { scoped: ".huv-calc" })] },
  ]), {});
  assert.equal(f.errors.length, 1);
  assert.match(f.errors[0].msg, /1 node\(s\): #a$/);
  assert.equal(f.warnings[0].rule, "axe-scoped/button-name");
  assert.ok(f.warnings[0].advisory && /in \.huv-calc/.test(f.warnings[0].msg));
  assert.equal(A11Y_SCOPED.length, 0, "no region is exempt, the explorers included");
  const allow = [{ rule: "button-name", target: /^#a$/, why: "fixture" }];
  const g = axeFindings(axeResult([{ id: "button-name", impact: "critical", help: "x", nodes: [node("#a"), node("#b")] }]), {}, allow);
  assert.equal(g.errors.length, 1);
  assert.match(g.errors[0].msg, /1 node\(s\): #b$/);
  assert.match(g.info[0], /allow-listed: #a — fixture/);
  assert.equal(axeFindings({ error: "axe-core is not loaded" }, {}).errors[0].rule, "axe");
  assert.equal(axeFindings(null, {}).errors[0].rule, "axe");
});

test("the allow-list matches Material's sidebar navs only, and every entry says why", () => {
  assert.ok(!A11Y_ALLOW.some((a) => a.rule === "landmark-unique"), "the site names its navs itself (docs/hooks/nav_names.py, layout.js)");
  const ts = 'nav[aria-labelledby="__nav_5_label"] > .md-nav__list > .md-nav__item:nth-child(5) > .md-nav__link';
  const run = (summary) => axeFindings(axeResult([{ id: "target-size", impact: "serious", help: "Touch targets", nodes: [node(ts, { summary })] }]), {});
  assert.equal(run("Target has insufficient size because it is partially obscured (smallest space is 210px by 4.8px)").errors.length, 0, "the sticky-heading form is listed");
  assert.equal(run("Target has insufficient size (210px by 18.2px, should be at least 24px by 24px)").errors.length, 1, "a genuinely small sidebar link still fails");
  for (const a of A11Y_ALLOW) assert.ok(a.rule && a.target instanceof RegExp && a.why.length > 20 && (!a.summary || a.summary instanceof RegExp), a.rule);
});

test("axeExpression injects axe once, freezes motion while it runs and keeps the element refs in the page", () => {
  const e = axeExpression("/* axe source */");
  assert.ok(e.includes('typeof window.axe === "undefined"') && e.includes(JSON.stringify("/* axe source */")));
  assert.ok(e.includes("animation:none!important;transition:none!important") && e.includes("freeze.remove()"));
  assert.ok(e.includes('"elementRef":true') && e.includes('"wcag22aa"') && !e.includes(".huv-calc"));
  assert.ok(axeExpression("", { scoped: [{ selector: ".x-owned" }] }).includes(".x-owned"), "a scope can still be passed");
  assert.ok(!axeExpression("").includes("eval"), "no source: no injection");
  assert.deepEqual(MODES["phone-dark"], { width: 390, height: 844, dark: true, mobile: true, media: "" });
});

// ------------------------------------------------------------------------------------------ connection flakes

test("connection-level failures are retried once; HTTP statuses and page errors never are", () => {
  const net = (e, url = "http://127.0.0.1:8793/highuvlith/javascripts/layout.js") => `log.error: Failed to load resource: net::${e} ${url}`;
  for (const e of ["ERR_CONNECTION_RESET", "ERR_SOCKET_NOT_CONNECTED", "ERR_EMPTY_RESPONSE", "ERR_CONNECTION_CLOSED", "ERR_CONNECTION_REFUSED", "ERR_CONNECTION_ABORTED"]) {
    assert.ok(connectionFailure(net(e)), e);
  }
  for (const line of [
    "log.error: Failed to load resource: the server responded with a status of 404 (Not Found) http://127.0.0.1:8793/x.png",
    "log.error: Failed to load resource: the server responded with a status of 500 (Internal Server Error) http://x/y",
    "EXCEPTION: ReferenceError: document$ is not defined (http://x/mathjax.js:3)",
    "console.error: something broke",
    net("ERR_NAME_NOT_RESOLVED", "https://unpkg.com/mathjax@3.2.2/es5/tex-mml-chtml.js"),
    net("ERR_FILE_NOT_FOUND"),
  ]) assert.equal(connectionFailure(line), false, line);
  assert.equal(needsRetry([]), false);
  assert.equal(needsRetry(["EXCEPTION: x", net("ERR_SOCKET_NOT_CONNECTED")]), true);
  assert.equal(needsRetry(["log.error: Failed to load resource: the server responded with a status of 404 (Not Found) x"]), false);
  assert.ok(CONNECTION_ERRORS instanceof RegExp);
});

test("a request to another host is a finding, once per address; the site's own and data: addresses are not", () => {
  const site = "http://127.0.0.1:8793/highuvlith";
  assert.deepEqual(thirdPartyFindings([site + "/", "http://127.0.0.1:8793/highuvlith/assets/fonts/huv-sans.woff2", "data:image/svg+xml,x", "blob:http://127.0.0.1:8793/1"], site), []);
  const f = thirdPartyFindings(["https://unpkg.com/a.js?x=1", "https://unpkg.com/a.js?x=2"], site);
  assert.deepEqual(f.map((e) => e.rule), ["third-party"]);
  assert.match(f[0].msg, /unpkg\.com\/a\.js$/);
});

test("a browser never outlives the script that started it", { skip: process.platform === "win32" }, async () => {
  const dir = mkdtempSync(join(tmpdir(), "huv-orphan-")), fake = join(dir, "browser"), pidFile = join(dir, "pid");
  writeFileSync(fake, `#!/bin/sh\necho $$ > "${pidFile}.part" && mv "${pidFile}.part" "${pidFile}"\nexec sleep 30\n`, { mode: 0o755 });
  const script = `import { launch } from ${JSON.stringify(new URL("./driver.mjs", import.meta.url).href)}; await launch({ chrome: ${JSON.stringify(fake)} });`;
  const run = spawn(process.execPath, ["--input-type=module", "-e", script], { stdio: "ignore" });
  const ended = new Promise((resolve) => run.once("exit", resolve));
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  try {
    for (let i = 0; i < 200 && !existsSync(pidFile); i++) await wait(50);
    const pid = Number(readFileSync(pidFile, "utf8"));
    process.kill(pid, 0);   // it lives while the script waits for it
    run.kill("SIGTERM");
    assert.equal(await ended, 143);
    let alive = true;
    for (let i = 0; i < 40 && alive; i++) { try { process.kill(pid, 0); await wait(25); } catch { alive = false; } }
    assert.equal(alive, false);
  } finally {
    run.kill("SIGKILL");
    rmSync(dir, { recursive: true, force: true });
  }
});

test("driver.key maps names to real key events (Enter and Space carry text, so they activate a focused button)", async () => {
  const { keyInfo } = await import("./driver.mjs");
  assert.deepEqual(keyInfo("Enter"), { key: "Enter", code: "Enter", vk: 13, text: "\r" });
  assert.deepEqual(keyInfo(" "), { key: " ", code: "Space", vk: 32, text: " " });
  assert.deepEqual(keyInfo("Space"), { key: " ", code: "Space", vk: 32, text: " " });
  assert.deepEqual(keyInfo("ArrowRight"), { key: "ArrowRight", code: "ArrowRight", vk: 39, text: undefined });
  assert.deepEqual(keyInfo("s"), { key: "s", code: "KeyS", vk: 83, text: "s" });
  assert.deepEqual(keyInfo("/"), { key: "/", code: "Slash", vk: 191, text: "/" });
  assert.deepEqual(keyInfo("4"), { key: "4", code: "Digit4", vk: 52, text: "4" });
});
