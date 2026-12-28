// Pure helpers for scripts/qa_site.mjs: the sample lists, the in-page probe, the finding
// rules (STRUCTURAL asserts are errors in every mode, PAGE-FORM asserts warn
// unless strict), and the github.com preview checks (markdown-it 14.1.0, vendored).
// Everything here is side-effect free and covered by scripts/cdp/qa_site.test.mjs.

import { createRequire } from "node:module";

const require = createRequire(import.meta.url);

/** The 16-page sample of a pull request, as site paths. Three of them stand for the explorers: /playground/aerial-image/
 *  (line plot), /playground/talbot-carpet/ (heat map, lazily loaded kit-plots.js) and /history/tool-data/ (scatter, fetched CSV). */
export const SAMPLE_PAGES = [
  "/", "/getting-started/", "/pipeline/", "/optics/", "/sources/", "/sources/lpp/",
  "/processes/volumetric-exposure/", "/capability-matrix/", "/history/", "/history/euv/",
  "/nodes/litho-math/", "/future/", "/playground/", "/playground/aerial-image/", "/playground/talbot-carpet/",
  "/history/tool-data/",
];

/** The five docs pages the GitHub preview renders by default. */
export const GITHUB_PREVIEW_SAMPLE = [
  "docs/index.md", "docs/pipeline.md", "docs/sources/lpp.md", "docs/future/index.md", "docs/capability-matrix.md",
];

/** Weights in bytes, counts of animated files, and how far down a page its first figure may start. */
export const BUDGETS = {
  pageImageBytes: 2.5 * 1024 * 1024,
  pageImageBytesWide: { "/python-api/": 4 * 1024 * 1024, "/sources/": 4 * 1024 * 1024, "/gui/": 4 * 1024 * 1024 },
  animSvg: 120 * 1024,
  animRaster: 1024 * 1024,
  animAssets: 3,
  autoplayRasters: 1,
  heroDesktopPx: 900,
  heroPhoneScreens: 2,
};

export const MODES = {
  light: { width: 1280, height: 900, dark: false, mobile: false, media: "" },
  dark: { width: 1280, height: 900, dark: true, mobile: false, media: "" },
  print: { width: 1280, height: 900, dark: false, mobile: false, media: "print" },
  phone: { width: 390, height: 844, dark: false, mobile: true, media: "" },
  "phone-dark": { width: 390, height: 844, dark: true, mobile: true, media: "" },
  // the dark scheme printed: Material's slate is screen-only and layout.js swaps to light on beforeprint;
  // emulation fires no beforeprint, so this mode proves the CSS fallback alone (extra.css, tokens.py).
  "print-dark": { width: 1280, height: 900, dark: true, mobile: false, media: "print" },
};

/** What --huv-implemented must compute to on paper (the light grade colour, 5.07:1 on white). */
export const PRINT_IMPLEMENTED = "#17703a";

/** Paths from a sitemap.xml, relative to the site root ("/" first). The root is the
 *  shortest <loc>; every other loc must start with it. */
export function sitemapPaths(xml) {
  const locs = [...xml.matchAll(/<loc>\s*([^<\s]+)\s*<\/loc>/g)].map((m) => m[1]);
  if (!locs.length) return [];
  const root = locs.reduce((a, b) => (b.length < a.length ? b : a));
  const base = root.endsWith("/") ? root : root + "/";
  const out = [];
  for (const loc of locs) {
    if (!loc.startsWith(base)) continue;
    let p = "/" + loc.slice(base.length);
    if (!p.endsWith("/") && !/\.[a-z0-9]+$/i.test(p)) p += "/";
    if (!out.includes(p)) out.push(p);
  }
  return out;
}

/**
 * Chrome's connection-level network failures: the local server dropped or refused the socket (a load flake, not a
 * site defect). qa_site.mjs reloads a page once when its log holds one and judges the page by the reload alone.
 * An HTTP status (a 404 or 500 is logged as "the server responded with a status of N") is never one of them.
 */
export const CONNECTION_ERRORS = /net::ERR_(?:CONNECTION_(?:RESET|CLOSED|ABORTED|REFUSED|FAILED)|SOCKET_NOT_CONNECTED|EMPTY_RESPONSE)\b/;
export function connectionFailure(line) { return CONNECTION_ERRORS.test(String(line)) && !/status of \d{3}/.test(String(line)); }
export function needsRetry(log) { return (log || []).some(connectionFailure); }

/** The site serves everything itself (fonts, MathJax, Mermaid): every request to another host is an error. */
export function thirdPartyFindings(requests, site) {
  const own = new URL(site).origin;
  const others = new Set((requests || []).filter((u) => /^(https?|wss?):/.test(u) && new URL(u).origin !== own).map((u) => u.split(/[?#]/)[0]));
  return [...others].map((u) => ({ rule: "third-party", msg: `the page requests ${u}` }));
}

/** "/history/euv/" -> "history-euv", "/" -> "home". */
export function pageSlug(path) {
  const s = path.replace(/^\/+|\/+$/g, "").replace(/\.html$/, "").replace(/[^A-Za-z0-9]+/g, "-");
  return s || "home";
}

/** The section hue a page should declare; null = no expectation (_kit, 404). */
export function expectedSection(path) {
  const p = path.replace(/^\/+/, "");
  if (p === "" || p === "index.html") return "home";
  const head = p.split("/")[0];
  if (head === "_kit" || head === "404.html" || head === "search") return null;
  if (["history", "nodes", "future"].includes(head)) return head;
  if (["reference", "capability-matrix", "configuration", "cli", "gui", "python-api", "python-api-modules", "extending", "roadmap"].includes(head)) return "reference";
  return "simulator"; // the simulator section, its wings and the Playground (which has no hue of its own)
}

/** Light/dark pair key of an <img src>, or null when the src is not a scheme variant. */
export function pairKey(src) {
  const m = (src || "").match(/^(.*?)-(light|dark)(\.[A-Za-z0-9]+)(\?[^#]*)?#(gh-light-mode-only|gh-dark-mode-only|only-light|only-dark)$/);
  if (!m) return null;
  return { key: m[1].replace(/-still$/, "-anim") + "-*" + m[3], variant: m[2], fragment: m[5] };
}

/**
 * The probe that runs inside a page (serialised with toString(), so it must be self-contained).
 * Returns plain JSON: every measurement the finding rules need.
 */
export function probeInPage(ctx, checkUrls) {
  const d = document, de = d.documentElement;
  const q = (s, r) => Array.prototype.slice.call((r || d).querySelectorAll(s));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const inClosedDetails = (el) => {
    for (let p = el.parentElement; p; p = p.parentElement) {
      if (p.tagName === "DETAILS" && !p.open && !(el.closest("summary") && p.contains(el.closest("summary")))) return true;
    }
    return false;
  };
  const hiddenByDesign = (el) => inClosedDetails(el) || !!el.closest("figure[data-huv-fallback]");
  const visible = (el) => {
    if (!el || !el.getClientRects().length) return false;
    const cs = getComputedStyle(el);
    return cs.display !== "none" && cs.visibility !== "hidden";
  };
  const short = (s) => (s || "").split("/").slice(-2).join("/");
  const res = {};
  for (const r of performance.getEntriesByType("resource")) {
    res[r.name.split("#")[0]] = r.transferSize || r.encodedBodySize || r.decodedBodySize || 0;
  }
  const bytesOf = (img) => res[(img.currentSrc || img.src || "").split("#")[0]] || 0;

  // --- scheme pairs ---------------------------------------------------------------------
  const pairRe = /^(.*?)-(light|dark)(\.[A-Za-z0-9]+)(\?[^#]*)?#(gh-light-mode-only|gh-dark-mode-only|only-light|only-dark)$/;
  const pairs = {};
  for (const img of q("img")) {
    const src = img.getAttribute("src") || "";
    const m = src.match(pairRe);
    if (!m) continue;
    const key = m[1].replace(/-still$/, "-anim") + "-*" + m[3];
    const a = img.closest("a.glightbox");
    (pairs[key] = pairs[key] || []).push({
      src: short(src), variant: m[2], visible: visible(img), closed: hiddenByDesign(img),
      gallery: a ? a.getAttribute("data-gallery") : null,
    });
  }

  // --- lightbox anchors: GLightbox pages a gallery-less anchor through EVERY anchor -----------
  const anchors = q("a.glightbox").map((a) => {
    const im = a.querySelector("img");
    return { src: short(a.getAttribute("href") || ""), gallery: a.getAttribute("data-gallery") || "", visible: visible(im || a), closed: hiddenByDesign(a) };
  });

  // --- zero-size focusables: a rendered tab stop with no box (a hidden image's anchor) --------
  // (pymdownx anchor_linenums' empty per-line <a id="__codelineno-…"> anchors are upstream's and skipped)
  const article = d.querySelector("article") || d.querySelector(".md-content") || d.body;
  const focusZero = [];
  for (const el of q("a[href], button, input, select, textarea, [tabindex]", article)) {
    if (hiddenByDesign(el) || el.tabIndex < 0 || el.disabled || el.offsetParent === null || /^__codelineno/.test(el.id || "")) continue;
    if (el.offsetWidth === 0 && el.offsetHeight === 0) {
      focusZero.push(el.tagName.toLowerCase() + (el.className ? "." + String(el.className).trim().split(/\s+/).join(".") : "") + " " + short(el.getAttribute("href") || (el.textContent || "").trim().slice(0, 30)));
    }
  }

  // --- overflow -------------------------------------------------------------------------
  const cueMachinery = typeof window.huvMarkOverflow === "function" || !!d.querySelector('script[src*="layout.js"]');
  const overflow = [];
  for (const sel of ["div.arithmatex", ".huv-diagram", ".md-typeset__scrollwrap", ".md-typeset pre > code"]) {
    for (const el of q(sel)) {
      if (!visible(el) || el.scrollWidth <= el.clientWidth + 1) continue;
      const ox = getComputedStyle(el).overflowX;
      overflow.push({
        sel, scrollWidth: el.scrollWidth, clientWidth: el.clientWidth, overflowX: ox,
        scrollable: ox === "auto" || ox === "scroll",
        cue: el.getAttribute("data-huv-overflow") === "true",
        text: (el.textContent || "").trim().slice(0, 40),
      });
    }
  }

  // --- text over text: runs of text, and labels placed by ::before/::after, that land on other text ------
  const textOver = [];
  {
    // The middle of each line box, so that tight leading does not count: half of it inside one block, 70 % between two.
    const runs = [], cells = new Map(), blocks = new Map();
    const blockOf = (el) => {
      if (!blocks.has(el)) blocks.set(el, /^(inline|contents)/.test(getComputedStyle(el).display) && el.parentElement ? blockOf(el.parentElement) : el);
      return blocks.get(el);
    };
    const add = (el, x, y, w, h, text) => {
      if (w < 3 || h < 5) return;
      const run = { el, x0: x, x1: x + w, y0: y + h * .15, y1: y + h * .85, slack: h * .2, text: text.trim().slice(0, 30) };
      for (let c = Math.floor(run.y0 / 40); c <= Math.floor(run.y1 / 40); c++) (cells.get(c) || cells.set(c, []).get(c)).push(run);
      runs.push(run);
    };
    const walk = d.createTreeWalker(article, NodeFilter.SHOW_TEXT);
    const range = d.createRange();
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const el = n.parentElement;
      if (!/\S/.test(n.data) || !el || el.closest("mjx-container, script, style, title")) continue;
      range.selectNodeContents(n);
      for (const r of range.getClientRects()) add(el, r.left, r.top, r.width, r.height, n.data);
    }
    for (const el of q("*", article)) {
      for (const side of ["::before", "::after"]) {
        const cs = getComputedStyle(el, side);
        if (cs.position !== "absolute" || !/^"\s*[^"\s]/.test(cs.content) || cs.opacity === "0" || !/, 0\)$/.test(cs.backgroundColor)) continue;
        const base = getComputedStyle(el).position === "static" ? el.offsetParent : el;
        if (!base || !el.getClientRects().length) continue;
        const b = base.getBoundingClientRect();
        add(el, b.left + base.clientLeft + parseFloat(cs.left), b.top + base.clientTop + parseFloat(cs.top), parseFloat(cs.width), parseFloat(cs.height), cs.content.split('"')[1]);
      }
    }
    // What the reader sees of a run: nothing if it is hidden, else its box cut to every ancestor that clips.
    const seenPart = (run) => {
      if (!run.el.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return null;
      let [x0, x1, y0, y1] = [run.x0, run.x1, run.y0, run.y1];
      for (let p = run.el; p && p !== d.body; p = p.parentElement) {
        const cs = getComputedStyle(p);
        if (cs.clipPath !== "none") return null;
        if (cs.overflowX === "visible" && cs.overflowY === "visible") continue;
        const r = p.getBoundingClientRect();
        x0 = Math.max(x0, r.left); x1 = Math.min(x1, r.right); y0 = Math.max(y0, r.top); y1 = Math.min(y1, r.bottom);
      }
      return x1 > x0 && y1 > y0 ? { x0, x1, y0, y1 } : null;
    };
    const told = new Set();
    for (const a of runs) {
      for (let c = Math.floor(a.y0 / 40); c <= Math.floor(a.y1 / 40) && textOver.length < 12; c++) {
        for (const b of cells.get(c)) {
          if (a === b || told.has(a) || told.has(b) || Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) < 3 || Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0) < 2) continue;
          const least = 2 + (blockOf(a.el) === blockOf(b.el) ? (a.slack + b.slack) / 2 : 0);
          const u = seenPart(a), v = u && seenPart(b);
          if (!v || Math.min(u.x1, v.x1) - Math.max(u.x0, v.x0) < 3 || Math.min(u.y1, v.y1) - Math.max(u.y0, v.y0) < least) continue;
          told.add(a).add(b);
          textOver.push({ a: a.text, b: b.text, y: Math.round(a.y0 + window.scrollY) });
        }
      }
    }
  }

  // --- python fences and their markers --------------------------------------------------
  const fences = [];
  const seen = new Set();
  const codeBlocks = q("div.language-python.highlight, div.highlight.language-python").concat(
    q("code.language-python").map((c) => c.closest("div.highlight") || c.closest("pre") || c)
  );
  for (const el of codeBlocks) {
    if (seen.has(el)) continue;
    seen.add(el);
    let n = el.previousSibling, marker = null;
    while (n && n.nodeType === 3 && !n.textContent.trim()) n = n.previousSibling;
    if (n && n.nodeType === 8) marker = n.textContent.trim();
    else if (n && n.nodeType === 1 && n.tagName === "P" && !(n.textContent || "").trim()) {
      // inside an admonition Python-Markdown wraps the comment in a <p> (left open before the <div>)
      const cs = Array.prototype.slice.call(n.childNodes).filter((c) => c.nodeType === 8);
      if (cs.length) marker = cs[cs.length - 1].textContent.trim();
    }
    fences.push({ ok: !!marker && /^(verify-example|example-skip:\s*\S)/.test(marker), marker, head: (el.textContent || "").trim().split("\n")[0].slice(0, 60) });
  }

  // --- details leaks --------------------------------------------------------------------
  const detailsLeaks = [];
  for (const det of q("details")) {
    const c = det.cloneNode(true);
    q("pre, code", c).forEach((e) => e.remove());
    const t = c.textContent || "";
    const hits = ["|---", "](", "!["].filter((h) => t.indexOf(h) >= 0);
    if (hits.length) detailsLeaks.push({ summary: ((det.querySelector("summary") || {}).textContent || "").trim().slice(0, 60), hits });
  }

  // --- images: lazy, anim, bytes, broken ------------------------------------------------
  const content = d.querySelector(".md-content") || d.body;
  const imgs = q("img", content).filter((i) => !/\b(twemoji|emojione|gemoji)\b/.test(i.className));
  const firstFigureImg = imgs.find((i) => i.closest("figure"));
  const lazyMissing = [];
  let after = false;
  for (const i of imgs) {
    if (i === firstFigureImg) { after = true; continue; }
    if (after && i.getAttribute("loading") !== "lazy") lazyMissing.push(short(i.getAttribute("src") || i.src));
  }
  const anim = [];
  for (const i of q("img")) {
    const src = i.getAttribute("src") || "";
    if (src.indexOf("-anim-") < 0 && !i.classList.contains("huv-anim")) continue;
    anim.push({
      src: short(src), still: i.getAttribute("data-huv-still"), stillOk: null, hasClass: i.classList.contains("huv-anim"),
      visible: visible(i) && !hiddenByDesign(i), raster: /\.(png|gif|webp|apng)(\?[^#]*)?(#.*)?$/i.test(src),
      svg: /\.svg(\?[^#]*)?(#.*)?$/i.test(src), bytes: bytesOf(i), currentIsStill: ((i.currentSrc || i.src || "").indexOf("-still-") >= 0),
    });
  }
  let bytesVisible = 0, bytesAll = 0;
  for (const i of q("img")) {
    const b = bytesOf(i);
    bytesAll += b;
    if (visible(i) && !hiddenByDesign(i)) bytesVisible += b;
  }
  // --- effects: the lightbox on every figure image; no reveal effect hiding a first-screen figure
  const lightboxMissing = [];
  for (const i of imgs) {
    const src = i.getAttribute("src") || "";
    if (!pairRe.test(src) || !i.closest("figure") || i.classList.contains("huv-no-zoom") || i.closest("a.glightbox") || hiddenByDesign(i)) continue;
    lightboxMissing.push(short(src));
  }
  const faded = [];
  for (const fig of q(".md-content figure")) {
    if (!visible(fig) || hiddenByDesign(fig)) continue;
    const r = fig.getBoundingClientRect();
    if (r.bottom <= 0 || r.top >= window.innerHeight) continue;
    const im = fig.querySelector("img");
    const op = Math.min(parseFloat(getComputedStyle(fig).opacity), im && visible(im) ? parseFloat(getComputedStyle(im).opacity) : 1);
    if (op < 0.05) faded.push({ text: ((fig.querySelector("figcaption") || fig).textContent || "").trim().slice(0, 40), opacity: op });
  }
  // The place a page keeps for an image is that of the file the browser picked: otherwise the text under it jumps.
  const jumps = [];
  for (const i of imgs) {
    if (!i.naturalWidth || !visible(i) || hiddenByDesign(i)) continue;
    const picture = i.parentElement.tagName === "PICTURE" ? Array.from(i.parentElement.querySelectorAll("source")) : [];
    const own = picture.find((s) => window.matchMedia(s.media || "all").matches) || i, cs = getComputedStyle(i);
    const wide = i.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const kept = Math.round(wide * own.getAttribute("height") / own.getAttribute("width")) || 0, is = Math.round(wide * i.naturalHeight / i.naturalWidth);
    if (Math.abs(kept - is) > 2) jumps.push(short(i.currentSrc) + ": the page keeps " + kept + " px for it and it is " + is + " px tall");
  }
  const broken = [];
  // HEADs go through checkUrls (a pool of 6 with one retry on a network failure; see below).
  const toCheck = q("img").filter((i) => (i.complete && i.naturalWidth === 0) || (!i.complete && i.getAttribute("loading") === "lazy")).slice(0, 60)
    .map((i) => (i.currentSrc || i.src || "").split("#")[0]).filter((u) => u && !u.startsWith("data:"));
  const stillAnim = anim.filter((a) => a.still);
  const checked = checkUrls(toCheck.concat(stillAnim.map((a) => a.still))).then((res) => {
    res.slice(0, toCheck.length).forEach((r) => { if (!r.ok) broken.push(short(r.url) + (r.status ? " (" + r.status + ")" : " (fetch failed)")); });
    res.slice(toCheck.length).forEach((r, k) => { stillAnim[k].stillOk = r.ok; });
  });

  // --- hero, status, section, calc, math, mermaid ---------------------------------------
  const lead = d.querySelector(".md-typeset .huv-lead");
  // The hero: the first figure behind the standfirst, with at most the rest of it, the Status line and the links between.
  let heroEl = lead;
  for (let i = 0; heroEl && i < 5 && heroEl.tagName !== "FIGURE"; i++) heroEl = /^H[1-6]$/.test((heroEl.nextElementSibling || {}).tagName || "") ? null : heroEl.nextElementSibling;
  if (!heroEl || heroEl.tagName !== "FIGURE") heroEl = d.querySelector(".huv-physics figure");
  // A landing page opens with its index instead, and its figures come after it.
  // The home page opens with its bench.
  const index = d.querySelector(".md-typeset .huv-index");
  heroEl = d.querySelector("table.huv-bench") || heroEl;
  if (index && (!heroEl || index.compareDocumentPosition(heroEl) & Node.DOCUMENT_POSITION_FOLLOWING)) heroEl = index;
  const figures = q(".md-typeset figure").filter(visible);
  const topOf = (el) => Math.round(el.getBoundingClientRect().top + window.scrollY);
  const status = d.querySelector("p.huv-status");
  const section = d.querySelector(".huv-section[data-huv-section]");

  return checked.then(() => ({
    path: location.pathname, title: d.title,
    ox: de.scrollWidth - de.clientWidth, viewport: { w: window.innerWidth, h: window.innerHeight },
    scheme: d.body.getAttribute("data-md-color-scheme"),
    mjx: q("mjx-container").length, mjxErr: q("mjx-merror").length,
    arithUntypeset: q(".arithmatex").filter((e) => !e.querySelector("mjx-container") && /\\[(\[]/.test(e.textContent)).length,
    mermaidPending: q("pre.mermaid").length, mermaid: q("div.mermaid").length,
    pairs, anchors, focusZero, overflow, textOver, cueMachinery, fences, detailsLeaks, lazyMissing, lightboxMissing, faded, anim,
    bytesVisible, bytesAll, broken, jumps,
    calc: q("[data-huv-calc]").length, mounted: q("[data-huv-mounted]").length,
    hero: heroEl ? { top: topOf(heroEl), declaredBy: heroEl === index ? "index" : lead && heroEl.closest(".huv-physics") == null ? "lead" : "physics" } : null,
    figYs: figures.slice(0, 3).map(topOf),
    status: status ? { chip: !!status.querySelector(".huv-chip"), grade: status.getAttribute("data-huv-grade") } : null,
    section: section ? section.getAttribute("data-huv-section") : null,
    motionToggle: !!d.querySelector("button.huv-motion"),
    motionPaused: de.getAttribute("data-huv-motion") === "paused",
  }));
}

/**
 * HEAD every url with at most `limit` requests in flight; a network failure (refused or reset
 * connection: a burst against a small local server with a listen backlog of 5) is retried
 * `retries` times after `delay` ms; an HTTP status is final and never retried. Resolves to
 * [{ url, ok, status }] in input order (status 0 = the network failed every try). Self-contained:
 * probeExpression() serialises it into the page next to probeInPage.
 */
export function checkUrls(urls, opts) {
  const o = Object.assign({ limit: 6, retries: 1, delay: 250, fetch: typeof fetch === "function" ? fetch : null }, opts || {});
  const out = new Array(urls.length);
  const get = o.fetch;  // called unbound: window.fetch throws "Illegal invocation" as a method of o
  let next = 0;
  const one = (url, left) => get(url, { method: "HEAD", cache: "no-store" }).then(
    (r) => ({ url, ok: r.ok, status: r.status }),
    () => (left > 0 ? new Promise((r) => setTimeout(r, o.delay)).then(() => one(url, left - 1)) : { url, ok: false, status: 0 }));
  const worker = () => {
    if (next >= urls.length) return Promise.resolve();
    const i = next++;
    return one(urls[i], o.retries).then((r) => { out[i] = r; return worker(); });
  };
  const workers = [];
  for (let w = 0; w < Math.min(o.limit, urls.length); w++) workers.push(worker());
  return Promise.all(workers).then(() => out);
}

/** The expression to pass to Runtime.evaluate for probeInPage. */
export function probeExpression(ctx = {}) {
  return `(${probeInPage.toString()})(${JSON.stringify(ctx)}, ${checkUrls.toString()})`;
}

/** Only the pair + animation part of the probe (cheap; re-run after re-emulation). */
export function pairsExpression() {
  return `(() => {
    const d = document, q = (s) => Array.prototype.slice.call(d.querySelectorAll(s));
    const inClosedDetails = (el) => { for (let p = el.parentElement; p; p = p.parentElement) { if (p.tagName === "DETAILS" && !p.open && !el.closest("summary")) return true; } return false; };
    const hiddenByDesign = (el) => inClosedDetails(el) || !!el.closest("figure[data-huv-fallback]");
    const visible = (el) => { if (!el || !el.getClientRects().length) return false; const cs = getComputedStyle(el); return cs.display !== "none" && cs.visibility !== "hidden"; };
    const short = (s) => (s || "").split("/").slice(-2).join("/");
    const pairRe = /^(.*?)-(light|dark)(\\.[A-Za-z0-9]+)(\\?[^#]*)?#(gh-light-mode-only|gh-dark-mode-only|only-light|only-dark)$/;
    const pairs = {};
    for (const img of q("img")) {
      const src = img.getAttribute("src") || ""; const m = src.match(pairRe); if (!m) continue;
      const key = m[1].replace(/-still$/, "-anim") + "-*" + m[3]; const a = img.closest("a.glightbox");
      (pairs[key] = pairs[key] || []).push({ src: short(src), variant: m[2], visible: visible(img), closed: hiddenByDesign(img), gallery: a ? a.getAttribute("data-gallery") : null });
    }
    const anchors = q("a.glightbox").map((a) => { const im = a.querySelector("img"); return { src: short(a.getAttribute("href") || ""), gallery: a.getAttribute("data-gallery") || "", visible: visible(im || a), closed: hiddenByDesign(a) }; });
    const anim = q("img").filter((i) => (i.getAttribute("src") || "").indexOf("-anim-") >= 0 || i.classList.contains("huv-anim") || (i.getAttribute("data-huv-anim") || "").indexOf("-anim-") >= 0)
      .map((i) => ({ src: short(i.getAttribute("src") || ""), visible: visible(i) && !hiddenByDesign(i), currentIsStill: ((i.currentSrc || i.src || "").indexOf("-still-") >= 0), raster: /\\.(png|gif|webp|apng)(\\?[^#]*)?(#.*)?$/i.test(i.getAttribute("src") || "") }));
    const faded = [];
    for (const fig of q(".md-content figure")) {
      if (!visible(fig) || hiddenByDesign(fig)) continue;
      const im = fig.querySelector("img");
      const op = Math.min(parseFloat(getComputedStyle(fig).opacity), im && visible(im) ? parseFloat(getComputedStyle(im).opacity) : 1);
      if (op < 0.05) faded.push({ text: ((fig.querySelector("figcaption") || fig).textContent || "").trim().slice(0, 40), opacity: op });
    }
    return { pairs, anchors, anim, faded, motionToggle: !!d.querySelector("button.huv-motion"), motionPaused: d.documentElement.getAttribute("data-huv-motion") === "paused", scheme: d.body.getAttribute("data-md-color-scheme") };
  })()`;
}

/** Findings for the pair rule alone (used by the normal, reduced-motion, toggle and print passes). */
export function pairFindings(pairs, label) {
  const errors = [];
  for (const [key, imgs] of Object.entries(pairs || {})) {
    const open = imgs.filter((i) => !i.closed);
    if (!open.length) continue;
    const vis = open.filter((i) => i.visible);
    if (vis.length !== 1) {
      errors.push({ rule: "pair-visible", msg: `${label}: pair ${key} has ${vis.length} visible variant(s) (${open.map((i) => i.variant + (i.visible ? "=shown" : "=hidden")).join(", ")})` });
      continue;
    }
    const hidden = open.filter((i) => !i.visible);
    for (const h of hidden) {
      if (h.gallery && vis[0].gallery && h.gallery === vis[0].gallery) {
        errors.push({ rule: "pair-gallery", msg: `${label}: hidden variant of ${key} shares lightbox gallery "${h.gallery}" with the visible one` });
      }
    }
  }
  return errors;
}

/**
 * Findings for the lightbox-gallery rule (the gallery a reader opens holds only what
 * they can see). GLightbox opens a gallery-less anchor on the page-wide list, so a visible anchor
 * with no data-gallery, or one whose gallery also holds a hidden anchor, pages through hidden images.
 * anchors: [{ src, gallery, visible, closed }] for every a.glightbox; closed ones are hidden by design.
 */
export function lightboxFindings(anchors, label) {
  const errors = [];
  const open = (anchors || []).filter((a) => !a.closed);
  const hidden = open.filter((a) => !a.visible);
  if (!hidden.length) return errors;
  const seen = new Set();
  for (const a of open) {
    if (!a.visible || seen.has(a.gallery)) continue;
    const shared = a.gallery ? hidden.filter((h) => h.gallery === a.gallery) : hidden;
    if (!shared.length) continue;
    seen.add(a.gallery);
    const what = a.gallery ? `shares lightbox gallery "${a.gallery}" with` : "has no data-gallery, so its lightbox pages through every anchor, including";
    errors.push({ rule: "lightbox-gallery", msg: `${label}: visible ${a.src} ${what} ${shared.length} hidden image(s) (${shared.slice(0, 2).map((h) => h.src).join(", ")}${shared.length > 2 ? ", …" : ""})` });
  }
  return errors;
}

/**
 * Findings for printing from the dark scheme (slate + print emulation). p: { pairs, anchors, implemented }
 * from pairsExpression() plus the computed --huv-implemented. Every open pair shows exactly one variant and
 * it is the light one; no lightbox gallery mixes in hidden images; the grade token is the light value.
 */
export function printDarkFindings(p) {
  const label = "print-dark";
  const errors = [...pairFindings(p.pairs, label), ...lightboxFindings(p.anchors, label)];
  for (const [key, imgs] of Object.entries(p.pairs || {})) {
    const vis = imgs.filter((i) => !i.closed && i.visible);
    if (vis.length === 1 && vis[0].variant !== "light") errors.push({ rule: "print-dark", msg: `${label}: pair ${key} prints its ${vis[0].variant} variant (paper needs the light one)` });
  }
  const got = String(p.implemented || "").trim().toLowerCase();
  if (got !== PRINT_IMPLEMENTED) errors.push({ rule: "print-dark", msg: `${label}: --huv-implemented computes to "${got || "(unset)"}", expected ${PRINT_IMPLEMENTED} (grade colours must print light)` });
  return errors;
}

/** Opens the first visible, non-trivial lightbox anchor; returns its href or null (no anchor on the page). */
export function lightboxOpenExpression() {
  return `(() => {
    const a = Array.prototype.slice.call(document.querySelectorAll("article a.glightbox")).find((x) => { const r = x.getBoundingClientRect(); return r.width > 40 && r.height > 20 && getComputedStyle(x).display !== "none"; });
    if (!a) return null; a.scrollIntoView({ block: "center" }); a.click(); return (a.getAttribute("href") || "").split("/").slice(-2).join("/");
  })()`;
}

/** The open lightbox slide: the image's computed background (it must stay transparent) and the media surface. */
export function lightboxStateExpression() {
  return `(() => {
    const img = document.querySelector(".gslide.current img"), media = document.querySelector(".gslide.current .gslide-media");
    if (!img) return null;
    return { bg: getComputedStyle(img).backgroundColor, media: media ? getComputedStyle(media).backgroundColor : null, scheme: document.body.getAttribute("data-md-color-scheme") };
  })()`;
}

/** Findings for an open lightbox: a transparent figure shown on a white (or any opaque) box is an error. */
export function lightboxBgFindings(state, label, href) {
  if (!state) return [];
  const m = String(state.bg || "").replace(/\s+/g, "").match(/^rgba\(\d+,\d+,\d+,([\d.]+)\)$/);
  const transparent = state.bg === "transparent" || (m && Number(m[1]) === 0);
  return transparent ? [] : [{ rule: "lightbox-bg", msg: `${label}: the lightbox image ${href || ""} has background ${state.bg} (must be transparent: the figures carry their own surface)` }];
}

// ------------------------------------------------------------------------------------------
// Accessibility pass (--a11y): axe-core 4.14.1 (MPL-2.0, vendored as vendor/axe.min.js).
// ------------------------------------------------------------------------------------------

/** The axe rule tags the gate runs: WCAG 2.0 / 2.1 / 2.2 levels A and AA, plus axe's best practices. */
export const AXE_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22a", "wcag22aa", "best-practice"];

/** The axe impacts that fail the gate; "moderate" and "minor" are advisory warnings (never promoted by --strict). */
export const AXE_BLOCKING = ["critical", "serious"];

/**
 * Regions whose findings are reported as advisory warnings, not errors: a part of the site that is being rewritten.
 * Nodes inside the selector are matched with Element.closest() in the page.
 */
export const A11Y_SCOPED = [
  // Empty: a finding blocks everywhere, inside the explorers (.huv-calc) too. An entry is { selector }.
];

/**
 * Upstream defects the site cannot fix without forking a third-party component. Each entry drops the matching
 * nodes (rule id + a regular expression over axe's CSS target, optionally one over axe's failure summary) to an
 * info line; keep it short and say why.
 */
export const A11Y_ALLOW = [
  // Material scrolls the sidebar to the current page, so the link just above it can sit half under the sticky
  // section heading of the lifted nav; axe then measures the uncovered strip. Every sidebar link is 24 px tall
  // (chrome.css), so only that "partially obscured" form is listed, never "insufficient size" alone.
  { rule: "target-size", target: /^nav\[aria-labelledby="__nav_[\d_]+_label"\] > \.md-nav__list > \.md-nav__item(:nth-child\(\d+\))? > \.md-nav__link$/, summary: /partially obscured/, why: "sidebar link under Material's sticky section heading at the scrolled position (upstream)" },
];

/**
 * The expression that injects axe (if absent) and runs it; returns a compact JSON result. The scan measures the
 * settled page: animations and transitions are frozen at their end state while axe runs, so that the fade of the
 * scheme switch is not sampled halfway, and restored afterwards.
 */
export function axeExpression(source, opts = {}) {
  const runOptions = { runOnly: { type: "tag", values: AXE_TAGS }, resultTypes: ["violations", "incomplete"], elementRef: true };
  const scoped = (opts.scoped || A11Y_SCOPED).map((s) => s.selector);
  return `(async () => {
    if (typeof window.axe === "undefined") { ${source ? `(0, eval)(${JSON.stringify(source)});` : ""} }
    if (typeof window.axe === "undefined") return { error: "axe-core is not loaded" };
    const scoped = ${JSON.stringify(scoped)};
    const freeze = document.createElement("style");
    freeze.textContent = "*,*::before,*::after{animation:none!important;transition:none!important}";
    document.head.appendChild(freeze);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    let r;
    try { r = await window.axe.run(document, ${JSON.stringify(runOptions)}); } finally { freeze.remove(); }
    const node = (n) => {
      const el = n.element, inScope = el && el.closest ? scoped.filter((s) => el.closest(s)) : [];
      const c = (n.any || []).concat(n.all || []).find((x) => x.data && x.data.contrastRatio !== undefined);
      return { target: (n.target || []).map(String).join(" "), html: String(n.html || "").slice(0, 240), summary: String(n.failureSummary || "").slice(0, 400),
        scoped: inScope[0] || null, contrast: c ? { fg: c.data.fgColor, bg: c.data.bgColor, ratio: c.data.contrastRatio, expected: c.data.expectedContrastRatio, size: c.data.fontSize, weight: c.data.fontWeight } : null };
    };
    return {
      axe: r.testEngine && r.testEngine.version, url: location.pathname,
      violations: r.violations.map((v) => ({ id: v.id, impact: v.impact, help: v.help, helpUrl: v.helpUrl, tags: v.tags.filter((t) => /^wcag|^best/.test(t)), nodes: v.nodes.map(node) })),
      incomplete: r.incomplete.map((v) => ({ id: v.id, impact: v.impact, count: v.nodes.length })),
    };
  })()`;
}

/**
 * Turn one axe result into findings. ctx: { mode }. Every violation node is (1) dropped to info when an A11Y_ALLOW
 * entry matches, (2) an advisory warning when it sits inside an A11Y_SCOPED region, else (3) an error when its
 * impact is critical or serious and an advisory warning otherwise. One finding per rule and class; the rule name
 * is "axe/<id>". Advisory warnings carry advisory: true, which --strict never promotes.
 */
export function axeFindings(result, ctx = {}, allow = A11Y_ALLOW) {
  const errors = [], warnings = [], info = [];
  if (!result || result.error) { errors.push({ rule: "axe", msg: `axe did not run: ${(result && result.error) || "no result"}` }); return { errors, warnings, info }; }
  const allowed = (id, n) => allow.find((a) => a.rule === id && a.target.test(n.target) && (!a.summary || a.summary.test(n.summary || "")));
  const list = (nodes) => nodes.slice(0, 3).map((n) => n.target + (n.contrast ? ` (${n.contrast.ratio}:1 ${n.contrast.fg} on ${n.contrast.bg}, needs ${n.contrast.expected})` : "")).join("; ") + (nodes.length > 3 ? `; … (+${nodes.length - 3})` : "");
  for (const v of result.violations || []) {
    const keep = [], scoped = [];
    for (const n of v.nodes) {
      const a = allowed(v.id, n);
      if (a) info.push(`axe/${v.id} allow-listed: ${n.target} — ${a.why}`);
      else if (n.scoped) scoped.push(n);
      else keep.push(n);
    }
    const head = `${v.impact} · ${v.help}`;
    if (keep.length) {
      const f = { rule: `axe/${v.id}`, msg: `${ctx.mode ? ctx.mode + ": " : ""}${head} — ${keep.length} node(s): ${list(keep)}`, impact: v.impact };
      if (AXE_BLOCKING.includes(v.impact)) errors.push(f); else warnings.push({ ...f, advisory: true });
    }
    if (scoped.length) warnings.push({ rule: `axe-scoped/${v.id}`, msg: `${ctx.mode ? ctx.mode + ": " : ""}${head} — ${scoped.length} node(s) in ${scoped[0].scoped} (owned elsewhere; advisory): ${list(scoped)}`, impact: v.impact, advisory: true });
  }
  return { errors, warnings, info };
}

/**
 * Turn one probe result into findings. ctx: { path, mode, strict }.
 * Returns { errors: [{rule,msg}], warnings: [{rule,msg}], info: [...] }; in strict mode the
 * page-form findings are moved into errors.
 */
export function findingsFromProbe(p, ctx) {
  const errors = [], warnings = [], info = [];
  const err = (rule, msg) => errors.push({ rule, msg });
  const form = (rule, msg) => warnings.push({ rule, msg });
  const mode = ctx.mode || "light";
  const phone = mode === "phone" || mode === "phone-dark";

  // STRUCTURAL (errors in every mode) ------------------------------------------------------
  if (p.ox > 0) err("overflow-x", `html.scrollWidth exceeds clientWidth by ${p.ox}px (horizontal page scroll)`);
  if (p.mjxErr > 0) err("mathjax-error", `${p.mjxErr} mjx-merror element(s)`);
  for (const b of p.broken || []) err("broken-image", `broken image ${b}`);
  for (const j of p.jumps || []) err("image-jump", j);
  errors.push(...pairFindings(p.pairs, "normal"));
  errors.push(...lightboxFindings(p.anchors, "normal"));
  for (const z of p.focusZero || []) err("focus-zero", `focusable ${z} is rendered with a 0x0 box (an invisible keyboard tab stop; hide the element, not just its image)`);
  for (const o of p.overflow || []) {
    if (!o.scrollable) err("overflow-clipped", `${o.sel} is ${o.scrollWidth}px in a ${o.clientWidth}px box with overflow-x:${o.overflowX} (content cut off): "${o.text}"`);
    else if (!o.cue) {
      const msg = `${o.sel} scrolls (${o.scrollWidth}>${o.clientWidth}px) without the data-huv-overflow cue: "${o.text}"`;
      if (p.cueMachinery) err("overflow-cue", msg);
      else form("overflow-cue", msg + " (cue machinery absent: layout.js not loaded)");
    }
  }
  for (const t of p.textOver || []) err("text-overlap", `"${t.a}" and "${t.b}" are printed over each other (at ${t.y}px)`);
  for (const f of p.fences || []) if (!f.ok) err("fence-marker", `python fence without <!-- verify-example --> / <!-- example-skip: … --> directly above: "${f.head}"`);
  if ((p.calc || 0) !== (p.mounted || 0)) err("calc-mounted", `${p.mounted} mounted widget(s) for ${p.calc} [data-huv-calc] placeholder(s)`);
  for (const l of p.detailsLeaks || []) err("details-leak", `details "${l.summary}" shows raw Markdown (${l.hits.join(" ")}) — use <details markdown="1"> with a blank line after </summary>`);

  // PAGE-FORM (warnings unless strict) -----------------------------------------------------
  if (p.status && !p.status.chip) form("status-chip", "the Status paragraph carries no .huv-chip (marker not followed by its own word, or the hook is the old one)");
  const expected = expectedSection(ctx.path || p.path || "/");
  if (expected) {
    if (!p.section) form("section-marker", `no .huv-section[data-huv-section] marker (expected "${expected}")`);
    else if (p.section !== expected) form("section-marker", `data-huv-section="${p.section}" but the path expects "${expected}"`);
  }
  if (p.hero) {
    const limit = phone ? BUDGETS.heroPhoneScreens * (p.viewport ? p.viewport.h : 844) : BUDGETS.heroDesktopPx;
    if (p.hero.top > limit) form("hero-fold", `the ${p.hero.declaredBy === "index" ? "index" : "hero figure"} starts at ${p.hero.top}px (limit ${limit}px in ${mode})`);
  }
  if (p.lightboxMissing && p.lightboxMissing.length) form("lightbox", `${p.lightboxMissing.length} figure image(s) not wrapped by the lightbox (a.glightbox; add .huv-no-zoom to opt out): ${p.lightboxMissing.slice(0, 3).join(", ")}${p.lightboxMissing.length > 3 ? ", …" : ""}`);
  for (const f of p.faded || []) form("effect-hidden", `figure "${f.text}" sits on the first screen at opacity ${f.opacity} (a reveal effect may not hide content)`);
  if (p.lazyMissing && p.lazyMissing.length) form("lazy-loading", `${p.lazyMissing.length} image(s) after the first figure without loading="lazy": ${p.lazyMissing.slice(0, 3).join(", ")}${p.lazyMissing.length > 3 ? ", …" : ""}`);
  const budget = (BUDGETS.pageImageBytesWide[ctx.path] || BUDGETS.pageImageBytes);
  if (p.bytesVisible > budget) form("image-bytes", `visible image bytes ${(p.bytesVisible / 1048576).toFixed(2)} MB exceed ${(budget / 1048576).toFixed(1)} MB`);
  const anim = p.anim || [];
  const autoplaying = anim.filter((a) => a.visible && a.raster && !a.currentIsStill);
  if (autoplaying.length > BUDGETS.autoplayRasters) form("anim-autoplay", `${autoplaying.length} autoplaying raster animation(s) on one page (≤ ${BUDGETS.autoplayRasters})`);
  const distinct = new Set(anim.map((a) => a.src.replace(/-(light|dark)\.[a-z0-9]+.*$/i, "")));
  if (distinct.size > BUDGETS.animAssets) form("anim-count", `${distinct.size} animated assets on one page (≤ ${BUDGETS.animAssets})`);
  for (const a of anim) {
    if (a.raster && a.bytes > BUDGETS.animRaster) form("anim-weight", `${a.src} is ${(a.bytes / 1024).toFixed(0)} KB (raster animation cap ${BUDGETS.animRaster / 1024} KB)`);
    if (a.svg && a.bytes > BUDGETS.animSvg) form("anim-weight", `${a.src} is ${(a.bytes / 1024).toFixed(0)} KB (animated SVG cap ${BUDGETS.animSvg / 1024} KB)`);
    if (!a.still) form("anim-still", `${a.src} has no data-huv-still`);
    else if (a.stillOk === false) form("anim-still", `${a.src}: data-huv-still ${a.still} does not resolve`);
    if (!a.hasClass) form("anim-class", `${a.src} lacks the .huv-anim class`);
  }
  if (p.mermaidPending > 0) form("mermaid-pending", `${p.mermaidPending} mermaid fence(s) not rendered within the settle window (offline?)`);
  if (p.arithUntypeset > 0) form("mathjax-pending", `${p.arithUntypeset} math block(s) not typeset within the settle window`);

  info.push(`ox=${p.ox} mjx=${p.mjx} mjxErr=${p.mjxErr} pairs=${Object.keys(p.pairs || {}).length} lb=${(p.anchors || []).length} figs=${(p.figYs || []).join("/") || "-"} calc=${p.calc} imgMB=${(p.bytesVisible / 1048576).toFixed(2)}`);
  if (ctx.strict) { errors.push(...warnings.map((w) => ({ ...w, promoted: true }))); warnings.length = 0; }
  return { errors, warnings, info };
}

// ------------------------------------------------------------------------------------------
// GitHub preview (markdown-it GFM): leaked site-only Markdown and the structure of the raw HTML blocks.
// ------------------------------------------------------------------------------------------

let _md = null;
export function markdownIt() {
  if (!_md) {
    const MarkdownIt = require("./vendor/markdown-it.min.js");
    _md = new MarkdownIt({ html: true, linkify: false, typographer: false, breaks: false });
  }
  return _md;
}

/** Render Markdown the way github.com would (GFM tables/strikethrough, raw HTML allowed). */
export function renderGfm(markdown) {
  return markdownIt().render(stripFrontMatter(markdown));
}

export function stripFrontMatter(text) {
  const m = text.match(/^---\r?\n[\s\S]*?\r?\n---\r?\n/);
  return m ? text.slice(m[0].length) : text;
}

const RULE_WORDS = /\b(must|never|not modell?ed|not the engine)\b/i;
const LEAK_MARKS = ["!!!", "???", "===", "{ .", ":material-"];
const OUTPUT_LIKE = /^[ \t]*(\?\?\?\+?\s+success\s+"Output"|Output\b[^`]*:\s*)$/;
const VERIFY = /^[ \t]*<!--\s*verify-example\s*-->\s*$/;
const SKIP = /^[ \t]*<!--\s*example-skip:\s*\S.*-->\s*$/;

function stripTags(html) {
  return html.replace(/<pre\b[\s\S]*?<\/pre>/gi, " ").replace(/<code\b[\s\S]*?<\/code>/gi, " ").replace(/<[^>]+>/g, " ");
}

/**
 * Check one Markdown file as github.com would show it.
 * kind: "readme" (README.md / CONTRIBUTING.md: GitHub-only, no Material syntax at all)
 *       or "docs" (a dual-surface page: Material syntax must not carry a rule, no ??? but
 *       success "Output", <details markdown="1"> form, verify-example output rule).
 * Returns { errors, warnings, html }.
 */
export function githubPreview(markdown, { path = "?", kind = "docs" } = {}) {
  const errors = [], warnings = [];
  const err = (rule, line, msg) => errors.push({ rule, msg: `${path}:${line}: ${msg}` });
  const warn = (rule, line, msg) => warnings.push({ rule, msg: `${path}:${line}: ${msg}` });
  const text = stripFrontMatter(markdown);
  const lines = text.split(/\r?\n/);
  const readme = kind === "readme";

  // --- source-level rules -----------------------------------------------------------------
  let inFence = null;
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i], n = i + 1;
    const fence = ln.match(/^[ \t]*(```+|~~~+)\s*([A-Za-z0-9_+-]*)/);
    if (fence) {
      if (!inFence) inFence = fence[1];
      else if (ln.trim().startsWith(inFence)) inFence = null;
      if (fence[2] === "python" && inFence === fence[1] && lines[i - 1] !== undefined) {
        const prev = lines[i - 1] || "";
        if (!VERIFY.test(prev) && !SKIP.test(prev)) err("fence-marker", n, "python fence without <!-- verify-example --> or <!-- example-skip: reason --> on the line above");
        const close = closingFence(lines, i, fence[1]);
        if (close >= 0) checkOutput(lines, i, close, VERIFY.test(prev), n, readme, err, warn);
      }
      continue;
    }
    if (inFence) continue;
    const t = ln.trim();
    if (/^\?\?\?\+?(\s|$)/.test(t)) {
      if (readme) err("admonition-leak", n, `"${t.slice(0, 40)}" prints literally on github.com (no admonitions in a GitHub-only file)`);
      else if (!/^\?\?\?\+?\s+success\s+"Output"\s*$/.test(t)) err("admonition-leak", n, `"${t.slice(0, 50)}": only ???/???+ success "Output" is allowed on a docs page (use <details markdown="1">)`);
    }
    if (/^!!!(\s|$)/.test(t) && readme) err("admonition-leak", n, `"${t.slice(0, 40)}" prints literally on github.com`);
    if (/^===\s+"/.test(t)) err("tab-leak", n, "Material tab syntax prints literally on github.com");
    if (/\{\s*(\.|#|width=|data-)/.test(ln) && !/^\s*```/.test(ln)) {
      (readme ? err : warn)("attr-list", n, `attr_list "{ … }" prints literally on github.com: ${ln.trim().slice(0, 60)}`);
    }
    if (/:(material|octicons|fontawesome|simple)-[a-z0-9-]+:/.test(ln)) (readme ? err : warn)("icon-shortcode", n, "icon shortcode prints literally on github.com");
    if (/^<details\b/.test(t)) {
      if (!readme && !/markdown="1"/.test(t)) err("details-form", n, '<details> without markdown="1" on a docs page (tables, links and bold inside print literally on the site)');
      const summaryLine = /<summary>/.test(t) ? i : (lines[i + 1] && /^\s*<summary>/.test(lines[i + 1]) ? i + 1 : -1);
      if (summaryLine < 0) err("details-form", n, "<details> must be followed by its <summary> line");
      else if (!/<\/summary>\s*$/.test(lines[summaryLine]) || (lines[summaryLine + 1] || "").trim() !== "") err("details-form", summaryLine + 1, "</summary> must end its line and be followed by a blank line (otherwise github.com keeps the Markdown inside the HTML block)");
    }
    if (/^<picture\b/.test(t) && readme) {
      let j = i, block = "";
      while (j < lines.length && !/<\/picture>/.test(lines[j]) && j < i + 12) block += lines[j++] + "\n";
      block += lines[j] || "";
      if (!/<source\b/.test(block)) err("picture-form", n, "<picture> without a <source> (no dark variant)");
      const img = block.match(/<img\b[^>]*>/);
      if (!img) err("picture-form", n, "<picture> without an <img>");
      else {
        if (!/\balt="[^"]+"/.test(img[0])) err("picture-form", n, "<img> inside <picture> has no alt");
        if (!/\bwidth="?\d/.test(img[0])) warn("picture-form", n, "<img> inside <picture> has no width (the README's only sizing)");
      }
    }
    if (/<figcaption>/.test(ln) && /\*\*|(^|[^*])\*[^*\s][^*]*\*([^*]|$)/.test(ln.replace(/<[^>]+>/g, ""))) warn("figcaption-markdown", n, "Markdown emphasis inside <figcaption> prints as asterisks on github.com (use <strong>/<em>)");
  }

  // --- rendered-HTML rules ----------------------------------------------------------------
  const html = renderGfm(markdown);
  for (const m of html.matchAll(/<p>([\s\S]*?)<\/p>/g)) {
    const t = stripTags(m[1]).replace(/\s+/g, " ").trim();
    if (!RULE_WORDS.test(t)) continue;
    const hits = LEAK_MARKS.filter((k) => t.includes(k));
    if (hits.length) errors.push({ rule: "rule-leak", msg: `${path}: a rule paragraph leaks Material syntax (${hits.join(" ")}): "${t.slice(0, 80)}"` });
  }
  for (const m of html.matchAll(/<details\b[\s\S]*?<\/details>/g)) {
    const t = stripTags(m[0]);
    const hits = ["|---", "](", "!["].filter((h) => t.includes(h));
    if (hits.length) {
      const sum = (m[0].match(/<summary>([\s\S]*?)<\/summary>/) || [, "?"])[1].replace(/<[^>]+>/g, "").trim().slice(0, 60);
      errors.push({ rule: "details-leak", msg: `${path}: details "${sum}" shows raw Markdown on github.com (${hits.join(" ")})` });
    }
  }
  return { errors, warnings, html };
}

function closingFence(lines, open, fence) {
  for (let j = open + 1; j < lines.length; j++) if (lines[j].trim() === fence) return j;
  return -1;
}

/** The runner's own find_output acceptance (tests/docs/test_site_examples.py) as a lint. */
function checkOutput(lines, open, close, verified, n, readme, err, warn) {
  let k = close + 1;
  while (k < lines.length && !lines[k].trim()) k++;
  const next = k < lines.length ? lines[k] : "";
  const nextIsAdmonition = /^[ \t]*\?\?\?\+?\s+success\s+"Output"\s*$/.test(next);
  const nextIsLeadIn = /^[ \t]*Output\b[^`]*:\s*$/.test(next);
  const nextIsText = /^[ \t]*```text\s*$/.test(next);
  const accepted = nextIsAdmonition || nextIsLeadIn || nextIsText;
  if (!accepted) {
    for (let j = close + 1; j <= Math.min(close + 10, lines.length - 1); j++) {
      if (OUTPUT_LIKE.test(lines[j])) { err("output-unchecked", j + 1, "an output block that is not the next non-blank block after its python fence is never checked by the runner"); break; }
    }
    if (verified) warn("output-missing", n, "verify-example with no recorded output block");
  } else if (readme) {
    if (nextIsLeadIn) warn("output-leadin", k + 1, 'README outputs are a bare ```text fence with no "Output:" line');
    if (nextIsAdmonition) err("admonition-leak", k + 1, "??? success \"Output\" prints literally on github.com; the README uses a bare ```text fence");
  } else if (nextIsLeadIn) {
    warn("output-leadin", k + 1, 'docs pages record outputs in a ???+ / ??? success "Output" admonition, not an "Output:" lead-in');
  }
}

/** Minimal document around a preview fragment, for archiving. */
export function wrapPreviewHtml(title, body) {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{max-width:980px;margin:2rem auto;padding:0 1rem;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:#1f2328}
table{border-collapse:collapse}th,td{border:1px solid #d0d7de;padding:.3em .8em}pre{background:#f6f8fa;padding:1em;overflow:auto}code{background:#f6f8fa;padding:.1em .3em;border-radius:4px}
img{max-width:100%}details{border:1px solid #d0d7de;border-radius:6px;padding:.5em 1em;margin:1em 0}summary{cursor:pointer}
@media (prefers-color-scheme: dark){body{background:#0d1117;color:#e6edf3}pre,code{background:#161b22}th,td,details{border-color:#30363d}}</style>
</head><body>
<p><em>github.com preview rendered by markdown-it 14.1.0 (GFM options); raw HTML passes through as on github.com.</em></p>
${body}
</body></html>`;
}
