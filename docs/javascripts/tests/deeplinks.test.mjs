// Drift test for explorer deep links (owner: p0b). Every link in docs/**/*.md that carries `?calc=` must
//   1. name an explorer the scripts register (playground.js core widgets, explore/<name>.js modules),
//   2. point at a page that holds that explorer's `<div … data-huv-calc="<name>">` placeholder,
//   3. use only `scenario=` ids that exist in that explorer's `meta.scenarios`, and
//   4. use only parameter names the explorer reads.
// Where the names come from: each script documents its deep-link parameters at the top of the file
// (explore/<name>.js: the " * Deep link: ?calc=<name>&a=…&b=…" comment; playground.js: the
// "rayleigh: preset lambda …" lines under " * Deep links"). The test parses those comments and cross-checks
// them against every scenario's params, so a scenario using an undocumented name fails here too.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, normalize, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const HERE = dirname(fileURLToPath(import.meta.url));
const JS = resolve(HERE, "..");
const DOCS = resolve(JS, "..");

/* ---- what the scripts declare */

function headerOf(file) {
  const src = readFileSync(file, "utf8");
  const end = src.indexOf("*/");
  return src.slice(0, end < 0 ? 0 : end);
}

function explorers() {
  const out = {};
  const core = require(join(JS, "playground.js"));
  const head = headerOf(join(JS, "playground.js")).replace(/\n \*\s*/g, " ");
  const deep = head.slice(head.indexOf("Deep links"));
  for (const name of Object.keys(core.META)) {
    const m = deep.match(new RegExp(name + ":\\s*([^·]*)"));
    assert.ok(m, `playground.js header documents the deep-link parameters of ${name}`);
    // "preset lambda … coh (+ k1 read-only: …)" → the bare words, plus "k1" from "(+ k1".
    const words = m[1].replace(/\(\+\s*(\w+)[^)]*\)?/g, " $1 ").split(/\s+/).filter((w) => /^[a-z]\w*$/i.test(w));
    out[name] = { scenarios: core.META[name].scenarios || [], params: new Set(words) };
  }
  for (const f of readdirSync(join(JS, "explore"))) {
    if (!f.endsWith(".js") || f === "kit-plots.js") continue;
    const mod = require(join(JS, "explore", f));
    const head = headerOf(join(JS, "explore", f)).replace(/\n \*\s*/g, "");
    const at = head.indexOf("?calc=" + mod.name);
    assert.ok(at >= 0, `explore/${f} documents its deep link (?calc=${mod.name}&…) at the top of the file`);
    const line = head.slice(at).split(/\s(?=[A-Z][a-z])|\n/)[0];
    const names = [...line.matchAll(/[?&]([a-z]\w*)=/gi)].map((x) => x[1]).filter((n) => n !== "calc");
    out[mod.name] = { scenarios: (mod.meta && mod.meta.scenarios) || [], params: new Set(names) };
  }
  for (const e of Object.values(out)) e.params.add("scenario");
  return out;
}

/* ---- what the pages contain */

function mdFiles(dir, acc = []) {
  for (const f of readdirSync(dir)) {
    const p = join(dir, f);
    if (statSync(p).isDirectory()) mdFiles(p, acc);
    else if (f.endsWith(".md")) acc.push(p);
  }
  return acc;
}

function hosts(files) {
  const map = {};
  for (const f of files) {
    for (const m of readFileSync(f, "utf8").matchAll(/data-huv-calc="([^"]+)"/g)) (map[m[1]] = map[m[1]] || new Set()).add(f);
  }
  return map;
}

/* Every Markdown link or href in `text` (from `file`) whose target carries ?calc=. */
function deepLinks(text, file) {
  const out = [];
  const re = /\]\(([^)\s]*\?calc=[^)\s]*)\)|href="([^"]*\?calc=[^"]*)"/g;
  let m;
  while ((m = re.exec(text))) {
    const target = (m[1] || m[2]).replace(/&amp;/g, "&");
    const line = text.slice(0, m.index).split("\n").length;
    out.push({ file, line, target });
  }
  return out;
}

function check(link, known, pagesOf) {
  const errors = [];
  const where = `${relative(DOCS, link.file)}:${link.line} ${link.target}`;
  const [pathPart, rest] = link.target.split("?");
  const query = rest.split("#")[0];
  const params = {};
  for (const pair of query.split("&")) {
    if (!pair) continue;
    const i = pair.indexOf("=");
    params[decodeURIComponent(i < 0 ? pair : pair.slice(0, i))] = decodeURIComponent(i < 0 ? "" : pair.slice(i + 1));
  }
  const name = params.calc;
  const e = known[name];
  if (!e) return [`${where}: unknown explorer "${name}"`];
  const page = pathPart ? normalize(resolve(dirname(link.file), pathPart)) : link.file;
  if (!(pagesOf[name] || new Set()).has(page)) {
    errors.push(`${where}: ${relative(DOCS, page)} does not hold the ${name} explorer (it lives on ${[...(pagesOf[name] || [])].map((p) => relative(DOCS, p)).join(", ") || "no page"})`);
  }
  if (params.scenario !== undefined && !e.scenarios.some((s) => s.id === params.scenario)) {
    errors.push(`${where}: ${name} has no scenario "${params.scenario}" (it has ${e.scenarios.map((s) => s.id).join(", ")})`);
  }
  for (const k of Object.keys(params)) {
    if (k !== "calc" && !e.params.has(k)) errors.push(`${where}: ${name} does not read the parameter "${k}"`);
  }
  return errors;
}

const known = explorers();
const files = mdFiles(DOCS);
const pagesOf = hosts(files);

test("the scripts declare explorers, deep-link parameters and scenarios the test can read", () => {
  for (const name of ["rayleigh", "shotnoise", "aerial", "window", "psm", "thinfilm", "multilayer", "throughput",
    "stochastics", "talbot", "resistblur", "multipatterning", "tools"]) {
    assert.ok(known[name], `explorer ${name} found`);
    assert.ok(known[name].params.size > 1, `${name}: deep-link parameter names parsed`);
    assert.ok(pagesOf[name] && pagesOf[name].size >= 1, `${name}: a page holds its placeholder`);
  }
  assert.ok(known.aerial.params.has("k1") && known.aerial.params.has("coh"), "aerial: k1 (read-only) and coh parsed");
});

test("the loader's redirect table (explore-loader.js PAGES) sends every explorer to a page that holds it", () => {
  const { PAGES } = require(join(JS, "explore-loader.js"));
  assert.deepEqual(Object.keys(PAGES).sort(), Object.keys(known).sort(), "one redirect target per explorer");
  for (const [name, slug] of Object.entries(PAGES)) {
    const page = join(DOCS, slug.replace(/\/$/, "") + ".md");
    assert.ok((pagesOf[name] || new Set()).has(page), `${name}: ${slug} holds data-huv-calc="${name}"`);
  }
});

test("every scenario uses parameter names its explorer documents", () => {
  for (const [name, e] of Object.entries(known)) {
    for (const s of e.scenarios) {
      for (const k of Object.keys(s.params || {})) assert.ok(e.params.has(k), `${name}/${s.id}: parameter "${k}" is not in the script's deep-link comment`);
    }
  }
});

test("every ?calc= link in docs/**/*.md names a real explorer, its page, its scenarios and its parameters", () => {
  const links = files.flatMap((f) => deepLinks(readFileSync(f, "utf8"), f));
  assert.ok(links.length > 0, "the site has deep links to check");
  const errors = links.flatMap((l) => check(l, known, pagesOf));
  assert.deepEqual(errors, []);
});

test("the checker catches a renamed scenario, a wrong page, an unknown explorer and an unknown parameter", () => {
  const file = join(DOCS, "playground", "index.md");
  const bad = [
    "[a](aerial-image.md?calc=aerial&scenario=dipole-renamed)",
    "[b](resolution.md?calc=aerial&scenario=dipole)",
    "[c](aerial-image.md?calc=aerials)",
    "[d](aerial-image.md?calc=aerial&sigmaout=0.5)",
  ].join("\n");
  const errors = deepLinks(bad, file).map((l) => check(l, known, pagesOf));
  assert.equal(errors.length, 4);
  assert.match(errors[0].join(), /no scenario "dipole-renamed"/);
  assert.match(errors[1].join(), /does not hold the aerial explorer/);
  assert.match(errors[2].join(), /unknown explorer "aerials"/);
  assert.match(errors[3].join(), /does not read the parameter "sigmaout"/);
  assert.deepEqual(deepLinks("[ok](aerial-image.md?calc=aerial&scenario=dipole#what-to-try)", file).flatMap((l) => check(l, known, pagesOf)), []);
});
