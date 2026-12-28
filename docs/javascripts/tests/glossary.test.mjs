// Tests for docs/javascripts/glossary.js (type-to-filter, live count, empty state, ?term= deep link).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { readFileSync } from "node:fs";
import { createWindow, h } from "./dom.test.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const G = require(join(here, "..", "glossary.js"));

/* The glossary page as MkDocs renders it: a marker div, the letter index, then per letter an h2
   and Material's scroll wrapper around a table whose rows carry a[id] in the term cell. */
function glossaryFixture(doc, body) {
  const row = (id, term, def, where) => h(doc, "tr", null, [
    h(doc, "td", null, [h(doc, "a", { id }), h(doc, "strong", null, [term])]),
    h(doc, "td", null, [def]),
    h(doc, "td", null, [where || "Explained: Metrics and process window"])
  ]);
  const table = (rows) => h(doc, "div", { class: "md-typeset__scrollwrap" }, [h(doc, "div", { class: "md-typeset__table" }, [
    h(doc, "table", { class: "huv-stack" }, [h(doc, "thead", null, [h(doc, "tr", null, [h(doc, "th", null, ["Term"]), h(doc, "th", null, ["Definition"]), h(doc, "th", null, ["Where"])])]), h(doc, "tbody", null, rows)])
  ])]);
  const mark = h(doc, "div", { "data-huv-glossary-filter": "" });
  const index = h(doc, "nav", { class: "huv-gloss-index" }, [h(doc, "p", null, [h(doc, "a", { href: "#a" }, ["A"]), "\u00a0· ", h(doc, "a", { href: "#e" }, ["E"]), "\u00a0· ", h(doc, "a", { href: "#k" }, ["K"])])]);
  const h2a = h(doc, "h2", { id: "a" }, ["A"]);
  const h2e = h(doc, "h2", { id: "e" }, ["E"]);
  const h2k = h(doc, "h2", { id: "k" }, ["K"]);
  const wrapA = table([row("aerial-image", "Aerial image", "The light-intensity pattern the projection lens forms."), row("altpsm", "AltPSM", "Alternating phase-shift mask: neighbouring openings differ by 180 degrees.")]);
  const wrapE = table([row("etendue", "Étendue", "The product of source area and solid angle; see k₁ for the scaling.", "Explained: Light sources (coherence)")]);
  const wrapK = table([row("k1-factor", "k₁ factor", "The process factor in CD = k₁ λ / NA; partial coherence lowers it.")]);
  const page = h(doc, "article", { class: "md-content__inner md-typeset" }, [h(doc, "p", null, ["lead"]), index, mark, h2a, wrapA, h2e, h(doc, "p", null, ["note"]), wrapE, h2k, wrapK]);
  body.appendChild(page);
  const toc = h(doc, "nav", { class: "md-nav md-nav--secondary" }, [h(doc, "ul", null, ["a", "e", "k"].map((id) => h(doc, "li", null, [h(doc, "a", { href: "#" + id }, [id.toUpperCase()])])))]);
  body.appendChild(toc);
  return { page, mark, index, toc, h2a, h2e, h2k, wrapA, wrapE, wrapK, rows: page.querySelectorAll("tbody tr") };
}

const visible = (f) => f.rows.filter((r) => !r.hidden).map((r) => r.querySelector("a[id]").id);

test("normalize folds case, accents, sub/superscript digits, dashes and quotes", () => {
  assert.equal(G.normalize("Étendue"), "etendue");
  assert.equal(G.normalize("k₁ factor"), "k1 factor");
  assert.equal(G.normalize("NA²"), "na2");
  assert.equal(G.normalize("Focus–exposure   matrix"), "focus-exposure matrix");
  assert.equal(G.normalize("Snell’s “n·sin θ”"), "snell's \"n·sin θ\"");
  assert.deepEqual(G.terms("  Partial   COHERENCE "), ["partial", "coherence"]);
  assert.deepEqual(G.terms(""), []);
});

test("matches requires every word, in any order, as a substring", () => {
  assert.ok(G.matches("Normalized image log-slope", "log-slope"));
  assert.ok(G.matches("Normalized image log-slope", "slope image"));
  assert.ok(G.matches("Étendue: source area times solid angle", "etendue"));
  assert.ok(G.matches("k₁ factor", "K1"));
  assert.ok(!G.matches("Normalized image log-slope", "image contrast"));
  assert.ok(G.matches("anything", "   "), "an empty query matches everything");
});

test("parseQuery and formatQuery round-trip the ?term= deep link and keep other parameters", () => {
  assert.equal(G.PARAM, "term", "not q: Material's search opens its dialog for ?q=");
  assert.equal(G.parseQuery("?q=nils"), "", "Material's ?q= is left to the site search");
  assert.equal(G.parseQuery("?term=partial+coherence"), "partial coherence");
  assert.equal(G.parseQuery("?x=1&term=k%E2%82%81#k"), "k₁");
  assert.equal(G.parseQuery("?term=%E0%A4%A"), "", "a malformed escape is ignored");
  assert.equal(G.parseQuery(""), "");
  assert.equal(G.formatQuery("", "partial coherence"), "?term=partial+coherence");
  assert.equal(G.formatQuery("?term=old&x=1", ""), "?x=1", "an empty filter drops the parameter");
  assert.equal(G.formatQuery("?term=old", "  "), "");
  assert.equal(G.parseQuery(G.formatQuery("?x=1", "a&b=c")), "a&b=c");
});

test("the filter activates only where its marker exists, once, and builds a labelled search box", () => {
  const { win, doc, body } = createWindow({ pathname: "/highuvlith/reference/glossary/" });
  assert.equal(G.activate(doc, win), false, "a page without the marker is left alone");
  const f = glossaryFixture(doc, body);
  assert.equal(G.activate(doc, win), true);
  assert.equal(G.activate(doc, win), false, "idempotent");
  const input = f.mark.querySelector("input");
  assert.equal(input.getAttribute("type"), "search");
  const label = f.mark.querySelector("label");
  assert.equal(label.getAttribute("for"), input.id, "a visible label names the input");
  assert.equal(label.textContent, "Filter the glossary");
  const status = f.mark.querySelector("[role=status]");
  assert.equal(status.getAttribute("aria-live"), "polite");
  assert.equal(input.getAttribute("aria-describedby"), status.id);
  assert.equal(status.textContent, "All 4 terms");
  assert.ok(f.mark.querySelector("button.huv-gloss__clear").hidden, "no filter: no Clear button");
  assert.ok(f.mark.querySelector(".huv-gloss__empty").hidden);
  assert.ok(f.page.hasAttribute("data-huv-glossary"), "the article is marked for the scoped [hidden] rule");
  assert.deepEqual(visible(f), ["aerial-image", "altpsm", "etendue", "k1-factor"]);
});

test("typing narrows rows by term, expansion and definition, hides empty letters and writes ?term=", () => {
  const { win, doc, body } = createWindow({ pathname: "/highuvlith/reference/glossary/", hash: "#k" });
  const f = glossaryFixture(doc, body);
  G.activate(doc, win);
  const input = f.mark.querySelector("input");
  const status = f.mark.querySelector("[role=status]");
  input.value = "phase";
  input.dispatchEvent(new win.Event("input"));
  assert.deepEqual(visible(f), ["altpsm"], "matched in the definition");
  assert.ok(f.h2e.hidden && f.wrapE.hidden && f.h2k.hidden && f.wrapK.hidden, "letters with no match are hidden");
  assert.ok(!f.h2a.hidden && !f.wrapA.hidden);
  assert.deepEqual(f.index.querySelectorAll("a").map((a) => a.hidden), [false, true, true], "the letter index follows");
  assert.deepEqual(f.toc.querySelectorAll("li").map((li) => li.hidden), [false, true, true], "and so does the table of contents");
  assert.equal(win.history.entries.at(-1), "/highuvlith/reference/glossary/?term=phase#k");
  assert.equal(status.textContent, "All 4 terms", "the live region waits for a pause in typing");
  win.flushFrames();
  assert.equal(status.textContent, "1 of 4 terms match");
  assert.ok(!f.mark.querySelector("button.huv-gloss__clear").hidden);

  input.value = "k1";
  input.dispatchEvent(new win.Event("input"));
  assert.deepEqual(visible(f), ["etendue", "k1-factor"], "k1 finds k₁ in a term and in a definition");
  input.value = "sources";
  input.dispatchEvent(new win.Event("input"));
  assert.deepEqual(visible(f), [], "the links cell is not searched");
  win.flushFrames();
  const empty = f.mark.querySelector(".huv-gloss__empty");
  assert.ok(!empty.hidden);
  assert.match(empty.textContent, /No glossary term matches “sources”/);
  assert.equal(status.textContent, "0 of 4 terms match");
});

test("the letter index loses its text separators, so hidden letters leave no orphan dots", () => {
  const { win, doc, body } = createWindow({ pathname: "/g/", search: "?term=phase" });
  const f = glossaryFixture(doc, body);
  assert.equal(f.index.textContent, "A · E · K", "without JavaScript the separators stay");
  G.activate(doc, win);
  const p = f.index.querySelector("p");
  assert.equal(p.childNodes.length, 3, "only the three links remain");
  assert.ok(p.childNodes.every((n) => n.nodeType === 1));
  assert.ok(f.index.hasAttribute("data-huv-js"), "CSS spaces the links instead");
  assert.deepEqual(p.childNodes.filter((n) => !n.hidden).map((n) => n.textContent), ["A"]);
});

test("Clear restores the full list, drops ?term= and returns focus to the box", () => {
  const { win, doc, body } = createWindow({ pathname: "/g/", search: "?term=etendue" });
  const f = glossaryFixture(doc, body);
  G.activate(doc, win);
  const input = f.mark.querySelector("input");
  assert.equal(input.value, "etendue", "?term= is read on load");
  assert.deepEqual(visible(f), ["etendue"]);
  assert.equal(f.mark.querySelector("[role=status]").textContent, "1 of 4 terms match", "the load state is written at once");
  f.mark.querySelector("button.huv-gloss__clear").click();
  assert.equal(input.value, "");
  assert.deepEqual(visible(f), ["aerial-image", "altpsm", "etendue", "k1-factor"]);
  assert.equal(win.history.entries.at(-1), "/g/");
  assert.equal(doc.activeElement, input);
});

test("samePageFragment reads relative and absolute links to this page only", () => {
  const win = { location: { pathname: "/highuvlith/reference/glossary/" } };
  assert.equal(G.samePageFragment("#nils", win), "nils");
  assert.equal(G.samePageFragment("http://127.0.0.1:8000/highuvlith/reference/glossary/#k1-factor", win), "k1-factor", "Material's instant navigation makes hrefs absolute");
  assert.equal(G.samePageFragment("http://127.0.0.1:8000/highuvlith/reference/glossary/?term=nils#ils", win), "ils", "the rewritten href keeps the query");
  assert.equal(G.samePageFragment("/highuvlith/pipeline/#flare", win), "", "another page");
  assert.equal(G.samePageFragment("../pipeline/", win), "");
});

test("the letter index follows when Material has made its hrefs absolute", () => {
  const { win, doc, body } = createWindow({ pathname: "/highuvlith/reference/glossary/", search: "?term=phase" });
  const f = glossaryFixture(doc, body);
  f.index.querySelectorAll("a").forEach((a) => a.setAttribute("href", "http://127.0.0.1:8000/highuvlith/reference/glossary/" + a.getAttribute("href")));
  G.activate(doc, win);
  assert.deepEqual(f.index.querySelectorAll("a").map((a) => a.hidden), [false, true, true]);
});

test("absolute same-page links follow the current ?term= so Material does not refetch an old filter", () => {
  const { win, doc, body } = createWindow({ pathname: "/g/", search: "?term=phase" });
  const f = glossaryFixture(doc, body);
  const toc = h(doc, "a", { href: "http://h:1/g/?term=phase#k" }, ["K"]);
  const other = h(doc, "a", { href: "http://h:1/pipeline/?term=phase#flare" }, ["flare"]);
  const rel = h(doc, "a", { href: "#k" }, ["K"]);
  body.appendChild(h(doc, "nav", null, [toc, other, rel]));
  G.activate(doc, win);
  const input = f.mark.querySelector("input");
  input.value = "k1";
  input.dispatchEvent(new win.Event("input"));
  assert.equal(toc.getAttribute("href"), "http://h:1/g/?term=k1#k");
  assert.equal(other.getAttribute("href"), "http://h:1/pipeline/?term=phase#flare", "links to other pages are left alone");
  assert.equal(rel.getAttribute("href"), "#k");
  f.mark.querySelector("button.huv-gloss__clear").click();
  assert.equal(toc.getAttribute("href"), "http://h:1/g/#k");
});

test("a same-page link to a hidden entry clears the filter so the jump lands", () => {
  const { win, doc, body } = createWindow({ pathname: "/g/", search: "?term=altpsm" });
  const f = glossaryFixture(doc, body);
  const xref = h(doc, "a", { href: "http://127.0.0.1:8000/g/#k1-factor" }, ["k₁ factor"]);
  f.rows[1].querySelectorAll("td")[1].appendChild(xref);
  G.activate(doc, win);
  assert.deepEqual(visible(f), ["altpsm"]);
  xref.click();
  assert.deepEqual(visible(f), ["aerial-image", "altpsm", "etendue", "k1-factor"]);
});

test("install runs on every Material page change and binds no keyboard shortcut", () => {
  const { win, doc, body } = createWindow();
  const subs = [];
  win.document$ = { subscribe: (fn) => subs.push(fn) };
  G.install(win);
  assert.equal(subs.length, 1);
  glossaryFixture(doc, body);
  subs[0]();
  assert.ok(doc.querySelector(".huv-gloss input"));
  const src = readFileSync(join(here, "..", "glossary.js"), "utf8");
  assert.ok(!/keydown|keyup|keypress/.test(src), "Material owns / s f; the glossary binds no keys");
});
