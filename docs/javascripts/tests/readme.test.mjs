// Keeps docs/javascripts/explore/README.md (the guide to writing an explorer) true: its minimal explorer and its
// test are extracted and run exactly as written, in a temporary copy of the kit, and every kit function named in
// its reference tables exists (with kit-plots.js attached), as does the quoted standard plot hint.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { freshKit, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const README = readFileSync(js("explore/README.md"), "utf8");
const blocks = [...README.matchAll(/```js\n([\s\S]*?)```/g)].map((m) => m[1]);

test("README: exactly two JavaScript blocks, the minimal explorer and its test", () => {
  assert.equal(blocks.length, 2);
  assert.ok(blocks[0].startsWith("/* explore/decay.js"));
  assert.ok(blocks[1].startsWith("import { test }"));
});

test("README: the minimal explorer and its test run as written (node --test in a copy of the kit)", () => {
  const dir = mkdtempSync(join(tmpdir(), "huv-readme-"));
  try {
    const root = join(dir, "javascripts");
    for (const d of ["", "explore", "tests"]) mkdirSync(join(root, d), { recursive: true });
    for (const f of ["playground.js", "huv-physics.js", "explore/kit-plots.js", "tests/harness.mjs", "tests/dom.test.mjs"]) copyFileSync(js(f), join(root, f));
    writeFileSync(join(root, "explore/decay.js"), blocks[0]);
    writeFileSync(join(root, "tests/explore-decay.test.mjs"), blocks[1]);
    const env = Object.assign({}, process.env);
    delete env.NODE_TEST_CONTEXT; // run as a top-level test run, not as a child of this one
    const out = execFileSync(process.execPath, ["--test", "--test-reporter=spec", join(root, "tests/explore-decay.test.mjs")], { encoding: "utf8", env });
    assert.match(out, /ℹ fail 0/);
    assert.match(out, /✔ mounts, reads out, links/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("README: every kit function in the reference tables exists; the quoted hint is the kit's", () => {
  const { PG } = freshKit();
  require(js("explore/kit-plots.js")).attach(PG);
  const options = new Set(["readout", "readoutPoint", "announce", "extras", "format"]); // linePlot / heatmap callbacks, not kit functions
  const names = new Set();
  for (const line of README.split("\n").filter((l) => l.startsWith("| `"))) {
    const first = line.split("|")[1]; // the signature column only
    for (const m of first.matchAll(/`([a-zA-Z]+)\(/g)) if (!options.has(m[1])) names.add(m[1]);
  }
  names.add("heatmap");
  assert.ok(names.size >= 30, `found ${names.size} names`);
  for (const n of names) assert.equal(typeof PG.kit[n], "function", "kit." + n);
  assert.ok(README.includes(`("${PG.kit.HINT}")`), "the quoted kit.HINT");
  for (const m of PG.kit.MARKERS) assert.ok(README.includes("`" + m + "`"), "marker " + m + " documented");
});
