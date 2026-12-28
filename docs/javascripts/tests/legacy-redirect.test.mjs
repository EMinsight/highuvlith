// Tests for docs/overrides/partials/legacy-redirect.html: the not-found page sends …/x.html, the address of a page
// while GitHub rendered docs/ itself, to …/x/. Run: node --test docs/javascripts/tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { readFileSync } from "node:fs";

const read = (name) => readFileSync(new URL("../../overrides/" + name, import.meta.url), "utf8");
const [, SCRIPT] = /<script>([\s\S]*)<\/script>/.exec(read("partials/legacy-redirect.html"));

// Where the script sends a visitor of `address`, or null when it leaves them on the not-found page.
function redirect(address) {
  const { protocol, origin, pathname, search, hash } = new URL(address);
  let target = null;
  const replace = (url) => { target = new URL(url, address).href; };
  vm.runInNewContext(SCRIPT, { window: { location: { protocol, origin, pathname, search, hash, replace } } });
  return target;
}
const site = "https://sonoransun.github.io/highuvlith";

test("legacy redirect: …/x.html goes to …/x/ and …/index.html to …/", () => {
  assert.equal(redirect(site + "/capability-matrix.html"), site + "/capability-matrix/");
  assert.equal(redirect(site + "/history/euv.html"), site + "/history/euv/");
  assert.equal(redirect(site + "/history/index.html"), site + "/history/");
  assert.equal(redirect(site + "/index.html"), site + "/");
  assert.equal(redirect("http://127.0.0.1:8000/highuvlith/cli.html"), "http://127.0.0.1:8000/highuvlith/cli/");
});

test("legacy redirect: query and hash are kept", () => {
  assert.equal(redirect(site + "/cli.html?a=1&b=x.html#sweep"), site + "/cli/?a=1&b=x.html#sweep");
});

test("legacy redirect: other addresses stay on the not-found page, so it never loops", () => {
  for (const path of ["/", "/nowhere/", "/nowhere", "/404.html", "/x.html/", "/.html", "/x.htm", "/a.png", "/x/?next=/y.html", "/x/#y.html"]) {
    assert.equal(redirect(site + path), null, path);
  }
  for (const path of ["/x.html", "/index.html", "/x.html.html", "/history/index.html"]) {
    assert.equal(redirect(redirect(site + path)), null, path + " is sent on once");
  }
});

test("legacy redirect: the target stays on this origin, and only http(s) is handled", () => {
  assert.equal(redirect("https://sonoransun.github.io//example.com/x.html"), "https://sonoransun.github.io//example.com/x/");
  assert.equal(redirect("https://sonoransun.github.io/\\example.com/x.html").startsWith("https://sonoransun.github.io/"), true);
  assert.equal(redirect("file:///site/x.html"), null);
});

test("legacy redirect: the not-found page includes it, in the head", () => {
  assert.match(read("404.html"), /\{% block site_meta %\}\{\{ super\(\) \}\}\{% include "partials\/legacy-redirect\.html" %\}\{% endblock %\}/);
});
