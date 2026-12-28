#!/usr/bin/env node
// The picture a shared link shows (og:image, docs/overrides/main.html): the home page's own title and bench, laid out
// at 1200 × 630 px from the built site, so its words, numbers and colours are the page's.
//   mkdocs build && python3 scripts/serve_site.py 8793 --directory site &
//   node scripts/make_card.mjs http://127.0.0.1:8793 [docs/assets/brand/card.png]
import { launch } from "./cdp/driver.mjs";

const [site = "http://127.0.0.1:8793", out = "docs/assets/brand/card.png"] = process.argv.slice(2);
const CSS = `
  .md-header, .md-tabs, .md-footer, .md-skip, .md-top, .huv-bench__control, .huv-hero__bench > p:not([class]),
  .huv-hero__text > :not(h1, .huv-kicker), .md-content__inner > :not(.huv-hero) { display: none !important; }
  html { font-size: 150% !important; overflow: hidden; }
  .md-main__inner, .md-content__inner { max-width: none !important; margin: 0 !important; padding: 0 !important; }
  .md-typeset .huv-hero { box-sizing: border-box; width: 1200px; height: 630px; max-width: none; margin: 0; padding: 0 60px;
    display: grid; grid-template-columns: 500px 1fr; gap: 56px; align-items: center; }
  .md-typeset .huv-hero h1 { margin: 26px 0 0; font-size: 82px; line-height: 1.04; }
  .md-typeset .huv-hero__text .huv-kicker { font-size: 17px; line-height: 1.5; letter-spacing: .06em; }
  .md-typeset .huv-hero__bench { padding: 22px 28px 16px; }
  .md-typeset .huv-hero__bench::after { content: "Half-pitch k₁·λ/NA at k₁ = 0.35"; display: block; font-size: 16px; color: var(--huv-ink-3); }
  .md-typeset .huv-hero__bench .huv-kicker { font-size: 17px; }
  .md-typeset table.huv-bench td { font-size: 17.5px; }
  .md-typeset table.huv-bench tbody tr { padding-bottom: 9px; }
  .md-typeset table.huv-bench tbody tr::after { height: 26px; }
  .huv-hero__text::before { content: ""; display: block; width: 72px; height: 72px; margin: 0 0 34px -3px; background: url(${JSON.stringify(site.replace(/\/$/, "") + "/assets/brand/logo.svg")}) left / contain no-repeat; }
`;

const page = await launch({ width: 1200, height: 630, dark: true });
try {
  if (!(await page.navigate(site.replace(/\/?$/, "/")))) throw new Error(`cannot open ${site}`);
  await page.settle({ extra: 300 });
  await page.evaluate(`(async () => {
    document.body.setAttribute("data-md-color-scheme", "slate");
    document.head.appendChild(Object.assign(document.createElement("style"), { textContent: ${JSON.stringify(CSS)} }));
    await document.fonts.ready; window.scrollTo(0, 0); return true;
  })()`);
  await page.settle({ extra: 400 });
  console.log(await page.screenshot(out));
} finally {
  await page.close();
}
