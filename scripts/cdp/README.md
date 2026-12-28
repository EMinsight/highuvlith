# `scripts/cdp/` — the headless QA driver and the site QA library

Everything `scripts/qa_site.mjs` and `scripts/docs_gates.sh --qa` need to look at the built
site the way a reader does, with no npm install: Node ≥ 22 (global `fetch` + `WebSocket`) and
a Chrome binary (`$CHROME`, the usual install paths, or `google-chrome` / `chromium` on `PATH`).

| File | What it is |
|---|---|
| `driver.mjs` | A minimal Chrome DevTools Protocol session: `launch()` → `navigate`, `settle` (load + MathJax + mermaid + images), `evaluate`, `setMedia` (dark / reduced-motion / print emulation), `setViewport`, `screenshot` (full page), `close`. Console errors, uncaught exceptions and failed requests are collected in `page.log`. Whatever ends the script also ends its browser, and a command that gets no answer within three minutes fails under its own name. |
| `cdp.mjs` | A small script-driven browser: `node scripts/cdp/cdp.mjs script.json` with `goto / wait / settle / eval / shot / scroll / media / mouse / click / key` steps (the header documents the syntax). Use it for ad-hoc screenshots of your pages. A `{"key": "Enter", "mods": 8}` step is a real key press (see `page.key` below). |
| `qa_lib.mjs` | Pure helpers: the 16-page sample, the size and motion budgets, the in-page probe (`probeInPage`), the finding rules (`findingsFromProbe`, `pairFindings`), the accessibility pass (`axeExpression`, `axeFindings`, `AXE_TAGS`, `A11Y_SCOPED`, `A11Y_ALLOW`) and the github.com preview (`githubPreview`, markdown-it GFM). No Chrome needed; covered by `qa_site.test.mjs`. |
| `qa_site.test.mjs` | `node --test scripts/cdp/qa_site.test.mjs` — the pure helpers on fixtures (gate 4 runs it). |
| `vendor/markdown-it.min.js`, `vendor/LICENSE` | markdown-it 14.1.0 (MIT), the renderer behind `--github-preview`. |
| `vendor/axe.min.js`, `vendor/LICENSE-axe-core`, `vendor/LICENSE-axe-core-3RD-PARTY.txt` | axe-core 4.14.1 (MPL-2.0; its bundled MIT parts listed in the third-party file), the engine behind `--a11y`. Fetched from the npm registry tarball `axe-core-4.14.1.tgz`, integrity `sha512-FHfa+lmNjQZfJz1q8wKqIDwC6DExcHt/pkjNQb09a3NPjCKg2rhu5qb2S4r76ASyFNNtuFooJpZe37OgudVGtQ==`, unmodified. To upgrade, replace the three files from a newer tarball and re-run `--self-test` and the full scan. |

## `scripts/qa_site.mjs`

```bash
node scripts/qa_site.mjs --site http://127.0.0.1:8793/highuvlith --modes light,dark,print,phone --sample --out <dir>  # PR CI (~1 min)
node scripts/qa_site.mjs --site <url> --all --github-preview --out <dir>       # nightly: every sitemap page, screenshots per page × mode
node scripts/qa_site.mjs --github-preview README.md CONTRIBUTING.md             # no server: markdown-it GFM render + structure checks
node scripts/qa_site.mjs --github-preview docs/future/index.md                  # any docs page
node scripts/qa_site.mjs --site <url> --sample --a11y --modes light,dark,print,print-dark,phone,phone-dark --out <dir>   # docs_gates.sh --qa
node scripts/qa_site.mjs --site <url> --all --a11y-only --modes dark,light,phone-dark,phone --out <dir>             # every page, axe only
node scripts/qa_site.mjs --self-test                                            # fixture pages prove every assert fires
```

`--site` is the URL at which `sitemap.xml` is served (the gate serves the mktemp parent dir, so
the site root is `…/highuvlith`; CI serves `site/` itself, so the root is `http://127.0.0.1:8793`).
`--pages /a/,/b/` restricts the walk; `--shots` saves screenshots even when a page passes;
`--strict` / `--tolerant` override `HUV_QA_STRICT`; `--settle <ms>` adds to the settle wait.

**Serving and connection flakes.** `scripts/docs_gates.sh --qa` and the CI QA step serve the built site with
`scripts/serve_site.py`. It is the stdlib `http.server` handler, threaded, with a listen backlog of 128
(`python3 -m http.server` listens with 5). On a loaded machine, Chrome's burst of parallel requests overflowed
that backlog: requests failed with `net::ERR_CONNECTION_RESET` / `ERR_SOCKET_NOT_CONNECTED`, a page could lose
`layout.js` or Material's bundle, and the cascade became findings. As a second line of defence, `qa_site.mjs`
reloads a page **once** when its console log holds a connection-level failure (`CONNECTION_ERRORS` in
`qa_lib.mjs`: reset, closed, aborted, refused, failed, socket not connected, empty response). It then judges the
page by the reload alone: the first load's log, including any console error caused by the failed request, is
dropped. The row's info and the report header count the reloads. An HTTP status (`the server responded with a
status of 404/500`), a DNS failure and a page exception are never a reason to reload. A connection failure that
repeats on the reload stays a finding. `--self-test` proves the classification against Chrome's real messages:
a fixture script drops its socket on the first load only, and a 404 stays a 404.
Exit 1 on any error, 2 on a usage or driver problem. The report is `<out>/qa-report.md` (+ `.json`):
a page × mode table, the errors, the warnings, and a per-rule count (plus, with `--a11y`, an axe table by
rule × impact and the raw results in `<out>/a11y-raw.json`). `--a11y-only` skips every other probe and
takes no screenshots unless `--shots` is given.

### Key presses (`page.key(name, mods)`)

`page.key()` behaves like a physical key: `rawKeyDown` with `code` and `windowsVirtualKeyCode`, then a `char`
event carrying the text for printable keys, Enter (`"\r"`) and Space (`" "`), then `keyUp`. Enter and Space
therefore activate a focused button, Tab and Shift+Tab move focus, and characters type into fields. Names:
`Enter`, `" "` or `Space`, `Tab`, `Escape`, `Backspace`, `Delete`, the four arrows, `Home`, `End`, `PageUp`,
`PageDown`, letters, digits and `/ . , - = ;`. `mods` are CDP modifier bits (1 Alt, 2 Ctrl, 4 Meta, 8 Shift); with
Alt, Ctrl or Meta no text is typed. A bare `keyDown` with only `key` produces no text and no key code, so
Enter would never activate a button, which looks like a defect of the page. `keyInfo()` holds the mapping (unit-tested),
and `--self-test` proves Enter and Space activation, Tab, Shift+Tab and typing on a fixture page.

**Headless frames.** Headless Chrome driven over CDP produces no animation frame after a key press that types a
character (Enter, Space, letters; Tab and the arrows are not affected) until something forces one. A click handler
that defers its work to `requestAnimationFrame`, as the explorer kit's `touch()` did, therefore seemed never to
run, and a keyboard check reported a false defect. A plain page with none of the site's
code shows the same. Scheduling a `requestAnimationFrame` from `Runtime.evaluate` does not unstick
it; a screenshot does. So `page.key()` ends every press with a 1×1-pixel `Page.captureScreenshot`, which forces
the frame (a few milliseconds). `page.key(name, mods, { frame: false })` skips it, for example to reproduce the
stall. The self-test fixture has a button whose click updates only inside an animation frame; Enter and Space
must both run it.

### Accessibility (`--a11y`, `--a11y-only`)

axe-core runs in every screen mode (`light`, `dark`, `phone`, `phone-dark`; never under print emulation)
after the page settles and the mode's colour scheme is set. It runs the `AXE_TAGS` rules: WCAG 2.0, 2.1
and 2.2 at levels A and AA, plus `best-practice`. Animations and transitions are frozen while it runs, so
the fade of the scheme switch is not sampled halfway.

| finding | class |
|---|---|
| `axe/<rule>` with impact critical or serious | **error** in every mode |
| `axe/<rule>` with impact moderate or minor | advisory warning (carries `advisory: true`, which `--strict` never promotes) |
| `axe-scoped/<rule>` (every node inside an `A11Y_SCOPED` region; the list is empty, so findings inside an explorer, `.huv-calc`, block too) | advisory warning |
| a node an `A11Y_ALLOW` entry matches (rule id + regular expression over axe's target) | info line only; every entry carries its reason |
| `axe` (axe did not load or run) | error |

`--self-test` serves two more fixtures: a clean page that axe must pass, and a page with one defect per
class (a missing alt, low contrast, an unnamed button inside and outside a region the fixture scopes out, an
empty link, a skipped heading). It proves the classes above, the allow-list and the strict rule.

### Two classes of findings

**Structural — errors in every mode**

| rule | assert |
|---|---|
| `overflow-x` | `html.scrollWidth <= html.clientWidth` (no horizontal page scroll), in every mode incl. 390 px |
| `mathjax-error` | `mjx-merror` count = 0 |
| `broken-image` | no `<img>` that is complete with `naturalWidth` 0 (and whose URL does not answer 200 to a HEAD) |
| `pair-visible` | exactly one visible `<img>` per `#gh-light-mode-only`/`#gh-dark-mode-only` (or `#only-light`/`#only-dark`) pair — in normal mode, under reduced-motion emulation, with the footer motion toggle pressed, and in print emulation; a pair inside a closed `<details>` or inside `figure[data-huv-fallback]` (a calculator's fallback figure, hidden on mount by `playground.js`) is hidden by design and skipped |
| `pair-gallery` | the hidden variant's `a.glightbox[data-gallery]` differs from the visible one's (when the lightbox wraps them) |
| `lightbox-gallery` | no visible `a.glightbox` lacks a `data-gallery` (GLightbox opens a gallery-less anchor on the page-wide list) or shares its gallery with a hidden anchor — in the same four passes as `pair-visible`; `page_kit.py` gives single-variant images `data-gallery="any"` (the gallery a reader opens holds only what they can see) |
| `focus-zero` | no rendered focusable element inside `<article>` (`a[href]`, `button`, form controls, `[tabindex]`) has a 0x0 box — an invisible keyboard tab stop (the off-scheme variant's lightbox anchor, unless the stylesheet hides it with its image); pymdownx's empty per-line `a#__codelineno-*` anchors are upstream's and skipped |
| `overflow-clipped` | no `div.arithmatex`, `.huv-diagram`, `.md-typeset__scrollwrap` or `pre > code` whose content is wider than its box while the box cannot scroll (content cut off) |
| `overflow-cue` | a scrollable watched block lacks `data-huv-overflow="true"` — an **error once `layout.js` is loaded** (the cue machinery exists), a page-form warning without it |
| `text-overlap` | a run of text, or a label that `::before`/`::after` places absolutely, is printed over other text (hidden and clipped text does not count; formulas are skipped) |
| `fence-marker` | every python code block has `<!-- verify-example -->` or `<!-- example-skip: … -->` directly before it (also inside admonitions, where Python-Markdown wraps the comment in a `<p>`) |
| `calc-mounted` | `[data-huv-mounted]` count = `[data-huv-calc]` count |
| `details-leak` | no `details` element whose text (outside `pre`/`code`) contains `|---`, `](` or `![` (a collapsed block whose Markdown leaked as text) |

**Page-form — warnings unless `HUV_QA_STRICT=1` or `--strict`**

| rule | assert |
|---|---|
| `status-chip` | every `p.huv-status` holds a `.huv-chip` |
| `section-marker` | `.huv-section[data-huv-section]` exists and equals the section expected from the path (`history`, `nodes`, `future`, `reference` for the Reference/Develop pages, `home`, else `simulator` — the Playground resolves to `simulator` by design) |
| `hero-fold` | on a page that declares a hero (`.huv-lead + figure`, `.huv-lead + p + figure`, `.huv-lead + .huv-actions + figure`, or a `.huv-physics figure`) the figure starts within 900 px at 1280 px / two screens at 390 px |
| `lazy-loading` | every `<img>` after the first figure image has `loading="lazy"` |
| `image-bytes` | visible image bytes ≤ 2.5 MB (`python-api`, `sources/index`, `gui` ≤ 4 MB) |
| `anim-autoplay`, `anim-count`, `anim-weight` | ≤ 1 autoplaying raster per page, ≤ 3 animated assets, APNG/GIF ≤ 1 MB, animated SVG ≤ 120 KB |
| `anim-still`, `anim-class`, `anim-still-swap` | every `-anim-` image carries `.huv-anim` and a resolvable `data-huv-still`, and shows its still under reduced motion and with the toggle on |
| `lightbox` | every figure image (a `#gh-*` variant inside `<figure>`) is wrapped by the lightbox (`a.glightbox`); `.huv-no-zoom` opts an image out (strips, raw `<picture>` embeds) |
| `effect-hidden` | no reveal effect leaves a visible figure at opacity < 0.05: on the first screen in normal mode, anywhere on the page under reduced-motion emulation, anywhere in print emulation (the site has no such effect; if one is added, it may never hide content) |
| `mermaid-pending`, `mathjax-pending` | a diagram / equation did not render within the settle window (offline?); a flowchart in a closed `<details>` is drawn only when that is opened, so the check opens each once |
| `console` | an uncaught exception or a failed request (the api.github.com release lookup is ignored) |

### `--github-preview`

Renders Markdown through markdown-it with GFM options (raw HTML passes through, as on github.com)
and checks, on the source and on the rendered HTML:

* **errors**: a *rule* paragraph (one containing "must", "never", "not modelled", "not the engine") that leaks `!!!`, `???`, `===`, `{ .` or `:material-`; any `???` line other than `success "Output"` on a docs page, and any `!!!`/`???` line in README/CONTRIBUTING; `=== "` tabs; a `details` whose text holds `|---`, `](` or `![`; `<details>` without `markdown="1"` (docs pages) or whose `</summary>` is not followed by a blank line; a `<picture>` without `<source>` / `<img alt>`; a python fence without its marker; an output-looking block within 10 lines of a fence that is not the next non-blank block (silently unchecked); a `???` output in the README.
* **warnings**: attr_list / icon shortcodes on a docs page (errors in the README); an `Output:` lead-in; a verify-example with no output block; `<img>` inside `<picture>` without `width`; Markdown emphasis inside `<figcaption>`.

The rendered HTML of every file is archived under `<out>/github-preview/` for a human look.

## `scripts/keyboard_walk.mjs`

```bash
node scripts/keyboard_walk.mjs --site http://127.0.0.1:8793/highuvlith                # thirteen pages at 1280 px
node scripts/keyboard_walk.mjs --site <url> --phone                                   # the same at 390 px: menu, search, drawer
node scripts/keyboard_walk.mjs --site <url> --out <dir> /playground/shot-noise/       # one page; also saves forced colours and more contrast
```

The checks behind [the accessibility statement](../../docs/reference/accessibility.md) that no rule engine makes,
with real key presses: the skip link comes first; each of the first 120 tab stops has a name and a visible focus mark
and is not covered; search, the phone menu and the figure viewer keep the focus and give it back; the scheme and motion
switches answer; an explorer's scenarios, read-outs, legend, sliders and data table work; nothing scrolls sideways at
640 and 320 px; nothing moves under reduced motion. It exits 1 on a problem. Animations end only when the browser draws
frames, so the script takes screenshots into `/dev/null` while it waits.

## `scripts/swap_check.mjs`

```bash
node scripts/swap_check.mjs --site http://127.0.0.1:8793/highuvlith                   # thirteen pages, ten seconds; --phone
node scripts/swap_check.mjs --site <url> --all                                        # every page, about two minutes
```

A reader loads one page; after that Material fetches the page behind a link and swaps it in (`navigation.instant`).
Every page is loaded in one window and reached by a link in another, and the two must show the same. After the swap the
title has been given to screen readers, the next Tab starts at the top or at the target of the link, a figure opens in
the viewer and an explorer's first slider moves. It exits 1 on a difference, and 2 if nothing was swapped: Material
compares every link with `sitemap.xml`, port included, so the server has to name itself there. `scripts/serve_site.py`
and `mkdocs serve` do; `python3 -m http.server` does not, and then every click loads a page.

## `scripts/docs_gates.sh`

Runs every documentation gate against one checkout (`scripts/docs_gates.sh <checkout> [--examples] [--qa] [--figures]
[--strict]`). Its header lists the gates, the flags and the environment variables that name the tools.
