---
description: "Accessibility statement for the highuvlith documentation site: the WCAG 2.2 AA target, what was tested and how, keyboard use, the known limitations and how to report a problem."
---

# Accessibility

**Status:** ✅ Implemented — the documentation site aims for WCAG 2.2 level AA, and an automated axe-core gate checks it in CI; the limitations below are known, and this page claims nothing that was not tested · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">This site aims for WCAG 2.2 level AA. Every page was scanned with axe-core in both colour schemes at desktop and phone widths, and the checks a tool cannot make were done by hand in headless Chrome. No screen reader has been tested yet. Use this page to find out what works, what does not, and how to report a problem.</p>

## What the site aims for

- **Standard:** the [Web Content Accessibility Guidelines (WCAG) 2.2](https://www.w3.org/TR/WCAG22/), levels A and AA.
- **Scope:** the pages at `sonoransun.github.io/highuvlith`. The same Markdown is also read on github.com, where GitHub's own interface applies.
- **Not claimed:** formal conformance. The site has known gaps, listed under [Known limitations](#known-limitations), and parts of it have never been tested with assistive technology.

## How it was tested

The last full review was in December 2026.

**Automated.** [axe-core](https://github.com/dequelabs/axe-core) 4.14.1 (vendored in the repository, MPL-2.0) ran the WCAG 2.0, 2.1 and 2.2 A and AA rules, plus axe's best-practice rules. It checked every page in the sitemap in four modes: dark and light at 1280 px, and dark and light at 390 px. The same scan is a gate: `scripts/qa_site.mjs --a11y` runs on a sample of pages in every pull request. A critical or serious finding fails the build; moderate and minor findings are reported. The gate's allow-list holds two upstream patterns: the unnamed sidebar and code-block navs, described under [Known limitations](#known-limitations), and sidebar links half covered by Material's sticky section heading.

**Manual, with headless Chrome through the DevTools protocol.** Each check below was run on a home page, a narrative chapter, a source page, a process page, the capability matrix, a reference page and the not-found page; the explorer keys were checked on five explorers (see [The Playground explorers](#the-playground-explorers)):

- Keyboard order and visible focus through the first 120 tab stops; the skip link; the search dialog; the figure viewer (lightbox); the colour-scheme and motion toggles.
- Reflow at 320 and 640 CSS px (the widths that 400 % and 200 % zoom produce on a 1280 px window); the WCAG 1.4.12 text-spacing override at 320 px.
- Reduced motion, forced colours and increased contrast, each emulated as a media feature.
- The accessibility tree: landmarks, headings, table roles in the phone card layout, and the names of controls.
- Abbreviation tooltips by keyboard and by touch, link text, the page language and page titles.

**Not tested:** real screen readers (NVDA, JAWS, VoiceOver, TalkBack); Windows High Contrast itself (forced colours were emulated); real browser zoom; Firefox and Safari; real touch devices (touch was emulated).

## Using the site with a keyboard

<!-- huv-table: stack -->

| Key | Where | What it does |
|---|---|---|
| `Tab` (first press) | any page | shows the "Skip to content" link; `Enter` jumps to the page heading |
| `/`, `s` or `f` | any page | opens search (unless [switched off](#single-key-shortcuts)) |
| `↓` `↑`, then `Enter` | search | move through the results and open one |
| `Esc` | search | closes search; the next `Tab` starts again at the top of the page |
| `n` or `.`, `p` or `,` | any page | next page, previous page (unless switched off) |
| `Enter`, `Space` or an arrow key | colour-scheme toggle | switches between dark and light; focus stays on the toggle |
| `Enter` or `Space` | "Pause animations" | pauses every animation on the page and shows its still |
| `Enter` | a figure | opens it in the viewer, with focus on Close |
| `Tab`, `←` `→`, `Esc` | figure viewer | move between Close and Next, change figure, close (focus returns to the figure) |
| `←` `→`, `Home`, `End` | Python / CLI / TOML / GUI tabs | switch the example's front end |
| `Tab`, then arrow keys | a wide equation, table, code block or diagram | each wide block is a tab stop, so the arrow keys scroll it sideways |

### Single-key shortcuts

The keys `/`, `s`, `f`, `n`, `.`, `p` and `,` act on their own, without Ctrl or Alt. That can get in the way of speech input or of a stray key press, so the site has a switch that turns them off. It sits on this page, on the site only (github.com shows no button). It is on by default; the site remembers the choice on every page. When it is off, those keys do nothing anywhere outside a text field. Typing in the search box and in number fields, and the arrow keys, `Tab`, `Enter`, `Esc` and `Space`, work as before. This "turn off" option is how the site meets WCAG 2.1.4 (character key shortcuts); each of those behaviours was checked in headless Chrome.

<!-- huv-shortcuts -->

### The Playground explorers

Every explorer is built from the same kit. These keys were checked with real key presses on five explorers, covering each kind of plot:
- [resolution](../playground/resolution.md), [shot noise](../playground/shot-noise.md) and [aerial image](../playground/aerial-image.md), line plots;
- [Talbot carpet](../playground/talbot-carpet.md), a heat map with a line plot under it;
- the [tool data](../history/tool-data.md) explorer, a scatter plot with a sortable table.

<!-- huv-table: stack -->

| Key | Where | What it does |
|---|---|---|
| `Tab` | an explorer | moves through the scenario buttons, Reset, Copy link, the plot, then each control (a slider with its number field, a select, a check box) and the "Show … as a table" summaries |
| `Enter` or `Space` | a scenario, Reset, Copy link | applies the scenario, restores the defaults, or copies a link to the current settings |
| `←` `→` (with `Shift` for larger steps), `Home`, `End`, `Page Up`, `Page Down` | a line plot | moves the read-out along the axis; the values at that point are announced and shown in a tooltip |
| arrow keys, `Home`, `End` | a heat map | the heat map has two read-outs, "along x" and "along z"; each moves its own crosshair and announces the position and the intensity there |
| `←` `→`, `Home`, `End` | the tool-data scatter plot | steps through the tools in year order and announces each one (model, maker, year, wavelength, NA, resolution) |
| `Esc` | any plot | hides the tooltip; focus stays on the plot |
| `Enter` or `Space` | a legend button (for example "at the plane", "g-line 436 nm") | shows or hides that series; the button reports whether it is pressed |
| `Enter` or `Space` | a column header in the tool-data table | sorts the table by that column; pressing again reverses the order |
| arrow keys, or typing a number | a slider, or its number field | changes the value; the plot, the readouts and the page address follow |
| `Enter` | "Show … as a table" | opens the plot's data as a table |

## Motion

Animated figures play at most three times and then stop on a designed still. A "Pause animations" button next to each animated figure, and another in the footer, shows the still versions everywhere on the site; the site remembers the choice. If your system asks for reduced motion, the stills are shown and the scroll-in effect on hero figures is turned off. Switching between dark and light crossfades for 0.18 s; with reduced motion, or with animations paused, the switch is instant.

## Colour and contrast

The site opens in the dark scheme, and the toggle in the header switches to light; the site remembers the choice. In both schemes, axe found no text below 4.5:1 against its background; it cannot measure text drawn over images or gradients. The grey outlines of the link pills, the readiness rungs and the "Show all" button are at least 3:1 (`docs/figures/tokens.py --contrast` prints the ratios). Links in running text are underlined, so colour is never the only cue. When forced colours are on (Windows High Contrast), controls keep their edges, and figures keep the background they were drawn on. If your system asks for more contrast, muted text, outlines and underlines become stronger.

## Known limitations

- **Not followed: the colour scheme your system prefers.** The site always opens in dark. This was a design decision: the light and dark versions of every figure follow the site's toggle, not the system setting.
- **Abbreviation expansions show on hover or tap only.** A keyboard cannot reach them. The [glossary](glossary.md) lists the terms on one page.
- **Figures are images of charts.** The alt text and caption of each figure say what it shows and give its key numbers. The underlying data is in a table on some pages, but not on all of them.
- **Static figures in the light scheme** use three series colours below 3:1 against white: green 2.82:1, amber 2.17:1 and pink 2.69:1 (the explorers use darker versions of these three).
- **Equations** are typeset by MathJax, which adds hidden MathML for assistive technology. How a screen reader speaks them has not been tested. On a phone, wide equations scroll sideways.
- **The figure viewer is a third-party component** (GLightbox). The site gives it a name, moves focus into it, copies each figure's alt text onto it and returns focus when it closes. The figure's caption does not appear inside the viewer.
- **Theme defects that have not been fixed:** the sidebar navigation landmarks, and the button bar of each code block, have missing or repeated names; closing search with `Esc` sends focus back to the top of the page. (Long breadcrumbs no longer get cut off on phones: below 720 px wide, a breadcrumb of four or more items drops "Home", which stays in the menu and the tabs.)
- **Text spacing at 320 px:** with the WCAG 1.4.12 spacing override, one inline equation on the [volumetric exposure](../processes/volumetric-exposure.md) page makes that page scroll sideways.
- **The Playground explorers** draw their plots on a canvas. Each plot has a keyboard read-out and a data table, but how a screen reader announces them has not been tested. In the light scheme every plot colour is at least 3.20:1 against the plot's white background (checked on the shot-noise explorer, whose legend uses all eight). Two of them, orange and amber, are hard to tell apart with red–green colour-vision deficiency (a simulation, not a test with readers); the legend names each series, and the data tables and named read-outs carry the same information.

## Report a problem

Open an issue on [GitHub](https://github.com/sonoransun/highuvlith/issues). Include the page address, your browser and any assistive technology you use, what you did, and what happened. Accessibility reports are treated as bugs.
