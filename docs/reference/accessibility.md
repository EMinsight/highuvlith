---
description: "Accessibility statement for the highuvlith documentation site: the WCAG 2.2 AA target, what was tested and how, keyboard use, the known limitations and how to report a problem."
---

# Accessibility

**Status:** ✅ Implemented — the documentation site aims for WCAG 2.2 level AA, and an automated axe-core gate checks it in CI; the limitations below are known, and this page claims nothing that was not tested · [matrix](../capability-matrix.md#frontends-and-infrastructure)

<p class="huv-lead">This site aims for WCAG 2.2 level AA. Every page was scanned with axe-core in both colour schemes at desktop and phone widths, and what a scanner cannot judge was checked with real key presses in headless Chrome. No screen reader has been tried yet. Use this page to find out what works, what does not, and how to report a problem.</p>

## What the site aims for

- **Standard:** the [Web Content Accessibility Guidelines (WCAG) 2.2](https://www.w3.org/TR/WCAG22/), levels A and AA.
- **Scope:** the pages at `sonoransun.github.io/highuvlith`. The same Markdown is also read on github.com, where GitHub's own interface applies.
- **Not claimed:** formal conformance. The site has known gaps, listed under [Known limitations](#known-limitations), and parts of it have never been tried with assistive technology.

## How it was tested

The last full review was in December 2026. Its two main parts are scripts in the repository, so anyone can repeat them.

**A scan of every page.** [axe-core](https://github.com/dequelabs/axe-core) 4.14.1 ran the WCAG 2.0, 2.1 and 2.2 A and AA rules and its own best-practice rules on every page in the sitemap, in dark and light, at 1280 px and at 390 px (`scripts/qa_site.mjs --a11y`). A sample of pages is scanned again for every pull request: a critical or serious finding fails the build, and a lesser one is reported. One pattern is let through, a sidebar link that Material's fixed section heading happens to cover halfway.

**A walk with the keyboard.** `scripts/keyboard_walk.mjs` presses real keys on thirteen pages, at 1280 px and at 390 px: the home page, a history chapter, a source, a process, the capability matrix, a long reference page, the not-found page, the Playground and five of its explorers. It checks that

- the skip link comes first, and each of the first 120 tab stops has a name and a visible focus mark and is not covered by anything;
- search, the menu on a small window and the figure viewer open, keep the focus while they are open, close with `Esc` and give the focus back;
- the switches for colour scheme and motion answer the keys, and so do an explorer's scenarios, read-outs, legend, sliders and data table;
- nothing scrolls sideways at 640 and 320 px, the widths that 200 % and 400 % zoom produce on a 1280 px window;
- nothing moves when the system asks for reduced motion.

**Pages reached by a link.** After the first page of a visit, a link swaps the new page in without loading it. A browser announces only a loaded page, so the site does the rest itself: the new title goes to screen readers, and the next `Tab` starts at the skip link, or at the place in the page that the link names. `scripts/swap_check.mjs` compares pages reached this way with the same pages loaded: thirteen by default, every page with `--all` (each night at desktop width).

**Other browsers.** Every page was loaded in Firefox: no script failed, every formula and flowchart was drawn, and nothing scrolled sideways. The keyboard was tried there on five pages. In WebKit, the engine of Safari, only the look of six pages was compared.

**By eye.** Forced colours and increased contrast, emulated in Chrome, and the text-spacing override of WCAG 1.4.12 at 320 px.

**Not tested:** screen readers (NVDA, JAWS, VoiceOver, TalkBack), the keyboard in Safari, Windows High Contrast itself, the zoom of a real browser, and real touch devices.

## Using the site with a keyboard

<!-- huv-table: stack -->

| Key | Where | What it does |
|---|---|---|
| `Tab`, the first press | any page | shows the "Skip to content" link; `Enter` jumps to the page heading |
| `/`, `s` or `f` | any page | opens search (unless [switched off](#single-key-shortcuts)) |
| `↓` `↑`, then `Enter` | search | move through the results and open one |
| `Esc` | search, or the menu on a small window | closes it and puts the focus back where it was |
| `Enter` or `Space` | the menu and search buttons of a small window | open the menu or search |
| `Esc` | the note that a link or an abbreviation shows | hides it |
| `n` or `.`, `p` or `,` | any page | next page, previous page (unless switched off) |
| `←` `→` | Dark, Light, Auto in the header | choose the colour scheme |
| `←` `→`, `Home`, `End` | the Python, CLI, TOML and GUI tabs of the [simulator page](../simulator/index.md#the-canonical-run) | switch the front end of the example |
| `Enter` or `Space` | "Pause animations" | shows the still of every animation, on every page, until it is pressed again |
| `Enter` | a figure | opens it in the viewer |
| `←` `→`, `Tab`, `Esc` | the figure viewer | change figure, move between its buttons, close it |
| `Tab`, then `←` `→` | a wide equation, table, code block or flowchart | scroll it sideways |

### Single-key shortcuts

The keys `/`, `s`, `f`, `n`, `.`, `p` and `,` act on their own, without Ctrl or Alt. That can get in the way of speech input or of a stray key press, so the switch below turns them off (on the site only: github.com shows no button). They are on by default, and the site remembers your choice on every page. Typing in the search box and in number fields, and the arrow keys, `Tab`, `Enter`, `Esc` and `Space`, work as before. This switch is how the site meets WCAG 2.1.4 (character key shortcuts).

<!-- huv-shortcuts -->

### The Playground explorers

All explorers are built from the same parts, so these keys work in every one of them. They were tried on five that cover each kind of plot: line plots ([resolution](../playground/resolution.md), [shot noise](../playground/shot-noise.md), [aerial image](../playground/aerial-image.md)), a heat map ([Talbot carpet](../playground/talbot-carpet.md)) and a scatter plot with a sortable table ([tool data](../history/tool-data.md)).

<!-- huv-table: stack -->

| Key | Where | What it does |
|---|---|---|
| `Tab` | an explorer | moves through the scenarios, Reset, Copy link, the plots, then each control and the data tables |
| `Enter` or `Space` | a scenario, Reset, Copy link | applies the scenario, restores the defaults, or copies a link to the current settings |
| `←` `→` (with `Shift` for larger steps), `Home`, `End`, `Page Up`, `Page Down` | a line plot | moves the read-out along the axis; the values there are announced and shown beside the pointer |
| arrow keys, `Home`, `End` | a heat map | it has two read-outs, "along x" and "along z"; each moves its own crosshair and announces the position and the intensity there |
| `←` `→`, `Home`, `End` | the scatter plot of the tool data | steps through the tools by year and announces each one (model, maker, year, wavelength, NA, resolution) |
| `Esc` | any plot | hides the read-out; the focus stays on the plot |
| `Enter` or `Space` | a legend button, for example "Aerial image" | shows or hides that series; the button reports whether it is pressed |
| `Enter` or `Space` | a column head of the tool-data table | sorts the table by that column; a second press reverses the order |
| arrow keys, or typing a number | a slider, or the number field beside it | changes the value; the plot, the results and the page address follow |
| `Enter` | "Show … as a table" | opens the plot's data as a table |

## Motion

An animated figure plays at most three times and then stops on a still that was drawn for the purpose. "Pause animations", beside each animated figure and at the foot of a page that has one, shows the stills everywhere, and the site remembers it. If your system asks for reduced motion, you get the stills from the start. Changing the colour scheme fades for 0.18 s; with reduced motion, or with the animations paused, it is instant.

## Colour and contrast

The site opens in its dark scheme. The switch in the header offers Dark, Light and Auto, and the site remembers the choice; Auto follows your system, also when the system changes while a page is open. Every figure exists in both schemes and changes with the page.

- **Text:** axe-core found none below 4.5:1 in either scheme. It cannot measure text drawn inside figures; the inks used there are the page's own.
- **Controls:** the outlines of buttons, fields and switches reach 3:1 (`docs/figures/tokens.py --contrast` prints every pair).
- **Links** in running text are underlined, so colour is never their only mark.
- **Lines in charts:** all eight series colours reach 3:1 on white and 4.5:1 on the dark card. Neighbouring colours, and any two of the first five, stay apart in a simulation of three kinds of colour blindness; a test computes both. Each line is also named beside it or in a key.
- **More contrast:** if your system asks for it, secondary text, outlines and underlines become stronger. With forced colours (Windows High Contrast) the controls keep their edges, the current page keeps its mark, and figures keep the background they were drawn on.

## Known limitations

- **No screen reader has been tried.** Landmarks, headings, names and roles were read from the browser's accessibility tree, which says what a screen reader is given but not how it sounds. That applies above all to the equations, which MathJax accompanies with hidden MathML, and to the explorers, which draw on a canvas and offer a keyboard read-out and a data table beside it.
- **Abbreviations explain themselves on hover or tap only.** The keyboard cannot reach them. The [glossary](glossary.md) lists the terms on one page.
- **Figures are pictures of charts.** The alternative text and the caption say what a figure shows and give its key numbers. The data behind it is in a table on some pages, not on all.
- **Phones:** the labels of a wide figure become too small to read on a narrow screen. Tapping the figure opens it at reading size, to be moved with a finger. Wide equations, code and flowcharts scroll sideways inside their own frame. In an explorer two or three key values stay at the top of the screen while you move a control; the plots are above, off the screen.
- **A later colour can look like an earlier one** to a colour-blind reader: only neighbours and the first five are kept apart. No figure relies on them alone, but the shot-noise explorer does draw all eight in one chart; its table gives the values of every line.
- **The figure viewer comes from a third party** (GLightbox). The site gives it a name, keeps the focus inside, copies each figure's alternative text into it and returns the focus afterwards. It does not repeat the caption.

## Report a problem

Open an issue on [GitHub](https://github.com/sonoransun/highuvlith/issues). Include the page address, your browser and any assistive technology you use, what you did, and what happened. Accessibility reports are treated as bugs.
