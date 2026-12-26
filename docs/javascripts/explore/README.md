# Writing a browser explorer

The site's playground pages (`docs/playground/`) carry small interactive explorers: closed-form
teaching toys that run in the reader's browser, next to a static figure of the same model. This
folder holds one script per explorer. This guide is for someone adding or changing one who has not
read the kit's source. Both JavaScript blocks below run as written:
[`tests/readme.test.mjs`](../tests/readme.test.mjs) extracts the minimal explorer and its test from
this file and runs them, and checks that every kit function listed in the reference exists.

An explorer is a **teaching toy, not the Rust engine**: plain JavaScript formulas, no build step, no
npm, no dependencies. It must say so on its page, and it may claim no more than the *Documentation site* row of
the [capability matrix](../../capability-matrix.md) says of the explorers (🔶 teaching toys); there are no per-explorer rows.

## Files an explorer consists of

`<name>` is the explorer's short name (for example `window`, `talbot`, `tools`). The script's file name,
the `name` the module exports and the page's `data-huv-calc` attribute must be the same string.

| File | What it is |
|---|---|
| `docs/javascripts/explore/<name>.js` | The explorer: pure physics, the widget (`init`) and its registration. At most 36 KB (tested). |
| `docs/javascripts/tests/explore-<name>.test.mjs` | Its tests: physics pins and a mount on the DOM shim (recipe below). |
| `docs/figures/playground/make_<name>_figure.py` | The static fallback figure: a script that draws the explorer's opening state and registers it with `registry.register(registry.AssetSpec(…, pages=("playground/<slug>.md",)))`; listed in `docs/figures/check_figures.py`. Copy `make_window_figure.py`. |
| `docs/assets/images/playground/playground-<name>-light.svg`, `…-dark.svg` | The two SVGs that script writes (never edited by hand). |
| `docs/playground/<slug>.md` | The page: Status line, lead, the fallback figure immediately followed by the placeholder (below), "What to try", the model, references. It also needs a `nav` entry in `mkdocs.yml`. |

Shared files, which an explorer uses but does not edit (except one `PAGES` entry in the loader, below):

| File (`docs/javascripts/…`) | What it is |
|---|---|
| `explore-loader.js` | The only explorer script on every page (at most 5 KB). Loads everything else on pages that need it, from the placeholder's `data-huv-calc` name alone. A new explorer adds one entry to its `PAGES` table (and raises the count in `tests/explore-loader.test.mjs`); the table only sends `?calc=` links from other pages to the explorer's page. |
| `huv-physics.js` | Physics of the three core explorers (resolution, shot noise, aerial image). |
| `playground.js` | The kit (`window.HUVPlayground.kit`), registration and mounting, and the three core explorers. |
| `explore/kit-plots.js` | The heat map, extra plot layers (bands, polygons, scatter) and extra marker shapes. |
| `tests/harness.mjs`, `tests/dom.test.mjs` | The test harness and the DOM shim it runs on. |
| `tests/fixtures/kitdemo.js` | A fixture explorer that uses every kit part (heat map with contour, references and points, bands, polygons, scatter, toggle legend, groups, three data tables). Read it for patterns the minimal example does not show. |
| `docs/stylesheets/explore.css` | All explorer CSS. Explorers add no CSS of their own. |

## How the loader finds an explorer

`explore-loader.js` runs on every page view, including the page swaps of Material's instant
navigation:

1. If the page has no `[data-huv-calc]` placeholder that is not yet mounted, it loads nothing.
2. Otherwise it adds a "Loading the explorer…" line to each placeholder and loads, once per visit,
   `huv-physics.js`, `playground.js` and then, for each placeholder's name that is not one of the
   three core explorers (`rayleigh`, `shotnoise`, `aerial`), **`explore/<name>.js`**, from the
   directory of the loader's own `src`. Your script registers itself under `<name>` when it runs.
3. If a registered explorer on the page declares `meta.needs = ["plots"]`, it then loads
   `explore/kit-plots.js`.
4. It calls `HUVPlayground.mountAll()`, which mounts every placeholder whose explorer is registered
   (and whose needs are loaded), hides its fallback figure, adds the toolbar and calls your `init`. On
   the next page view, `mountAll()` first runs the cleanup of widgets whose placeholder has left the page.
5. If your script fails to load or registers nothing under that name, the placeholder gets
   `data-huv-load="failed"` and a visible message, and the fallback figure stays. If your `init` throws,
   the card shows "This explorer failed to start: …" and the figure is shown again.

Old deep links of the form `?calc=<name>` on a page without that placeholder are sent to the
explorer's own page; the name-to-page table is `PAGES` in `explore-loader.js`.

## 1. The explorer module: a complete minimal file

Copy this, rename `decay` to your explorer's name throughout, and replace the physics. It is a
complete, working explorer: physics, controls, readout tiles, a plot with its keyboard readout and data
table, a scenario, a deep link and cleanup.

```js
/* explore/decay.js — Exponential decay (a template). Teaching toy, not the Rust engine.
 * Exports: name, physics { profile(p) -> { x, y }, halfDepth(p) }, meta { title, scenarios }, init(root, link, kit).
 * Deep link: ?calc=decay&scenario=<id>&length=<nm>&depth=<nm>
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;          // node: tests import it
  else if (root.HUVPlayground) root.HUVPlayground.register(mod.name, mod.init, mod.meta); // site
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  /* Pure physics: plain objects in, plain objects out, no DOM. Tests pin these numbers. */
  var physics = {
    halfDepth: function (p) { return p.length * Math.LN2; },
    profile: function (p) {
      var x = [], y = [];
      for (var i = 0; i <= 200; i++) { x.push((p.depth * i) / 200); y.push(Math.exp(-x[i] / p.length)); }
      return { x: x, y: y };
    }
  };

  var meta = {
    title: "Exponential decay",
    scenarios: [
      { id: "short", label: "Short length", params: { length: 20 },
        note: "A short decay length empties the profile within the first tenth of the depth." }
    ]
  };

  function init(root, link, kit) {
    var box = kit.card(root, "Exponential decay (toy)");
    var update;
    var run = kit.updater(function () { update(); });          // one compute per animation frame
    var length = kit.rangeField({ label: "Decay length", unit: "nm", min: 5, max: 500, step: 1, value: 100, onInput: run.touch });
    var depth = kit.rangeField({ label: "Depth shown", unit: "nm", min: 50, max: 1000, step: 10, value: 400, onInput: run.touch });
    var out = kit.tiles([["half", "Half-intensity depth"], ["end", "Left at the bottom"]]);
    var speak = kit.announcer();
    var plot = kit.linePlot({
      root: root, label: "Intensity against depth", xLabel: "depth (nm)", panels: [{ yLabel: "relative intensity" }],
      readout: function (i) {
        var d = state.x[i];
        return { title: "depth " + kit.fixed(d, 0) + " nm", rows: [[1, false, kit.fixed(state.y[i], 3), "intensity"]] };
      }
    });
    var data = kit.dataTable("Intensity against depth", ["Depth (nm)", "Relative intensity"]);
    var state = null;

    kit.layout(box, {
      readouts: [out, speak],
      main: [plot, kit.hint("H" + kit.HINT.slice(1))],
      side: [kit.controls("Decay inputs", [length, depth])],
      after: [data]
    });

    run.write = kit.linkFields("decay", link, {
      fields: [["length", length, function () { return 100; }], ["depth", depth, function () { return 400; }]]
    });

    update = function () {
      var p = { length: length.get(), depth: depth.get() };
      state = physics.profile(p);
      var half = physics.halfDepth(p);
      out.set.half(kit.nm(half), "L · ln 2");
      out.set.end(kit.percent(state.y[200]), "at " + kit.nm(p.depth, 0));
      speak.say("Half intensity at " + kit.nm(half) + ".");
      plot.set({ x: state.x, xmin: 0, xmax: p.depth, panels: [{ min: 0, max: 1.05,
        series: [{ y: state.y, color: 1, label: "I/I₀" }], refs: [{ x: half, label: "half" }] }] });
      plot.label("Relative intensity falls from 1 to " + kit.percent(state.y[200]) + " over " + kit.nm(p.depth, 0) + "; half at " + kit.nm(half) + ".");
      data.rows(state.x.filter(function (v, i) { return i % 20 === 0; }).map(function (v, k) {
        return { cells: [kit.fixed(v, 0), kit.fixed(state.y[k * 20], 3)] };
      }));
    };
    update();
    return kit.watch([plot], update);   // redraws on resize and scheme change; the cleanup for page swaps
  }

  return { name: "decay", physics: physics, meta: meta, init: init };
});
```

The rules this file follows. `tests/kit.test.mjs` checks the first five for every script in this
folder ("explorer modules: header, Node export shape, scenarios, and a clean mount").

1. **Top-of-file comment.** The first `/* … */` block names the file, says "teaching toy, not the
   Rust engine", and has an `Exports:` line naming `name`, `physics` (with its functions), `meta` and
   `init`, plus the deep-link parameters.
2. **The wrapper**, exactly as above: `module.exports` in Node, else
   `HUVPlayground.register(name, init, meta)`. Do not touch `window` or `document` at load time, and do
   not read the kit at load time: it arrives as the third argument of `init`.
3. **Plain ES5-style script**: `var`, `function`, no modules, no arrow functions, no template literals,
   no build step. `Object.assign`, `Array.prototype.map` and the like are fine.
4. **Physics is pure**: functions of plain objects returning plain objects, arrays or numbers. No DOM,
   no kit. Tests require the module in Node and call `physics.*` directly.
5. **`init(root, link, kit)`** builds everything inside `root`, calls `update()` once, and returns the
   cleanup (`kit.watch(...)` returns one). It adds no listeners outside `root` except through
   `kit.watch` and keeps no timers running after cleanup.
6. **`meta`**: `title` (names the toolbar), optional `scenarios`, optional `needs: ["plots"]` (for the
   heat map and the extra plot layers), optional `toolbar: false` (avoid).

## 2. The page and the fallback figure

The placeholder comes right after the fallback figure. The figure must be **the element immediately
before** the placeholder (a blank line between them is fine; nothing else):

```html
<figure markdown="span">

![…alt…](../assets/images/playground/playground-decay-light.svg#gh-light-mode-only)
![…alt…](../assets/images/playground/playground-decay-dark.svg#gh-dark-mode-only)

<figcaption>…the opening state, and "teaching toy, not the engine"…</figcaption>
</figure>

<div class="huv-calc" data-huv-calc="decay">
<noscript>This explorer needs JavaScript. The figure above shows its opening state.</noscript>
</div>
```

Optional: `data-huv-title="…"` on the placeholder overrides the card title.

The figure is what readers without JavaScript, on github.com and in print see. When the explorer
mounts, the figure is hidden (`data-huv-fallback="hidden"`); printing shows it again (and hides the
controls), and so does a failure to start.

## 3. Deep links and scenarios

* **Format**: `?calc=<name>&<param>=<value>&…`. Reserved parameter names: `calc`, `scenario`, `preset`.
  Use short lowercase names (`dose`, `na`, `sigma`) and list them in the header comment.
* **Reading and writing**: `kit.linkFields(name, link, spec)` applies the link once at mount (only if
  `link.calc === name`) and returns the **writer**. Assign it to `run.write`; the updater calls it after
  each user edit, and it rewrites the address bar (debounced, `history.replaceState`) with only the
  values that differ from their defaults. Booleans are written `1`/`0`.
* `spec = { preset: { field, apply(id) }?, fields: [[param, field, defaultFn, parseFn?]], after()? }`.
  `parseFn` defaults to `parseFloat`; **select fields need one** (`function (v) { return v; }`, or a
  whitelist), checkboxes use `kit.flag`. A `defaultFn` that returns `undefined` means "always write".
  `after()` runs after the link was applied (for example to mark a preset as custom).
* **Scenarios** (`meta.scenarios`, two to five of them; more crowd the phone toolbar):
  `{ id, label, note, params }`. `id` matches `[a-z0-9-]+`, `label` is a short button text, `note` is
  one or two sentences on what to notice and why, and `params` are deep-link parameters (strings or
  numbers). Choosing one restarts the widget from its opening state with those parameters, marks the
  button `aria-current="true"`, shows "<label>: <note>" in a visible, polite status line, and writes
  `?calc=<name>&scenario=<id>`. The first edit afterwards releases the button and writes explicit
  values. In `?calc=<name>&scenario=<id>&x=…` the explicit parameters win.
* **A scenario note is prose with numbers**: every number in it must be pinned by a test (see the
  scenario tests at the end of `tests/playground.test.mjs`, which read each quoted value back from the
  widget). Qualitative notes are safest. If the page's "What to try" describes the same experiment,
  keep the names and numbers consistent.
* **Reset** restarts the widget with no link and clears the address bar if the query was this widget's.
  **Copy link** copies the current state as a link (or `?calc=<name>&scenario=<id>` right after a
  scenario), announces "Link copied", and without a clipboard shows the link selected in a text field.
  For both to be exact, every user-settable control must be in `linkFields`.

## 4. Kit reference

`kit` is the third argument of `init` (and `HUVPlayground.kit`). Field objects (`rangeField` and the
others) can be passed directly wherever a node is expected (`controls`, `group`, `layout`, `el`
children).

### 4.1 Card, layout and controls

| Function | Purpose |
|---|---|
| `card(root, title) -> box` | The card (`fieldset.huv-calc__fieldset`) with its visible title; the toolbar goes under the title. Call it first. On a restart (Reset, scenarios) it returns the same, emptied card. |
| `layout(box, { readouts, main, side, after })` | `readouts` (tiles, message, announcer) and `after` (tables, data tables) span the card; `main` (legends, plots, hints) and `side` (the controls form) sit side by side when the widget is at least 52em wide, and stack in that order otherwise, so readouts and plot come first in reading and focus order. Each entry is an array of nodes or kit objects. |
| `controls(label, children) -> form` | The controls form, with an accessible name; submitting is prevented. |
| `group(label, fields) -> fieldset` | A titled group (`fieldset.huv-group`). **Group the controls once there are more than six** (Optics, Mask, Process …). |
| `rangeField({ label, unit?, min, max, step, value, onInput, hint?, output? })` | Slider plus number box (or a read-only `<output>` with `output: true`). Returns `{ node, input, get(), set(v), setLimits(min, max, step?), setHint(text) }`. The slider speaks "value unit" (`aria-valuetext`); an out-of-range number is marked invalid with a visible, polite message ("Enter a number from … to …") and is clamped when the box is left. `set()` clamps and never fires `onInput`. |
| `selectField({ label, options: [[value, text]], value, onChange(value), hint? })` | Returns `{ node, input, get(), set(v) }`. |
| `checkField({ label, value, onChange })` | Returns `{ node, input, get(), set(v) }`. |
| `hint(text) -> p` | Quiet helper text. `kit.HINT` is the standard plot hint ("hover or touch the plot to read values; with the keyboard, Tab to the plot and use the arrow keys (Escape hides the readout)."); capitalise it with `"H" + kit.HINT.slice(1)`. |
| `el(tag, props, children) -> element` | DOM helper: `props.text` and `props.className` set text and class; other props become attributes (`true` gives an empty attribute, `null` or `false` none). |

Setting the `hidden` attribute on a field's `node` (or on a group, plot or tile) hides it.

### 4.2 Readouts and tables

| Function | Purpose |
|---|---|
| `tiles([[key, label], …]) -> { node, set: { key(text, note?) } }` | The headline readout tiles. Format numbers before passing them. |
| `message() -> { node, show(text or null) }` | A warning line (`role="status"`), hidden when empty. Say what is wrong in words. |
| `announcer() -> { node, say(text) }` | A polite live region; `say` is debounced (700 ms), so call it once per update with one summary sentence. |
| `table(caption, headers) -> { node, table, caption(text), headers(list), rows([{ cells, current? }]) }` | A visible table; the first cell of each row is a row header; with more than four columns the rows become cards on phones (every cell labelled by its header). |
| `dataTable(caption, headers, summary?)` | The same table in a collapsed `<details>` ("Show the data as a table"). **Every plot needs one**; with several plots give each a `summary` ("Show the map as a table"). |
| `legend([[color, label, style?], …]) -> ul` | A decorative key (hidden from assistive technology: the plot's accessible name and its table carry the content). `style`: `dashed`, `dotted`, `mask`, or a marker name (`dot` or `circle`, `square`, `triangle`, `triangle-down`, `diamond`, `plus`, `hexagon`, `star`). |

### 4.3 Line plot

`kit.linePlot(opts)` returns `{ node, canvas, probe, set(data), redraw(), label(text), shown(key) }`.
There is one x axis; `panels` are stacked, each with its own y axis (never two scales on one panel).

`opts`:

| Option | Meaning |
|---|---|
| `root` | Your `root` (for colours and fonts). Required. |
| `label` | The initial accessible name. After every `set()`, call `plot.label(text)` with a sentence that states what the plot shows now, with its key values. |
| `xLabel`, `logX` | The x-axis label (drawn) and log scale. |
| `panels: [{ yLabel, logY, yTicks }]` | One entry per stacked panel. `yTicks: [[value, "text"], …]` draws exactly those ticks (gridline and label; the left margin fits the widest label) instead of the automatic ones, for example the process stages of a cross-section; `yTicks: []` draws none. |
| `height` | CSS height of the canvas (default `17rem`). |
| `readout(i) -> { title, rows: [[color, dashed, valueText, name, key?]] }` | What the crosshair at sample `i` of `data.x` reads, in the tooltip and as the readout input's `aria-valuetext`. Rows whose `key` is toggled off are dropped. |
| `readoutPoint(point, group)` | The same for scatter points. |
| `announce(i) -> text` | Optional plain-text override of the readout text for screen readers. |
| `probeLabel` | Name of the readout input (default "Read values along <xLabel>"). |
| `legend: [{ key, label, color, style?, hidden? }]` | A **toggle legend** of real buttons (`aria-pressed`) inside the plot; it hides every series, band, polygon or scatter group with that `key`. |
| `extras(ctx, geom, pal, data)` | Escape hatch for extra marks; `geom = { sx, sy[panel], top[], bottom[], left, right, plotW, width, pad, k }`. |
| `xExtra`, `padRight` | Extra pixels under the x axis (for example for a mask strip) and extra right padding. |

**Display options are read at every draw.** `xLabel`, `logX` and each `opts.panels[i]`'s `yLabel`,
`logY` and `yTicks` may be changed on the objects you passed, for example to switch the y quantity or
rename the rows of a cross-section; the change shows at the next `set()` or `redraw()`. A
`yLabel` given in `data.panels[i]` of a `set()` call overrides the option for that draw. Fixed at
creation: `root`, `height`, `xExtra`, `probeLabel` (so if `xLabel` changes meaning, pass a neutral
`probeLabel`) and `legend`. `tests/kit.test.mjs` pins this ("display options are live").

`data` for `set()`:

```text
{ x: [...],                      shared x samples (omit for a scatter-only plot: "point mode")
  xmin, xmax,                    the axis range
  marks: [x, ...],               dashed vertical markers across all panels (for example the current value)
  panels: [{ min, max, yLabel?,  y range of this panel; yLabel overrides the option for this draw
    series:   [{ y: [...], color, dashed, dash: [7, 5], width, alpha, key, label }]   label = direct label at the curve end
    points:   [{ x, y, color, ring, marker }]                     decorative dots (no hit testing)
    refs:     [{ x | y, label, color, dashed }]                   labelled reference lines
    bands:    [{ lower: [...], upper: [...], color, alpha, key }] filled between two curves (needs kit-plots)
    polygons: [{ points: [[x, y], ...], color, alpha, stroke, dashed, key, label }]   (needs kit-plots)
    scatter:  [{ key, label, color, marker, labels, points: [{ x, y, label }] }]      (needs kit-plots)
  }] }
```

Non-finite values leave a gap; on a log axis values at or below zero are skipped. Linear tick labels
take their decimals from the tick step. Labels of vertical references that would overlap move down a
row. Markers are `circle`, `square`, `triangle` and `diamond`, and with kit-plots also `triangle-down`,
`plus`, `hexagon` and `star` (`kit.MARKERS` lists them once kit-plots is loaded; an unknown name draws
a circle): distinguish categories by shape, not only by colour. In point mode the pointer picks the
nearest point within about 24 px in 2-D, and the readout input walks the visible points sorted by x.

### 4.4 Links, scheduling, colours and formatting

| Function | Purpose |
|---|---|
| `updater(fn) -> { schedule(), touch(), write }` | `touch()` marks the state as edited and schedules `fn` for the next animation frame (repeated calls coalesce); after `fn` runs, `write()` updates the address bar (assign `run.write = linkFields(...)`). `schedule()` recomputes without writing. |
| `scheduler(fn) -> fn` | An animation-frame-coalesced wrapper (what `updater` uses). |
| `linkFields(name, link, spec) -> writer` | Section 3. |
| `watch(plots, update) -> cleanup` | Re-runs `update` when a plot is resized and redraws on colour-scheme and forced-colours changes; the returned function disconnects all of it. Return it from `init`. |
| `seriesColor(root, slot) -> "#rrggbb"` | The current scheme's series colour for slot 1–8. Prefer passing the **slot number** itself as `color` in plots, legends and readout rows: it is resolved when drawing (canvas) or as `var(--huv-series-N)` (CSS), so a scheme change recolours everything. |
| `palette(root)` | `{ ink, muted, faint, grid, axis, surface, fs, k, font, forced }` for custom drawing (`fs` is the canvas font size in px, `k = fs / 11`). |
| `fixed(v, d)`, `sig(v, d)`, `sci(v, d)`, `percent(v)`, `nm(v, d?)`, `minus(text)` | Number formatting (`—` for non-finite values; `sci` writes × 10ⁿ; `percent(0.0123)` gives "1.2 %"; `nm(12.27)` gives "12.3 nm"; `minus` turns the first hyphen into a minus sign). |
| `ticks(lo, hi, n)`, `logTicks(lo, hi)` | Axis tick helpers. |
| `siteRoot()` | The site root URL (`…/highuvlith/`, taken from the loader's own `src`; empty if absent), for fetching data: `kit.siteRoot() + "assets/data/…"`. |
| `flag(v)` | Parses `"1"`, `"true"` or `true` as true (the checkbox deep-link parser). |
| `presetById(id)`, `presetOptions(presets)`, `presetDefault(preset, pick)` | Helpers for the core wavelength presets (`HUVPhysics.PRESETS`); reuse them only if your explorer uses those presets. |

`kit.parts`, `kit.layers` and `kit.shapes` are internals of `kit-plots.js`; explorers do not use them.

## 5. Heat map and the extra plot layers

`kit.heatmap`, the `bands`, `polygons` and `scatter` entries of a line plot, and the extra marker
shapes live in `explore/kit-plots.js`. Declare `needs: ["plots"]` in `meta`; the loader then fetches it
before mounting (and the test harness attaches it). Without it `kit.heatmap` is `undefined`, and a line
plot given bands, polygons or scatter throws an error naming `meta.needs`, so the widget shows "failed
to start" rather than silently drawing less.

`kit.heatmap(opts)` returns `{ node, canvas, probes: [x, y], set(data), redraw(), label(text), table(dataTable, o) }`.

* `opts`: `root`, `label`, `xLabel`, `yLabel`, `zLabel` (the colour-bar label), `height` (default
  `20rem`), `format(z)` (colour-bar ticks and the default readout), `readout(ix, iy) -> { title, rows }`.
* `data`: `{ nx, ny, z, xmin, xmax, ymin, ymax, zmin?, zmax?, contour?, refs?, bands?, points? }`. `z`
  is row-major, `z[iy * nx + ix]`, with `iy = 0` at `ymin` (drawn at the bottom); cell centres sit at
  `xmin + (ix + 0.5)(xmax − xmin)/nx`. `zmin` and `zmax` default to the finite range; non-finite cells are
  transparent. Axes are linear.
* `contour`: one iso-line (marching squares), also marked on the colour bar.
* `refs: [{ y } or { x }, label?, dashed? (default true), color?]`: labelled reference lines.
  `bands: [{ ymin, ymax } or { xmin, xmax }, label?, color?]`: hatched, outlined strips (for example a
  scanned range). `points: [{ x, y, label? }]`: ringed markers (for example the current setting).
  Anything outside the axes is skipped. Describe them in `heat.label(…)` too.
* **Marks are drawn for the colour scale, not for the page**: contour, references, bands, points and
  the crosshair are a white core in a near-black outline, and labels sit on opaque dark chips that move
  apart instead of overlapping. They look the same in both colour schemes (system colours under forced
  colours); against every part of the scale one of the two strokes holds 3:1. A `color` given for a
  reference or band replaces the white core and may lose that contrast at one end of the scale.
* The colour scale is viridis (perceptually uniform, safe for colour-vision deficiencies, legible in
  both schemes); `require("explore/kit-plots.js").VIRIDIS` lists its nine stops.
* Keyboard: two visually hidden range inputs ("Read values along <xLabel>" and "… <yLabel>") move the
  crosshair; pointer and touch work too; Escape hides the readout.
* `table(dt, { cols: 6, rows: 8, x(v), y(v), z(v), corner })` fills a `dataTable` with a sampled grid
  (top row = largest y): the heat map's data-table alternative.
* **Keep the grid at about 160 × 120 cells or less.** The pixels go through one `ImageData` per
  `set()`, scaled with `drawImage`, so a slider drag stays smooth on a phone; compute at that resolution,
  not at canvas resolution.

## 6. CSS classes (all in `docs/stylesheets/explore.css`)

| Class | Element |
|---|---|
| `.huv-calc` | The placeholder and card: one accent rule in the section colour, hairlines, the series variables `--huv-series-1` … `--huv-series-8`, and a size container (`huv-calc`). |
| `.huv-calc__fieldset`, `.huv-calc__title` | The card and its title. |
| `.huv-toolbar`, `.huv-toolbar__scenarios`, `.huv-toolbar__label`, `.huv-toolbar__actions`, `.huv-toolbar__status`, `.huv-toolbar__url`, `.huv-btn`, `.huv-btn--scenario` | The toolbar (built by the kit). |
| `.huv-scenario-note` | The scenario note. |
| `.huv-calc__body`, `.huv-calc__main`, `.huv-calc__side` | The two-column or stacked layout (container query at 52em). |
| `.huv-calc__controls`, `.huv-group`, `.huv-group__title`, `.huv-field`, `.huv-field__row`, `.huv-field__hint`, `.huv-field__error`, `.huv-field__output`, `.huv-check` | Controls. |
| `.huv-tiles` (`.huv-tile__label`, `.huv-tile__value`, `.huv-tile__note`) | Readout tiles. |
| `.huv-calc__message` | The warning line. |
| `.huv-plot`, `.huv-plot--heat`, `.huv-plot__probe`, `.huv-tooltip` (`.huv-tooltip__x`, `.huv-tooltip__row`) | Plots. |
| `.huv-legend`, `.huv-legend--toggle`, `.huv-legend__toggle`, `.huv-legend__key` (with `--dashed`, `--dotted`, `--mask`, `--dot`, `--circle`, `--square`, `--triangle`, `--triangle-down`, `--diamond`, `--plus`, `--hexagon`, `--star`) | Legends. |
| `.huv-calc__row` | A flex row for a plot and a companion figure (the aerial image's pupil). |
| `.huv-calc__table`, `.huv-calc__tablewrap`, `.huv-calc__data`, `.huv-stack` | Tables. |
| `.huv-calc__loading` | The loader's placeholder line. |
| `.huv-sr-only` | Visually hidden text (defined in `extra.css`). |

Colours: only the site tokens (`--huv-*`, `--md-*`), the eight series slots and the heat-map scale.
In the light scheme the explorers use darker series slots 3–5 (`#0c9e93`, `#a58c07`, `#d56a93`) than
the static figures (`#1baf7a`, `#eda100`, `#e87ba4` in `docs/figures/tokens.py`), so that every series
line reaches 3:1 against the page; pass slot numbers, never hex values, and you get the right ones.

## 7. Accessibility checklist (WCAG 2.2 AA)

The kit does most of this if you use its parts; the items in **bold** are yours.

1. Every control has a visible label and a programmatic name: use the kit's fields, never a bare input.
2. Sliders speak their unit (the `unit` option); errors are described in words (the kit does both).
3. **More than six controls: group them with `group()`.**
4. **Every plot has an accurate, current accessible name**: call `plot.label(sentence)` in every update,
   with the key numbers in it.
5. Plots are read by keyboard through the kit's readout input (arrow keys, Shift+arrow, Home, End,
   Page Up, Page Down; Escape hides the readout). **Your `readout()` text must make sense read aloud**
   ("depth 120 nm: intensity 0.301"), with units.
6. **Every plot has a data table** (`dataTable`); the module contract test counts them.
7. **One `announcer.say()` per update**, with one summary sentence; never announce on every frame.
8. **Series are distinguishable without colour**: use `dashed` or `dash`, direct `label`s at curve ends,
   marker shapes for scatter groups, or a toggle legend. Under forced colours the kit draws in the system
   text colour with automatic dash patterns.
9. Warnings go through `message().show(text)`, in words, never by colour alone.
10. Targets are at least 24 px (44 px on touch screens); custom buttons use `.huv-btn`.
11. The widget works at 320 px width and at 200 % zoom without sideways scrolling: **no fixed pixel widths**
    in your markup; wide tables go through `table()` or `dataTable()`, which stack on phones.
12. Focus order follows the visual order: build with `layout()`, do not reorder with CSS.
13. Canvas text uses `palette().font`, which scales with the root font size: **no fixed `11px`** in your
    own drawing.
14. **Add no motion**; if you must, respect `prefers-reduced-motion` and the site's motion toggle.

## 8. Performance rules

* All computation happens in `update`, scheduled through `kit.updater` (at most once per animation
  frame); input handlers only call `run.touch`.
* Line plots: about 800 samples per series at most (the aerial-image explorer uses
  `min(801, max(241, canvas width))`). Heat maps: about 160 × 120 cells. Data tables: a sampled subset
  (about 25 rows).
* `readout()` runs on every pointer move: precompute in `update` and keep the arrays in a closure
  variable (`state` in the minimal example).
* Create no observers, intervals or global listeners yourself; `kit.watch` covers resize, colour-scheme
  and forced-colours changes and is disconnected on cleanup.
* Keep your script within 36 KB (tested). If the physics is long, keep the interface lean.

## 9. Tests

Create `docs/javascripts/tests/explore-<name>.test.mjs` and run
`node --test docs/javascripts/tests/*.test.mjs`. For the minimal explorer:

```js
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mountExplorer, input, click, key, field, tiles, js } from "./harness.mjs";

const require = createRequire(import.meta.url);
const { physics } = require(js("explore/decay.js"));

test("physics pins (numbers the page and the figure script quote)", () => {
  assert.equal(physics.halfDepth({ length: 100 }).toFixed(4), "69.3147");
  assert.equal(physics.profile({ length: 100, depth: 400 }).y[200].toFixed(5), "0.01832");
});

test("mounts, reads out, links", () => {
  const env = mountExplorer("explore/decay.js", { search: "?calc=decay&length=50" });
  assert.equal(env.root.getAttribute("data-huv-mounted"), "true");
  assert.equal(env.figure.hidden, true);                                   // fallback hidden on mount
  assert.equal(tiles(env.root)["Half-intensity depth"], "34.7 nm");        // deep link applied
  input(env, field(env.root, "Decay length"), "100");                      // set + dispatch "input" + flush frames
  assert.equal(tiles(env.root)["Half-intensity depth"], "69.3 nm");
  assert.equal(env.win.history.entries.at(-1), "/highuvlith/playground/?calc=decay"); // defaults are not written
  const probe = env.root.querySelector(".huv-plot__probe");                 // the plot's keyboard readout
  input(env, probe, "0");
  assert.equal(probe.getAttribute("aria-valuetext"), "depth 0 nm: intensity 1.000");
  click(env, env.root.querySelector(".huv-btn--scenario"));               // first scenario
  assert.equal(tiles(env.root)["Half-intensity depth"], "13.9 nm");
  assert.match(env.root.querySelector(".huv-scenario-note").textContent, /^Short length: /);
});
```

What the harness (`tests/harness.mjs`) does and gives you:

* `mountExplorer(file, { search, width, pathname, figure })` builds a shim window with `HUVPhysics`,
  requires a fresh `playground.js`, requires your module, attaches `kit-plots.js` **only if**
  `meta.needs` contains `"plots"` (exactly like the loader), appends a fallback `<figure>` and the
  placeholder, installs and registers, then flushes frames. It returns
  `{ win, doc, body, PG, kit, mod, root, figure }`.
* `input(env, el, value)` sets `el.value`, dispatches `input` and flushes; `change(env, el, value)` does
  the same with `change` (for a checkbox pass `true` or `false`); `click(env, el)`;
  `key(env, el, "ArrowRight", { shiftKey: true })`. Each one flushes frames.
* `field(root, "Label start")` finds the slider (or select, or checkbox) whose visible label starts with
  that text: prefer it to index-based `querySelectorAll(...)[n]`, which breaks when the layout changes.
  `tiles(root)` maps tile labels to their displayed values.
* **Frames and timers**: the shim queues both `requestAnimationFrame` and `setTimeout` callbacks;
  `env.win.flushFrames()` runs them until the queue is empty, so one flush also runs the debounced
  address-bar writer and the announcer. The harness helpers flush for you.
* The shim canvas records calls: `canvas.getContext("2d").calls` is a list like
  `["fillText", "label", x, y]`; the canvas is 480 × 272 (heat maps 480 × 320). Pointer events:
  `canvas.dispatchEvent(new env.win.Event("pointermove", { clientX, clientY }))` (the canvas starts at
  0, 0). `env.win.history.entries` lists every `replaceState` URL.
* `env.win.resize(el)` fires ResizeObservers; `env.win.resizeObserverCount()` counts live ones.
* The shim reflects only common attributes as properties: read `max`, `min` and `aria-*` with
  `getAttribute`.

`tests/kit.test.mjs` also checks every script in this folder automatically: the header convention,
`name` equal to the file name, `init`, `physics` and `meta.title` present, the scenario shape, a clean
mount, an accessible name on every plot canvas, at least one data table per plot, and the 36 KB budget.

## 10. Honesty rules for explorers

The site's rules are in [CONTRIBUTING.md](../../../CONTRIBUTING.md); for explorers they come down to:

* The card title, the page's Status line, its lead and the fallback figure's caption say "teaching toy,
  not the Rust engine" in some form, and the grade is copied from what the capability matrix's *Documentation site*
  row says of the explorers (🔶 teaching toys), never re-derived.
* Every number that is a fixed claim (in a scenario note, a tile note, a hint, a message, the page or the
  figure caption) is reproduced by something that runs: a JS test pin or the figure script's checks.
  Live readouts are computed, so they are fine.
* Illustrative values (presets, example tools) are not presented as specific products unless the page
  cites a source for them.

## 11. Gotchas

* `rangeField.set(v)` clamps to the current limits and does not fire `onInput`: when one control's
  limits depend on another, call `setLimits` before `set`.
* `linkFields` applies fields in array order: list a field before the ones whose limits it sets.
* Keep no DOM references across a restart: Reset and scenarios call your `init` again on an emptied card
  (the title, toolbar and scenario note persist, and `card()` returns the same box). Everything should
  live inside `init`'s closure.
* With instant navigation pages swap under running scripts: never cache `document.querySelector` results
  at load time.
* The toolbar is named from `meta.title`; without it, it falls back to the explorer's name.
* An explorer with more than one plot gives each `dataTable` its own `summary`.
* If the kit lacks something you need, extend the kit (in `playground.js` or `kit-plots.js`, with a test
  and a line in this guide) rather than copying kit code into an explorer. `playground.js` is close to
  its size ceiling: new plot features belong in `kit-plots.js`.
