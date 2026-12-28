/* playground.js — the explorer kit and the core widgets rayleigh, shotnoise, aerial. Guide: explore/README.md.
 * Loaded on demand by explore-loader.js after huv-physics.js; node: require() it, then install(win) on the shim.
 * Exports: install(win), mountAll() (idempotent: mounts new [data-huv-calc] placeholders and sets data-huv-mounted;
 *   cleans up widgets whose root left the page), register(name, init(root, link, kit), meta { title, needs,
 *   scenarios: [{ id, label, note, params }] }), WIDGETS, META, kit, parseLink(search) -> {calc, params},
 *   formatLink(calc, params), fallbackFor(root) (the <figure> before a placeholder: hidden on mount as
 *   data-huv-fallback="hidden", shown for print or if the widget fails), ticks, niceStep, logTicks, SERIES.
 * kit: el rangeField selectField checkField group tiles message table dataTable controls card layout hint legend
 *   linePlot announcer scheduler updater linkFields presetDefault presetById presetOptions seriesColor palette
 *   watch flag fixed sig sci percent nm minus ticks logTicks (+ heatmap from explore/kit-plots.js).
 * Deep links ?calc=<name>&scenario=<id>&<param>=…: applied on mount, rewritten (non-default values) after input.
 *   rayleigh: preset lambda na n k1 k2 · shotnoise: preset lambda dose shape size fabs target · aerial: preset
 *   lambda n na sigma sigmain pitch cd z t coh (+ k1 read-only: pitch = 2·k1·λ/NA, duty cycle kept).
 */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else { root.HUVPlayground = api; api.install(root); }
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var P = null; // window.HUVPhysics (bound by install)
  var W = null; // window
  var D = null; // document

  /* ---- formatting: thousands with a comma, a true minus, × 10ⁿ instead of a row of zeros, "—" for no number */

  var SUPERSCRIPT = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³",
    "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

  function fixed(v, digits) {
    if (!isFinite(v)) return "—";
    return minus(v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }));
  }

  function sig(v, digits) {
    if (!isFinite(v)) return "—";
    if (Math.abs(v) >= Math.pow(10, digits)) return fixed(v, 0);
    if (v && Math.abs(v) < 1e-4) return sci(v, digits);
    return minus(v.toLocaleString("en-US", { maximumSignificantDigits: digits }));
  }

  function sci(v, digits) {
    if (!isFinite(v) || v === 0) return sig(v, digits);
    var parts = v.toExponential(digits - 1).split("e");
    var exponent = String(parseInt(parts[1], 10)).replace(/[-0-9]/g, function (c) { return SUPERSCRIPT[c]; });
    return minus(parts[0]) + " × 10" + exponent;
  }

  function percent(v) {
    if (!isFinite(v)) return "—";
    return sig(v * 100, 2) + " %";
  }

  function nm(v, digits) {
    return (digits === undefined ? sig(v, 3) : fixed(v, digits)) + " nm";
  }

  function minus(text) { return String(text).replace(/^-(?=[0.]+$)/, "").replace("-", "−"); } // no minus before a zero
  /* "−1, 0, +1"; of more than five orders the first and the last */
  function orderList(orders) {
    var t = orders.map(function (m) { return (m > 0 ? "+" : "") + minus(m); });
    return t.length > 5 ? t[0] + " to " + t[t.length - 1] : t.join(", ");
  }

  /* ---- DOM helpers */

  var uid = 0;

  /* Replaces a node's text; the letters after "_" become a subscript: "z_T". */
  function write(node, text) {
    node.textContent = "";
    return add(node, text);
  }
  /* Lines do not break between a value and its unit, beside a sign, in a short bracket, a range or a quotient:
     "40 nm", "z = 5", "7.6 × 10⁻¹¹", "(1 + σ)", "29–35", "p/λ", "period-p". A run too long for a narrow tile may break at its signs. */
  function tie(text) {
    return String(text).replace(/([\d¹²³⁰-⁹]) (?=(?:[nµmk]?[mWsJV]|[kM]?(?:Hz|eV)|%|°|mJ|wph|z_T)(?![a-z]))/g, "$1\u00a0")
      .replace(/(\([^\s()]{1,8}) ([+−·]) (?=[^\s()]{1,8}\))/g, "$1\u00a0$2\u00a0").replace(/ ([=≈≤≥<>/±]) (?=\S)/g, "\u00a0$1\u00a0").replace(/(\d) × (?=\d)/g, "$1\u00a0×\u00a0")
      .replace(/[^ ]{25,}/g, function (run) { return run.replace(/\u00a0([=≈≤≥<>/±×])\u00a0/g, " $1 "); })
      .replace(/(?:\d–|[/|]|[A-Z]-)(?=[^ ])|-(?=[a-z]\b)/g, "$&\u2060"); // a line may end at "|", even before a no-break space
  }
  function add(node, text) {
    tie(text).split(/_([A-Za-z]+)/).forEach(function (part, i) {
      if (part) node.appendChild(i % 2 ? el("sub", null, [part]) : D.createTextNode(part));
    });
    return node;
  }

  function el(tag, props, children) {
    var node = D.createElement(tag);
    if (props) {
      Object.keys(props).forEach(function (key) {
        var value = props[key];
        if (value === null || value === undefined || value === false) return;
        if (key === "text") write(node, value);
        else if (key === "className") node.className = value;
        else node.setAttribute(key, value === true ? "" : String(value));
      });
    }
    (children || []).forEach(function (child) {
      if (child === null || child === undefined) return;
      if (typeof child === "string") add(node, child);
      else node.appendChild(child.node && !child.nodeType ? child.node : child);
    });
    return node;
  }

  function list(nodes) { return Array.prototype.slice.call(nodes || []); }
  function clampTo(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

  function decimals(step) {
    var s = String(step);
    return s.indexOf(".") < 0 ? 0 : s.length - s.indexOf(".") - 1;
  }

  /* Label and number (or <output>) on one line, the slider under them. The unit is spoken with the label and shown
     after the number; bad numbers are described, then clamped. */
  function rangeField(opts) {
    var id = "huv-field-" + ++uid;
    var hintId = opts.hint ? id + "-hint" : null;
    var errId = id + "-err";
    var min = opts.min;
    var max = opts.max;
    var step = opts.step;
    var unit = opts.unit ? " " + opts.unit : "";
    var label = el("label", { for: opts.output ? id + "-range" : id, id: id + "-label", text: opts.label },
      [unit ? el("span", { className: "huv-sr-only", text: " (" + opts.unit + ")" }) : null]);
    var range = el("input", {
      type: "range", id: id + "-range", min: min, max: max, step: step, value: opts.value,
      "aria-labelledby": id + "-label", "aria-describedby": hintId
    });
    var number = opts.output ? el("output", { for: id + "-range", className: "huv-field__output" }) : el("input", {
      type: "number", id: id, min: min, max: max, step: "any", value: opts.value,
      inputmode: "decimal", "aria-describedby": hintId
    });
    var hint = opts.hint ? el("span", { className: "huv-field__hint", id: hintId, text: opts.hint }) : null;
    var error = el("span", { className: "huv-field__error", id: errId, "aria-live": "polite" });
    var node = el("div", { className: "huv-field" }, [label, el("span", { className: "huv-field__value" },
      [number, unit ? el("span", { className: "huv-field__unit", "aria-hidden": "true", text: opts.unit }) : null]), range, hint, error]);
    var value = Number(opts.value);

    function clamp(v) { return clampTo(v, min, max); }
    function text(v) { return String(Number(Number(v).toFixed(decimals(step) + 2))); } // what a number field takes
    function said(v) { return minus(Number(text(v)).toLocaleString("en-US", { maximumFractionDigits: 6 })); }
    function valid() {
      number.removeAttribute("aria-invalid");
      if (!opts.output) number.setAttribute("aria-describedby", hintId || "");
      if (!hintId && !opts.output) number.removeAttribute("aria-describedby");
      error.textContent = "";
    }
    /* Speak the value, and fill the track from zero (or the end nearest to it) to the thumb (extra.css draws it). */
    function speak() {
      range.setAttribute("aria-valuetext", said(value) + unit.replace("_", " "));
      var zero = clampTo(0, min, max);
      [["--huv-from", Math.min(zero, value)], ["--huv-fill", Math.max(zero, value)]].forEach(function (p) {
        range.style.setProperty(p[0], +(100 * (p[1] - min) / (max - min || 1)).toFixed(2) + "%");
      });
    }

    function show(v) {
      value = v;
      range.value = String(v);
      if (opts.output) number.textContent = said(v); else number.value = text(v);
      valid();
      speak();
    }
    show(value);

    range.addEventListener("input", function () {
      value = Number(range.value);
      if (opts.output) number.textContent = said(value); else number.value = range.value;
      valid();
      speak();
      opts.onInput();
    });
    number.addEventListener("input", function () {
      var v = parseFloat(number.value);
      if (isFinite(v) && v >= min && v <= max) {
        value = v;
        range.value = String(v);
        valid();
        speak();
        opts.onInput();
      } else {
        number.setAttribute("aria-invalid", "true");
        number.setAttribute("aria-describedby", (hintId ? hintId + " " : "") + errId);
        write(error, "Enter a number from " + said(min) + " to " + said(max) + unit + ".");
      }
    });
    number.addEventListener("change", function () {
      var v = parseFloat(number.value);
      show(clamp(isFinite(v) ? v : value));
      opts.onInput();
    });

    return {
      node: node,
      input: range,
      get: function () { return value; },
      set: function (v) { show(clamp(v)); },
      setLimits: function (newMin, newMax, newStep) {
        if (newStep === undefined) newStep = step;
        if (newMin === min && newMax === max && newStep === step) return;
        min = newMin;
        max = newMax;
        step = newStep;
        range.min = String(min);
        range.max = String(max);
        if (!opts.output) { number.min = String(min); number.max = String(max); }
        range.step = String(step);
        show(clamp(value));
      },
      setHint: function (t) { if (hint) write(hint, t); }
    };
  }

  function selectField(opts) {
    var id = "huv-field-" + ++uid;
    var hint = opts.hint ? el("span", { className: "huv-field__hint", id: id + "-hint", text: opts.hint }) : null;
    var select = el("select", { id: id, "aria-describedby": hint ? id + "-hint" : null }, opts.options.map(function (o) {
      return el("option", { value: o[0], text: o[1] });
    }));
    select.value = opts.value;
    select.addEventListener("change", function () { opts.onChange(select.value); });
    return {
      node: el("div", { className: "huv-field" }, [el("label", { for: id, text: opts.label }), select, hint]),
      input: select,
      get: function () { return select.value; },
      set: function (v) { if (opts.options.some(function (o) { return o[0] === v; })) select.value = v; }
    };
  }

  function checkField(opts) {
    var id = "huv-field-" + ++uid;
    var input = el("input", { type: "checkbox", id: id, checked: opts.value ? true : null });
    input.checked = !!opts.value;
    input.addEventListener("change", opts.onChange);
    return {
      node: el("div", { className: "huv-check" }, [input, el("label", { for: id, text: opts.label })]),
      input: input,
      get: function () { return input.checked; },
      set: function (v) { input.checked = !!v; }
    };
  }

  /* A titled group of fields: <fieldset class="huv-group"><legend>. Use it once a widget has more than six controls.
     The title is set in capitals, which would turn k₁ into another symbol: words with a subscript keep their case. */
  function group(label, fields) {
    return el("fieldset", { className: "huv-group" }, [el("legend", { className: "huv-group__title" }, label.split(/(\S+[₀-₉])/).map(function (t, i) {
      return i % 2 ? el("span", { className: "huv-symbol", text: t }) : t;
    }))].concat(fields));
  }

  /* "24.7 %", "≥ 669 nm", "2.4 × 10⁻⁴ %", "50.0 nm (p/2)": one number, then what follows it. Ranges and lists stay whole. */
  var NUMBER_UNIT = /^(\D{0,3}[\d.,]+(?: × 10[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)?)( [^\d→(]+(?:\(.*\))?)$/;

  /* A spec's third entry, a short name, puts the value into the strip too: layout() keeps it in sight above the controls of
     a narrow panel, where tiles and plots are off the screen while a control moves. */
  function tiles(specs) {
    var node = el("ul", { className: "huv-tiles" });
    var strip = el("p", { className: "huv-live", "aria-hidden": "true" });
    var setters = {};
    specs.forEach(function (spec) {
      var value = el("span", { className: "huv-tile__value", text: "—" });
      var note = el("span", { className: "huv-tile__note" });
      var twin = el("b", { text: "—" });
      if (spec[2]) strip.appendChild(el("span", null, [spec[2], twin]));
      node.appendChild(el("li", null, [el("span", { className: "huv-tile__label", text: spec[1] }), value, note]));
      setters[spec[0]] = function (text, noteText) {
        var m = NUMBER_UNIT.exec(text);
        value.textContent = m ? m[1] : text;
        // More than ten full-width characters: a narrow panel sets them smaller, on one line
        value.className = "huv-tile__value" + ((m ? m[1] : text).replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹⁻₀₁₂₃₄]/g, "").length > 10 ? " huv-tile__value--long" : "");
        if (m) value.appendChild(el("span", { className: "huv-tile__unit", text: m[2] }));
        write(note, noteText || "");
        twin.textContent = text.replace(/^.* (?=→ )| \(.*\)$| masks?$/g, ""); // "→ 0.372", "50.0 nm", "SAQP, 2"
      };
    });
    return { node: node, set: setters, strip: strip };
  }

  function message() {
    var line = el("p", { className: "huv-calc__message", role: "status", hidden: true });
    return {
      node: el("div", { className: "huv-calc__room" }, [line]),
      show: function (text) {
        write(line, text || "");
        line.hidden = !text;
      }
    };
  }

  /* More than four columns cannot fit a phone column: those tables take the kit's .huv-stack
     (one card per row below 45em, each td labelled by its header) instead of a sideways scroll. */
  function table(caption, headers) {
    var captionNode = el("caption", { className: "huv-sr-only", text: caption });
    var head = el("thead");
    var body = el("tbody");
    var node = el("table", { className: "huv-calc__table" }, [captionNode, head, body]);
    function setHeaders(h) {
      headers = h;
      head.textContent = "";
      head.appendChild(el("tr", null, h.map(function (t) { return el("th", { scope: "col", text: t }); })));
      node.className = "huv-calc__table" + (h.length > 4 ? " huv-stack" : "");
    }
    setHeaders(headers);
    return {
      node: el("div", { className: "huv-calc__tablewrap" }, [node]),
      table: node,
      caption: function (text) { captionNode.textContent = text; },
      headers: setHeaders,
      rows: function (rows) {
        body.textContent = "";
        rows.forEach(function (row) {
          var tr = el("tr", { "aria-current": row.current ? "true" : null });
          row.cells.forEach(function (cell, i) {
            // On paper a cell of several words may wrap, a number and its unit may not.
            var words = / .* /.test(cell) && !/^\S+ × 10\S+( \S+)?$/.test(cell) ? "huv-calc__words" : null;
            tr.appendChild(el(i === 0 ? "th" : "td", i === 0 ? { scope: "row", text: cell } : { "data-label": headers[i], className: words, text: cell }));
          });
          body.appendChild(tr);
        });
      }
    };
  }

  /* Every plot's data-table alternative (collapsed); `summary` when a widget has several plots. */
  function dataTable(caption, headers, summary) {
    var t = table(caption, headers);
    t.node = el("details", { className: "huv-calc__data" }, [el("summary", { text: summary || "Show the data as a table" }), t.node]);
    return t;
  }

  function controls(label, children) {
    var form = el("form", { className: "huv-calc__controls", "aria-label": label }, children);
    form.addEventListener("submit", function (event) { event.preventDefault(); });
    return form;
  }

  var building = null; // the mount whose init() is running (card() places its toolbar)

  function card(root, title) {
    var m = building && building.root === root ? building : null;
    if (m && m.box) return m.box;
    var fieldset = el("fieldset", { className: "huv-calc__fieldset" }, [
      el("legend", { className: "huv-calc__title", text: root.getAttribute("data-huv-title") || title })
    ]);
    root.appendChild(fieldset);
    if (m) {
      m.box = fieldset;
      if (m.bar) { fieldset.appendChild(m.bar.node); fieldset.appendChild(m.bar.note); }
    }
    return fieldset;
  }

  /* parts = { readouts, main, side, after }. In a wide panel main and side stand side by side and the shorter one
     stays in view while the page scrolls past the longer one (explore.css), so a slider keeps its plot. */
  function layout(box, parts) {
    function add(n) { if (n) box.appendChild(n.node && !n.nodeType ? n.node : n); }
    var strips = [];
    (parts.readouts || []).forEach(function (r) { add(r); if (r.strip && r.strip.firstChild) strips.push(r.strip); });
    var body = el("div", { className: "huv-calc__body" }, [el("div", { className: "huv-calc__main" }, parts.main || []), el("div", { className: "huv-calc__side" }, strips.concat(parts.side || []))]);
    add(body);
    (parts.after || []).forEach(add);
    /* While a slider is held the warning line keeps its room, so the plots stand still; one that comes up lies over them. */
    var room = body.querySelector(".huv-calc__room");
    ["pointerdown", "pointerup", "pointercancel", "change"].forEach(function (type, i) {
      if (room) body.addEventListener(type, function (e) { if (i || e.target.type === "range") room.style.height = i ? "" : room.offsetHeight + "px"; });
    });
  }

  /* The site root URL ("…/highuvlith/"), for files under assets/, from this file's own address while it runs: after a swap
     of pages the relative src of a script tag reads as if the script lay beside the new page. */
  function rootAbove(script) { return script && script.src ? script.src.replace(/javascripts\/(playground|explore-loader)\.js.*$/, "") : ""; }
  var ROOT = typeof document === "undefined" ? "" : rootAbove(document.currentScript);
  function siteRoot() { return ROOT || rootAbove(D.querySelector('script[src*="explore-loader.js"]')); }

  var HINT = "Point at or touch a plot to read values, or Tab to it and use the arrow keys; Escape hides the readout.";
  /* Of a hint, the sentence about pointer and keys (HINT) is left out on paper. */
  function hint(text) {
    var around = text.split(HINT);
    return el("p", { className: "huv-field__hint" }, around.length < 2 ? [text] : [around[0], el("span", { className: "huv-calc__howto", text: HINT }), around[1]]);
  }

  /* Polite live region: one summary once the inputs settle, not every tile per step. */
  function announcer() {
    var node = el("p", { className: "huv-sr-only", "aria-live": "polite" });
    var timer = null;
    return {
      node: node,
      say: function (text) {
        W.clearTimeout(timer);
        timer = W.setTimeout(function () { node.textContent = text; }, 700);
      }
    };
  }

  function scheduler(fn) {
    var pending = false;
    return function () {
      if (pending) return;
      pending = true;
      W.requestAnimationFrame(function () {
        pending = false;
        fn();
      });
    };
  }

  /* A colour may be a series slot 1–8 (var() in CSS, resolved when drawing). */
  function cssColor(c) { return typeof c === "number" ? "var(--huv-series-" + c + ")" : c; }

  /* Forced colours leave one ink, so a solid curve takes the dash of its slot there and its key shows the same one
     (--huv-key-dash, explore.css); none of them is a dash that an explorer sets itself. */
  var DASHES = [null, [14, 5], [14, 5, 2, 5], [14, 5, 2, 5, 2, 5], [4, 4], [6, 4, 2, 4], [14, 5, 6, 5], [1, 6]];

  function key(item) {
    var own = !!item[2] && typeof item[2] === "object"; // the curve's own dash pattern
    var dash = own ? item[2] : item[2] ? null : DASHES[item[0] - 1];
    var x = 0, ink = own ? "var(--huv-key-color) " : "CanvasText ";
    // The plots draw round caps: a dash is 2 px longer than its number, a gap as much shorter.
    var stripes = dash && dash.map(function (d, i) { return (i % 2 ? "transparent " : ink) + x + "px " + (x += i % 2 ? d - 2 : d + 2) + "px"; }).join(", ");
    return el("span", {
      className: "huv-legend__key" + (item[2] ? " huv-legend__key--" + (own ? "pattern" : item[2]) : ""),
      style: item[0] ? "--huv-key-color: " + cssColor(item[0]) + (dash ? "; --huv-key-dash: repeating-linear-gradient(90deg, " + stripes + ")" : "") : null
    });
  }

  /* items: [[color, label, style]]: decorative key (aria-hidden). */
  function legend(items) {
    return el("ul", { className: "huv-legend", "aria-hidden": "true" }, items.map(function (item) {
      return el("li", null, [key(item), el("span", { text: item[1] })]);
    }));
  }

  function presetById(id) {
    for (var i = 0; i < P.PRESETS.length; i++) if (P.PRESETS[i].id === id) return P.PRESETS[i];
    return null;
  }

  function presetOptions(presets) {
    return presets.map(function (p) { return [p.id, p.label + (p.illustrative ? " *" : "")]; })
      .concat([["custom", "Custom values"]]);
  }

  /* ---- colours */

  /* tokens.SERIES slots 1–8 (docs/figures/tokens.py; never cycled); --huv-series-N on .huv-calc overrides. */
  var SERIES = {
    light: ["#2a78d6", "#eb6834", "#116c63", "#864900", "#c6669f", "#008300", "#4a3aa7", "#e34948"],
    dark: ["#4690ea", "#e5642e", "#3accab", "#d8c740", "#d272a6", "#2e952e", "#9a8ff0", "#ec6f6f"]
  };

  function css(node, name, fallback) {
    var v = W.getComputedStyle(node).getPropertyValue(name).trim();
    return v || fallback;
  }

  function seriesColor(node, slot) {
    return css(node, "--huv-series-" + slot, SERIES[D.body.getAttribute("data-md-color-scheme") === "slate" ? "dark" : "light"][slot - 1]);
  }

  function forced() { return !!(W.matchMedia && W.matchMedia("(forced-colors: active)").matches); }

  /* The site's roles (extra.css) as canvas colours, text at the size of the page's labels (0.62rem, at least 11 px);
     forced colours: system ink, dashed series. */
  function palette(node) {
    var family = css(D.body, "--huv-sans", "");
    var root = parseFloat(W.getComputedStyle(D.documentElement).fontSize) || 20;
    var fs = Math.max(11, Math.round(root * 0.62 * 10) / 10);
    var pal = {
      ink: css(node, "--huv-ink", "#2b2a27"),
      muted: css(node, "--huv-ink-3", "#686660"),
      faint: css(node, "--huv-line", "#8b897f"),
      axis: css(node, "--huv-line", "#8b897f"),
      grid: css(node, "--huv-border", "#e1e0d9"),
      surface: css(node, "--huv-surface", "#fff"),
      accent: css(node, "--huv-accent", "#b87400"),
      fs: fs,
      k: fs / 11,
      font: fs + "px " + (family ? family + ", " : "") + "system-ui, sans-serif",
      forced: forced()
    };
    if (pal.forced) {
      var cs = W.getComputedStyle(node);
      pal.ink = pal.muted = pal.axis = pal.accent = cs.color || "CanvasText";
      pal.faint = pal.ink;
      pal.grid = pal.ink.replace(/^rgb\((.*)\)$/, "rgba($1, 0.35)"); // the grid, and the open parts of a mask strip, stay behind the data
      pal.surface = cs.backgroundColor && cs.backgroundColor !== "rgba(0, 0, 0, 0)" ? cs.backgroundColor : "Canvas";
    }
    return pal;
  }

  /* ---- axes */

  function niceStep(span, target) {
    var raw = span / Math.max(1, target);
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / mag;
    return (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
  }

  function ticks(lo, hi, target) {
    var step = niceStep(hi - lo, target);
    var out = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return { values: out, step: step };
  }

  function logTicks(lo, hi) {
    var major = [];
    var minor = [];
    for (var e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      var d = Math.pow(10, e);
      if (d >= lo * (1 - 1e-9) && d <= hi * (1 + 1e-9)) major.push(d);
      [2, 5].forEach(function (k) { if (k * d >= lo && k * d <= hi) minor.push(k * d); });
    }
    return { major: major, minor: minor };
  }

  function tickLabel(v, step) {
    if (step !== undefined) return fixed(v, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)));
    return v >= 1 ? fixed(v, 0) : String(+v.toPrecision(2));
  }

  function decade(v, up) { return Math.pow(10, (up ? Math.ceil : Math.floor)(Math.log10(v))); }

  function line(ctx, x0, y0, x1, y1, color, alpha) {
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha || 1;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  /* Markers: circle (default), square, triangle, diamond; kit-plots.js adds more (kit.shapes). */
  var BASIC = { triangle: [0, -1.15, 1, 0.75, -1, 0.75], diamond: [0, -1.2, 1.1, 0, 0, 1.2, -1.1, 0] };
  function marker(ctx, shape, x, y, r, color, surface) {
    var q = (kit.shapes || BASIC)[shape];
    ctx.beginPath();
    if (shape === "square") ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
    else if (q) {
      for (var i = 0; i < q.length; i += 2) ctx[i ? "lineTo" : "moveTo"](x + q[i] * r, y + q[i + 1] * r);
      ctx.closePath();
    } else ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.strokeStyle = surface;
    ctx.lineWidth = 1.5;
    ctx.fill();
    ctx.stroke();
  }

  function sizeCanvas(canvas, fallbackH) {
    var ratio = W.devicePixelRatio || 1;
    var width = canvas.clientWidth || 480;
    var height = canvas.clientHeight || fallbackH;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx: ctx, width: width, height: height };
  }

  /* ---- plot readout: a hidden range input (aria-valuetext; Shift+arrow, Escape) */
  function probe(label, onMove, onExit) {
    var input = el("input", { type: "range", className: "huv-plot__probe huv-sr-only", min: 0, max: 100, step: 1, value: 50, "aria-label": label });
    var count = 101;
    input.addEventListener("input", function () { onMove(Number(input.value)); });
    input.addEventListener("focus", function () { onMove(Number(input.value)); });
    input.addEventListener("blur", onExit);
    input.addEventListener("keydown", function (event) {
      if (event.key === "Escape") { onExit(); return; }
      var d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
      if (!d || !event.shiftKey) return;
      event.preventDefault();
      input.value = String(clampTo(Number(input.value) + d * Math.max(1, Math.round(count / 20)), 0, count - 1));
      onMove(Number(input.value));
    });
    return {
      node: input,
      count: function (n) {
        n = Math.max(1, n);
        if (n !== count) { input.value = String(Math.round((Number(input.value) * (n - 1)) / Math.max(1, count - 1))); count = n; input.setAttribute("max", String(n - 1)); }
      },
      at: function (pos) { input.value = String(clampTo(Math.round(pos), 0, count - 1)); },
      pos: function () { return Number(input.value); },
      size: function () { return count; },
      text: function (t) { input.setAttribute("aria-valuetext", t); }
    };
  }

  /* The same as spoken text: "z_T" is read as "z T". */
  function readoutText(out) {
    return (out.title + ": " + out.rows.map(function (r) { return r[3] + " " + r[2]; }).join(", ")).replace(/_/g, " ");
  }

  function fillTooltip(tooltip, out) {
    tooltip.textContent = "";
    tooltip.appendChild(el("div", { className: "huv-tooltip__x", text: out.title }));
    out.rows.forEach(function (row) {
      tooltip.appendChild(el("div", { className: "huv-tooltip__row" }, [
        el("span", { className: "huv-legend__key" + (row[1] ? " huv-legend__key--dashed" : ""), style: row[0] ? "--huv-key-color: " + cssColor(row[0]) : null }),
        el("strong", { text: row[2] }),
        el("span", { text: row[3] })
      ]));
    });
    tooltip.hidden = false;
  }

  function placeTooltip(tooltip, x, y, width) {
    var tipWidth = tooltip.offsetWidth || 150;
    var left = x + 12;
    if (left + tipWidth > width) left = x - tipWidth - 12;
    tooltip.style.left = Math.max(0, left) + "px";
    tooltip.style.top = y + "px";
  }

  /* Legend whose items are real toggle buttons (aria-pressed); onToggle(key, shown). */
  function toggles(items, onToggle) {
    return el("ul", { className: "huv-legend huv-legend--toggle", "aria-label": "Show or hide series" }, items.map(function (item) {
      var button = el("button", { type: "button", className: "huv-legend__toggle", "aria-pressed": item.hidden ? "false" : "true" },
        [key([item.color, item.label, item.style || null]), el("span", { text: item.label })]);
      button.addEventListener("click", function () {
        var shown = button.getAttribute("aria-pressed") !== "true";
        button.setAttribute("aria-pressed", shown ? "true" : "false");
        onToggle(item.key, shown);
      });
      return el("li", null, [button]);
    }));
  }

  /* ---- the line plot */

  /* Text that stays legible where a line runs under it. */
  function haloText(ctx, text, x, y, color, pal) {
    ctx.save();
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.strokeStyle = pal.surface;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  /* The name of a curve or of a reference line goes just above or below it, where every other curve, mark and name
     is farthest away; the right-hand end is preferred, and a name keeps its place until another is clearly better,
     so it does not wander while a slider moves. A curve's name is at least twice as near to its own curve as to any
     other; with no such place it is left out: the legend and the readout have it. A reference line is crossed by
     curves all the time, so there it is enough that none runs through the name.
     labels: { text, panel, own (the curve as y at every `cell` px, or the line's y), color }. */
  function directLabels(ctx, labels, curves, busy, geom, cell, pal, places) {
    var h = pal.fs * 1.1, gap = 4 * geom.k, enough = 1.6 * h, reach = Math.ceil(enough / cell);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    labels.forEach(function (l) {
      var w = ctx.measureText(l.text).width + 2, half = Math.ceil(w / 2 / cell), last = Math.floor(geom.plotW / cell);
      var top = geom.top[l.panel], bottom = geom.bottom[l.panel], id = l.panel + l.text, best = null;
      for (var c = half + 1; c <= last - half; c++) {
        var lo = Infinity, hi = -Infinity;
        for (var j = c - half; j <= c + half; j++) {
          var v = l.own.length === undefined ? l.own : l.own[j];
          if (v === undefined) { lo = NaN; break; }
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
        if (!isFinite(lo) || lo < top - 1 || hi > bottom + 1) continue;
        for (var side = -1; side < 2; side += 2) {
          var y = side < 0 ? lo - gap - h : hi + gap, x = geom.left + c * cell - w / 2, room = enough;
          if (y < top + 1 || y + h > bottom - 1) continue;
          curves[l.panel].forEach(function (track) {
            if (track === l.own) return;
            for (var m = c - half - reach; m < c + half + reach; m++) { // each step as a whole: a steep one can pass the text
              var a = track[m], b = track[m + 1];
              if (a === undefined || b === undefined) continue;
              var dx = Math.max(0, (c - m - 1) * cell - w / 2, (m - c) * cell - w / 2), dy = Math.max(y - Math.max(a, b), Math.min(a, b) - y - h);
              room = Math.min(room, dx && dy > 0 ? Math.sqrt(dx * dx + dy * dy) : Math.max(dx, dy));
            }
          });
          if (room < 2 * gap && l.own.length !== undefined) continue;
          busy.forEach(function (b) {
            if (b[0] === l.panel && !(b[4] === 0 && b[2] === l.own)) room = Math.min(room, Math.max(b[1] - x - w, x - b[1] - b[3], b[2] - y - h, y - b[2] - b[4]));
          });
          if (room < 2) continue;
          var held = places[id], score = room - (hi - lo) * 0.3 - 0.5 * h * (last - c) / last + (held && held[1] === side && Math.abs(held[0] - c) < 3 ? h : 0);
          if (!best || score > best.score) best = { score: score, c: c, side: side, x: x + w / 2, y: y };
        }
      }
      places[id] = best && [best.c, best.side];
      if (!best) return;
      busy.push([l.panel, best.x - w / 2 - h, best.y, w + 2 * h, h]); // two names never read as one
      haloText(ctx, l.text, best.x, best.y, l.color, pal);
    });
  }

  /* Stacked panels on one x axis; options and data: explore/README.md §4.3. No data.x = point mode. */
  function linePlot(opts) {
    var canvas = el("canvas", { role: "img", "aria-label": opts.label });
    if (opts.height) canvas.style.height = opts.height;
    var tooltip = el("div", { className: "huv-tooltip", hidden: true });
    var data = null;
    var hover = null; // x index, or index into flat (point mode)
    var geom = null;
    var flat = [];
    var hidden = {};
    var places = {}; // where the direct labels stood in the last draw
    var xExtra = opts.xExtra || 0;
    var reader = probe(opts.probeLabel || "Read values along " + opts.xLabel, function (pos) { show(fromPos(pos), true); }, hide);
    var toggleList = opts.legend ? toggles(opts.legend, function (k, shown) {
      hidden[k] = !shown;
      hover = null;
      tooltip.hidden = true;
      sync();
    }) : null;
    (opts.legend || []).forEach(function (item) { if (item.hidden) hidden[item.key] = true; });
    var node = el("div", { className: "huv-plot" }, [toggleList, canvas, reader.node, tooltip]);

    function scaleX(x) { return opts.logX ? Math.log10(x) : x; }
    function pointMode() { return !!data && !data.x; }
    function on(item) { return !(item.key && hidden[item.key]); }
    function len() { return pointMode() ? flat.length : data.x.length; }
    function fromPos(pos) { var n = len(); return reader.size() >= n ? Math.round(pos) : Math.round((pos * (n - 1)) / (reader.size() - 1)); }
    function toPos(i) { var n = len(); return reader.size() >= n ? i : (i * (reader.size() - 1)) / Math.max(1, n - 1); }

    function draw() {
      if (!data) return;
      var c = sizeCanvas(canvas, 272);
      var ctx = c.ctx;
      var width = c.width;
      var height = c.height;
      var pal = palette(opts.root);
      var k = pal.k;
      var col = function (color) { return pal.forced ? pal.ink : typeof color === "number" ? seriesColor(opts.root, color) : color; };
      ctx.font = pal.font;
      ctx.lineWidth = 1;

      // Each panel's y label stands over it at the left edge; data.panels[i].yLabel overrides per set().
      var heads = data.panels.map(function (panel, i) { return panel.yLabel || opts.panels[i].yLabel; });
      var head = (heads.some(Boolean) ? 2 : 0.8) * pal.fs;
      var n = data.panels.length;
      var gap = head + 12 * k;
      var foot = 39 * k + xExtra;
      var panelH = Math.max(10, (height - head - foot - gap * (n - 1)) / n);
      // y ticks per panel as [value, text], fewer on a low panel; panels[i].yTicks replaces the automatic ones ([] = none).
      var yTicks = data.panels.map(function (panel, i) {
        var o = opts.panels[i];
        if (o.yTicks) return { list: o.yTicks, minor: [] };
        var t = o.logY ? logTicks(panel.min, panel.max) : ticks(panel.min, panel.max, clampTo(Math.round(panelH / (26 * k)), 2, 5));
        return { list: (o.logY ? t.major : t.values).map(function (v) { return [v, tickLabel(v, o.logY ? undefined : t.step)]; }), minor: o.logY ? t.minor : [] };
      });
      var widest = 0;
      yTicks.forEach(function (t) { t.list.forEach(function (p) { widest = Math.max(widest, ctx.measureText(String(p[1])).width); }); });
      var pad = { left: Math.max(38 * k, Math.ceil(widest) + 9 * k), right: (opts.padRight || 14) * k, top: head, bottom: foot };
      var plotW = Math.max(10, width - pad.left - pad.right);
      var x0 = scaleX(data.xmin);
      var x1 = scaleX(data.xmax);
      var sx = function (x) { return pad.left + ((scaleX(x) - x0) / (x1 - x0)) * plotW; };
      var tops = [];
      var sy = data.panels.map(function (panel, i) {
        var top = pad.top + i * (panelH + gap);
        tops.push(top);
        var log = !!opts.panels[i].logY;
        var lo = log ? Math.log10(panel.min) : panel.min;
        var hi = log ? Math.log10(panel.max) : panel.max;
        return function (y) { return top + panelH - (((log ? Math.log10(y) : y) - lo) / (hi - lo)) * panelH; };
      });
      var bottom = tops[n - 1] + panelH;
      geom = { sx: sx, sy: sy, top: tops, bottom: tops.map(function (t) { return t + panelH; }), left: pad.left, right: pad.left + plotW, plotW: plotW, width: width, pad: pad, k: k };

      var stems = []; // [panel, x, y, w, h] of axis titles and of the lines at the reader's setting
      data.panels.forEach(function (panel, i) {
        var log = !!opts.panels[i].logY;
        var t = yTicks[i];
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        t.minor.forEach(function (v) { var y = Math.round(sy[i](v)) + 0.5; line(ctx, pad.left, y, pad.left + plotW, y, pal.grid, 0.5); });
        t.list.forEach(function (p) {
          var y = Math.round(sy[i](p[0])) + 0.5;
          line(ctx, pad.left, y, pad.left + plotW, y, !log && p[0] === 0 ? pal.axis : pal.grid);
          ctx.fillStyle = pal.muted;
          ctx.fillText(String(p[1]), pad.left - 6 * k, y);
        });
        var base = Math.round(tops[i] + panelH) + 0.5;
        line(ctx, pad.left, base, pad.left + plotW, base, pal.axis);
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillStyle = pal.muted;
        if (!heads[i]) return;
        ctx.fillText(heads[i], 0, tops[i] - head + 1);
        stems.push([i, 0, tops[i] - head + 1, ctx.measureText(heads[i]).width + 8 * k, pal.fs]);
      });

      var xt = opts.logX ? logTicks(data.xmin, data.xmax) : ticks(data.xmin, data.xmax, Math.max(3, Math.floor(plotW / (90 * k))));
      var xs = opts.logX ? xt.major.concat(xt.major.length < 3 ? xt.minor : []) : xt.values;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      xs.forEach(function (v) {
        if (v < data.xmin || v > data.xmax) return;
        var x = sx(v);
        if (opts.logX) tops.forEach(function (t) { line(ctx, Math.round(x) + 0.5, t, Math.round(x) + 0.5, t + panelH, pal.grid); });
        else if (!xExtra) line(ctx, Math.round(x) + 0.5, bottom, Math.round(x) + 0.5, bottom + 3 * k, pal.axis);
        ctx.fillStyle = pal.muted;
        ctx.fillText(opts.years ? String(v) : tickLabel(v, opts.logX ? undefined : xt.step), x, bottom + 9 * k + xExtra);
      });
      ctx.textAlign = "right";
      ctx.fillText(opts.xLabel, pad.left + plotW, bottom + 23 * k + xExtra);

      var labels = []; // direct labels, placed once everything is drawn
      var busy = []; // [panel, x, y, w, h] of what they must keep clear of
      if (kit.layers) kit.layers.areas(ctx, data, geom, pal, col, on, busy); // bands and polygons (kit-plots.js)
      if (opts.extras) opts.extras(ctx, geom, pal, data);

      // Where the reader's setting stands (data.marks, or a reference with set: true): an amber pointer under the axis.
      function pointer(px) {
        ctx.fillStyle = pal.accent;
        ctx.beginPath();
        ctx.moveTo(px, bottom + 2);
        ctx.lineTo(px - 3.5 * k, bottom + 7.5 * k);
        ctx.lineTo(px + 3.5 * k, bottom + 7.5 * k);
        ctx.fill();
      }
      (data.marks || []).forEach(function (x) {
        if (x < data.xmin || x > data.xmax) return;
        var mx = Math.round(sx(x)) + 0.5;
        ctx.save();
        ctx.setLineDash([4, 4]);
        tops.forEach(function (t, i) { line(ctx, mx, t, mx, t + panelH, pal.axis); stems.push([i, mx, t, 0, panelH]); });
        ctx.restore();
        pointer(mx);
      });

      var shelf = []; // the names of the x references: [panel, x of the line, text]
      data.panels.forEach(function (panel, i) {
        (panel.refs || []).forEach(function (r) {
          ctx.save();
          ctx.setLineDash(r.dashed === false ? [] : [4, 4]);
          var color = col(r.color || pal.axis);
          if (r.x !== undefined) {
            if (r.x < data.xmin || r.x > data.xmax) { ctx.restore(); return; }
            var rx = Math.round(sx(r.x)) + 0.5;
            line(ctx, rx, tops[i], rx, tops[i] + panelH, color);
            busy.push([i, rx, tops[i], 0, panelH]);
            if (r.set) pointer(rx);
            if (r.label) shelf.push([i, rx, r.label]);
          } else {
            var ry = Math.round(sy[i](r.y)) + 0.5;
            if (!isFinite(ry) || ry < tops[i] || ry > tops[i] + panelH) { ctx.restore(); return; }
            line(ctx, pad.left, ry, pad.left + plotW, ry, color);
            busy.push([i, pad.left, ry, plotW, 0]);
            if (r.label) labels.push({ text: r.label, panel: i, own: ry, color: pal.muted });
          }
          ctx.restore();
        });
      });

      // Series: gaps where a value is not finite or not drawable on a log axis.
      var curves = data.panels.map(function () { return []; }); // per panel and series: y in px at every `cell` px
      var cell = 6;
      data.panels.forEach(function (panel, i) {
        var log = !!opts.panels[i].logY;
        (panel.series || []).filter(on).forEach(function (series) {
          ctx.save();
          ctx.strokeStyle = col(series.color);
          ctx.lineWidth = series.width || 2;
          ctx.globalAlpha = series.alpha === undefined ? 1 : series.alpha;
          ctx.lineJoin = ctx.lineCap = "round";
          var dash = series.dash || (series.dashed ? [7, 5] : pal.forced ? DASHES[series.color - 1] : null);
          if (dash) ctx.setLineDash(dash);
          ctx.beginPath();
          var pen = null; // the last point drawn
          var track = [];
          for (var j = 0; j < data.x.length; j++) {
            var y = series.y[j];
            if (!isFinite(y) || (log && y <= 0)) { pen = null; continue; }
            var p = [sx(data.x[j]), sy[i](y)];
            ctx[pen ? "lineTo" : "moveTo"](p[0], p[1]);
            for (var g = pen ? Math.max(0, Math.ceil((pen[0] - pad.left) / cell)) : 1; pen && g * cell + pad.left <= p[0] && g * cell <= plotW; g++) {
              track[g] = pen[1] + (p[1] - pen[1]) * (g * cell + pad.left - pen[0]) / (p[0] - pen[0] || 1);
            }
            pen = p;
          }
          ctx.stroke();
          ctx.restore();
          curves[i].push(track);
          if (series.label) labels.unshift({ text: series.label, panel: i, own: track, color: pal.ink });
        });
        (panel.points || []).forEach(function (pt) {
          if (!isFinite(pt.y) || (log && pt.y <= 0)) return;
          var r = (pt.ring ? 6 : 4) * Math.min(k, 1.5);
          marker(ctx, pt.marker, sx(pt.x), sy[i](pt.y), r, col(pt.color), pal.surface);
          busy.push([i, sx(pt.x) - r, sy[i](pt.y) - r, 2 * r, 2 * r]);
        });
      });
      // The name of an x reference goes beside its line, on the right if it can, in the highest row where it lies on no
      // name or mark (1000), stays in the plot (500), and is crossed by no curve (100) and no line (20). Row -1 is above
      // the plot, level with the axis title: for a corner that is full.
      var rowH = pal.fs * 1.3, textH = pal.fs * 1.1, rows = Math.max(1, Math.floor((panelH - 2 * k) / rowH));
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      shelf.forEach(function (q) {
        var i = q[0], w = ctx.measureText(q[2]).width, id = i + "|" + q[2], best = null;
        [q[1] + 4 * k, q[1] - 4 * k - w].forEach(function (x, left) {
          for (var row = heads[i] ? -1 : 0; row < rows; row++) {
            var y = tops[i] + (row < 0 ? 1 - head : 2 * k + row * rowH), at = left + "/" + row;
            var score = (row < 0 ? 6 : row) + 1.5 * left - (places[id] === at ? 2 : 0) + (x < pad.left || x + w > pad.left + plotW ? 500 : 0);
            busy.concat(stems).forEach(function (b) {
              if (b[0] === i && b[1] !== q[1] && b[1] < x + w + 4 && b[1] + b[3] > x - 4 && b[2] < y + textH && b[2] + b[4] > y) score += b[3] && b[4] ? 1000 : 20;
            });
            curves[i].forEach(function (track) {
              for (var g = Math.floor((x - pad.left) / cell); g < (x + w - pad.left) / cell; g++) {
                if (Math.max(track[g], track[g + 1]) > y - 3 && Math.min(track[g], track[g + 1]) < y + textH) { score += 100; break; }
              }
            });
            if (!best || score < best.score) best = { score: score, x: x, y: y, at: at };
          }
        });
        places[id] = best.at;
        busy.push([i, best.x, best.y, w, textH]);
        haloText(ctx, q[2], best.x, best.y, pal.muted, pal);
        if (best.y < tops[i]) line(ctx, q[1], best.y, q[1], tops[i], pal.axis, 1); // the line reaches up to its name
      });
      directLabels(ctx, labels, curves, busy, geom, cell, pal, places);

      // Scatter groups (kit-plots.js): `flat` is what the pointer and the probe walk in point mode.
      flat = kit.layers ? kit.layers.scatter(ctx, data, opts, geom, pal, col, on, marker) : [];
      if (hover !== null && !pointMode() && hover < data.x.length) {
        var hx = Math.round(sx(data.x[hover])) + 0.5; // the crosshair: a caliper from the top of the plot to its foot
        ctx.lineWidth = 1;
        tops.forEach(function (t) { line(ctx, hx, t, hx, t + panelH, pal.ink); });
        [tops[0], bottom].forEach(function (y) { line(ctx, hx - 4 * k, Math.round(y) + 0.5, hx + 4 * k, Math.round(y) + 0.5, pal.ink); });
        data.panels.forEach(function (panel, i) {
          (panel.series || []).filter(on).forEach(function (series) {
            var y = series.y[hover];
            if (isFinite(y) && (!opts.panels[i].logY || y > 0)) marker(ctx, null, hx, sy[i](y), 4, col(series.color), pal.surface);
          });
        });
      } else if (hover !== null && pointMode() && flat[hover]) kit.layers.ring(ctx, flat[hover], pal, k);
    }

    function readout(i) {
      var out;
      if (pointMode()) {
        var f = flat[i];
        out = opts.readoutPoint ? opts.readoutPoint(f.point, f.group)
          : { title: f.point.label || "", rows: [[f.group.color, false, sig(f.point.x, 4) + ", " + sig(f.point.y, 4), f.group.label || ""]] };
      } else out = opts.readout(i);
      out.rows = out.rows.filter(function (r) { return !(r[4] && hidden[r[4]]); });
      return out;
    }

    function show(index, fromKeys) {
      if (!data || !geom || !len()) return;
      hover = clampTo(index, 0, len() - 1);
      draw();
      var out = readout(hover);
      fillTooltip(tooltip, out);
      if (pointMode()) placeTooltip(tooltip, flat[hover].px, Math.max(geom.pad.top, flat[hover].py - 40 * geom.k), geom.width);
      else placeTooltip(tooltip, geom.sx(data.x[hover]), geom.pad.top, geom.width);
      if (!fromKeys) reader.at(toPos(hover));
      reader.text(opts.announce && !pointMode() ? opts.announce(hover) : readoutText(out));
    }

    function hide() {
      hover = null;
      tooltip.hidden = true;
      draw();
    }

    function indexFromEvent(event) {
      if (!data || !geom) return null;
      var rect = canvas.getBoundingClientRect();
      var px = event.clientX - rect.left;
      if (pointMode()) return kit.layers.nearest(flat, px, event.clientY - rect.top, geom.k);
      var frac = (px - geom.left) / geom.plotW;
      if (frac < -0.02 || frac > 1.02) return null;
      var target = scaleX(data.xmin) + frac * (scaleX(data.xmax) - scaleX(data.xmin));
      var b = 0;
      for (var i = 1; i < data.x.length; i++) if (Math.abs(scaleX(data.x[i]) - target) < Math.abs(scaleX(data.x[b]) - target)) b = i;
      return b;
    }

    function pointer(event) {
      var i = indexFromEvent(event);
      if (i === null) hide(); else show(i, false);
    }
    canvas.addEventListener("pointermove", pointer);
    canvas.addEventListener("pointerdown", pointer);
    canvas.addEventListener("pointerleave", function (event) { if (event.pointerType !== "touch") hide(); });

    function sync() {
      if (!data) return;
      draw();
      reader.count(pointMode() ? Math.max(1, flat.length) : Math.min(data.x.length, 101));
      if (len()) {
        var i = hover === null ? fromPos(reader.pos()) : clampTo(hover, 0, len() - 1);
        if (hover !== null) show(i, true); else reader.text(opts.announce && !pointMode() ? opts.announce(i) : readoutText(readout(i)));
      }
    }

    return {
      node: node,
      canvas: canvas,
      probe: reader.node,
      set: function (d) {
        if (!kit.layers && d.panels.some(function (p) { return p.bands || p.polygons || p.scatter; })) throw new Error("bands, polygons and scatter need meta.needs = [\"plots\"] (explore/kit-plots.js)");
        data = d;
        sync();
      },
      redraw: draw,
      label: function (text) { canvas.setAttribute("aria-label", text.replace(/_/g, " ")); },
      shown: function (k) { return !hidden[k]; }
    };
  }

  /* Keeps the plots true to their width, the colour scheme and the loaded font; returns the function that stops it.
     The same observer gives layout()'s columns their height as --huv-h: one taller than the window sticks by its foot. */
  function watch(plots, update) {
    var again = scheduler(update);
    var body = plots.length ? plots[0].node.closest(".huv-calc__body") : null;
    var columns = body ? [body.childNodes[0], body.childNodes[1].lastChild].filter(Boolean) : [];
    var resize = typeof W.ResizeObserver === "function" ? new W.ResizeObserver(function (seen) {
      seen.forEach(function (e) {
        if (columns.indexOf(e.target) < 0) again();
        else e.target.style.setProperty("--huv-h", e.target.offsetHeight + "px");
      });
    }) : null;
    if (resize) plots.map(function (p) { return p.node; }).concat(columns).forEach(function (n) { resize.observe(n); });
    var redraw = function () { plots.forEach(function (p) { p.redraw(); }); };
    // At once, not in the next frame: layout.js turns the page light in beforeprint, and paper waits for no frame
    var observer = new W.MutationObserver(redraw);
    observer.observe(D.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    var media = W.matchMedia ? W.matchMedia("(forced-colors: active)") : null;
    var fonts = D.fonts && D.fonts.addEventListener ? D.fonts : null; // a canvas keeps the fallback font it was drawn in
    if (media && media.addEventListener) media.addEventListener("change", redraw);
    if (fonts) fonts.addEventListener("loadingdone", redraw);
    return function () {
      if (resize) resize.disconnect();
      observer.disconnect();
      if (media && media.removeEventListener) media.removeEventListener("change", redraw);
      if (fonts) fonts.removeEventListener("loadingdone", redraw);
    };
  }

  /* ---- deep links */

  function parseLink(search) {
    var params = {};
    var calc = null;
    String(search || "").replace(/^\?/, "").split("&").forEach(function (pair) {
      if (!pair) return;
      var i = pair.indexOf("=");
      var k = decodeURIComponent(i < 0 ? pair : pair.slice(0, i));
      var v = i < 0 ? "" : decodeURIComponent(pair.slice(i + 1).replace(/\+/g, " "));
      if (k === "calc") calc = v; else params[k] = v;
    });
    return { calc: calc, params: params };
  }

  function formatLink(calc, params) {
    var parts = ["calc=" + encodeURIComponent(calc)];
    Object.keys(params || {}).forEach(function (k) {
      if (params[k] !== undefined && params[k] !== null) parts.push(encodeURIComponent(k) + "=" + encodeURIComponent(String(params[k])));
    });
    return "?" + parts.join("&");
  }

  function same(a, b) {
    return typeof a === "number" ? Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b)) : a === b;
  }

  /* Applies ?calc=<name>&… on mount; returns the writer (values differing from the preset defaults).
       spec = { preset: { field, apply(id) }, fields: [[name, field, defaultFn, parseFn]], after() } */
  function linkFields(name, link, spec) {
    var q = link && link.calc === name ? link.params : null;
    if (q) {
      if (spec.preset && q.preset !== undefined) spec.preset.apply(q.preset);
      spec.fields.forEach(function (f) {
        if (q[f[0]] === undefined) return;
        var v = f[3] ? f[3](q[f[0]]) : parseFloat(q[f[0]]);
        if (v !== undefined && !(typeof v === "number" && !isFinite(v))) f[1].set(v);
      });
      if (spec.after) spec.after();
    }
    return function () {
      var params = {};
      if (spec.preset) params.preset = spec.preset.field.get();
      spec.fields.forEach(function (f) {
        var v = f[1].get();
        if (v === undefined) return;
        var d = f[2] ? f[2]() : undefined;
        if (d === undefined || !same(v, d)) params[f[0]] = typeof v === "number" ? String(+v.toFixed(6)) : typeof v === "boolean" ? (v ? "1" : "0") : String(v);
      });
      link.write(name, params);
    };
  }

  function readLink() {
    var link = parseLink(W.location ? W.location.search : "");
    var timer = null;
    function url(query) { return W.location.pathname + query + (W.location.hash || ""); }
    link.write = function (name, params) {
      W.clearTimeout(timer);
      timer = W.setTimeout(function () {
        try { W.history.replaceState(null, "", url(formatLink(name, params))); } catch (e) { /* rate-limited */ }
      }, 250);
    };
    link.clear = function (name) {
      W.clearTimeout(timer);
      timer = null;
      if (parseLink(W.location.search).calc !== name) return;
      try { W.history.replaceState(null, "", url("")); } catch (e) { /* rate-limited */ }
    };
    return link;
  }

  function flag(v) { return v === "1" || v === "true" || v === true; }

  function updater(fn) {
    var dirty = false;
    var out = { write: null };
    out.schedule = scheduler(function () { fn(); if (dirty) { dirty = false; if (out.write) out.write(); } });
    out.touch = function () { dirty = true; out.schedule(); };
    return out;
  }

  function presetDefault(preset, pick) {
    return function () { var p = presetById(preset.get()); return p ? pick(p) : undefined; };
  }

  /* ---- (a) Rayleigh */

  var NA_GRID = (function () {
    var out = [];
    for (var na = 0.05; na <= 1.7 + 1e-9; na += 0.0125) out.push(+na.toFixed(4));
    return out;
  })();

  function initRayleigh(root, link) {
    var box = card(root, "Resolution and depth of focus");
    var update;
    var run = updater(function () { update(); });
    var touch = run.touch;
    function usePreset(id) {
      var p = presetById(id);
      preset.set(id);
      if (p) {
        lambda.set(p.wavelength);
        na.set(p.na);
        index.set(p.n);
      }
    }
    var preset = selectField({
      label: "Wavelength preset (* = illustrative NA)",
      options: presetOptions(P.PRESETS),
      value: "arf",
      onChange: function (id) { usePreset(id); touch(); }
    });
    function edited() {
      var p = presetById(preset.get());
      if (p && (p.wavelength !== lambda.get() || p.na !== na.get() || p.n !== index.get())) preset.set("custom");
      touch();
    }
    var lambda = rangeField({ label: "Wavelength λ", unit: "nm", min: 1, max: 500, step: 0.1, value: 193, onInput: edited });
    var na = rangeField({ label: "Numerical aperture NA", min: 0.05, max: 1.7, step: 0.01, value: 0.93, onInput: edited });
    var index = rangeField({
      label: "Medium index n", min: 1, max: 1.9, step: 0.01, value: 1, onInput: edited,
      hint: "1 for air or vacuum; 1.437 for water at 193 nm"
    });
    var k1 = rangeField({
      label: "Process factor k₁", min: 0.2, max: 1, step: 0.01, value: 0.3, onInput: touch,
      hint: "0.25 is the single-exposure floor for dense lines"
    });
    var k2 = rangeField({
      label: "DOF factor k₂", min: 0.2, max: 1.5, step: 0.05, value: 1, onInput: touch,
      hint: "1 reproduces Rayleigh's quarter-wave criterion"
    });
    var out = tiles([
      ["r", "Half-pitch R = k₁λ/NA", "half-pitch"],
      ["p", "Minimum pitch 2R", "pitch"],
      ["dofp", "Depth of focus, paraxial"],
      ["dofe", "Depth of focus, exact", "DOF, exact"]
    ]);
    var note = message();
    var c1 = 1;
    var c2 = 2;
    var key = legend([
      [c1, "R = k₁λ/NA at your λ", null],
      [c2, "DOF exact (ends at NA = n)", null],
      [c2, "DOF paraxial k₂λ/NA²", "dashed"],
      [null, "dots: every preset at its own λ and NA", "dot"]
    ]);
    var plot = linePlot({
      root: root, label: "Resolution and depth of focus against numerical aperture", xLabel: "numerical aperture NA",
      panels: [{ yLabel: "nm (log scale)", logY: true }],
      readout: function (i) {
        var x = NA_GRID[i];
        var r = P.rayleigh({ wavelength: lambda.get(), na: x, n: index.get(), k1: k1.get(), k2: k2.get() });
        var rows = [[c1, false, nm(r.halfPitch), "half-pitch R"], [c2, true, nm(r.dofParaxial), "DOF paraxial"]];
        if (isFinite(r.dofExact)) rows.push([c2, false, nm(r.dofExact), "DOF exact"]);
        P.PRESETS.forEach(function (p) {
          if (Math.abs(p.na - x) <= 0.0063) rows.push([c1, false, nm(P.rayleigh({ wavelength: p.wavelength, na: p.na, n: p.n, k1: k1.get(), k2: k2.get() }).halfPitch), p.label.split(",")[0] + " preset, R"]);
        });
        return { title: "NA = " + fixed(x, 2) + " at λ = " + nm(lambda.get()), rows: rows };
      }
    });
    var tbl = table("Rayleigh resolution and depth of focus for every preset", [
      "Preset", "λ (nm)", "NA", "R (nm)", "Pitch (nm)", "DOF paraxial (nm)", "DOF exact (nm)"
    ]);
    var tableNote = hint("");
    var curveTable = dataTable("The plotted curves at your settings, every 0.1 in NA", ["NA", "R (nm)", "DOF paraxial (nm)", "DOF exact (nm)"]);

    var speak = announcer();
    layout(box, { readouts: [out, speak], main: [note, key, plot, hint(HINT)],
      side: [controls("Resolution inputs", [preset, lambda, na, index, k1, k2])], after: [tbl, tableNote, curveTable] });

    run.write = linkFields("rayleigh", link, {
      preset: { field: preset, apply: usePreset },
      fields: [
        ["lambda", lambda, presetDefault(preset, function (p) { return p.wavelength; })],
        ["na", na, presetDefault(preset, function (p) { return p.na; })],
        ["n", index, presetDefault(preset, function (p) { return p.n; })],
        ["k1", k1, function () { return 0.3; }],
        ["k2", k2, function () { return 1; }]
      ],
      after: function () { var p = presetById(preset.get()); if (p && (p.wavelength !== lambda.get() || p.na !== na.get() || p.n !== index.get())) preset.set("custom"); }
    });

    update = function () {
      var r = P.rayleigh({ wavelength: lambda.get(), na: na.get(), n: index.get(), k1: k1.get(), k2: k2.get() });
      out.set.r(nm(r.halfPitch), "λ/NA = " + nm(lambda.get() / na.get()));
      out.set.p(nm(r.pitch));
      out.set.dofp(nm(r.dofParaxial), "k₂λ/NA²");
      out.set.dofe(isFinite(r.dofExact) ? nm(r.dofExact) : "—", "quarter-wave, non-paraxial");
      speak.say("Half-pitch " + nm(r.halfPitch) + ", pitch " + nm(r.pitch) + ", depth of focus " +
        nm(r.dofParaxial) + " paraxial" + (isFinite(r.dofExact) ? ", " + nm(r.dofExact) + " exact." : "."));

      if (na.get() >= index.get()) {
        note.show("NA cannot reach the medium index n, because NA = n·sinθ. NA above 1 needs an immersion liquid: pick the ArF immersion preset or raise n.");
      } else if (k1.get() < 0.25) {
        note.show("k₁ below 0.25 is out of reach for dense lines in one exposure: the first diffraction orders no longer fit through the pupil together with the zeroth. Multiple patterning splits such pitches over several exposures.");
      } else {
        note.show(null);
      }

      var rows = P.PRESETS.map(function (p) {
        var q = P.rayleigh({ wavelength: p.wavelength, na: p.na, n: p.n, k1: k1.get(), k2: k2.get() });
        return {
          current: p.id === preset.get(),
          cells: [p.label + (p.illustrative ? " *" : ""), sig(p.wavelength, 3), fixed(p.na, 2),
            sig(q.halfPitch, 3), sig(q.pitch, 3), sig(q.dofParaxial, 3), sig(q.dofExact, 3)],
          r: q
        };
      });
      tbl.rows(rows);
      var caption = "Every preset at k₁ = " + fixed(k1.get(), 2) + " and k₂ = " + fixed(k2.get(), 2) +
        ", each with its own NA and medium index. * Illustrative NA, not a specific tool.";
      tbl.caption(caption);
      write(tableNote, caption);

      // Curves at the current settings; dots for every preset at its own λ.
      var rCurve = [], dofP = [], dofE = [], lo = Infinity, hi = 0, sampled = [];
      NA_GRID.forEach(function (x, i) {
        var q = P.rayleigh({ wavelength: lambda.get(), na: x, n: index.get(), k1: k1.get(), k2: k2.get() });
        rCurve.push(q.halfPitch);
        dofP.push(q.dofParaxial);
        dofE.push(q.dofExact);
        lo = Math.min(lo, q.halfPitch);
        hi = Math.max(hi, q.dofParaxial);
        if (i % 8 === 4) sampled.push({ cells: [fixed(x, 2), sig(q.halfPitch, 3), sig(q.dofParaxial, 3), sig(q.dofExact, 3)] });
      });
      curveTable.rows(sampled);
      curveTable.caption("Half-pitch and depth of focus against NA at " + nm(lambda.get()) + ", n " + fixed(index.get(), 2) + ", k₁ " + fixed(k1.get(), 2) + ", k₂ " + fixed(k2.get(), 2));
      var points = [{ x: na.get(), y: r.halfPitch, color: c1, ring: true }, { x: na.get(), y: r.dofExact, color: c2, ring: true }];
      P.PRESETS.forEach(function (p, i) {
        var q = rows[i].r;
        var dof = isFinite(q.dofExact) ? q.dofExact : q.dofParaxial;
        points.push({ x: p.na, y: q.halfPitch, color: c1, ring: p.id === preset.get() }, { x: p.na, y: dof, color: c2, ring: p.id === preset.get() });
        lo = Math.min(lo, q.halfPitch);
        hi = Math.max(hi, dof);
      });
      plot.set({
        x: NA_GRID, xmin: 0.05, xmax: 1.7, marks: [na.get()],
        panels: [{ min: decade(lo), max: decade(hi, true), points: points,
          series: [{ y: dofP, color: c2, dashed: true, width: 1.5, label: "DOF paraxial" }, { y: dofE, color: c2, label: "DOF exact" }, { y: rCurve, color: c1, label: "R" }] }]
      });
      plot.label("Half-pitch and depth of focus against NA at " + nm(lambda.get()) + ", k₁ " + fixed(k1.get(), 2) + ", k₂ " + fixed(k2.get(), 2) +
        ": at NA " + fixed(na.get(), 2) + " R is " + nm(r.halfPitch) + " and the exact depth of focus " + (isFinite(r.dofExact) ? nm(r.dofExact) : "undefined") +
        "; dots mark the nine presets at their own wavelengths.");
    };
    update();
    return watch([plot], update);
  }

  /* ---- (b) shot noise */

  var WAVELENGTHS = [
    { id: "g", label: "436 nm, g-line", wavelength: 436 },
    { id: "i", label: "365 nm, i-line", wavelength: 365 },
    { id: "krf", label: "248 nm, KrF", wavelength: 248 },
    { id: "arf", label: "193 nm, ArF", wavelength: 193 },
    { id: "f2", label: "157 nm, F₂", wavelength: 157 },
    { id: "euv", label: "13.5 nm, EUV", wavelength: 13.5 },
    { id: "beuv", label: "6.7 nm, beyond-EUV", wavelength: 6.7 }
  ];

  var SIZE_GRID = (function () {
    var out = [];
    for (var i = 0; i <= 60; i++) out.push(+Math.pow(10, Math.log10(2) + (i / 60) * Math.log10(100)).toPrecision(5));
    return out;
  })();

  function wavelengthById(id) {
    for (var i = 0; i < WAVELENGTHS.length; i++) if (WAVELENGTHS[i].id === id) return WAVELENGTHS[i];
    return null;
  }

  function initShotNoise(root, link) {
    var box = card(root, "Photon shot noise");
    var update;
    var run = updater(function () { update(); });
    var touch = run.touch;
    function usePreset(id) {
      var p = wavelengthById(id);
      preset.set(id);
      if (p) lambda.set(p.wavelength);
    }
    var preset = selectField({
      label: "Wavelength preset",
      options: WAVELENGTHS.map(function (p) { return [p.id, p.label]; }).concat([["custom", "Custom wavelength"]]),
      value: "euv",
      onChange: function (id) { usePreset(id); touch(); }
    });
    function edited() {
      var p = wavelengthById(preset.get());
      if (p && p.wavelength !== lambda.get()) preset.set("custom");
    }
    var lambda = rangeField({
      label: "Wavelength λ", unit: "nm", min: 1, max: 500, step: 0.1, value: 13.5,
      onInput: function () { edited(); touch(); }
    });
    var dose = rangeField({ label: "Dose", unit: "mJ/cm²", min: 1, max: 200, step: 1, value: 30, onInput: touch });
    var shape = selectField({
      label: "Feature shape",
      options: [["square", "Square pixel (size = side)"], ["circle", "Round contact (size = diameter)"]],
      value: "square",
      onChange: touch
    });
    var size = rangeField({ label: "Feature size", unit: "nm", min: 2, max: 200, step: 1, value: 20, onInput: touch });
    var absorbed = rangeField({
      label: "Fraction absorbed in the resist", min: 0.01, max: 1, step: 0.01, value: 1, onInput: touch,
      hint: "1 counts every incident photon"
    });
    var target = rangeField({ label: "Target 1σ fluctuation", unit: "%", min: 0.2, max: 10, step: 0.1, value: 2, onInput: touch });
    var out = tiles([
      ["energy", "Photon energy"],
      ["density", "Photons per nm²"],
      ["count", "Photons in the feature", "photons"],
      ["sigma", "1σ fluctuation 1/√N", "1σ"],
      ["dose", "Dose for the target", "for the target"]
    ]);
    var key = legend(WAVELENGTHS.map(function (p, i) { return [i + 1, p.label, null]; }).concat([[8, "custom λ", null]]));
    function curves() {
      var set = WAVELENGTHS.map(function (w, i) { return { id: w.id, label: w.label, wavelength: w.wavelength, slot: i + 1 }; });
      if (!wavelengthById(preset.get())) set.push({ id: "custom", label: "custom " + nm(lambda.get()), wavelength: lambda.get(), slot: 8 });
      return set;
    }
    var plot = linePlot({
      root: root, label: "Photons per feature and their fluctuation against feature size", xLabel: "feature size (nm, log scale)", logX: true, height: "24rem",
      probeLabel: "Read values along feature size",
      panels: [{ yLabel: "incident photons × fraction absorbed, Poisson only", logY: true }, { yLabel: "1σ = 1/√N (%)", logY: true }],
      readout: function (i) {
        var area = P.featureArea(shape.get(), SIZE_GRID[i]);
        return {
          title: "feature " + nm(SIZE_GRID[i], 0) + " (" + sig(area, 3) + " nm²) at " + sig(dose.get(), 3) + " mJ/cm²",
          rows: curves().map(function (c) {
            var q = P.shotNoise({ wavelength: c.wavelength, dose: dose.get(), area: area, absorbed: absorbed.get() });
            return [c.slot, false, sig(q.count, 3), c.label + " · 1σ " + percent(q.relSigma)];
          })
        };
      }
    });
    var tbl = table("Photon statistics at every preset wavelength", [
      "Wavelength", "E (eV)", "Photons/nm²", "Photons in feature", "1σ", "Dose for target (mJ/cm²)"
    ]);
    var tableNote = hint("");
    var SIZES = [2, 5, 10, 20, 50, 100, 200];
    var curveTable = dataTable("Photons in the feature at every plotted wavelength", ["Size (nm)"]);

    var speak = announcer();
    layout(box, { readouts: [out, speak], main: [key, plot, hint("Both panels share the size axis. " + HINT)],
      side: [controls("Shot-noise inputs", [group("Exposure", [preset, lambda, dose]), group("Feature", [shape, size]), group("Resist and target", [absorbed, target])])],
      after: [tbl, tableNote, curveTable] });

    run.write = linkFields("shotnoise", link, {
      preset: { field: preset, apply: usePreset },
      fields: [
        ["lambda", lambda, function () { var p = wavelengthById(preset.get()); return p ? p.wavelength : undefined; }],
        ["dose", dose, function () { return 30; }],
        ["shape", shape, function () { return "square"; }, function (v) { return v === "circle" ? "circle" : "square"; }],
        ["size", size, function () { return 20; }],
        ["fabs", absorbed, function () { return 1; }],
        ["target", target, function () { return 2; }]
      ],
      after: edited
    });

    update = function () {
      var area = P.featureArea(shape.get(), size.get());
      var common = { dose: dose.get(), area: area, absorbed: absorbed.get() };
      var r = P.shotNoise(Object.assign({ wavelength: lambda.get() }, common));
      var need = P.doseForNoise({ wavelength: lambda.get(), area: area, absorbed: absorbed.get(), relSigma: target.get() / 100 });
      out.set.energy(sig(r.energyEV, 4) + " eV", sci(r.energyJ, 4) + " J");
      out.set.density(sig(r.perNm2, 3), "at " + sig(dose.get(), 3) + " mJ/cm²");
      out.set.count(sig(r.count, 3), "area " + sig(area, 3) + " nm²");
      out.set.sigma(percent(r.relSigma), "3σ = " + percent(3 * r.relSigma));
      out.set.dose(sig(need, 3) + " mJ/cm²", "for 1σ = " + sig(target.get(), 2) + " %");
      speak.say(sig(r.count, 3) + " photons in the feature, a 1 sigma fluctuation of " + percent(r.relSigma) +
        "; a dose of " + sig(need, 3) + " millijoules per square centimetre gives " + sig(target.get(), 2) + " %.");
      tbl.rows(WAVELENGTHS.map(function (p) {
        var q = P.shotNoise(Object.assign({ wavelength: p.wavelength }, common));
        var d = P.doseForNoise({ wavelength: p.wavelength, area: area, absorbed: absorbed.get(), relSigma: target.get() / 100 });
        return {
          current: p.id === preset.get(),
          cells: [p.label, sig(q.energyEV, 3), sig(q.perNm2, 3), sig(q.count, 3), percent(q.relSigma), sig(d, 3)]
        };
      }));
      var caption = "Every preset wavelength at " + sig(dose.get(), 3) + " mJ/cm² on " + sig(area, 3) +
        " nm² with f = " + fixed(absorbed.get(), 2) + "; last column: dose for a " + sig(target.get(), 2) + " % 1σ fluctuation.";
      tbl.caption(caption);
      write(tableNote, caption);
      var set = curves();
      curveTable.headers(["Size (nm)"].concat(set.map(function (c) { return c.label.split(",")[0]; })));
      curveTable.rows(SIZES.map(function (s) {
        return { cells: [String(s)].concat(set.map(function (c) {
          return sig(P.shotNoise({ wavelength: c.wavelength, dose: dose.get(), area: P.featureArea(shape.get(), s), absorbed: absorbed.get() }).count, 3);
        })) };
      }));
      curveTable.caption("Photons in a " + shape.get() + " feature at " + sig(dose.get(), 3) + " mJ/cm² with f = " + fixed(absorbed.get(), 2) + "; 1σ = 1/√N.");

      // One curve per wavelength; the selected one bold and labelled.
      var selected = wavelengthById(preset.get()) ? preset.get() : "custom";
      var counts = [], sigmas = [], nmin = Infinity, nmax = 0, ringColor = 8;
      set.forEach(function (c) {
        var ys = [], ss = [];
        SIZE_GRID.forEach(function (s) {
          var q = P.shotNoise({ wavelength: c.wavelength, dose: dose.get(), area: P.featureArea(shape.get(), s), absorbed: absorbed.get() });
          ys.push(q.count);
          ss.push(100 * q.relSigma);
          nmin = Math.min(nmin, q.count);
          nmax = Math.max(nmax, q.count);
        });
        var on = c.id === selected;
        var style = { color: c.slot, width: on ? 2.5 : 1.25, label: on ? c.label.split(",")[0] : null };
        if (on) ringColor = style.color;
        counts.push(Object.assign({ y: ys }, style));
        sigmas.push(Object.assign({ y: ss }, style));
      });
      plot.set({
        x: SIZE_GRID, xmin: 2, xmax: 200, marks: [size.get()],
        panels: [
          { min: decade(nmin), max: decade(nmax, true), series: counts, points: [{ x: size.get(), y: r.count, color: ringColor, ring: true }] },
          { min: decade(100 / Math.sqrt(nmax)), max: decade(100 / Math.sqrt(nmin), true), series: sigmas, points: [{ x: size.get(), y: 100 * r.relSigma, color: ringColor, ring: true }] }
        ]
      });
      plot.label("Photons in the feature (top) and their 1σ fluctuation (bottom) against feature size from 2 to 200 nm at " + sig(dose.get(), 3) +
        " mJ/cm², one curve per preset wavelength; at " + nm(size.get(), 0) + " the selected " + nm(lambda.get()) + " receives " + sig(r.count, 3) +
        " photons, a 1σ fluctuation of " + percent(r.relSigma) + ".");
    };
    update();
    return watch([plot], update);
  }

  /* ---- (c) aerial image */

  function presetGeometry(p) {
    // Half-pitch at k1 = 0.45, rounded: a pitch that images comfortably.
    var pitch = Math.max(10, Math.round((2 * 0.45 * p.wavelength) / p.na));
    return { pitch: pitch, cd: Math.round(pitch / 2) };
  }

  /* The live pupil: rim of radius 1 (NA/λ), dashed support circle at 1 + σ, a copy of the
     source at every order m/(2k₁) tinted by |m|, the sampled diameter through each copy. */
  function pupilView(root) {
    function svg(tag, attrs, style) {
      var n = D.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.keys(attrs).forEach(function (k) { n.setAttribute(k, String(attrs[k])); });
      Object.keys(style || {}).forEach(function (k) { n.style[k] = style[k]; });
      return picture.appendChild(n);
    }
    // One pupil radius is 83 px at any width: a wider panel shows more orders, not larger text.
    var picture = D.createElementNS("http://www.w3.org/2000/svg", "svg");
    ["class", "huv-pupil__svg", "viewBox", "-1.9 -1.3 3.8 2.6", "width", "100%", "height", "216", "role", "img"]
      .forEach(function (v, i, a) { if (i % 2 === 0) picture.setAttribute(v, a[i + 1]); });
    var key = legend([
      [1, "order 0", "circle"], [2, "orders ±1", "circle"], [3, "orders ±2", "circle"],
      ["var(--huv-ink)", "pupil rim, NA/λ"], ["var(--huv-line)", "support, (1+σ)NA/λ", "dashed"]
    ]);
    var node = el("div", { className: "huv-pupil" }, [key, picture]);

    function update(geo, pitch) {
      picture.textContent = "";
      svg("line", { x1: -9, y1: 0, x2: 9, y2: 0, "stroke-width": 0.012 }, { stroke: "var(--huv-line)" });
      var s = geo.source;
      var passing = [];
      geo.samples.forEach(function (sample) {
        sample.orders.forEach(function (o) { if (o.inside && passing.indexOf(o.m) < 0) passing.push(o.m); });
      });
      for (var m = -6; m <= 6; m++) {
        var cx = m * geo.spacing;
        var slot = Math.abs(m) + 1;
        var color = slot <= 3 ? cssColor(slot) : "var(--huv-line)";
        var passes = passing.indexOf(m) >= 0;
        var copies = s.kind === "dipole" ? [cx - s.centre, cx + s.centre] : [cx];
        copies.forEach(function (c) {
          if (s.radius <= 0) return;
          svg("circle", { cx: c, cy: 0, r: s.radius, "stroke-width": 0.015 }, { fill: color, fillOpacity: passes ? "0.22" : "0.08", stroke: color, strokeOpacity: passes ? "0.9" : "0.45" });
          svg("line", { x1: c - s.radius, y1: 0, x2: c + s.radius, y2: 0, "stroke-width": 0.05, "stroke-linecap": "round" }, { stroke: color, strokeOpacity: passes ? "1" : "0.45" });
        });
        svg("circle", { cx: cx, cy: 0, r: 0.065, "stroke-width": 0.03 }, { fill: passes ? color : "none", stroke: color });
        if (m === 0 || (Math.abs(m) <= 3 && geo.spacing > 0.25)) svg("text", { x: cx, y: -1.1, "text-anchor": "middle", "font-size": 0.15 }, { fill: "var(--huv-ink-2)" }).textContent = m > 0 ? "+" + m : minus(String(m));
      }
      svg("circle", { cx: 0, cy: 0, r: 1, fill: "none", "stroke-width": 0.024 }, { stroke: "var(--huv-ink)" });
      // The support as two arcs: only the horizontal diameter is sampled, and the picture ends above and below.
      var ay = Math.min(1.02, geo.support), ax = Math.sqrt(Math.max(0, geo.support * geo.support - ay * ay));
      [1, -1].forEach(function (h) {
        svg("path", { d: "M" + h * ax + " " + -ay + "A" + geo.support + " " + geo.support + " 0 0 " + (h > 0 ? 1 : 0) + " " + h * ax + " " + ay, fill: "none", "stroke-width": 0.018, "stroke-dasharray": "0.07 0.05" }, { stroke: "var(--huv-line)" });
      });
      var passText = passing.length ? orderList(passing.sort(function (a, b) { return a - b; })) : "none";
      picture.setAttribute("aria-label", "Pupil diagram: the orders of the " + nm(pitch, 0) + " grating sit every " + fixed(geo.spacing, 2) +
        " pupil units (NA/λ = 1); a copy of the " + (s.kind === "coherent" ? "on-axis point source" : s.kind === "dipole" ? "two-pole source" : "σ " + fixed(s.outer, 2) + " source") +
        " is drawn at each order and only its horizontal diameter is sampled; orders reaching the pupil for some source point: " + passText +
        "; support circle at " + fixed(geo.support, 2) + ".");
    }
    return { node: node, update: update };
  }

  function initAerial(root, link) {
    var box = card(root, "Partially coherent aerial image (1D toy)");
    var update;
    var run = updater(function () { update(); });
    var touch = run.touch;
    var start = presetById("arf");
    function usePreset(id) {
      var p = presetById(id);
      preset.set(id);
      if (p) {
        lambda.set(p.wavelength);
        index.set(p.n);
        na.setLimits(0.05, Math.round((p.n - 0.01) * 100) / 100, 0.01);
        na.set(p.na);
        var g = presetGeometry(p);
        pitch.set(g.pitch);
        cd.setLimits(1, g.pitch - 1, 0.5);
        cd.set(g.cd);
        focus.set(0);
      }
    }
    var preset = selectField({
      label: "Wavelength preset (* = illustrative NA)",
      options: presetOptions(P.PRESETS),
      value: "arf",
      onChange: function (id) { usePreset(id); touch(); }
    });
    function edited() {
      var p = presetById(preset.get());
      if (p && (p.wavelength !== lambda.get() || p.na !== na.get() || p.n !== index.get())) preset.set("custom");
    }
    function changed() { edited(); touch(); }
    var lambda = rangeField({ label: "Wavelength λ", unit: "nm", min: 1, max: 500, step: 0.1, value: start.wavelength, onInput: changed });
    var index = rangeField({
      label: "Medium index n", min: 1, max: 1.9, step: 0.01, value: start.n,
      onInput: function () {
        na.setLimits(0.05, Math.round((index.get() - 0.01) * 100) / 100, 0.01);
        changed();
      }
    });
    var na = rangeField({ label: "Numerical aperture NA", min: 0.05, max: 0.99, step: 0.01, value: start.na, onInput: changed });
    /* k₁ = (p/2)·NA/λ: drives the pitch (duty cycle kept) and follows it. */
    var k1Slider = rangeField({
      label: "k₁ of the half-pitch (sets the pitch)", min: 0.2, max: 2, step: 0.01, value: 0.45, output: true,
      onInput: function () { setK1(k1Slider.get()); touch(); },
      hint: "0.5 coherent limit · 1/(2(1+σ)) partially coherent · 0.25 dipole floor"
    });
    function setK1(v) {
      var p = Math.max(10, Math.round((2 * v * lambda.get()) / na.get()));
      var duty = cd.get() / pitch.get();
      pitch.set(p);
      cd.setLimits(1, Math.max(2, p - 1), 0.5);
      cd.set(Math.round(duty * p));
    }
    var sigmaOut = rangeField({
      label: "Source σ outer", min: 0, max: 1, step: 0.01, value: 0.7, onInput: touch,
      hint: "0 = coherent; extent of the 1D source in pupil units"
    });
    var sigmaIn = rangeField({
      label: "Source σ inner", min: 0, max: 1, step: 0.01, value: 0, onInput: touch,
      hint: "0 = conventional; above 0 = two poles (dipole)"
    });
    var g0 = presetGeometry(start);
    var pitch = rangeField({
      label: "Pitch p", unit: "nm", min: 10, max: 2000, step: 1, value: g0.pitch,
      onInput: function () {
        cd.setLimits(1, Math.max(2, pitch.get() - 1), 0.5);
        touch();
      }
    });
    var cd = rangeField({ label: "Line width (opaque)", unit: "nm", min: 1, max: g0.pitch - 1, step: 0.5, value: g0.cd, onInput: touch });
    var focus = rangeField({ label: "Defocus z", unit: "nm", min: -1000, max: 1000, step: 1, value: 0, onInput: touch });
    var threshold = rangeField({
      label: "Resist threshold", min: 0.02, max: 1.2, step: 0.01, value: 0.3, onInput: touch,
      hint: "intensity (clear field = 1) below which the line prints"
    });
    var coherent = checkField({ label: "Compare with coherent illumination (σ = 0)", value: true, onChange: touch });

    var out = tiles([
      ["k1", "k₁ of the half-pitch"],
      ["contrast", "Image contrast", "contrast"],
      ["nils", "NILS at the line edge", "NILS"],
      ["cd", "Printed line width", "printed line"],
      ["orders", "Orders through the pupil"]
    ]);
    var note = message();
    var c1 = 1;
    var c2 = 2;
    var key = legend([[c1, "Partially coherent", null], [c2, "Coherent (σ = 0)", "dashed"], ["var(--huv-line)", "Resist threshold", "dashed"], [null, "Opaque mask lines", "mask"]]);
    var legendMainText = key.children[0].lastElementChild;
    var legendRefItem = key.children[1];
    var state = null; // last computed curves, for the readout
    var plot = linePlot({
      root: root, label: "Aerial image intensity plot", xLabel: "x (nm)", height: "19rem", xExtra: 14, probeLabel: "Read the image along x",
      panels: [{ yLabel: "Intensity (clear field = 1)" }],
      extras: function (ctx, s, pal, d) {
        // The mask as a strip under the plot, its opaque lines filled.
        var stripTop = s.bottom[0] + 6 * s.k;
        ctx.fillStyle = pal.grid;
        ctx.fillRect(s.left, stripTop, s.plotW, 7);
        ctx.fillStyle = pal.muted;
        for (var k = Math.floor(d.xmin / d.pitch) - 1; k <= Math.ceil(d.xmax / d.pitch) + 1; k++) {
          var a = Math.max(d.xmin, k * d.pitch - d.cd / 2);
          var b = Math.min(d.xmax, k * d.pitch + d.cd / 2);
          if (b > a) ctx.fillRect(s.sx(a), stripTop, s.sx(b) - s.sx(a), 7);
        }
      },
      readout: function (i) {
        var rows = [[c1, false, fixed(state.main.intensity[i], 3), "partially coherent"]];
        if (state.ref) rows.push([c2, true, fixed(state.ref.intensity[i], 3), "coherent"]);
        return { title: "x = " + fixed(state.main.x[i], 1) + " nm", rows: rows };
      },
      announce: function (i) {
        return "x " + fixed(state.main.x[i], 1) + " nm: intensity " + fixed(state.main.intensity[i], 3) +
          (state.ref ? ", coherent " + fixed(state.ref.intensity[i], 3) : "");
      }
    });
    var pupil = pupilView(root);
    var row = el("div", { className: "huv-calc__row" }, [plot.node, pupil.node]);
    var dataTbl = dataTable("Aerial image samples over one period", ["x (nm)", "Partially coherent", "Coherent"]);

    var speak = announcer();
    layout(box, { readouts: [out, speak], main: [note, key, row,
      hint("Below the image, the pupil holds a copy of the source at every diffraction order. " + HINT)],
    side: [controls("Aerial image inputs", [
      group("Optics", [preset, lambda, index, na]),
      group("Illumination and k₁", [k1Slider, sigmaOut, sigmaIn, coherent]),
      group("Mask", [pitch, cd]),
      group("Focus and resist", [focus, threshold])
    ])], after: [dataTbl] });

    var k1Field = { get: function () { return undefined; }, set: setK1 };
    run.write = linkFields("aerial", link, {
      preset: { field: preset, apply: usePreset },
      fields: [
        ["lambda", lambda, presetDefault(preset, function (p) { return p.wavelength; })],
        ["n", index, presetDefault(preset, function (p) { return p.n; })],
        ["na", na, presetDefault(preset, function (p) { return p.na; })],
        ["k1", k1Field],
        ["pitch", pitch, presetDefault(preset, function (p) { return presetGeometry(p).pitch; })],
        ["cd", cd, presetDefault(preset, function (p) { return presetGeometry(p).cd; })],
        ["sigma", sigmaOut, function () { return 0.7; }],
        ["sigmain", sigmaIn, function () { return 0; }],
        ["z", focus, function () { return 0; }],
        ["t", threshold, function () { return 0.3; }],
        ["coh", coherent, function () { return true; }, flag]
      ],
      after: edited
    });

    update = function () {
      if (sigmaIn.get() > sigmaOut.get()) sigmaIn.set(sigmaOut.get());
      var dof = lambda.get() / (na.get() * na.get());
      var span = Math.max(50, Math.ceil((4 * dof) / 50) * 50);
      focus.setLimits(-span, span, 1);

      var params = {
        wavelength: lambda.get(), na: na.get(), n: index.get(), pitch: pitch.get(), cd: cd.get(),
        sigmaIn: sigmaIn.get(), sigmaOut: sigmaOut.get(), defocus: focus.get(), threshold: threshold.get()
      };
      var model = P.aerialModel(params);
      var metrics = P.imageMetrics(model, params);
      var samples = Math.min(801, Math.max(241, Math.round(plot.canvas.clientWidth || 480)));
      var main = model.sample(samples, 2);
      var ref = null;
      var refModel = null;
      var refMetrics = null;
      if (coherent.get()) {
        var refParams = Object.assign({}, params, { sigmaIn: 0, sigmaOut: 0 });
        refModel = P.aerialModel(refParams);
        ref = refModel.sample(samples, 2);
        refMetrics = P.imageMetrics(refModel, refParams);
      }
      state = { params: params, model: model, main: main, ref: ref, metrics: metrics };

      var k1 = (pitch.get() / 2) * na.get() / lambda.get();
      k1Slider.set(k1);
      out.set.k1(fixed(k1, 3), "(p/2)·NA/λ");
      out.set.contrast(fixed(metrics.contrast, 3), refMetrics ? "coherent: " + fixed(refMetrics.contrast, 3) : "");
      out.set.nils(isFinite(metrics.nils) ? fixed(metrics.nils, 2) : "—", "w·|d ln I/dx| at x = w/2");
      var printed = metrics.printedCd;
      out.set.cd(
        printed === 0 ? "does not print" : printed >= pitch.get() - 1e-9 ? "space closes" : nm(printed, 1),
        "mask line " + nm(cd.get(), 1)
      );
      out.set.orders(
        model.ordersOnAxis.length === 1 ? "0th only" : orderList(model.ordersOnAxis),
        "for the on-axis source point; " + model.sourceCount + " source point" + (model.sourceCount === 1 ? "" : "s") + " in total");
      legendRefItem.hidden = !ref;
      legendMainText.textContent = sigmaOut.get() === 0 ? "Your settings (σ = 0, coherent)"
        : "Partially coherent (σ " + (sigmaIn.get() > 0 ? fixed(sigmaIn.get(), 2) + "–" : "≤ ") + fixed(sigmaOut.get(), 2) + ")";

      var cutoff = lambda.get() / ((1 + sigmaOut.get()) * na.get());
      if (!model.passesFirstOrder) {
        note.show("The pitch is below λ/((1 + σ)NA) = " + nm(cutoff) + ": no first diffraction order passes the pupil for any source point, so the image is flat and the pattern cannot be resolved.");
      } else if (na.get() >= index.get()) {
        note.show("NA must stay below the medium index n.");
      } else {
        note.show(null);
      }

      var rows = [];
      for (var i = 0; i <= 20; i++) {
        var x = -pitch.get() / 2 + (pitch.get() * i) / 20;
        rows.push({ cells: [fixed(x, 1), fixed(model.at(x), 4), refModel ? fixed(refModel.at(x), 4) : "—"] });
      }
      dataTbl.rows(rows);

      speak.say("Contrast " + fixed(metrics.contrast, 2) + ", NILS " +
        (isFinite(metrics.nils) ? fixed(metrics.nils, 1) : "undefined") + ", printed line " +
        (printed === 0 ? "does not print" : printed >= pitch.get() - 1e-9 ? "fills the pitch" : nm(printed, 1)) + ".");
      plot.label(
        "Aerial image over two periods of " + nm(pitch.get(), 0) + ": intensity from " + fixed(metrics.imin, 2) +
        " to " + fixed(metrics.imax, 2) + " of the clear-field level, contrast " + fixed(metrics.contrast, 2) +
        (ref ? "; the coherent image reaches contrast " + fixed(refMetrics.contrast, 2) : "") + ".");
      var series = [{ y: main.intensity, color: c1 }];
      if (ref) series.unshift({ y: ref.intensity, color: c2, dashed: true });
      plot.set({
        x: main.x, xmin: -pitch.get(), xmax: pitch.get(), pitch: pitch.get(), cd: cd.get(),
        panels: [{ refs: [{ y: params.threshold }], min: 0, max: Math.max(1, metrics.imax, ref ? Math.max.apply(null, ref.intensity) : 0, params.threshold) * 1.08, series: series }]
      });
      pupil.update(P.pupilOrders({ k1: k1, sigma: sigmaOut.get(), fill: sigmaIn.get() > 0 ? "dipole" : "conventional", poles: sigmaIn.get() }), pitch.get());
    };
    update();
    return watch([plot], update);
  }

  /* ---- toolbar: scenarios, Reset, Copy link */

  function toolbar(m) {
    var meta = META[m.name] || {};
    var title = m.root.getAttribute("data-huv-title") || meta.title || m.name;
    var status = el("span", { className: "huv-toolbar__status", role: "status" });
    var url = el("input", { type: "text", className: "huv-toolbar__url", readonly: true, "aria-label": "Link to this state", hidden: true });
    var note = el("p", { className: "huv-scenario-note", role: "status", hidden: true });
    var buttons = [];
    var reset = el("button", { type: "button", className: "huv-btn", text: "Reset" });
    var copy = el("button", { type: "button", className: "huv-btn", text: "Copy link" });
    var scenarios = (meta.scenarios || []).length ? el("div", { className: "huv-toolbar__scenarios", role: "group", "aria-label": "Guided scenarios" },
      [el("span", { className: "huv-toolbar__label", "aria-hidden": "true", text: "Try" })].concat(meta.scenarios.map(function (s) {
        var b = el("button", { type: "button", className: "huv-btn huv-btn--scenario", "data-scenario": s.id, text: s.label });
        b.addEventListener("click", function () { apply(s); b.focus(); });
        buttons.push(b);
        return b;
      }))) : null;
    var node = el("div", { className: "huv-toolbar", role: "group", "aria-label": title + ": tools" },
      [scenarios, el("div", { className: "huv-toolbar__actions" }, [reset, copy, status]), url]);
    var timer = null;

    function say(text) {
      status.textContent = text;
      W.clearTimeout(timer);
      timer = W.setTimeout(function () { status.textContent = ""; }, 4000);
    }
    function current(id) {
      buttons.forEach(function (b) {
        if (b.getAttribute("data-scenario") !== id) { b.removeAttribute("aria-current"); return; }
        b.setAttribute("aria-current", "true");
        // A narrow panel scrolls its row of tabs, and only to a tab that is out of sight (40 px: the faded end)
        var x = b.offsetLeft, from = scenarios.scrollLeft;
        if (x && (x < from || x + b.offsetWidth > from + scenarios.clientWidth - 40)) scenarios.scrollLeft = x - 48;
      });
    }
    function showNote(s) {
      note.textContent = "";
      if (s) note.appendChild(el("strong", { text: s.label + ": " })), add(note, s.note);
      note.hidden = !s;
      current(s ? s.id : null);
    }
    function apply(s) {
      restart(m, { calc: m.name, params: { scenario: s.id } });
      m.link.write(m.name, { scenario: s.id });
    }
    reset.addEventListener("click", function () {
      restart(m, { calc: null, params: {} });
      m.link.clear(m.name);
      say("Back to the opening state");
      reset.focus();
    });
    copy.addEventListener("click", function () {
      var href = (W.location.origin || "") + W.location.pathname + formatLink(m.name, m.params);
      var clip = W.navigator && W.navigator.clipboard;
      function fallback() {
        url.value = href;
        url.hidden = false;
        url.focus();
        if (url.select) url.select();
        say("Copy the selected link with Ctrl+C or ⌘C");
      }
      if (clip && clip.writeText) clip.writeText(href).then(function () { url.hidden = true; say("Link copied"); }, fallback);
      else fallback();
    });
    return { node: node, note: note, showNote: showNote, edited: function () { current(null); } };
  }

  /* ---- registration and mounting */

  var WIDGETS = {};
  var META = {};
  var mounts = []; // { root, name, cleanup, params, bar, box, link }
  var scrolled = false;

  function scenarioById(name, id) {
    var list2 = (META[name] && META[name].scenarios) || [];
    for (var i = 0; i < list2.length; i++) if (list2[i].id === id) return list2[i];
    return null;
  }

  /* meta.needs: ["plots"] = explore/kit-plots.js (kit.heatmap); such a widget waits until it has loaded. */
  function ready(name) { return ((META[name] || {}).needs || []).indexOf("plots") < 0 || !!kit.heatmap; }

  function register(name, init, meta) {
    WIDGETS[name] = init;
    META[name] = meta || {};
    if (D && ready(name) && D.querySelector('[data-huv-calc="' + name + '"]:not([data-huv-mounted])')) mountAll();
  }

  function fallbackFor(root) {
    var prev = root.previousElementSibling;
    return prev && prev.tagName === "FIGURE" ? prev : null;
  }

  function showFallbacks(show) {
    list(D.querySelectorAll('figure[data-huv-fallback="hidden"]')).forEach(function (fig) {
      fig.hidden = !show;
      fig.style.display = show ? "" : "none";
    });
  }

  /* (Re)build a widget; a scenario id expands to its params (explicit params win). */
  function start(m, link) {
    var q = link && link.calc === m.name ? Object.assign({}, link.params) : null;
    var s = q && q.scenario ? scenarioById(m.name, q.scenario) : null;
    if (q) {
      delete q.scenario;
      m.params = s && !Object.keys(q).length ? { scenario: s.id } : q;
      if (s) Object.keys(s.params).forEach(function (k) { if (q[k] === undefined) q[k] = String(s.params[k]); });
    } else m.params = {};
    var own = {
      calc: q ? m.name : null,
      params: q || {},
      write: function (name, params) {
        if (!D.contains(m.root)) return;
        m.params = params;
        if (m.bar) m.bar.edited();
        m.link.write(name, params);
      }
    };
    building = m;
    try {
      var cleanup = WIDGETS[m.name](m.root, own, kit);
      m.cleanup = typeof cleanup === "function" ? cleanup : null;
      if (m.bar && !m.bar.node.parentNode) { m.root.insertBefore(m.bar.note, m.root.firstChild); m.root.insertBefore(m.bar.node, m.bar.note); }
      if (typeof W.huvMarkOverflow === "function") W.huvMarkOverflow(m.root);
    } catch (error) {
      m.root.appendChild(el("p", { className: "huv-calc__message", text: "This explorer failed to start: " + error.message }));
      var fig = fallbackFor(m.root);
      if (fig && fig.getAttribute("data-huv-fallback") === "hidden") { fig.setAttribute("data-huv-fallback", "failed"); fig.hidden = false; fig.style.display = ""; }
      if (W.console) W.console.error(error);
    }
    building = null;
    if (m.bar) m.bar.showNote(s);
  }

  function restart(m, link) {
    if (m.cleanup) m.cleanup();
    m.cleanup = null;
    var keep = [m.bar && m.bar.node, m.bar && m.bar.note];
    if (m.box) list(m.box.childNodes).forEach(function (n) { if (n.tagName !== "LEGEND" && keep.indexOf(n) < 0) m.box.removeChild(n); });
    else list(m.root.childNodes).forEach(function (n) { if (n.tagName !== "NOSCRIPT" && keep.indexOf(n) < 0) m.root.removeChild(n); });
    start(m, link);
  }

  function mountAll() {
    mounts = mounts.filter(function (m) {
      if (D.contains(m.root)) return true;
      if (m.cleanup) m.cleanup();
      return false;
    });
    var link = readLink();
    list(D.querySelectorAll("[data-huv-calc]")).forEach(function (root) {
      var name = root.getAttribute("data-huv-calc");
      if (!WIDGETS[name] || !ready(name) || root.getAttribute("data-huv-mounted")) return;
      root.setAttribute("data-huv-mounted", "true");
      list(root.querySelectorAll(".huv-calc__loading")).forEach(function (n) { n.remove(); });
      var fig = fallbackFor(root);
      if (fig) {
        fig.setAttribute("data-huv-fallback", "hidden");
        fig.hidden = true;
        fig.style.display = "none";
      }
      var m = { root: root, name: name, cleanup: null, params: {}, box: null, link: link };
      m.bar = (META[name] || {}).toolbar === false ? null : toolbar(m);
      mounts.push(m);
      start(m, link);
    });
    if (link.calc && !scrolled) {
      var target = D.querySelector('[data-huv-calc="' + link.calc + '"][data-huv-mounted]');
      if (target) scrolled = true;
      if (target && !(W.location && W.location.hash) && target.scrollIntoView) target.scrollIntoView();
    }
  }

  /* The core widgets' scenarios; the numbers they quote are pinned in playground.test.mjs. */
  register("rayleigh", initRayleigh, { title: "Resolution and depth of focus", scenarios: [
    { id: "wavelength", label: "Shorter wavelength", params: { preset: "euv" },
      note: "EUV's 13.5 nm light cuts the half-pitch from 62.3 to 12.3 nm even at NA 0.33, but the paraxial depth of focus falls only from 223 to 124 nm: R scales with λ/NA, the depth of focus with λ/NA²." },
    { id: "aperture", label: "Open the aperture", params: { preset: "arf", na: "0.6" },
      note: "At NA 0.6 the exact depth of focus is 483 nm, 0.90 of the paraxial 536 nm; drag NA to 0.8 and the ratio falls to 0.80 (241 against 302 nm): the paraxial formula overstates the depth of focus more as the aperture opens." },
    { id: "wall", label: "The index wall", params: { preset: "arf", na: "1.1" },
      note: "NA = n·sinθ cannot reach the medium index: in air (n 1) NA 1.1 is impossible, so the exact depth of focus has no value. Raise n, or pick the immersion preset, and it returns." },
    { id: "immersion", label: "Immersion's depth of focus", params: { preset: "arf", n: "1.437" },
      note: "Water (n 1.437) at the same NA 0.93 leaves R (62.3 nm) and the paraxial depth of focus (223 nm) unchanged, but the rays travel at smaller angles in the liquid, so the exact depth of focus grows from 153 to 283 nm." },
    { id: "floor", label: "Below the floor", params: { preset: "arfi", k1: "0.27" },
      note: "ArF immersion at k₁ 0.27 prints a 38.6 nm half-pitch. Slide k₁ below 0.25 and the warning explains why one exposure cannot go further: the first orders no longer fit through the pupil with the zeroth." }
  ] });
  register("shotnoise", initShotNoise, { title: "Photon shot noise", scenarios: [
    { id: "wavelength", label: "Same dose, longer wavelength", params: { preset: "arf" },
      note: "At the same 30 mJ/cm² a 193 nm photon carries about 14 times less energy than a 13.5 nm one, so the 20 nm square collects 116,590 photons instead of 8,155 and the 1σ fluctuation falls from 1.1 % to 0.29 %." },
    { id: "smaller", label: "Halve the feature", params: { size: "10" },
      note: "Halving the side quarters the area and the photon count (2,039) and doubles the 1σ fluctuation to 2.2 %: Poisson noise 1/√N grows as one over the feature size." },
    { id: "contact", label: "A real contact", params: { shape: "circle", fabs: "0.3" },
      note: "A round 20 nm contact has π/4 of the square's area, and a resist that absorbs 30 % of the light counts only those photons: 1,922 of them, a 1σ fluctuation of 2.3 %." },
    { id: "dose", label: "Buy it back with dose", params: { target: "1" },
      note: "A 1 % fluctuation needs N = 10,000 photons, which at 13.5 nm on this 20 nm square takes 36.8 mJ/cm². Raise the dose to 120 mJ/cm² and the 1σ falls to 0.55 %: noise falls only as the square root of dose." },
    { id: "beuv", label: "Beyond EUV", params: { preset: "beuv" },
      note: "A 6.7 nm photon carries 185.1 eV, about twice a 13.5 nm photon's energy, so the same dose delivers about half the photons (4,047) and the fluctuation grows by about √2." }
  ] });
  register("aerial", initAerial, { title: "Partially coherent aerial image (1D toy)", scenarios: [
    { id: "k1-walk", label: "Walk k₁ down", params: { k1: "0.6" },
      note: "At k₁ 0.6 the ±1 orders pass for every source point: contrast 0.929, coherent 1.000. Walk k₁ down: near 0.49 the coherent image goes flat, at 0.40 the contrast is 0.642, at 0.30 only 0.061, and at 0.29 the pitch falls below λ/((1 + σ)NA) and the image is flat." },
    { id: "dipole", label: "Match a dipole", params: { k1: "0.3", sigma: "0.83", sigmain: "0.83" },
      note: "Two poles at σ 0.83 ≈ 1/(4k₁) put the zeroth and one first order symmetrically in the pupil: contrast 0.909 at k₁ 0.30, where the conventional source gave 0.061, and it stays 0.909 at any defocus (try z = 400 nm)." },
    { id: "defocus", label: "Defocus a conventional source", params: { z: "100" },
      note: "Three-beam imaging loses contrast out of focus: 0.792 in focus, 0.519 at z = 100 nm, 0.132 at 200 nm, and at 300 nm, either sign, the line no longer prints." },
    { id: "floor", label: "The dipole floor", params: { k1: "0.25", sigma: "1", sigmain: "1" },
      note: "With poles at the pupil edge (σ 1) two-beam imaging survives to k₁ 0.251, contrast 0.906; at k₁ 0.24 no first order fits and the image is flat. That is the 0.25 floor of a single exposure." },
    { id: "threshold", label: "Move the threshold", params: { t: "0.2" },
      note: "The threshold only sets where the resist cuts the image: the printed line is 62.3 nm at 0.2 and 109.2 nm at 0.4, nothing prints at 0.05 and the space closes at 0.6, while contrast and NILS stay put." }
  ] });

  var kit = {
    el: el, write: write, rangeField: rangeField, selectField: selectField, checkField: checkField, group: group, tiles: tiles,
    message: message, table: table, dataTable: dataTable, controls: controls, card: card, layout: layout, hint: hint,
    HINT: HINT, legend: legend, linePlot: linePlot, announcer: announcer, scheduler: scheduler,
    updater: updater, linkFields: linkFields, presetDefault: presetDefault, presetById: presetById,
    presetOptions: presetOptions, seriesColor: seriesColor, palette: palette, watch: watch, flag: flag, siteRoot: siteRoot,
    fixed: fixed, sig: sig, sci: sci, percent: percent, nm: nm, minus: minus, ticks: ticks, logTicks: logTicks,
    /* building blocks for explore/kit-plots.js (heatmap), not for explorers */
    parts: { probe: probe, sizeCanvas: sizeCanvas, line: line, tickLabel: tickLabel, fillTooltip: fillTooltip,
      placeTooltip: placeTooltip, readoutText: readoutText, clampTo: clampTo, marker: marker }
  };

  function install(win) {
    W = win;
    D = win.document;
    P = win.HUVPhysics || (typeof require === "function" ? require("./huv-physics.js") : null);
    if (!P) return false;
    win.addEventListener("beforeprint", function () { showFallbacks(true); });
    win.addEventListener("afterprint", function () { showFallbacks(false); });
    if (win.HUVExplore) return true; // the loader drives mountAll on every page view
    if (win.document$) win.document$.subscribe(mountAll);
    else if (D.readyState === "loading") D.addEventListener("DOMContentLoaded", mountAll);
    else mountAll();
    return true;
  }

  return {
    install: install,
    mountAll: mountAll,
    register: register,
    WIDGETS: WIDGETS,
    META: META,
    kit: kit,
    parseLink: parseLink,
    formatLink: formatLink,
    fallbackFor: fallbackFor,
    ticks: ticks,
    niceStep: niceStep,
    logTicks: logTicks,
    SERIES: SERIES
  };
});
