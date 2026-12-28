/* explore/kit-plots.js — kit plots that only some explorers need: heatmap, and the linePlot layers for bands,
 * polygons and scatter groups. The loader fetches it after an explorer that registers meta.needs = ["plots"].
 * Browser: attaches itself to window.HUVPlayground; node: require(...).attach(PG) after PG.install(win).
 * Exports: name, attach(PG) (sets PG.kit.heatmap, PG.kit.layers = { areas, scatter }, PG.kit.shapes and PG.kit.MARKERS:
 *   circle, square, triangle, triangle-down, diamond, plus, hexagon, star), FIELD (heat-map stops).
 * heatmap(opts).set(data): explore/README.md §5. Pixel work is one ImageData per set(), scaled by drawImage.
 */
(function (root, factory) {
  "use strict";
  var mod = factory();
  if (typeof module === "object" && module.exports) module.exports = mod;
  else if (root.HUVPlayground) mod.attach(root.HUVPlayground);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var kit, el, probe, palette, sizeCanvas, ticks, tickLabel, line, fillTooltip, placeTooltip, readoutText, clampTo, sig;

  /* Heat-map scale: the field ramp of the site's figures (docs/figures/tokens.py FIELD_ANCHORS_OKLCH), so that the
     toy's carpet and the engine's read alike. One blue hue, even steps of lightness, dark = none, light = full: it
     survives every colour-vision deficiency. Nine samples of svgkit.field_ramp(), interpolated linearly in sRGB. */
  var FIELD = ["#030b1a", "#062248", "#0f3c76", "#1b59a6", "#2a78d7", "#5b9be8", "#92bdf1", "#c7defa", "#f6fbff"];
  /* Marks drawn on the heat map: a light core in a dark outline. White holds 3:1 on the dark end of the ramp, the
     near-black outline on the light end (contrasts in tests/kit.test.mjs). */
  var SCALE_LIGHT = "#ffffff", SCALE_DARK = "#14121a";
  function hex(c) { return [1, 3, 5].map(function (i) { return parseInt(c.slice(i, i + 2), 16); }); }
  var LUT = null;
  function lut() {
    if (LUT) return LUT;
    LUT = [];
    var stops = FIELD.map(hex);
    for (var i = 0; i < 256; i++) {
      var t = (i / 255) * (stops.length - 1);
      var a = Math.min(stops.length - 2, Math.floor(t));
      var f = t - a;
      LUT.push([0, 1, 2].map(function (c) { return Math.round(stops[a][c] + f * (stops[a + 1][c] - stops[a][c])); }));
    }
    return LUT;
  }

  /* Canvas text from x on, the letters after "_" as a subscript ("z_T/2"). Returns its width; without y it only measures. */
  function textRun(ctx, text, x, y) {
    var font = ctx.font, size = parseFloat(font.match(/[\d.]+(?=px)/)[0]), w = 0;
    text.split(/_([A-Za-z]+)/).forEach(function (part, i) {
      ctx.font = i % 2 ? font.replace(/[\d.]+px/, 0.75 * size + "px") : font;
      if (y !== undefined) ctx.fillText(part, x + w, y + (i % 2 ? 0.25 * size : 0));
      w += ctx.measureText(part).width;
    });
    ctx.font = font;
    return w;
  }

  /* Bands (between two curves on data.x) and polygons (a process window), drawn under the series. The edges of a
     simple polygon go into `busy`, so that no direct label lies across them. */
  function areas(ctx, data, geom, pal, col, on, busy) {
    var sx = geom.sx, sy = geom.sy;
    data.panels.forEach(function (panel, i) {
      (panel.bands || []).filter(on).forEach(function (b) {
        ctx.save();
        ctx.globalAlpha = b.alpha === undefined ? 0.18 : b.alpha;
        ctx.fillStyle = col(b.color);
        ctx.beginPath();
        var pts = [];
        data.x.forEach(function (x, j) { if (isFinite(b.lower[j]) && isFinite(b.upper[j])) pts.push(j); });
        pts.forEach(function (j, m) { ctx[m ? "lineTo" : "moveTo"](sx(data.x[j]), sy[i](b.upper[j])); });
        pts.slice().reverse().forEach(function (j) { ctx.lineTo(sx(data.x[j]), sy[i](b.lower[j])); });
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      });
      (panel.polygons || []).filter(on).forEach(function (g) {
        if (!g.points.length) return;
        ctx.save();
        ctx.beginPath();
        g.points.forEach(function (p, m) {
          var q = g.points[(m + 1) % g.points.length], a = [sx(p[0]), sy[i](p[1])], b = [sx(q[0]), sy[i](q[1])];
          ctx[m ? "lineTo" : "moveTo"](a[0], a[1]);
          if (g.points.length < 9) busy.push([i, Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])]);
        });
        ctx.closePath();
        ctx.globalAlpha = g.alpha === undefined ? 0.2 : g.alpha;
        ctx.fillStyle = col(g.color);
        ctx.fill();
        ctx.globalAlpha = 1;
        if (g.stroke !== false) {
          ctx.strokeStyle = col(g.color);
          ctx.lineWidth = 1.5;
          if (g.dashed) ctx.setLineDash([5, 4]);
          ctx.stroke();
        }
        if (g.label) {
          var cx = 0, cy = 0;
          g.points.forEach(function (p) { cx += sx(p[0]); cy += sy[i](p[1]); });
          ctx.fillStyle = pal.ink;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(g.label, cx / g.points.length, cy / g.points.length);
        }
        ctx.restore();
      });
    });
  }

  /* Scatter groups: a marker shape per group (readable without colour), optional point labels; returns the
     visible points sorted by x, which the pointer (nearest in 2-D) and the probe walk. */
  function scatter(ctx, data, opts, geom, pal, col, on, marker) {
    var sx = geom.sx, sy = geom.sy, k = geom.k, flat;
    flat = [];
    data.panels.forEach(function (panel, i) {
      var log = !!opts.panels[i].logY;
      (panel.scatter || []).filter(on).forEach(function (g) {
        g.points.forEach(function (pt) {
          if (!isFinite(pt.y) || !isFinite(pt.x) || (log && pt.y <= 0) || (opts.logX && pt.x <= 0)) return;
          var px = sx(pt.x), py = sy[i](pt.y);
          marker(ctx, g.marker, px, py, 4.5 * Math.min(k, 1.5), col(g.color), pal.surface);
          if (g.labels && pt.label) {
            ctx.fillStyle = pal.ink;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(pt.label, px + 7 * k, py);
          }
          flat.push({ point: pt, group: g, px: px, py: py });
        });
      });
    });
    flat.sort(function (a, b) { return a.point.x - b.point.x || a.point.y - b.point.y; });
    return flat;
  }

  /* A 2-D field on a canvas: the field ramp with a labelled colour bar, an optional contour, a crosshair read
     by pointer or by two hidden range inputs (x and y).
       heatmap({ root, label, xLabel, yLabel, zLabel, height, format(z), readout(ix, iy) -> { title, rows } })
       .set({ nx, ny, z (row-major, z[iy*nx + ix], iy = 0 at ymin), xmin, xmax, ymin, ymax, zmin, zmax, contour,
              refs: [{ x | y, label, dashed, color }], bands: [{ ymin, ymax | xmin, xmax, label, color }],
              points: [{ x, y, label }] })
     Keep nx·ny ≤ 160·120: the pixels go through one ImageData, scaled by drawImage. */
  function heatmap(opts) {
    var canvas = el("canvas", { role: "img", "aria-label": opts.label });
    canvas.style.height = opts.height || "20rem";
    var tooltip = el("div", { className: "huv-tooltip", hidden: true });
    var data = null, geom = null, image = null, segments = [];
    var hover = null; // [ix, iy]
    var px = probe("Read values along " + opts.xLabel, function (pos) { move(pos, null); }, hide);
    var py = probe("Read values along " + opts.yLabel, function (pos) { move(null, pos); }, hide);
    var node = el("div", { className: "huv-plot huv-plot--heat" }, [canvas, px.node, py.node, tooltip]);
    var fmt = opts.format || function (v) { return sig(v, 3); };

    function cellIndex(pos, probeObj, n) { return Math.round((pos * (n - 1)) / Math.max(1, probeObj.size() - 1)); }
    function move(xpos, ypos) {
      if (!data) return;
      var cur = hover || [Math.floor(data.nx / 2), Math.floor(data.ny / 2)];
      show(xpos === null ? (hover ? cur[0] : cellIndex(px.pos(), px, data.nx)) : cellIndex(xpos, px, data.nx),
        ypos === null ? (hover ? cur[1] : cellIndex(py.pos(), py, data.ny)) : cellIndex(ypos, py, data.ny), true);
    }

    function range() {
      var lo = data.zmin, hi = data.zmax;
      if (lo === undefined || hi === undefined) {
        var a = Infinity, b = -Infinity;
        for (var i = 0; i < data.z.length; i++) if (isFinite(data.z[i])) { a = Math.min(a, data.z[i]); b = Math.max(b, data.z[i]); }
        if (lo === undefined) lo = a;
        if (hi === undefined) hi = b;
      }
      if (!(hi > lo)) hi = lo + 1;
      return [lo, hi];
    }

    function build() {
      var r = range();
      data.lo = r[0];
      data.hi = r[1];
      var off = el("canvas");
      off.width = data.nx;
      off.height = data.ny;
      var octx = off.getContext("2d");
      var img = octx.createImageData(data.nx, data.ny);
      var table = lut();
      for (var iy = 0; iy < data.ny; iy++) {
        for (var ix = 0; ix < data.nx; ix++) {
          var v = data.z[iy * data.nx + ix];
          var o = ((data.ny - 1 - iy) * data.nx + ix) * 4;
          if (!isFinite(v)) { img.data[o + 3] = 0; continue; }
          var c = table[Math.round(clampTo((v - data.lo) / (data.hi - data.lo), 0, 1) * 255)];
          img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      image = off;
      segments = data.contour === undefined || data.contour === null ? [] : contour(data.contour);
    }

    /* Marching squares at one level; segments in fractional cell coordinates. */
    function contour(level) {
      var out = [], nx = data.nx, z = data.z;
      function at(ix, iy) { return z[iy * nx + ix]; }
      function cross(a, b, va, vb) { var t = (level - va) / (vb - va); return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; }
      for (var iy = 0; iy < data.ny - 1; iy++) {
        for (var ix = 0; ix < nx - 1; ix++) {
          var c = [[ix, iy], [ix + 1, iy], [ix + 1, iy + 1], [ix, iy + 1]];
          var v = c.map(function (p) { return at(p[0], p[1]); });
          if (!v.every(isFinite)) continue;
          var pts = [];
          for (var e = 0; e < 4; e++) {
            var a = e, b = (e + 1) % 4;
            if ((v[a] < level) !== (v[b] < level)) pts.push(cross(c[a], c[b], v[a], v[b]));
          }
          if (pts.length === 2) out.push(pts);
          else if (pts.length === 4) { out.push([pts[0], pts[1]]); out.push([pts[2], pts[3]]); }
        }
      }
      return out;
    }

    function draw() {
      if (!data) return;
      var c = sizeCanvas(canvas, 320);
      var ctx = c.ctx;
      var pal = palette(opts.root);
      var k = pal.k;
      ctx.font = pal.font;
      ctx.lineWidth = 1;
      var yt = ticks(data.ymin, data.ymax, 5);
      var zt = ticks(data.lo, data.hi, 4);
      var widest = 0, zWidest = 0;
      yt.values.forEach(function (v) { widest = Math.max(widest, ctx.measureText(tickLabel(v, yt.step)).width); });
      zt.values.forEach(function (v) { zWidest = Math.max(zWidest, ctx.measureText(fmt(v)).width); });
      // The y label stands over the map at the left edge, the z label over the colour bar at the right edge.
      var bar = 10 * k;
      var pad = { left: Math.max(38 * k, Math.ceil(widest) + 9 * k), right: bar + zWidest + 20 * k, top: 2 * pal.fs, bottom: 37 * k };
      var plotW = Math.max(10, c.width - pad.left - pad.right);
      var plotH = Math.max(10, c.height - pad.top - pad.bottom);
      var sx = function (x) { return pad.left + ((x - data.xmin) / (data.xmax - data.xmin)) * plotW; };
      var sy = function (y) { return pad.top + plotH - ((y - data.ymin) / (data.ymax - data.ymin)) * plotH; };
      var cx = function (fx) { return pad.left + ((fx + 0.5) / data.nx) * plotW; };
      var cy = function (fy) { return pad.top + plotH - ((fy + 0.5) / data.ny) * plotH; };
      geom = { left: pad.left, top: pad.top, plotW: plotW, plotH: plotH, width: c.width, cx: cx, cy: cy, k: k };

      ctx.imageSmoothingEnabled = true;
      if (image) ctx.drawImage(image, pad.left, pad.top, plotW, plotH);
      ctx.strokeStyle = pal.axis;
      ctx.strokeRect(pad.left + 0.5, pad.top + 0.5, plotW - 1, plotH - 1);

      ctx.fillStyle = pal.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      yt.values.forEach(function (v) { var y = Math.round(sy(v)) + 0.5; line(ctx, pad.left - 3 * k, y, pad.left, y, pal.axis); ctx.fillStyle = pal.muted; ctx.fillText(tickLabel(v, yt.step), pad.left - 6 * k, y); });
      var xt = ticks(data.xmin, data.xmax, Math.max(3, Math.floor(plotW / (90 * k))));
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      xt.values.forEach(function (v) { var x = Math.round(sx(v)) + 0.5; line(ctx, x, pad.top + plotH, x, pad.top + plotH + 3 * k, pal.axis); ctx.fillStyle = pal.muted; ctx.fillText(tickLabel(v, xt.step), x, pad.top + plotH + 7 * k); });
      ctx.textAlign = "right";
      ctx.fillText(opts.xLabel, pad.left + plotW, pad.top + plotH + 21 * k);
      if (opts.zLabel) ctx.fillText(opts.zLabel, c.width, 1);
      ctx.textAlign = "left";
      ctx.fillText(opts.yLabel, 0, 1);

      // Colour bar with ticks and the contour level.
      var bx = pad.left + plotW + 14 * k;
      var table = lut();
      for (var i = 0; i < plotH; i++) {
        var t = table[Math.round((1 - i / plotH) * 255)];
        ctx.fillStyle = "rgb(" + t.join(",") + ")";
        ctx.fillRect(bx, pad.top + i, bar, 1.5);
      }
      ctx.strokeStyle = pal.axis;
      ctx.strokeRect(bx + 0.5, pad.top + 0.5, bar - 1, plotH - 1);
      var bz = function (v) { return pad.top + plotH - ((v - data.lo) / (data.hi - data.lo)) * plotH; };
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      zt.values.forEach(function (v) { var y = Math.round(bz(v)) + 0.5; line(ctx, bx + bar, y, bx + bar + 3 * k, y, pal.axis); ctx.fillStyle = pal.muted; ctx.fillText(fmt(v), bx + bar + 6 * k, y); });
      if (data.contour !== undefined && data.contour !== null) {
        var ly = Math.round(bz(data.contour)) + 0.5;
        if (ly >= pad.top && ly <= pad.top + plotH) duo(function (c) { line(ctx, bx - 3 * k, ly, bx + bar + 3 * k, ly, c); }, 1.2);
      }

      // Contour: the scale pair (a light core in a dark outline), legible on every part of the scale.
      if (segments.length) duo(function (c) {
        ctx.strokeStyle = c;
        ctx.lineCap = "round";
        ctx.beginPath();
        segments.forEach(function (seg) { ctx.moveTo(cx(seg[0][0]), cy(seg[0][1])); ctx.lineTo(cx(seg[1][0]), cy(seg[1][1])); });
        ctx.stroke();
      }, 1.5);

      // Bands, labelled reference lines and points over the image, drawn for the colour scale, not for the page:
      // the same light-core/dark-outline pair and dark label chips in both schemes (system colours when forced).
      var x0 = pad.left, x1 = pad.left + plotW, y0 = pad.top, y1 = pad.top + plotH;
      var core = function (c) { return pal.forced || c === undefined ? CORE() : typeof c === "number" ? kit.seriesColor(opts.root, c) : c; };
      var placed = [];
      /* A label chip: dark, opaque, light text; moved by `dir` (±1) rows until it overlaps no earlier chip. */
      var chip = function (t, x, y, align, dir) {
        var w = textRun(ctx, t) + 8 * k, h = pal.fs * 1.45, l = align === "right" ? x - w : x, top = y;
        for (var n = 0; n < 12 && placed.some(function (q) { return l < q[0] + q[2] && q[0] < l + w && top < q[1] + q[3] && q[1] < top + h; }); n++) top += dir * (h + 2);
        placed.push([l, top, w, h]);
        ctx.fillStyle = OUTLINE();
        ctx.fillRect(l, top, w, h);
        ctx.fillStyle = CORE();
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        textRun(ctx, t, l + 4 * k, top + h / 2);
      };
      (data.bands || []).forEach(function (b) {
        var vert = b.xmin !== undefined;
        var a = vert ? clampTo(sx(b.xmin), x0, x1) : clampTo(sy(b.ymax), y0, y1);
        var e = vert ? clampTo(sx(b.xmax), x0, x1) : clampTo(sy(b.ymin), y0, y1);
        if (e - a < 0.5) return;
        var r = vert ? [a, y0, e - a, plotH] : [x0, a, plotW, e - a];
        ctx.save();
        ctx.beginPath();
        ctx.rect(r[0], r[1], r[2], r[3]);
        ctx.clip();
        duo(function (c, i) {
          ctx.strokeStyle = i ? core(b.color) : c;
          ctx.beginPath();
          for (var d = -r[3]; d < r[2]; d += 9 * k) { ctx.moveTo(r[0] + d, r[1] + r[3]); ctx.lineTo(r[0] + d + r[3], r[1]); }
          ctx.stroke();
          ctx.strokeRect(r[0], r[1], r[2], r[3]);
        }, 1);
        ctx.restore();
        if (b.label) chip(b.label, r[0] + 3 * k, r[1] + 3 * k, "left", 1);
      });
      (data.refs || []).forEach(function (rf) {
        var vert = rf.x !== undefined;
        var p = Math.round(vert ? sx(rf.x) : sy(rf.y)) + 0.5;
        if (!isFinite(p) || p < (vert ? x0 : y0) - 0.5 || p > (vert ? x1 : y1) + 0.5) return;
        ctx.save();
        ctx.setLineDash(rf.dashed === false ? [] : [6, 4]);
        duo(function (c, i) { c = i ? core(rf.color) : c; if (vert) line(ctx, p, y0, p, y1, c); else line(ctx, x0, p, x1, p, c); }, 1.5);
        ctx.restore();
        if (!rf.label) return;
        var right = vert && p > x0 + plotW * 0.75;
        if (vert) chip(rf.label, p + (right ? -3 : 3) * k, y0 + 3 * k, right ? "right" : "left", 1);
        else chip(rf.label, x1 - 3 * k, p - pal.fs * 1.45 - 2 * k < y0 ? p + 2 * k : p - pal.fs * 1.45 - 2 * k, "right", p - pal.fs * 1.45 - 2 * k < y0 ? 1 : -1);
      });
      (data.points || []).forEach(function (pt) {
        var px = sx(pt.x), py = sy(pt.y);
        if (!(px >= x0 && px <= x1 && py >= y0 && py <= y1)) return;
        duo(function (c) { ctx.strokeStyle = c; ctx.beginPath(); ctx.arc(px, py, 5 * Math.min(k, 1.5), 0, 2 * Math.PI); ctx.stroke(); }, 2);
        if (pt.label) chip(pt.label, px + (px > x0 + plotW * 0.75 ? -9 : 9) * k, py - pal.fs * 0.72, px > x0 + plotW * 0.75 ? "right" : "left", -1);
      });
      ctx.lineWidth = 1;

      if (hover) {
        var hx = Math.round(cx(hover[0])) + 0.5, hy = Math.round(cy(hover[1])) + 0.5;
        duo(function (c) {
          line(ctx, hx, pad.top, hx, pad.top + plotH, c);
          line(ctx, pad.left, hy, pad.left + plotW, hy, c);
        }, 1);
        ctx.lineWidth = 1;
      }

      /* The scale pair: draw(colour, 0) with a wide dark outline, then draw(colour, 1) with the light core. */
      function duo(fn, width) {
        ctx.save();
        ctx.lineWidth = width + 2.5;
        fn(OUTLINE(), 0);
        ctx.lineWidth = width;
        fn(CORE(), 1);
        ctx.restore();
      }
      function CORE() { return pal.forced ? pal.ink : SCALE_LIGHT; }
      function OUTLINE() { return pal.forced ? pal.surface : SCALE_DARK; }
    }

    function readout(ix, iy) {
      if (opts.readout) return opts.readout(ix, iy);
      var x = data.xmin + ((ix + 0.5) / data.nx) * (data.xmax - data.xmin), y = data.ymin + ((iy + 0.5) / data.ny) * (data.ymax - data.ymin);
      return { title: opts.xLabel + " " + sig(x, 3) + ", " + opts.yLabel + " " + sig(y, 3), rows: [[null, false, fmt(data.z[iy * data.nx + ix]), opts.zLabel || "value"]] };
    }

    function show(ix, iy, fromKeys) {
      if (!data || !geom) return;
      hover = [clampTo(ix, 0, data.nx - 1), clampTo(iy, 0, data.ny - 1)];
      draw();
      var out = readout(hover[0], hover[1]);
      fillTooltip(tooltip, out);
      placeTooltip(tooltip, geom.cx(hover[0]), Math.max(geom.top, geom.cy(hover[1]) - 40 * geom.k), geom.width);
      if (!fromKeys) {
        px.at((hover[0] * (px.size() - 1)) / Math.max(1, data.nx - 1));
        py.at((hover[1] * (py.size() - 1)) / Math.max(1, data.ny - 1));
      }
      var text = readoutText(out);
      px.text(text);
      py.text(text);
    }

    function hide() {
      hover = null;
      tooltip.hidden = true;
      draw();
    }

    function pointer(event) {
      if (!data || !geom) return;
      var rect = canvas.getBoundingClientRect();
      var fx = (event.clientX - rect.left - geom.left) / geom.plotW;
      var fy = 1 - (event.clientY - rect.top - geom.top) / geom.plotH;
      if (fx < 0 || fx > 1 || fy < 0 || fy > 1) { hide(); return; }
      show(Math.floor(fx * data.nx), Math.floor(fy * data.ny), false);
    }
    canvas.addEventListener("pointermove", pointer);
    canvas.addEventListener("pointerdown", pointer);
    canvas.addEventListener("pointerleave", function (event) { if (event.pointerType !== "touch") hide(); });

    return {
      node: node,
      canvas: canvas,
      probes: [px.node, py.node],
      set: function (d) {
        data = d;
        build();
        px.count(Math.min(d.nx, 101));
        py.count(Math.min(d.ny, 101));
        if (hover) show(hover[0], hover[1], true);
        else {
          draw();
          var t = readoutText(readout(cellIndex(px.pos(), px, d.nx), cellIndex(py.pos(), py, d.ny)));
          px.text(t);
          py.text(t);
        }
      },
      redraw: draw,
      label: function (text) { canvas.setAttribute("aria-label", text.replace(/_/g, " ")); },
      /* Fill a dataTable with a cols × rows sample of the field (fx, fy, fz format x, y and z). */
      table: function (dt, o) {
        if (!data) return;
        o = o || {};
        var pick = function (n, m) { var out = []; for (var i = 0; i < m; i++) out.push(Math.round((i * (n - 1)) / Math.max(1, m - 1))); return out; };
        var xs = pick(data.nx, Math.min(data.nx, o.cols || 6));
        var ys = pick(data.ny, Math.min(data.ny, o.rows || 8)).reverse();
        var fx = o.x || function (v) { return sig(v, 3); };
        var fy = o.y || fx;
        var fz = o.z || fmt;
        var xv = function (ix) { return data.xmin + ((ix + 0.5) / data.nx) * (data.xmax - data.xmin); };
        var yv = function (iy) { return data.ymin + ((iy + 0.5) / data.ny) * (data.ymax - data.ymin); };
        dt.headers([o.corner || opts.yLabel + " \\ " + opts.xLabel].concat(xs.map(function (ix) { return fx(xv(ix)); })));
        dt.rows(ys.map(function (iy) { return { cells: [fy(yv(iy))].concat(xs.map(function (ix) { return fz(data.z[iy * data.nx + ix]); })) }; }));
      }
    };
  }

  /* Point mode of linePlot (scatter only): the hover ring, and the nearest point within 24 px (or null). */
  function hoverRing(ctx, f, pal, k) {
    ctx.save();
    ctx.strokeStyle = pal.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(f.px, f.py, 9 * Math.min(k, 1.5), 0, 2 * Math.PI);
    ctx.stroke();
    ctx.restore();
  }
  function nearest(flat, px, py, k) {
    var best = null, bestD = Math.pow(24 * k, 2);
    flat.forEach(function (f, i) { var d = Math.pow(f.px - px, 2) + Math.pow(f.py - py, 2); if (d < bestD) { bestD = d; best = i; } });
    return best;
  }

  /* Polygon markers for scatter groups and points (unit radius; y down). */
  function ring(n, a, b) {
    for (var p = [], i = 0; i < n; i++) p.push((i % 2 ? b : a) * Math.cos(Math.PI * (2 * i / n - 0.5)), (i % 2 ? b : a) * Math.sin(Math.PI * (2 * i / n - 0.5)));
    return p;
  }
  var SHAPES = {
    triangle: [0, -1.15, 1, 0.75, -1, 0.75], "triangle-down": [0, 1.15, 1, -0.75, -1, -0.75], diamond: [0, -1.2, 1.1, 0, 0, 1.2, -1.1, 0],
    plus: [-0.4, -1.1, 0.4, -1.1, 0.4, -0.4, 1.1, -0.4, 1.1, 0.4, 0.4, 0.4, 0.4, 1.1, -0.4, 1.1, -0.4, 0.4, -1.1, 0.4, -1.1, -0.4, -0.4, -0.4],
    hexagon: ring(6, 1.1, 1.1), star: ring(10, 1.3, 0.55)
  };

  function attach(PG) {
    kit = PG.kit;
    var p = kit.parts;
    el = kit.el; palette = kit.palette; ticks = kit.ticks; sig = kit.sig;
    probe = p.probe; sizeCanvas = p.sizeCanvas; tickLabel = p.tickLabel; line = p.line; fillTooltip = p.fillTooltip;
    placeTooltip = p.placeTooltip; readoutText = p.readoutText; clampTo = p.clampTo;
    kit.heatmap = heatmap;
    kit.layers = { areas: areas, scatter: scatter, ring: hoverRing, nearest: nearest };
    kit.shapes = SHAPES;
    kit.MARKERS = ["circle", "square"].concat(Object.keys(SHAPES));
    return kit;
  }

  return { name: "kit-plots", attach: attach, FIELD: FIELD, SCALE_LIGHT: SCALE_LIGHT, SCALE_DARK: SCALE_DARK };
});
