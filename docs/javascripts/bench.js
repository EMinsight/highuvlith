/* bench.js: the home page's bench. The table's rows are drawn by CSS from their own numbers (page_kit.py puts λ and
 * NA on each row, chrome in extra.css); this adds the k₁ slider and keeps the printed half-pitches in step.
 * Without it the table stands as written, at k₁ = 0.35. Exports (window.HUVBench, node): halfPitch, format, mount. */
(function (root, factory) {
  var api = factory();
  if (typeof module === "object" && module.exports) { module.exports = api; return; }
  root.HUVBench = api;
  if (root.document$) root.document$.subscribe(function () { api.mount(root.document); });
  else if (root.document.readyState === "loading") root.document.addEventListener("DOMContentLoaded", function () { api.mount(root.document); });
  else api.mount(root.document);
})(typeof window !== "undefined" ? window : this, function () {
  "use strict";

  var K1 = { min: 0.25, max: 0.8, step: 0.01, value: 0.35 };

  function halfPitch(k1, wavelength, na) { return (k1 * wavelength) / na; }
  function format(nm) { return (nm >= 10 ? String(Math.round(nm + 1e-9)) : nm.toFixed(1)) + " nm"; } // 108.5 rounds up
  /* Where tools have sat: k₁ = R·NA/λ of the vendor-stated resolutions in litho_tools.csv (bench.test.mjs checks it). */
  function say(k1) {
    return k1 <= 0.25 ? "the floor for one exposure" : k1 < 0.29 ? "like an immersion scanner" : k1 < 0.34 ? "like an EUV scanner" :
      k1 < 0.45 ? "like a KrF scanner" : k1 < 0.7 ? "like a 1990s stepper" : "like a 1980s stepper";
  }

  function mount(doc) {
    Array.prototype.forEach.call(doc.querySelectorAll("[data-huv-bench]:not([data-huv-bench-ready])"), function (frame) {
      var table = frame.querySelector("table"), heads = frame.querySelectorAll("th"), head = heads[heads.length - 1];
      var rows = Array.prototype.slice.call(frame.querySelectorAll("tbody tr"));
      frame.setAttribute("data-huv-bench-ready", "true");
      var box = doc.createElement("div"), label = doc.createElement("label"), out = doc.createElement("output"), input = doc.createElement("input");
      box.className = "huv-bench__control";
      label.textContent = "k₁, how hard the process is pushed";
      label.htmlFor = input.id = "huv-bench-k1";
      input.type = "range";
      input.min = K1.min; input.max = K1.max; input.step = K1.step; input.value = K1.value;
      [label, out, input].forEach(function (n) { box.appendChild(n); });
      frame.appendChild(box);
      function draw() {
        var k1 = Number(input.value), text = k1.toFixed(2);
        table.style.setProperty("--huv-k1", k1);
        head.textContent = "Half-pitch at k₁ = " + text;
        out.textContent = text + " · " + say(k1);
        input.setAttribute("aria-valuetext", text + ", " + say(k1));
        input.style.setProperty("--huv-fill", ((k1 - K1.min) / (K1.max - K1.min)) * 100 + "%");
        rows.forEach(function (row) {
          var cells = row.children;
          cells[3].textContent = format(halfPitch(k1, Number(cells[1].textContent), Number(cells[2].textContent)));
        });
      }
      input.addEventListener("input", draw);
      draw();
    });
  }

  return { halfPitch: halfPitch, format: format, say: say, mount: mount };
});
