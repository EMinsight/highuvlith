/* Mermaid diagrams: the library the site serves, and wide diagrams that stay readable.
 *
 * Material fetches mermaid from a CDN unless window.mermaid exists. The stand-in below takes its
 * place: it keeps the configuration and loads the vendored file (scripts/vendor_js.py) when the
 * first diagram asks to be rendered. The library then replaces the stand-in. Most flowcharts lie in a
 * closed <details>: they are drawn, and the library is fetched for them, when a reader opens one.
 *
 * Material renders each diagram into a closed shadow root, and mermaid scales the SVG
 * down to the column width, so a long left-to-right flowchart ends up with unreadable
 * text. This script wraps every rendered diagram in a .huv-diagram container (see
 * extra.css) and, when the fitted diagram would be drawn at less than MIN_SCALE of its
 * natural size, gives it a minimum width (at most MAX_STRETCH column widths) so it
 * scrolls sideways instead of shrinking.
 * The natural size is measured from outside the shadow root by briefly letting the
 * diagram grow to its full width. The overflow cue (data-huv-overflow, tabindex,
 * aria-label, the "scrolls →" label drawn by extra.css) is left to layout.js
 * (window.huvMarkOverflow) after every fit; the tabindex/aria-label fallback below
 * runs only when layout.js is absent.
 */
(function () {
  "use strict";

  if (typeof window.mermaid === "undefined" && document.currentScript) {
    var source = new URL("../assets/vendor/mermaid-11.17.2/mermaid.min.js", document.currentScript.src).href;
    var config = {}, library = null;
    // Nodes get the thin grey line of the arrows instead of one as bright as their text, and the words on an
    // arrow lose mermaid's half-transparent backing, whose edges showed as a faint frame around them. A group of nodes
    // is a dashed outline, not a second box behind the boxes.
    var CALM = ".node :is(rect,polygon,circle,ellipse,path){stroke:var(--md-mermaid-edge-color)}.labelBkg{background-color:transparent}" +
      ".cluster rect{fill:none;stroke:var(--md-mermaid-edge-color);stroke-dasharray:2 4}";
    // A drawing's words are the size of a caption, not of running text, and its boxes stand closer than mermaid's
    // own spacing puts them: a flowchart of five boxes is an aside, not a poster. A line of a label is broken where
    // its author broke it, unless it is longer than wrappingWidth. mermaid measures in pixels.
    var FLOW = { nodeSpacing: 28, rankSpacing: 34, padding: 10, diagramPadding: 4, wrappingWidth: 260, subGraphTitleMargin: { top: 6, bottom: 8 } };
    window.mermaid = {
      initialize: function (options) {
        config = Object.assign({}, options, {
          themeCSS: (options.themeCSS || "") + CALM,
          themeVariables: Object.assign({}, options.themeVariables, { fontSize: captionSize() }),
          flowchart: Object.assign({}, options.flowchart, FLOW)
        });
      },
      render: function (id, text) {
        return unfolded(text).then(function () {
          library = library || new Promise(function (resolve, reject) {
            var script = document.createElement("script");
            script.src = source;
            script.onload = function () { window.mermaid.initialize(config); resolve(window.mermaid); };
            script.onerror = function () { reject(new Error("mermaid did not load; the diagram stays as text")); };
            document.head.appendChild(script);
          });
          return library;
        }).then(function (mermaid) { return mermaid.render(id, text); });
      }
    };
  }

  /* Resolves once no closed <details> holds the diagram with this source; never, if the page is left before. */
  function unfolded(text) {
    var pre = Array.prototype.filter.call(document.querySelectorAll("pre.mermaid"), function (p) { return p.textContent === text; })[0];
    function folded() { return pre && pre.closest("details:not([open])"); }
    if (!folded()) return Promise.resolve();
    return new Promise(function (resolve) {
      document.addEventListener("toggle", function check() {
        var here = document.contains(pre);
        if (here && folded()) return;
        document.removeEventListener("toggle", check, true);
        if (here) resolve();
      }, true);
    });
  }

  function captionSize() {
    return Math.round(parseFloat(getComputedStyle(document.documentElement).fontSize) * 0.72) + "px";
  }

  var MIN_SCALE = 0.88; // smallest drawing scale before the diagram scrolls instead: its words stay at the size of a label
  var MAX_STRETCH = 4; // never make a diagram wider than this many column widths
  var observer = null;
  var resizer = typeof ResizeObserver === "function"
    ? new ResizeObserver(function (entries) {
        entries.forEach(function (entry) { fit(entry.target); });
      })
    : null;

  function fit(box) {
    var host = box.firstElementChild;
    if (!host) return;
    host.style.minWidth = "";
    var fitted = host.getBoundingClientRect();
    if (fitted.height > 0 && fitted.width > 0) {
      host.style.width = "10000px"; // wider than any diagram: the SVG stops at its natural size
      var natural = host.getBoundingClientRect().height;
      host.style.width = "";
      var scale = fitted.height / natural;
      if (natural > 0 && scale < MIN_SCALE - 0.01) {
        var width = Math.min((fitted.width * MIN_SCALE) / scale, box.clientWidth * MAX_STRETCH);
        if (width > box.clientWidth + 1) host.style.minWidth = Math.ceil(width) + "px";
      }
    }
    if (typeof window.huvMarkOverflow === "function") {
      window.huvMarkOverflow(box);
    } else if (box.scrollWidth > box.clientWidth + 1) {
      box.setAttribute("tabindex", "0");
      box.setAttribute("aria-label", "Diagram (scrolls sideways)");
    } else {
      box.removeAttribute("tabindex");
      box.setAttribute("aria-label", "Diagram");
    }
  }

  function wrap(host) {
    var parent = host.parentElement;
    if (!parent || parent.classList.contains("huv-diagram")) return;
    var box = document.createElement("div");
    box.className = "huv-diagram";
    box.setAttribute("role", "group");
    parent.insertBefore(box, host);
    box.appendChild(host);
    if (resizer) resizer.observe(box);
    fit(box);
  }

  function scan(root) {
    if (root.matches && root.matches("div.mermaid")) {
      wrap(root);
      return;
    }
    if (root.querySelectorAll) root.querySelectorAll("div.mermaid").forEach(wrap);
  }

  function init() {
    var content = document.querySelector(".md-content") || document.body;
    if (observer) observer.disconnect();
    scan(content);
    observer = new MutationObserver(function (records) {
      records.forEach(function (record) {
        record.addedNodes.forEach(function (node) {
          if (node.nodeType === 1) scan(node);
        });
      });
    });
    observer.observe(content, { childList: true, subtree: true });
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
