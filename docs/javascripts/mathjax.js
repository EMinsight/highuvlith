/* MathJax configuration and on-demand loader for pymdownx.arithmatex (generic mode),
   following the Material for MkDocs recipe. arithmatex wraps math in .arithmatex spans/divs
   using \( \) and \[ \] delimiters; only those elements are typeset. MathJax itself (pinned
   below, about 1 MB) is not in extra_javascript: this file requests it only when the page,
   or a page reached by instant navigation, contains .arithmatex. */
var HUV_MATHJAX_SRC = "https://unpkg.com/mathjax@3.2.2/es5/tex-mml-chtml.js";

/* MathJax does not line-break inline formulas, and Material hides page-level horizontal
   overflow, so an inline formula wider than its text block (a long expression on a phone)
   would be cut off. Give only those formulas a horizontal scroller (.huv-math-scroll in
   extra.css). The natural width is read from MathJax's own container, which the scroller
   does not shrink, so re-measuring after a resize is stable. */
function huvFitInlineMath() {
  document.querySelectorAll(".md-typeset span.arithmatex").forEach(function (span) {
    var formula = span.querySelector("mjx-container");
    var block = span.closest("p, li, td, th, dd, figcaption, .admonition, details") || span.parentElement;
    if (!formula || !block) return;
    var style = window.getComputedStyle(block);
    var room = block.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    span.classList.toggle("huv-math-scroll", formula.getBoundingClientRect().width > room + 1);
  });
}

/* Display math (div.arithmatex) scrolls sideways with the site-wide overflow cue of
   layout.js (window.huvMarkOverflow, owner G0b, DESIGN §4.9): data-huv-overflow="true",
   tabindex and a name while the typeset block is wider than the column. Both are run
   after the initial typeset and after every instant-navigation re-typeset. */
function huvAfterTypeset() {
  huvFitInlineMath();
  if (typeof window.huvMarkOverflow === "function") window.huvMarkOverflow();
}

window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  },
  startup: {
    pageReady: function () {
      return window.MathJax.startup.defaultPageReady().then(huvAfterTypeset);
    }
  }
};

/* One pass per page: the initial page and every instant-navigation swap. MathJax's startup
   typesets whatever page is current when it finishes loading, so a page is typeset exactly
   once: by startup (first page with math) or by typesetPromise (every later one). Typesetting
   a page twice would re-render MathJax's hidden assistive MathML and make screen readers
   announce each equation twice. */
var huvMathRequested = false;
function huvMathPage() {
  if (!document.querySelector(".arithmatex")) return;
  var mj = window.MathJax;
  if (mj && mj.startup && mj.startup.output && mj.typesetPromise) {
    mj.startup.output.clearCache();
    mj.typesetClear();
    mj.texReset();
    mj.typesetPromise().then(huvAfterTypeset);
  } else if (!huvMathRequested) {
    huvMathRequested = true;
    var script = document.createElement("script");
    script.src = HUV_MATHJAX_SRC;
    script.async = true;
    document.head.appendChild(script);
  }
}

if (typeof document$ !== "undefined") {
  document$.subscribe(huvMathPage);
} else if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", huvMathPage);
} else {
  huvMathPage();
}

(function () {
  var timer = null;
  window.addEventListener("resize", function () {
    window.clearTimeout(timer);
    timer = window.setTimeout(huvFitInlineMath, 200);
  });
})();
