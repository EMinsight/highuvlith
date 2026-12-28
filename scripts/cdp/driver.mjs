// Minimal Chrome DevTools Protocol driver for headless site QA.
//
// No npm dependencies: it uses Node's global fetch and WebSocket (Node >= 22). Chrome is
// found through $CHROME, then the usual install paths and PATH names (findChrome()).
//
//   import { launch } from "./driver.mjs";
//   const page = await launch({ width: 1280, height: 900, dark: false });
//   await page.navigate("http://127.0.0.1:8793/highuvlith/");
//   await page.settle();                                   // load + MathJax + mermaid + images
//   const title = await page.evaluate("document.title");   // any expression; promises awaited
//   await page.setMedia({ reducedMotion: true });          // prefers-reduced-motion: reduce
//   await page.setMedia({ media: "print" });               // print emulation
//   await page.screenshot("/tmp/page.png", { full: true });
//   await page.close();
//
// Console errors/warnings, uncaught exceptions and failed network requests are collected
// in page.log (and printed when { verbose: true }); page.resetLog() clears it per page.

import { spawn } from "node:child_process";
import { accessSync, constants, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";

const CHROME_CANDIDATES = [
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Chromium.app/Contents/MacOS/Chromium",
  "/usr/bin/google-chrome",
  "/usr/bin/google-chrome-stable",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/opt/google/chrome/chrome",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
];
const CHROME_NAMES = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"];

function executable(p) {
  try { accessSync(p, constants.X_OK); return true; } catch { return false; }
}

/** The Chrome binary to use: $CHROME, a known install path, or a PATH name. */
export function findChrome() {
  if (process.env.CHROME && executable(process.env.CHROME)) return process.env.CHROME;
  for (const p of CHROME_CANDIDATES) if (executable(p)) return p;
  const dirs = (process.env.PATH || "").split(delimiter).filter(Boolean);
  for (const name of CHROME_NAMES) for (const dir of dirs) {
    const p = join(dir, name);
    if (executable(p)) return p;
  }
  return null;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** A command without an answer after this long fails under its own name: a hung page must not hang the run. */
const ANSWER_MS = 180000;

// Whatever ends the script (an error, Ctrl+C, a job's time limit) also ends the browsers it started.
const running = new Map();   // child process -> its profile folder
function endBrowsers() {
  for (const [chrome, profile] of running) {
    chrome.kill("SIGKILL");
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 2 }); } catch { /* best effort */ }
  }
  running.clear();
}
let watching = false;
function endBrowsersOnExit() {
  if (watching) return;
  watching = true;
  process.on("exit", endBrowsers);
  for (const [signal, number] of [["SIGHUP", 1], ["SIGINT", 2], ["SIGTERM", 15]]) process.once(signal, () => process.exit(128 + number));
}

const NAMED_KEYS = {
  Enter: [13, "Enter", "\r"], Tab: [9, "Tab"], Escape: [27, "Escape"], Backspace: [8, "Backspace"], Delete: [46, "Delete"],
  " ": [32, "Space", " "], Space: [32, "Space", " "], ArrowLeft: [37, "ArrowLeft"], ArrowUp: [38, "ArrowUp"],
  ArrowRight: [39, "ArrowRight"], ArrowDown: [40, "ArrowDown"], Home: [36, "Home"], End: [35, "End"],
  PageUp: [33, "PageUp"], PageDown: [34, "PageDown"],
};
const PUNCT = { "/": [191, "Slash"], ".": [190, "Period"], ",": [188, "Comma"], "-": [189, "Minus"], "=": [187, "Equal"], ";": [186, "Semicolon"] };

/** key name -> { key, code, vk, text } for Input.dispatchKeyEvent (exported for the tests). */
export function keyInfo(key) {
  if (NAMED_KEYS[key]) { const [vk, code, text] = NAMED_KEYS[key]; return { key: key === "Space" ? " " : key, code, vk, text }; }
  if (/^[a-z]$/i.test(key)) return { key, code: "Key" + key.toUpperCase(), vk: key.toUpperCase().charCodeAt(0), text: key };
  if (/^[0-9]$/.test(key)) return { key, code: "Digit" + key, vk: key.charCodeAt(0), text: key };
  if (PUNCT[key]) return { key, code: PUNCT[key][1], vk: PUNCT[key][0], text: key };
  return { key, code: key, vk: 0, text: key.length === 1 ? key : undefined };
}

/** Launch headless Chrome and attach to its first page target. */
export async function launch(opts = {}) {
  const width = opts.width || 1280, height = opts.height || 900;
  const chromePath = opts.chrome || findChrome();
  if (!chromePath) throw new Error("Chrome not found: set $CHROME to the browser binary");
  const profile = mkdtempSync(join(tmpdir(), "huv-cdp-"));
  const args = [
    "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
    "--disable-extensions", "--disable-background-networking", "--disable-sync",
    "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--hide-scrollbars",
    `--window-size=${width},${height}`,
  ];
  if (process.env.CI || process.env.CHROME_NO_SANDBOX || (process.getuid && process.getuid() === 0)) {
    args.push("--no-sandbox", "--disable-dev-shm-usage");
  }
  args.push("about:blank");
  const chrome = spawn(chromePath, args, { stdio: "ignore" });
  running.set(chrome, profile);
  endBrowsersOnExit();
  let port = 0;
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 150 && !port; i++) {
    if (existsSync(portFile)) {
      const first = readFileSync(portFile, "utf8").split("\n")[0].trim();
      port = Number(first) || 0;
    }
    if (!port) await sleep(100);
  }
  let targets = null;
  for (let i = 0; i < 100 && port; i++) {
    try {
      targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      if (targets.some((t) => t.type === "page")) break;
    } catch { /* not up yet */ }
    await sleep(100);
  }
  if (!port || !targets || !targets.some((t) => t.type === "page")) {
    chrome.kill();
    running.delete(chrome);
    rmSync(profile, { recursive: true, force: true });
    throw new Error(`Chrome did not expose a DevTools page (${chromePath})`);
  }
  const target = targets.find((t) => t.type === "page");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", (e) => reject(new Error(`DevTools websocket: ${e.message || e}`)), { once: true });
  });

  let seq = 0;
  const pending = new Map();
  const loadWaiters = [];
  const log = [], requests = [];
  const verbose = !!opts.verbose;
  const note = (line) => { log.push(line); if (verbose) console.log(line); };
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
    switch (msg.method) {
      case "Page.loadEventFired":
        while (loadWaiters.length) loadWaiters.shift()();
        break;
      case "Network.requestWillBeSent":
        requests.push(msg.params.request.url);
        break;
      case "Runtime.consoleAPICalled":
        if (["error", "warning", "assert"].includes(msg.params.type)) {
          const text = msg.params.args.map((a) => a.value ?? a.description ?? "").join(" ");
          note(`console.${msg.params.type}: ${text.slice(0, 300)}`);
        }
        break;
      case "Runtime.exceptionThrown": {
        const d = msg.params.exceptionDetails;
        const where = d.url ? ` (${d.url}:${d.lineNumber})` : "";
        note(`EXCEPTION: ${((d.exception && d.exception.description) || d.text || "").slice(0, 300)}${where}`);
        break;
      }
      case "Log.entryAdded": {
        const e = msg.params.entry;
        if (["error", "warning"].includes(e.level)) note(`log.${e.level}: ${e.text} ${e.url || ""}`.slice(0, 300));
        break;
      }
      default:
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++seq;
    const late = setTimeout(() => { pending.delete(id); reject(new Error(`${method}: no answer within ${ANSWER_MS / 1000} s`)); }, ANSWER_MS);
    late.unref();
    pending.set(id, (m) => { clearTimeout(late); if (m.error) reject(new Error(`${method}: ${JSON.stringify(m.error)}`)); else resolve(m.result); });
    ws.send(JSON.stringify({ id, method, params }));
  });
  ws.addEventListener("close", () => {
    const open = [...pending.values()];
    pending.clear();
    for (const answer of open) answer({ error: "the browser closed the connection" });
  });

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Log.enable");
  await send("Network.enable");

  const state = { width, height, mobile: !!opts.mobile, scheme: opts.dark ? "dark" : "light", reduced: !!opts.reducedMotion, media: opts.media || "" };
  async function applyViewport() {
    await send("Emulation.setDeviceMetricsOverride", { width: state.width, height: state.height, deviceScaleFactor: 1, mobile: state.mobile });
    await send("Emulation.setTouchEmulationEnabled", { enabled: state.mobile });
  }
  async function applyMedia() {
    await send("Emulation.setEmulatedMedia", {
      media: state.media,
      features: [
        { name: "prefers-color-scheme", value: state.scheme },
        { name: "prefers-reduced-motion", value: state.reduced ? "reduce" : "no-preference" },
      ],
    });
  }
  await applyViewport();
  await applyMedia();

  const page = {
    chromePath,
    log,
    requests,
    state,
    send,
    resetLog() { log.length = 0; requests.length = 0; },
    /** Change the viewport; { width, height, mobile }. */
    async setViewport(v) { Object.assign(state, v); await applyViewport(); },
    /** Change emulated media; { dark, reducedMotion, media } ("print" | "screen" | ""). */
    async setMedia(m) {
      if (m.dark !== undefined) state.scheme = m.dark ? "dark" : "light";
      if (m.reducedMotion !== undefined) state.reduced = !!m.reducedMotion;
      if (m.media !== undefined) state.media = m.media || "";
      await applyMedia();
    },
    /** Navigate and wait for the load event (timeout in ms). */
    async navigate(url, timeout = 20000) {
      const loaded = new Promise((r) => loadWaiters.push(r));
      await send("Page.navigate", { url });
      let timer;
      const ok = await Promise.race([loaded.then(() => true), new Promise((r) => { timer = setTimeout(() => r(false), timeout); })]);
      clearTimeout(timer);
      if (!ok) note(`warn: load event timeout for ${url}`);
      return ok;
    },
    /** Evaluate an expression in the page (promises awaited, value returned by JSON). */
    async evaluate(expression) {
      const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      if (r.exceptionDetails) {
        const d = r.exceptionDetails;
        throw new Error(`evaluate: ${(d.exception && d.exception.description) || d.text}`);
      }
      return r.result.value;
    },
    /** Wait until the page is quiet: readyState complete, MathJax typeset, mermaid rendered,
     *  images decoded (each with its own timeout), then `extra` ms. A flowchart in a closed <details> is drawn
     *  when that is opened; `folds` opens each once and closes it again, so that a broken one shows up. */
    async settle({ extra = 300, timeout = 8000, folds = false } = {}) {
      await page.evaluate(`(async () => {
        const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
        const until = async (test, limit) => { const t0 = Date.now(); while (!test() && Date.now() - t0 < limit) await sleep(100); };
        if (document.readyState !== "complete") await new Promise((r) => window.addEventListener("load", r, { once: true }));
        if (window.MathJax && MathJax.startup && MathJax.startup.promise) { try { await MathJax.startup.promise; } catch (e) {} }
        await until(() => ![...document.querySelectorAll(".arithmatex")].some((e) => !e.querySelector("mjx-container") && /\\\\[(\\[]/.test(e.textContent)), ${timeout});
        const closed = ${folds} ? [...document.querySelectorAll("details:not([open])")].filter((d) => d.querySelector("pre.mermaid")) : [];
        closed.forEach((d) => { d.open = true; });
        await until(() => ![...document.querySelectorAll("pre.mermaid")].some((p) => !p.closest("details:not([open])")), ${timeout});
        closed.forEach((d) => { d.open = false; });
        const imgs = [...document.images].filter((i) => !i.complete && i.loading !== "lazy");
        await Promise.race([Promise.all(imgs.map((i) => new Promise((r) => { i.addEventListener("load", r, { once: true }); i.addEventListener("error", r, { once: true }); }))), sleep(${timeout})]);
        await sleep(${extra});
        return true;
      })()`);
    },
    async scrollTo(y) { await page.evaluate(`window.scrollTo(0, ${Number(y) || 0})`); await sleep(150); },
    async click(x, y) {
      await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
      await send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
      await send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
    },
    async mouse(x, y) { await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y }); },
    /** A real key press: rawKeyDown with code and keyCode, a char event for printable keys (and Enter), keyUp.
     *  A bare { type: "keyDown", key } never activates a focused button with Enter or Space and types
     *  nothing. mods: CDP modifier bits (1 Alt, 2 Ctrl, 4 Meta, 8 Shift).
     *  Headless Chrome over CDP schedules no animation frame after a key press that types a character (Enter,
     *  Space, letters) until something forces one, so a handler that defers its update to requestAnimationFrame
     *  looks as if it never ran, which reads as a keyboard defect of the page. A 1×1 screenshot forces that frame;
     *  a requestAnimationFrame scheduled from Runtime.evaluate does not. { frame: false } skips it. */
    async key(key, mods = 0, { frame = true } = {}) {
      const k = keyInfo(key);
      const base = { key: k.key, code: k.code, windowsVirtualKeyCode: k.vk, nativeVirtualKeyCode: k.vk, modifiers: mods };
      await send("Input.dispatchKeyEvent", { type: "rawKeyDown", ...base });
      if (k.text && !(mods & 7)) await send("Input.dispatchKeyEvent", { type: "char", ...base, text: k.text, unmodifiedText: k.text });
      await send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
      if (frame) await send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: 1, height: 1, scale: 1 } });
    },
    /** PNG screenshot; { full: true } captures the whole document (height capped at 30000). */
    async screenshot(path, { full = false } = {}) {
      let restore = false;
      if (full) {
        const m = await send("Page.getLayoutMetrics");
        const h = Math.min(Math.ceil((m.cssContentSize || m.contentSize).height), 30000);
        await send("Emulation.setDeviceMetricsOverride", { width: state.width, height: h, deviceScaleFactor: 1, mobile: state.mobile });
        await sleep(300);
        restore = true;
      }
      const shot = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full });
      writeFileSync(path, Buffer.from(shot.data, "base64"));
      if (restore) { await applyViewport(); await sleep(100); }
      return path;
    },
    async close() {
      try { ws.close(); } catch { /* already closed */ }
      chrome.kill();
      running.delete(chrome);
      await sleep(100);
      try { rmSync(profile, { recursive: true, force: true }); } catch { /* best effort */ }
    },
  };
  return page;
}
