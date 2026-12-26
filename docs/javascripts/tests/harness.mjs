// Shared harness for explorer tests (work/explore/KIT.md §9): mounts an explorer module on the DOM shim the way
// explore-loader.js does on the site (fresh playground.js, kit-plots.js when meta.needs has "plots", the fallback
// figure before the placeholder), plus small helpers to drive controls and read tiles.
//
// Exports: js(name), Physics, freshKit(opts) -> env + PG, mountExplorer(file, opts) -> env + { PG, kit, mod, root,
//   figure }, input(env, el, value), change(env, el, value), click(env, el), key(env, el, key, extra),
//   field(root, label) -> the range (or select / checkbox) whose label starts with `label`, tiles(root) -> { label: value }.
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { dirname, isAbsolute, join } from "node:path";
import { createWindow, h } from "./dom.test.mjs";

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));

export const js = (name) => join(here, "..", name);
export const Physics = require(js("huv-physics.js"));

/* A window with HUVPhysics and a freshly required playground.js (module state is per require). */
export function freshKit(opts) {
  const env = createWindow(Object.assign({ physics: Physics }, opts || {}));
  delete require.cache[require.resolve(js("playground.js"))];
  const PG = require(js("playground.js"));
  return Object.assign(env, { PG });
}

/* mountExplorer("explore/window.js", { search: "?calc=window&scenario=x", width: 900, figure: true }) */
export function mountExplorer(file, opts = {}) {
  const env = freshKit(opts);
  const path = isAbsolute(file) ? file : js(file);
  delete require.cache[require.resolve(path)];
  const mod = require(path);
  if (((mod.meta && mod.meta.needs) || []).includes("plots")) require(js("explore/kit-plots.js")).attach(env.PG);
  const { doc, body, win } = env;
  const figure = opts.figure === false ? null : h(doc, "figure", null, [h(doc, "img", { src: "fallback-light.svg#gh-light-mode-only", alt: "fallback" })]);
  const root = h(doc, "div", { class: "huv-calc", "data-huv-calc": mod.name }, [h(doc, "noscript", null, ["needs JavaScript"])]);
  root.clientWidth = opts.width || 900;
  if (figure) body.appendChild(figure);
  body.appendChild(root);
  win.location.search = opts.search || "";
  env.PG.install(win);
  env.PG.register(mod.name, mod.init, mod.meta);
  win.flushFrames();
  return Object.assign(env, { kit: env.PG.kit, mod, root, figure });
}

export function input(env, el, value) {
  el.value = String(value);
  el.dispatchEvent(new env.win.Event("input"));
  env.win.flushFrames();
}

export function change(env, el, value) {
  if (value !== undefined) { if (el.type === "checkbox") el.checked = !!value; else el.value = String(value); }
  el.dispatchEvent(new env.win.Event("change"));
  env.win.flushFrames();
}

export function click(env, el) {
  el.dispatchEvent(new env.win.Event("click"));
  env.win.flushFrames();
}

export function key(env, el, name, extra) {
  el.dispatchEvent(new env.win.Event("keydown", Object.assign({ key: name }, extra || {})));
  env.win.flushFrames();
}

/* The control whose visible label starts with `label` (range for sliders, else the select or checkbox). */
export function field(root, label) {
  const lab = root.querySelectorAll("form.huv-calc__controls label").find((l) => l.textContent.startsWith(label));
  if (!lab) throw new Error("no control labelled " + label);
  const box = lab.parentNode;
  return box.querySelector("input[type='range']") || box.querySelector("select") || box.querySelector("input");
}

export function tiles(root) {
  return Object.fromEntries(root.querySelectorAll(".huv-tiles > li").map((li) => [li.querySelector(".huv-tile__label").textContent, li.querySelector(".huv-tile__value").textContent]));
}
