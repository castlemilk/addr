// Exercise the real layer lifecycle without a GPU. Only the renderer, map
// instance and browser animation queue are substitutes.
import assert from "node:assert/strict";
import { buildSync } from "esbuild";
import * as maplibre from "maplibre-gl";
import * as three from "three";

const code = buildSync({
  entryPoints: ["src/lib/real-roof-layer.ts"],
  external: ["maplibre-gl", "three"],
  platform: "node", format: "cjs", bundle: true, write: false,
}).outputFiles[0].text;

let created = 0, disposed = 0, queries = 0, nextFrame = 0;
const frames = new Map();
class Renderer {
  shadowMap = {};
  constructor() { created++; }
  dispose() { disposed++; }
}
const modules = { "maplibre-gl": maplibre, three: { ...three, WebGLRenderer: Renderer } };
const target = { exports: {} };
new Function("require", "module", "exports", "requestAnimationFrame", "cancelAnimationFrame", code)(
  name => modules[name], target, target.exports,
  callback => { frames.set(nextFrame, callback); return nextFrame++; },
  handle => frames.delete(handle),
);
function renderFrame() {
  const pending = [...frames.values()];
  frames.clear();
  for (const callback of pending) callback();
}

const layer = new target.exports.RealRoofLayer();
let attached = true;
const map = {
  getCanvas: () => ({}),
  getLayer: () => attached ? layer : undefined,
  getCenter: () => ({ lng: 145, lat: -37 }),
  triggerRepaint() {},
  querySourceFeatures() {
    assert(attached, "must never read a detached map style");
    queries++;
    return [];
  },
};
layer.onAdd(map, {});
layer.setAddressRecords([]);
layer.setSceneCoverage([]);
assert.equal(frames.size, 1, "updates share a frame, including frame zero");
attached = false;
renderFrame();
assert.equal(queries, 0);

// A full style replacement can re-add the layer without calling onRemove.
attached = true;
layer.onAdd(map, {});
assert.equal(disposed, 1);
layer.setVisible(true);
layer.rebuild();
renderFrame();
assert.equal(queries, 1, "an immediate rebuild satisfies the pending frame");
layer.setAddressRecords([]);
assert.equal(frames.size, 1);
layer.onRemove();
layer.setSceneCoverage([]);
assert.equal(frames.size, 0, "leaving the map cancels redraws");
layer.onRemove();
assert.equal(created, disposed, "all renderers released exactly once");
console.log("Roof layer passed frame coalescing, style replacement, cancellation and renderer cleanup.");
