// Geographic contracts between the selected address, the map and the Three.js viewport.
// Synthetic metre offsets and tile windows only. No imagery requests or external data.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import ts from "typescript";

function load(name, modules = {}) {
  const code = ts.transpileModule(readFileSync(`src/lib/${name}.ts`, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const exports = {};
  new Function("exports", "require", code)(exports, id => modules[id]);
  return exports;
}
const model = load("deep-3d-model");
const { studioFrame, depthWindow, sunDirection } = load("studio-site", { "./deep-3d-model": model, "./local-mercator":load("local-mercator") });
const near = (actual, expected) => assert(Math.abs(expected - actual) < 1e-7, `${actual} != ${expected}`);
const centroid = { lat: -37.79, lon: 145.31 };
const site = { lat: -37.7901, lon: 145.3101, building: {
  centroid, widthMeters: 25, depthMeters: 10, ringMeters: [[0, 0], [25, 0], [25, 10], [0, 10]],
} };
const metres = 40075016.686 * Math.cos(centroid.lat * Math.PI / 180);
const north = Math.log(Math.tan(Math.PI/4 + centroid.lat * Math.PI/360));
const ring = (x, y, r) => [[x,y],[x+r,y],[x+r,y+r],[x,y+r],[x,y]].map(([e,n]) => [
  centroid.lon + e * 360 / metres, Math.atan(Math.exp(north + n*2*Math.PI/metres))*360/Math.PI - 90,
]);
const polygon = (role, coordinates, type = "Polygon") => ({ properties: { role }, geometry: { type, coordinates } });
const parcel = polygon("property", [ring(-15,-15,30), ring(-5,-5,3)]);
const trees = polygon("canopy", [[ring(1,2,3), ring(2,3,1)], [ring(-10,-12,3)]], "MultiPolygon");
const invalid = polygon("canopy", [ring(1,2,3).slice(0,-1)]);
const distant = polygon("canopy", [ring(120,5,2)]);
const fixture = { ...site, outlines: { features: [parcel, trees, invalid, distant] } };
const frame = studioFrame(fixture);
assert.equal(frame.lat, centroid.lat);
assert.equal(frame.lon, centroid.lon);
assert.equal(frame.zoom, 19);
near(frame.scale * frame.width, 32);
near(frame.footprint.ring[2][0], .5 + 25 / frame.width);
near(frame.footprint.ring[2][1], .5 - 10 / frame.width);
assert.equal(frame.parcel.length, 2, "keep the interior ring");
assert.equal(frame.crowns.length, 2, "unclosed and distant polygons are skipped");
assert.equal(frame.crowns[0].length, 2);
assert.equal(frame.crowns[0][0].length, 4, "no redundant closure vertex");
near(frame.crowns[0][0][0][0], 1);
near(frame.crowns[0][0][0][1], 2);
near(frame.crowns[1][0][0][0], -10);
assert.equal(studioFrame({ ...site, outlines: { features: [parcel, parcel] } }).parcel.length, 0, "never guess between lots");
assert.deepEqual(studioFrame({ ...fixture, building: { ...site.building, parcelRingMeters: site.building.ringMeters } }).parcel,
  [site.building.ringMeters], "prefer an explicitly associated parcel");
const imagery = studioFrame({ ...fixture, building: null });
assert.equal(imagery.lat, site.lat);
assert.equal(imagery.footprint, undefined);
assert.equal(imagery.crowns.length, 2, "registered trees remain available without a roof");
assert.equal(imagery.parcel.length, 2);
const large = studioFrame({ ...site, building: { ...site.building, widthMeters: 110 } });
assert(large.zoom < frame.zoom && large.width >= 110 * 1.8);

const level = frame.zoom - 1;
const { x, y } = model.latLonToTile(frame.lat, frame.lon, level);
const { window } = depthWindow(frame, { marginFraction: 0.125 });
near(window.span, .8);
const projectedX = (frame.lon + 180) * 2 ** level / 360;
const projectedY = (1 - Math.asinh(Math.tan(frame.lat * Math.PI / 180)) / Math.PI) * 2 ** (level - 1);
near(x + (window.x + window.span / 2) * 1.25 - .125, projectedX);
near(y + (window.y + window.span / 2) * 1.25 - .125, projectedY);
near(depthWindow(frame, {}).window.span, 1 / (1 + 2 * 32 / 512));
for (const [az, el, expected] of [
  [0,0,[0,0,-1]], [90,0,[1,0,0]], [180,0,[0,0,1]], [270,0,[-1,0,0]], [110,90,[0,1,0]],
]) sunDirection(az, el).forEach((value, i) => near(value, expected[i]));
near(Math.hypot(...sunDirection(30, 55)), 1);
console.log("Verified Studio dimensions, metre offsets, crown polygons, lot provenance, depth margins and sun direction.");
