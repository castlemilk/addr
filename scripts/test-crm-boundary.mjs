// Map editing uses geographic coordinates. The image editor still enforces the scene format limits.
import assert from "node:assert/strict";
import { buildSync } from "esbuild";

const bundle = buildSync({
  stdin: {
    contents: 'export * from "./src/lib/crm-boundary"; export { polygonIssues } from "./src/lib/scene-types";',
    resolveDir: process.cwd(),
  },
  platform: "node", format: "esm", bundle: true, write: false,
});
const { boundaryIssue, readBoundary, exportBoundary, replaceRing, polygonIssues } =
  await import("data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64"));

const circle = (n, radius, x = 0, y = 0) => Array.from({ length: n }, (_, i) => {
  const a = i * Math.PI * 2 / n;
  return [145 + (x + Math.cos(a) * radius) / 88000, -37 + (y + Math.sin(a) * radius) / 111320];
});
const close = ring => [...ring, ring[0]];
const outside = circle(2150, 35), gap = circle(260, 5).reverse();
const shape = { type: "MultiPolygon", coordinates: [[close(outside), close(gap)], [close(circle(5, 3, 50))]] };
const original = readBoundary(JSON.stringify(shape));
assert.deepEqual(exportBoundary(original), shape);
assert.equal(boundaryIssue(original), null);
assert(polygonIssues(outside).length > 0, "the scene format keeps its original point limit");
const crossing = outside.slice();
[crossing[5], crossing[14]] = [crossing[14], crossing[5]];
assert.match(boundaryIssue(replaceRing(original, 0, 0, crossing)), /edges cross/);
assert.match(boundaryIssue(replaceRing(original, 0, 1, circle(260, 6, 33))), /Gap 1 must stay inside/);
assert.match(boundaryIssue(replaceRing(original, 0, 1, [...gap, gap[0]])), /points overlap/);
assert.match(boundaryIssue(replaceRing(original, 1, 0, [[145, -37], [144, -37]])), /three valid/);
assert.deepEqual(exportBoundary(original), shape, "validation never repairs or mutates the import");
const gaps = Array.from({ length: 34 }, (_, i) => circle(5, .3, i - 17, 0));
const multiple = { type: "Polygon", parts: [[circle(100, 30), ...gaps]] };
assert.equal(boundaryIssue(multiple), null);
assert.match(boundaryIssue(replaceRing(multiple, 0, gaps.length, gaps[0])), /overlap/);
assert.equal(readBoundary(JSON.stringify({ type: "Polygon", coordinates: [outside] })), null, "reject unclosed rings");
assert.equal(readBoundary(JSON.stringify({ type: "LineString", coordinates: outside })), null);
assert.equal(readBoundary(JSON.stringify({ type: "Polygon", coordinates: [close([[0,0],[145,-37],[180,91]])] })), null);
console.log("Map boundaries passed round trips, 2,150-point edges, 260-point gaps, 34 gaps, multipart edits and invalid imports.");
