import { planArea } from "../roof-surface";
import type { MapObject, Origin } from "./types";
import { MAX_CROWN_RADIUS, crownCentre, type CrownPoint, matchCrownPoints, unmeasuredTree } from "./vicmap";

type Curve = { context: number; radii: number[]; percentiles: number[][] };
export type CrownModel = {
  version: "vicmap-crown-v2";
  method: "radius" | "local-size" | "local-area";
  mapScale: { method: "other-crown-median"; minOthers: number };
  range: [number, number];
  annulus: [number, number];
  curves: Curve[];
  bounds: [number, number, number, number];
};
export type CrownFeatures = { radius: number; neighbours: number; sum_r2: number };

/** Drop coincident survey points, even if only one has a usable size. */
function distinctSizes(points: CrownPoint[]) {
  const sizes = new Map<string, CrownPoint | null>();
  for (const point of points) {
    const key = point.xy.join("/");
    const r = point.radius;
    sizes.set(key, sizes.has(key) || r == null || !(r > 0 && r <= MAX_CROWN_RADIUS) ? null : point);
  }
  return [...sizes.values()].filter((p): p is CrownPoint => p != null);
}

/** Match tree_height_data.neighbourhood. Transform to ground metres at the
 * crown so changing map origins does not change the radius or context. */
function features(tree: MapObject, origin: Origin, sizes: CrownPoint[], model: CrownModel) {
  if (tree.reviewed || !unmeasuredTree(tree)) return null;
  const [x, y] = crownCentre(tree);
  const cos = Math.cos(origin.lat * Math.PI / 180);
  const metres = 40075016.686 * cos;
  const northing = Math.asinh(Math.tan(origin.lat * Math.PI / 180)) + y * 2 * Math.PI / metres;
  const scale = 1 / (Math.cosh(northing) * cos);
  const radius = Math.sqrt(planArea(tree.ring, tree.holes) / Math.PI) * scale;
  if (!Number.isFinite(radius) || !(radius > 0)) return null;
  const lon = origin.lon + x * 360 / metres;
  const lat = Math.atan(Math.sinh(northing)) * 180 / Math.PI;
  const [west, south, east, north] = model.bounds;
  const [inner, outer] = model.annulus;
  if (Math.min((lon-west)*cos*scale, (east-lon)*cos*scale, lat-south, north-lat)*111320 <= outer+2) return null;
  let sum = 0, neighbours = 0;
  for (const point of sizes) {
    const d = Math.hypot(point.xy[0]-x, point.xy[1]-y) * scale;
    if (d < inner || d > outer || !point.radius) continue;
    neighbours++;
    sum += point.radius**2;
  }
  return { centre: { lon, lat }, inputs: { radius, neighbours, sum_r2: Math.round(sum * 1e6) / 1e6 } };
}

function interpolate(x: number, knots: number[], values: number[]) {
  const i = knots.findIndex(k => x <= k);
  if (i === -1) return values[values.length - 1];
  if (!i) return values[0];
  const t = (x-knots[i-1]) / (knots[i]-knots[i-1]);
  return values[i-1]*(1-t) + values[i]*t;
}

/** Evaluate the frozen percentile curves. Null keeps the existing height. */
export function predictTreeHeight(model: CrownModel, features: CrownFeatures) {
  const { radius, neighbours, sum_r2 } = features;
  if (!(radius >= model.range[0] && radius <= model.range[1]) ||
      !Number.isInteger(neighbours) || neighbours < 0 || !Number.isFinite(sum_r2) || sum_r2 < 0) return null;
  const context = model.method === "local-size" ? Math.sqrt(sum_r2 / Math.max(1, neighbours))
    : model.method === "local-area" ? sum_r2 : 0;
  const centres = model.curves.map(c => c.context);
  const [low, median, high] = [0,1,2].map(k => interpolate(context, centres,
    model.curves.map(c => interpolate(radius, c.radii, c.percentiles[k]))));
  return { height: Math.round(Math.max(2, Math.min(24, median)) * 10) / 10, low, high };
}

/**
 * Estimate on a complete registered frame, before any viewport culling.
 * Vicmap and image segmentation draw different crown extents. Estimate their
 * relative scale using only other, unambiguous crowns from the same capture.
 * A tree without a survey match can still receive an estimate.
 */
export function estimateFrame(model: CrownModel, origin: Origin, objects: MapObject[], points: CrownPoint[]) {
  if (model.version !== "vicmap-crown-v2" || model.mapScale?.method !== "other-crown-median" ||
      !Number.isInteger(model.mapScale.minOthers) || model.mapScale.minOthers < 5) {
    throw new Error("Unsupported tree height model");
  }
  const sizes = distinctSizes(points);
  const matches = matchCrownPoints(objects, points);
  const inputs = new Map<MapObject, { centre: Origin; inputs: CrownFeatures }>();
  const anchors = new Map<MapObject, number>();
  for (const tree of objects) {
    const row = features(tree, origin, sizes, model);
    if (!row) continue;
    inputs.set(tree, row);
    const r = matches.get(tree)?.radius;
    if (r && r <= MAX_CROWN_RADIUS) anchors.set(tree, r / row.inputs.radius);
  }
  const ordered = [...anchors].sort((a, b) => a[1] - b[1]);
  const estimates = new Map<MapObject, {
    centre: Origin;
    inputs: CrownFeatures;
    others: number;
    scale: number | null;
    prediction: ReturnType<typeof predictTreeHeight>;
  }>();
  for (const [tree, row] of inputs) {
    const ratios = ordered.filter(([other]) => other.scene === tree.scene && other.id !== tree.id);
    const n = ratios.length;
    const scale = n < model.mapScale.minOthers ? null
      : (ratios[Math.floor((n-1)/2)][1] + ratios[Math.floor(n/2)][1]) / 2;
    const prediction = scale == null ? null : predictTreeHeight(model, { ...row.inputs, radius: row.inputs.radius * scale });
    estimates.set(tree, { ...row, others: n, scale, prediction });
  }
  return estimates;
}
