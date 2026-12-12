import { ShapeUtils, Vector2 } from "three";

/**
 * Shared roof geometry: fits planes to an extracted roof footprint (metres, x=east,
 * y=north) and emits vertex positions (east, north, up)
 * for walls and pitched/flat roof planes. Used by the MapLibre RealRoofLayer
 * and the Deep 3D Studio so both render the same building shape.
 */

export type RoofRing = [number, number][];

/**
 * Roof surface materials to mesh colours. Only corrections set a material
 * today (e.g. terracotta red tile via the CRM roof override); everything
 * else falls back to the caller's type/palette colour. A future pipeline
 * imagery-hue pass can extend this registry without touching the renderers.
 */
export const ROOF_MATERIAL_COLORS: Record<string, number> = {
  terracotta: 0xa84a2d,
};

export function roofColorFor(
  material: string | null | undefined,
  fallback: number
): number {
  if (!material) return fallback;
  return ROOF_MATERIAL_COLORS[material.trim().toLowerCase()] ?? fallback;
}

export function minAreaRect(ring: RoofRing): { angle: number; aspect: number } {
  let best = { area: Infinity, angle: 0, aspect: 1 };
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const theta = Math.atan2(b[1] - a[1], b[0] - a[0]);
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const [x, y] of ring) {
      const rx = x * cos + y * sin;
      const ry = -x * sin + y * cos;
      minX = Math.min(minX, rx);
      maxX = Math.max(maxX, rx);
      minY = Math.min(minY, ry);
      maxY = Math.max(maxY, ry);
    }
    const width = maxX - minX;
    const height = maxY - minY;
    const area = width * height;
    if (area < best.area) {
      const longSide = Math.max(width, height);
      const shortSide = Math.max(0.5, Math.min(width, height));
      best = {
        area,
        angle: width >= height ? theta : theta + Math.PI / 2,
        aspect: longSide / shortSide,
      };
    }
  }
  return best;
}

export function minAreaRectRing(ring: RoofRing): RoofRing {
  let best: {
    area: number;
    corners: [number, number][];
  } | null = null;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const theta = Math.atan2(b[1] - a[1], b[0] - a[0]);
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const [x, y] of ring) {
      const rx = x * cos + y * sin;
      const ry = -x * sin + y * cos;
      minX = Math.min(minX, rx);
      maxX = Math.max(maxX, rx);
      minY = Math.min(minY, ry);
      maxY = Math.max(maxY, ry);
    }
    const area = (maxX - minX) * (maxY - minY);
    if (!best || area < best.area) {
      const corners: [number, number][] = [
        [minX, minY],
        [maxX, minY],
        [maxX, maxY],
        [minX, maxY],
      ].map(([rx, ry]) => [
        rx * cos - ry * sin,
        rx * sin + ry * cos,
      ]) as [number, number][];
      best = { area, corners };
    }
  }
  return best ? best.corners : ring;
}

export function triangulateRing(points: { x: number; y: number }[]): [number, number, number][] {
  // Quantised partition junctions may duplicate consecutive vertices. The old
  // ear clipper treated those duplicates as points inside every candidate ear,
  // stopped early, and silently left most of the roof unrendered.
  const indices: number[] = [];
  for (let i = 0; i < points.length; i++) {
    const point = points[i];
    if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) return [];
    const previous = points[indices[indices.length - 1]];
    if (!previous || Math.hypot(point.x - previous.x, point.y - previous.y) > 1e-8) indices.push(i);
  }
  if (indices.length > 2) {
    const first = points[indices[0]], last = points[indices[indices.length - 1]];
    if (Math.hypot(first.x - last.x, first.y - last.y) < 1e-8) indices.pop();
  }
  if (indices.length < 3) return [];
  const contour = indices.map(index => new Vector2(points[index].x, points[index].y));
  return ShapeUtils.triangulateShape(contour, []).map(([a, b, c]) => [indices[a], indices[b], indices[c]]);
}

/** Triangulate a footprint without covering courtyard or occlusion gaps. */
export function triangulateFootprint(ring: RoofRing, holes: RoofRing[] = []) {
  if (!holes.length) return { points: ring, triangles: triangulateRing(ring.map(([x,y]) => ({ x,y }))) };
  // ShapeUtils removes a repeated last point. Open each contour before
  // flattening or all following hole indices move by one.
  const rings = [ring, ...holes].map(boundary => {
    const last = boundary[boundary.length - 1];
    return last && last[0] === boundary[0][0] && last[1] === boundary[0][1] ? boundary.slice(0,-1) : boundary;
  });
  const contours = rings.map(boundary => boundary.map(p => new Vector2(...p)));
  const triangles = ShapeUtils.triangulateShape(contours[0], contours.slice(1)) as [number,number,number][];
  return { points: rings.flat(), triangles };
}

export function buildWallStrip(
  ring: RoofRing,
  base: number,
  top: number,
  parts: RooflinePart[] = []
): number[] {
  const positions: number[] = [];
  const signedArea = ring.reduce((sum, p, i) => sum + p[0] * ring[(i + 1) % ring.length][1] - ring[(i + 1) % ring.length][0] * p[1], 0);
  const boundary = signedArea < 0 ? [...ring].reverse() : ring;
  for (let i = 0; i < boundary.length; i++) {
    const [x1, y1] = boundary[i];
    const [x2, y2] = boundary[(i + 1) % boundary.length];
    const dx = x2 - x1, dy = y2 - y1, length2 = dx * dx + dy * dy;
    if (length2 < 1e-12) continue;
    const edges: { t1: number; t2: number; z1: number; z2: number }[] = [];
    const breaks = [0, 1];
    for (const part of parts) {
      if (part.ring.length !== part.z.length) continue;
      for (let j = 0; j < part.ring.length; j++) {
        const a = part.ring[j], b = part.ring[(j + 1) % part.ring.length];
        if (![...a, ...b, part.z[j], part.z[(j + 1) % part.z.length]].every(Number.isFinite)) continue;
        const distance = (p: number[]) => Math.abs(dx * (p[1] - y1) - dy * (p[0] - x1)) / Math.sqrt(length2);
        if (distance(a) > 1e-4 || distance(b) > 1e-4) continue;
        const t1 = ((a[0] - x1) * dx + (a[1] - y1) * dy) / length2;
        const t2 = ((b[0] - x1) * dx + (b[1] - y1) * dy) / length2;
        if (Math.abs(t1 - t2) < 1e-8 || Math.max(t1, t2) < 0 || Math.min(t1, t2) > 1) continue;
        edges.push({ t1, t2, z1: part.z[j], z2: part.z[(j + 1) % part.z.length] });
        breaks.push(Math.max(0, Math.min(1, t1)), Math.max(0, Math.min(1, t2)));
      }
    }
    const sorted = [...new Set(breaks)].sort((a, b) => a - b);
    for (let j = 0; j < sorted.length - 1; j++) {
      const a = sorted[j], b = sorted[j + 1], mid = (a + b) / 2;
      if (b - a < 1e-8) continue;
      const edge = edges.find(e => mid >= Math.min(e.t1, e.t2) - 1e-8 && mid <= Math.max(e.t1, e.t2) + 1e-8);
      const height = (t: number) => edge ? edge.z1 + (edge.z2 - edge.z1) * (t - edge.t1) / (edge.t2 - edge.t1) : top;
      const ax = x1 + a * dx, ay = y1 + a * dy, bx = x1 + b * dx, by = y1 + b * dy;
      const az = Math.max(base, height(a)), bz = Math.max(base, height(b));
      positions.push(ax, ay, base, bx, by, base, bx, by, bz);
      positions.push(ax, ay, base, bx, by, bz, ax, ay, az);
    }
  }
  return positions;
}

export interface RooflinePart {
  ring: RoofRing;
  z: number[];
  kind?: string;
  slope_deg?: number;
}

/** A single plane can have two lobes touching at a roof junction. Earcut
 * expects simple contours, so split there first, without inventing a new XYZ.
 * Both the XY location and interpolated height must agree to a micrometre. */
export function triangulateRoofFace(ring: RoofRing, z: number[]) {
  const faces: [number, number, number][] = [];
  const pending = [ring.map((_, i) => i)];
  while (pending.length) {
    const indices = pending.pop()!;
    const n = indices.length;
    if (n < 3) continue;
    let split = false;
    for (let i = 0; i < n && !split && n >= 4; i++) {
      const k = indices[i], p = ring[k];
      for (let offset = 1; offset < n - 1; offset++) {
        const j = (i + offset) % n;
        const from = indices[j], to = indices[(j + 1) % n];
        const a = ring[from], b = ring[to];
        const dx = b[0] - a[0], dy = b[1] - a[1];
        const t = ((p[0]-a[0])*dx + (p[1]-a[1])*dy) / (dx*dx + dy*dy);
        if (!(t > 1e-8 && t < 1 - 1e-8) ||
            Math.hypot(p[0] - a[0] - t*dx, p[1] - a[1] - t*dy) > 1e-6 ||
            Math.abs(z[k] - z[from] - t*(z[to] - z[from])) > 1e-6) continue;
        const rotated = indices.slice(i).concat(indices.slice(0, i));
        pending.push(rotated.slice(0,offset+1), [k, ...rotated.slice(offset+1)]);
        split = true;
        break;
      }
    }
    if (split) continue;
    const contour = indices.map(i => ({ x: ring[i][0], y: ring[i][1] }));
    for (const [a,b,c] of triangulateRing(contour)) faces.push([indices[a], indices[b], indices[c]]);
  }
  return faces;
}

/**
 * Builds per-plane roof surfaces from a roofline partition: each part ring is
 * triangulated (earcut-style, concave-safe) and lifted to its per-vertex plane
 * heights. Where adjacent parts meet with a vertical step delta, vertical connector
 * quads are generated to produce a watertight LoD2 solid model.
 * Positions are metres, x east / y north / z up.
 */
export function buildRooflineMesh(parts: RooflinePart[], connectSteps = true): number[] {
  const roof: number[] = [];
  const normalizedParts: { ring: RoofRing; z: number[] }[] = [];

  for (const part of parts) {
    if (part.ring.length < 3 || part.ring.length !== part.z.length) continue;
    let signedArea = 0;
    for (let i = 0; i < part.ring.length; i++) {
      const [x1, y1] = part.ring[i];
      const [x2, y2] = part.ring[(i + 1) % part.ring.length];
      signedArea += x1 * y2 - x2 * y1;
    }
    const flip = signedArea < 0;
    const ring = flip ? [...part.ring].reverse() : part.ring;
    const z = flip ? [...part.z].reverse() : part.z;
    normalizedParts.push({ ring, z });

    const faces = triangulateRoofFace(ring, z);
    for (const [a, b, c] of faces) {
      roof.push(ring[a][0], ring[a][1], z[a]);
      roof.push(ring[b][0], ring[b][1], z[b]);
      roof.push(ring[c][0], ring[c][1], z[c]);
    }
  }

  if (connectSteps) addRoofSteps(roof, normalizedParts);
  return roof;
}

/** Close only a shared interval of two opposite edges. A ridge can end
 * halfway along its neighbour after a plane is cut to a courtyard. Matching
 * whole edges by endpoint proximity misses those joins and bridges gaps. */
function addRoofSteps(roof: number[], faces: RooflinePart[]) {
  const edges = faces.flatMap(({ring, z}, face) => ring.map(([x,y], i) => {
    const j = (i+1) % ring.length;
    const [ex,ey] = ring[j];
    return { x, y, dx: ex-x, dy: ey-y, z: z[i], dz: z[j]-z[i], face,
      left: Math.min(x,ex), right: Math.max(x,ex), bottom: Math.min(y,ey), top: Math.max(y,ey) };
  })).sort((a,b) => a.left-b.left);
  const tolerance = 1e-6;
  for (let i = 0; i < edges.length; i++) {
    const a = edges[i];
    const length = Math.hypot(a.dx, a.dy);
    if (length < tolerance) continue;
    for (let j = i+1; j < edges.length; j++) {
      const b = edges[j];
      if (b.left > a.right + tolerance) break;
      if (b.face === a.face || b.top < a.bottom - tolerance || b.bottom > a.top + tolerance) continue;
      const dot = a.dx*b.dx + a.dy*b.dy;
      if (dot >= 0) continue;
      const cross = a.dx*(b.y-a.y) - a.dy*(b.x-a.x);
      if (Math.abs(cross) > tolerance*length || Math.abs(cross + a.dx*b.dy - a.dy*b.dx) > tolerance*length) continue;
      // Parameterise both height profiles on edge A, then compare on their overlap.
      const t = (a.dx*(b.x-a.x) + a.dy*(b.y-a.y)) / (length*length);
      const span = dot / (length*length);
      const start = Math.max(0, t + span), end = Math.min(1, t);
      if ((end-start)*length <= tolerance) continue;
      const at = (u: number) => ({
        x: a.x+a.dx*u, y: a.y+a.dy*u, first: a.z + u*a.dz, second: b.z + (u-t)*b.dz/span,
      });
      const left = at(start), right = at(end);
      const l = left.first-left.second, r = right.first-right.second;
      if (Math.max(Math.abs(l), Math.abs(r)) < .001) continue;
      // If the two pitches exchange sides, split at their meeting point.
      const cuts = l*r < 0 ? [left, at(start+(end-start)*l/(l-r)), right] : [left,right];
      for (let k = 1; k < cuts.length; k++) {
        const p = cuts[k-1], q = cuts[k];
        const [u,v] = p.first+q.first >= p.second+q.second ? [p,q] : [q,p];
        const bottom = Math.min(u.first,u.second), top = Math.max(u.first,u.second);
        const low = Math.min(v.first,v.second), high = Math.max(v.first,v.second);
        if (high-low > tolerance) roof.push(u.x,u.y,bottom, v.x,v.y,low, v.x,v.y,high);
        if (top-bottom > tolerance) roof.push(u.x,u.y,bottom, v.x,v.y,high, u.x,u.y,top);
      }
    }
  }
}

export interface RoofSectionOptions {
  ring: RoofRing;
  eave: number;
  ridge: number;
  roofType: string;
  ridgeAngleDeg: number | null;
  holes?: RoofRing[];
  /** Extends walls below ground so sloped terrain never shows a gap. */
  baseDrop?: number;
}

/** Clip one convex patch to a half-plane. Cutting the footprint before lifting
 * it keeps every gable end, courtyard and small return on the original eaves. */
function below(polygon: RoofRing, difference: (point: RoofRing[number]) => number): RoofRing {
  const out: RoofRing = [];
  for (let i = 0; i < polygon.length; i++) {
    const a = polygon[i], b = polygon[(i + 1) % polygon.length];
    const da = difference(a), db = difference(b);
    if (da <= 0) out.push(a);
    if (da * db < 0) {
      const t = da / (da - db);
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
  }
  return out;
}

/** A continuous fallback for footprints without registered roof planes.
 * The fitted axes define pitches only. Never substitute the support rectangle
 * for the actual silhouette, or build a separate pyramid on each convex piece. */
function fittedParts({ ring, holes = [], eave, ridge, roofType, ridgeAngleDeg }: RoofSectionOptions) {
  const { points, triangles } = triangulateFootprint(ring, holes);
  const level = roofType === "flat" || ridge - eave < .05;
  const angle = ridgeAngleDeg !== null && Number.isFinite(ridgeAngleDeg)
    ? ridgeAngleDeg * Math.PI / 180 : minAreaRect(ring).angle;
  const cos = Math.cos(angle), sin = Math.sin(angle);
  type Plane = (point: RoofRing[number]) => number;
  const across: Plane = ([x, y]) => -x * sin + y * cos;
  const along: Plane = ([x, y]) => x * cos + y * sin;
  const planes: Plane[] = [];
  if (level) planes.push(() => ridge);
  else {
    const axes = roofType === "gabled" ? [across] : [across, along];
    const limits = axes.map(axis => {
      const values = ring.map(axis);
      return { axis, lo: Math.min(...values), hi: Math.max(...values) };
    });
    const slope = (ridge - eave) * 2 / Math.max(.01, Math.min(...limits.map(l => l.hi - l.lo)));
    for (const { axis, lo, hi } of limits) {
      planes.push(p => eave + (axis(p) - lo) * slope, p => eave + (hi - axis(p)) * slope);
    }
  }
  const parts: RooflinePart[] = [];
  for (const indices of triangles) {
    const triangle = indices.map(index => points[index]);
    for (const plane of planes) {
      let patch = triangle;
      for (const other of planes) {
        if (plane !== other) patch = below(patch, p => plane(p) - other(p));
        if (patch.length < 3) break;
      }
      if (patch.length >= 3) parts.push({ ring: patch, z: patch.map(plane) });
    }
  }
  return parts;
}

/** Keep the courtyard normals facing the void irrespective of source winding. */
export function roofWalls(ring: RoofRing, holes: RoofRing[], base: number, eave: number, parts: RooflinePart[]) {
  const walls = buildWallStrip(ring, base, eave, parts);
  for (const hole of holes) {
    const inner = buildWallStrip(hole, base, eave, parts);
    for (let i = 0; i < inner.length; i += 9) {
      walls.push(...inner.slice(i + 6, i + 9), ...inner.slice(i + 3, i + 6), ...inner.slice(i, i + 3));
    }
  }
  return walls;
}

export function buildRoofSections(options: RoofSectionOptions) {
  const { ring, holes = [], eave, baseDrop = 0 } = options;
  if (ring.length < 3) return { wall: [], roof: [] };
  const parts = fittedParts(options);
  return {
    wall: roofWalls(ring, holes, -baseDrop, eave, parts),
    roof: buildRooflineMesh(parts, false),
  };
}
