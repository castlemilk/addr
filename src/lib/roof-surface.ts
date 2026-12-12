import type { Deep3DBuildingData } from "./deep-3d-model";
import { convexIntersection } from "./polygon-clipping";
import {
  buildRoofSections, buildRooflineMesh, roofWalls, triangulateFootprint, triangulateRoofFace, type RoofRing, type RooflinePart,
} from "./roof-geometry";
import { ringArea, type ScenePoint } from "./scene-types";

const cross = (a: ScenePoint, b: ScenePoint, c: ScenePoint) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
const bounds = (ring: RoofRing) => {
  const x = ring.map(p => p[0]), y = ring.map(p => p[1]);
  return { x0: Math.min(...x), x1: Math.max(...x), y0: Math.min(...y), y1: Math.max(...y) };
};
type Bounds = ReturnType<typeof bounds>;
const intersects = (a: Bounds, b: Bounds) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

export function planArea(ring: RoofRing, holes: RoofRing[] = []) {
  return ringArea(ring) - holes.reduce((area, hole) => area + ringArea(hole), 0);
}

/** Prepare the first shape once for comparisons against multiple footprints. */
export function overlapArea(ring: RoofRing, holes: RoofRing[]) {
  const box = bounds(ring);
  const source = triangulateFootprint(ring, holes);
  const triangles = source.triangles.map(face => {
    const points = face.map(i => source.points[i]);
    return { points, box: bounds(points) };
  });
  return (other: RoofRing, gaps: RoofRing[] = [], stopAt = Infinity) => {
    if (!intersects(box, bounds(other))) return 0;
    const target = triangulateFootprint(other, gaps);
    let common = 0;
    for (const face of target.triangles) {
      const patch = face.map(i => target.points[i]);
      const patchBox = bounds(patch);
      for (const triangle of triangles) {
        if (!intersects(triangle.box, patchBox)) continue;
        common += ringArea(convexIntersection(patch, triangle.points));
        if (common >= stopAt) return common;
      }
    }
    return common;
  };
}

/** Suppress a tile copy of the selected roof, without removing an adjacent
 * garage or a building inside a courtyard merely because its centre is near. */
export function replacementTest(ring: RoofRing, holes: RoofRing[]) {
  const common = overlapArea(ring, holes);
  const area = planArea(ring, holes);
  return (other: RoofRing, gaps: RoofRing[] = []) => {
    const threshold = Math.min(area, planArea(other, gaps)) * .5;
    return threshold > 0 && common(other, gaps, threshold) >= threshold;
  };
}

/** Address rings were serialised to whole centimetres, while plane coordinates
 * retained full precision. Prefer the exact corner before projecting onto an edge.
 * Half a centimetre in each axis is at most 7.1 mm. */
function weld(p: ScenePoint, boundaries: RoofRing[]) {
  let best = p, distance = .0071;
  for (const boundary of boundaries) for (const vertex of boundary) {
    const d = Math.hypot(vertex[0] - p[0], vertex[1] - p[1]);
    if (d < distance) { best = vertex; distance = d; }
  }
  if (best !== p) return best;
  for (const boundary of boundaries) {
    for (let i = 0; i < boundary.length; i++) {
      const a = boundary[i], b = boundary[(i + 1) % boundary.length];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)));
      const x = a[0] + t * dx, y = a[1] + t * dy;
      const d = Math.hypot(x - p[0], y - p[1]);
      if (d < distance) { best = [x, y]; distance = d; }
    }
  }
  return best;
}

/** Test actual projected coverage, not metadata or just the sum of areas.
 * A duplicated face must never compensate for a hole on the other side.
 * Retained faces crossing a courtyard are trimmed in XY and lifted on their
 * original plane. No linework is moved to another object's boundary. */
export function registeredRoofFaces(ring: RoofRing, holes: RoofRing[], parts: RooflinePart[]) {
  if (!parts.length || parts.length > 300) return null;
  const target = planArea(ring, holes);
  const boundaries = [ring, ...holes];
  // A georeferenced scene is already full precision. Snapping a genuine
  // junction a few mm from a courtyard can move a corner across another face.
  const rounded = boundaries.every(boundary => boundary.every(p =>
    p.every(n => Math.abs(n * 100 - Math.round(n * 100)) < 1e-7)));
  const footprint = triangulateFootprint(ring, holes);
  const base = footprint.triangles.map(indices => {
    const points = indices.map(i => footprint.points[i]);
    return { points, box: bounds(points) };
  });
  const patches: RooflinePart[] = [];
  const previous: { points: RoofRing; box: Bounds }[] = [];
  let covered = 0, outside = 0;
  // Permit rounding at shared endpoints, never a missing section of roof.
  const tolerance = Math.max(.00001, target * .000001);
  for (const part of parts) {
    if (!Array.isArray(part.ring) || part.ring.length < 3 || part.ring.length > 300 ||
        !Array.isArray(part.z) || part.ring.length !== part.z.length ||
        !part.z.every(z => Number.isFinite(z) && z > 0 && z <= 150) ||
        !part.ring.every(p => p.length === 2 && p.every(Number.isFinite))) return null;
    const polygon = rounded ? part.ring.map(p => weld(p, boundaries)) : part.ring;
    const triangles = triangulateRoofFace(polygon, part.z);
    for (const indices of triangles) {
      if (previous.length > 1500) return null;
      const points = indices.map(i => polygon[i]), z = indices.map(i => part.z[i]);
      const [a, b, c] = points, denominator = cross(a, b, c);
      const area = Math.abs(denominator) / 2;
      if (area < 1e-8) continue;
      const dx = ((z[1] - z[0]) * (c[1] - a[1]) - (z[2] - z[0]) * (b[1] - a[1])) / denominator;
      const dy = ((b[0] - a[0]) * (z[2] - z[0]) - (c[0] - a[0]) * (z[1] - z[0])) / denominator;
      if (Math.hypot(dx, dy) > Math.tan(70 * Math.PI / 180)) {
        if (area <= tolerance) continue;
        return null;
      }
      const box = bounds(points);
      for (const other of previous) {
        if (intersects(other.box, box) && ringArea(convexIntersection(other.points, points)) > 1e-7) return null;
      }
      previous.push({ points, box });
      const clipped: RooflinePart[] = [];
      let inside = 0;
      for (const triangle of base) {
        if (!intersects(triangle.box, box)) continue;
        const patch = convexIntersection(triangle.points, points);
        const size = ringArea(patch);
        if (size < 1e-10) continue;
        inside += size;
        clipped.push({ ring: patch, z: patch.map(p => z[0] + dx * (p[0] - a[0]) + dy * (p[1] - a[1])) });
      }
      covered += inside;
      outside += Math.max(0, area - inside);
      // Avoid additional triangulation edges on faces already inside the roof.
      if (Math.abs(area - inside) < 1e-9) patches.push({ ring: points, z });
      else patches.push(...clipped);
    }
  }
  const voidArea = holes.reduce((area, hole) => area + ringArea(hole), 0);
  if (!patches.length || Math.abs(target - covered) > tolerance || outside > voidArea + tolerance) return null;
  return patches;
}

export function roofMeasurements(roof: number[]) {
  let plan = 0, surface = 0, volume = 0, pitch = 0, peak = 0;
  for (let i = 0; i < roof.length; i += 9) {
    const [x, y, z, bx, by, bz, cx, cy, cz] = roof.slice(i, i + 9);
    const projected = Math.abs((bx - x) * (cy - y) - (by - y) * (cx - x)) / 2;
    if (projected < 1e-10) continue; // A vertical step is not part of the roof covering.
    const nx = (by - y) * (cz - z) - (bz - z) * (cy - y);
    const ny = (bz - z) * (cx - x) - (bx - x) * (cz - z);
    const slope = Math.hypot(nx, ny) / 2;
    plan += projected;
    surface += Math.hypot(projected, slope);
    volume += projected * (z + bz + cz) / 3;
    pitch += projected * Math.atan2(slope, projected);
    peak = Math.max(peak, z, bz, cz);
  }
  return { plan, surface, volume, pitch: plan ? pitch * 180 / Math.PI / plan : 0, peak };
}

/** A height trial stretches the actual folds around the eaves. Only a change
 * of roof family calls for fitting a new shape to the footprint. */
export function previewBuilding(
  building: Deep3DBuildingData, trial: Pick<Deep3DBuildingData, "roofType" | "eaveHeight" | "ridgeHeight">,
): Deep3DBuildingData {
  const rise = building.ridgeHeight - building.eaveHeight;
  const next = trial.ridgeHeight - trial.eaveHeight;
  const scale = rise > 0 ? next / rise : 1;
  const keepFaces = trial.roofType === building.roofType && (rise > 0 || next === 0);
  const rooflineParts = keepFaces ? building.rooflineParts?.map(part => ({
    ...part, z: part.z.map(z => trial.eaveHeight + (z - building.eaveHeight) * scale),
  })) : null;
  return { ...building, ...trial, height: trial.ridgeHeight, rooflineParts };
}

/** Both the selected map mesh and Studio use this exact local-metre surface. */
export function buildingSurface(building: Deep3DBuildingData, baseDrop = 0) {
  const { ringMeters: ring, holesMeters: holes = [], eaveHeight: eave, ridgeHeight: ridge, roofType } = building;
  const faces = registeredRoofFaces(ring, holes, building.rooflineParts ?? []);
  const mesh = faces ? {
    roof: buildRooflineMesh(faces),
    wall: roofWalls(ring, holes, -baseDrop, eave, faces),
  } : buildRoofSections({ ring, holes, eave, ridge, roofType, ridgeAngleDeg: building.ridgeAngle, baseDrop });
  return { ...mesh, registered: !!faces, measurements: roofMeasurements(mesh.roof) };
}
