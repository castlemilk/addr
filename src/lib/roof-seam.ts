import type { RooflinePart, RoofRing } from "./roof-geometry";
import { pointOnBoundary } from "./roof-annotations";
import { overlapArea, registeredRoofFaces } from "./roof-surface";
import { metricPolygonIssues, ringArea } from "./scene-types";

/** A straight seam is determined by the two common XYZ endpoints of distinct
 * planes. Accept just one unshared bend on either side, never a branch, step,
 * non-planar surface or change to an external edge. */
function join(a: RooflinePart, b: RooflinePart, shared: number[], parts: RooflinePart[], outline: RoofRing) {
  const ends = shared.flatMap((j,i) => j < 0 ? [] : [i]);
  if (ends.length !== 2) return;
  const [p,q] = ends;
  const [x,y] = a.ring[p], dx = a.ring[q][0] - x, dy = a.ring[q][1] - y;
  const length = Math.hypot(dx,dy);
  if (length < .01) return;

  function straighten(face: RooflinePart, start: number, end: number) {
    const n = face.ring.length;
    // A quadrilateral has two possible paths of length two. Do not guess.
    if (n < 5 || metricPolygonIssues(face.ring, []).length) return;
    const i = (start + 2) % n === end ? (start + 1) % n
      : (end + 2) % n === start ? (end + 1) % n : -1;
    if (i < 0) return;
    const bend = face.ring[i];
    if (pointOnBoundary(bend, outline, 1e-6) ||
        parts.some(other => other !== face && pointOnBoundary(bend, other.ring, 1e-6))) return;
    // In a frame along the join, height across it must have one constant slope.
    const points = face.ring.map(([u,v], j) => {
      const t = ((u-x)*dx + (v-y)*dy) / (length*length);
      const d = ((v-y)*dx - (u-x)*dy) / length;
      return { t, d, rise: face.z[j] - a.z[p] - t*(a.z[q] - a.z[p]) };
    });
    if (points[i].t <= 0 || points[i].t >= 1 || Math.abs(points[i].d) > .5) return;
    const far = points.reduce((one,two) => Math.abs(one.d) > Math.abs(two.d) ? one : two);
    const slope = far.rise / far.d;
    if (!Number.isFinite(slope) || points.some(pt => Math.abs(pt.rise - pt.d*slope) > 1e-6)) return;
    const ring = face.ring.filter((_,j) => i !== j);
    if (metricPolygonIssues(ring, []).length) return;
    return { slope, face: { ...face, ring, z: face.z.filter((_,j) => i !== j) } };
  }

  const one = straighten(a, p, q), two = straighten(b, shared[p], shared[q]);
  if (!one || !two || Math.abs(one.slope - two.slope) < .001) return;
  return [one.face, two.face];
}

/** Only for unedited automatic detections. A sliver between two independently
 * fitted edges needn't discard every other fitted plane. Verify the union
 * before and after, then rerun the full coverage, pitch and overlap checks. */
export function reconcileRoofSeam(ring: RoofRing, parts: RooflinePart[]) {
  if (parts.length < 2 || parts.length > 300) return;
  const area = ringArea(ring);
  const excess = parts.reduce((n, f) => n + ringArea(f.ring), 0) - area;
  if (!(excess > Math.max(.00001, area*1e-6) && excess <= Math.min(.1, area*.001))) return;
  if (parts.some(f => f.ring.length > 300 || f.ring.length !== f.z.length ||
      f.z.some(z => !Number.isFinite(z) || z <= 0 || z > 150))) return;
  const keys = parts.map(f => f.ring.map(([x,y],i) => [x,y,f.z[i]].join(",")));
  const indices = keys.map(group => new Map(group.map((key,i) => [key,i])));
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      const a = parts[i], b = parts[j];
      const shared = keys[i].map(key => indices[j].get(key) ?? -1);
      const joined = join(a, b, shared, parts, ring);
      if (!joined) continue;
      const overlap = overlapArea(a.ring, [])(b.ring);
      if (Math.abs(overlap - excess) > 1e-6) continue;
      const after = parts.slice();
      [after[i], after[j]] = joined;
      if (!registeredRoofFaces(ring, [], after)) continue;
      // Both originals must be subsets of the new, disjoint pair, and the
      // new pair must have exactly the area of the original union.
      const [u,v] = joined.map(f => f.ring);
      const union = ringArea(a.ring) + ringArea(b.ring) - overlap;
      if (Math.abs(ringArea(u) + ringArea(v) - union) > 1e-6) continue;
      if ([a,b].every(f => {
        const inside = overlapArea(f.ring, []);
        return Math.abs(inside(u) + inside(v) - ringArea(f.ring)) < 1e-6;
      })) return after;
    }
  }
}
