import { DatabaseSync } from "node:sqlite";
import path from "node:path";
import { pointInRoof } from "../roof-annotations";
import { planArea } from "../roof-surface";
import { pointSegmentDistance } from "../scene-initial-view";
import type { ScenePoint } from "../scene-types";
import { registration } from "../studio-site";
import { extent } from "./coverage";
import { DETAIL_RADIUS, VICMAP_TREES, type MapObject, type Origin, type SurveyMarker } from "./types";

type RecordPoint = { ufi: string; radius: number | null; height: number | null };
type Point = RecordPoint & { xy: ScenePoint };
export type CrownPoint = Omit<Point, "height">;

/** Local import only. An absent or incompatible comparison survey must never
 * prevent the map from showing the actual photographic outlines. */
function surveyWindow(origin: Origin,
  file = path.join(process.cwd(), "data/vicmap/tree-urban-mooroolbark.sqlite")) {
  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(file, { readOnly: true });
    if (db.prepare("PRAGMA user_version").get()?.user_version !== 1) return;
    const details = db.prepare("SELECT details FROM provenance").get()?.details;
    if (typeof details !== "string") return;
    const meta = JSON.parse(details);
    if (meta.source !== VICMAP_TREES || meta.sourceId !== "ANZVI0008103701" ||
        meta.sourceDates?.join("/") !== "2019-10-23/2019-11-05" || meta.heightId !== "ANZVI0008103503" ||
        meta.heightDates?.join("/") !== "2017-11-28/2018-10-27" ||
        !Array.isArray(meta.bounds) || meta.bounds.length !== 4 || !meta.bounds.every(Number.isFinite)) return;
    const [west,south,east,north] = meta.bounds as number[];
    if (west < -180 || east > 180 || south <= -90 || north >= 90 || west >= east || south >= north) return;
    const { lat, lon } = origin;
    const dy = (DETAIL_RADIUS+50)/111320, dx = dy/Math.cos(lat*Math.PI/180);
    const rows = db.prepare(`SELECT ufi,lon,lat,radius,height FROM tree
      WHERE lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?`).all(lon-dx,lon+dx,lat-dy,lat+dy) as (Origin & RecordPoint)[];
    // The WFS import admits a small rounding margin at the tile edge.
    // An inconsistent window cannot support a complete patch statistic.
    if (rows.some(row => !/^[a-f0-9]{32}$/.test(row.ufi) ||
        !Number.isFinite(row.lon) || !Number.isFinite(row.lat) ||
        row.lon < west-.0001 || row.lon > east+.0001 || row.lat < south-.0001 || row.lat > north+.0001)) return;
    const points = rows.map((row): Point => {
      const { dx, dy } = registration(row,lon,lat);
      return { ufi:row.ufi, radius:row.radius, height:row.height, xy:[dx,dy] };
    });
    const sw = registration({ lon:west, lat:south },lon,lat);
    const ne = registration({ lon:east, lat:north },lon,lat);
    return { points, bounds: { left:sw.dx, bottom:sw.dy, right:ne.dx, top:ne.dy } };
  } catch {
    return;
  } finally { db?.close(); }
}

export function treePoints(origin: Origin, file?: string): Point[] {
  return surveyWindow(origin,file)?.points ?? [];
}

// The local tree model admits radii up to 25 m. This is a display
// limit, not a biological upper bound. It does not depend on which
// optional historical data happens to be loaded at the map centre.
export const MAX_CROWN_RADIUS = 25;

export function canopyPatch(tree: MapObject) {
  return !tree.reviewed && unmeasuredTree(tree) &&
    planArea(tree.ring, tree.holes) > Math.PI * MAX_CROWN_RADIUS ** 2;
}

function usableHeight(p: Point): p is Point & { height: number } {
  return typeof p.height === "number" && p.height >= 1.5 && p.height <= 45;
}

/** The comparison survey is a separate layer. A dot does not establish
 * ownership, survival or a one-to-one correspondence with a crown. */
export function surveyMarkers(points: Point[]): SurveyMarker[] {
  return points.filter((p): p is SurveyMarker => usableHeight(p) &&
    typeof p.radius === "number" && p.radius > 0 && p.radius <= MAX_CROWN_RADIUS &&
    Math.hypot(...p.xy) <= DETAIL_RADIUS);
}

// Only summarise an outline entirely inside both the import and the
// displayed survey radius. A partial ring would under-count its records.
export function patchHeights(tree: MapObject, survey: SurveyMarker[],
  bounds: { left:number; bottom:number; right:number; top:number }): MapObject["patchHeights"] {
  if (!tree.canopyPatch || tree.ring.some(([x,y])=> x < bounds.left || x > bounds.right ||
      y < bounds.bottom || y > bounds.top || Math.hypot(x,y) > DETAIL_RADIUS)) return;
  const heights = survey.filter(p => pointInRoof(p.xy,tree.ring,tree.holes,0))
    .map(p => p.height).sort((a,b)=>a-b);
  const count = heights.length;
  if (!count) return;
  const median = (heights[Math.floor(count/2)] + heights[Math.floor((count-1)/2)])/2;
  return { count, low:heights[0], median, high:heights[count-1] };
}

export function treeEvidence(origin: Origin, objects: MapObject[]) {
  const sample = surveyWindow(origin);
  if (!sample) return { objects };
  const survey = surveyMarkers(sample.points);
  const matched = matchHeights(objects,sample.points);
  return { survey, objects: matched.map(tree => {
    const summary = patchHeights(tree,survey,sample.bounds);
    return summary ? { ...tree, patchHeights:summary } : tree;
  }) };
}

// Area-weighted centre, independent of ring orientation and sampling density.
export function crownCentre(tree: MapObject): ScenePoint {
  let x=0, y=0, weight=0;
  for (const ring of [tree.ring,...tree.holes]) {
    let u=0, v=0, area=0;
    for (let i=0; i<ring.length; i++) {
      const [a,b]=ring[i], [c,d]=ring[(i+1)%ring.length], cross=a*d-b*c;
      u+=(a+c)*cross;
      v+=(b+d)*cross;
      area+=cross;
    }
    const sign=Math.sign(area)*(ring===tree.ring ? 1 : -1);
    x+=sign*u;
    y+=sign*v;
    weight+=sign*area;
  }
  return [x/(3*weight),y/(3*weight)];
}

export function unmeasuredTree(tree: MapObject) {
  return tree.kind === "tree" && !tree.footprintOnly && tree.model.height_source === "class-prior" &&
    !tree.model.height_verified && tree.model.height_m > 0 && tree.model.base_m === 0;
}

/** A point is only a possible historical correspondence. Never move a crown
 * to a point, use the same point twice, or choose one tree from a cluster. */
export function matchCrownPoints<T extends CrownPoint>(objects: MapObject[], points: T[]) {
  const claims = new Map<string, number>();
  const single = new Map<MapObject, T>();
  for (const tree of objects) {
    if (tree.kind !== "tree") continue;
    const { left,right,bottom,top } = extent(tree);
    const inside = points.filter(({ xy })=>xy[0]>=left && xy[0]<=right && xy[1]>=bottom && xy[1]<=top &&
      pointInRoof(xy,tree.ring,tree.holes));
    for (const p of inside) claims.set(p.ufi, (claims.get(p.ufi) ?? 0)+1);
    if (inside.length===1) single.set(tree,inside[0]);
  }
  const matches = new Map<MapObject, T>();
  for (const [tree,p] of single) {
    if (claims.get(p.ufi)!==1 || !p.radius || !unmeasuredTree(tree)) continue;
    const radius=Math.sqrt(planArea(tree.ring,tree.holes)/Math.PI);
    const [x,y]=crownCentre(tree);
    // Check comparable size, centrality, and clearance even on concave shapes.
    if (!(p.radius >= radius*.66 && p.radius <= radius*1.5 &&
          Math.hypot(p.xy[0]-x,p.xy[1]-y) <= radius*.5)) continue;
    const clearance = Math.max(.8,radius*.22);
    if ([tree.ring,...tree.holes].some(r=>r.some((a,i)=>pointSegmentDistance(p.xy,a,r[(i+1)%r.length])<clearance))) continue;
    matches.set(tree,p);
  }
  return matches;
}

export function matchHeights(objects: MapObject[], points: Point[]): MapObject[] {
  if (!points.length) return objects;
  const matches = matchCrownPoints(objects, points);
  return objects.map(tree=>{
    const p = matches.get(tree);
    if (!p || !usableHeight(p)) return tree;
    return { ...tree, vicmap: { ufi:p.ufi, height:p.height } };
  });
}
