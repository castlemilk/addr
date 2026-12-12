import { DatabaseSync } from "node:sqlite";
import path from "node:path";
import { pointInRoof } from "../roof-annotations";
import { planArea } from "../roof-surface";
import { pointSegmentDistance } from "../scene-initial-view";
import type { ScenePoint } from "../scene-types";
import { registration } from "../studio-site";
import { extent } from "./coverage";
import { DETAIL_RADIUS, type MapObject, type Origin } from "./types";

type RecordPoint = { ufi: string; radius: number | null; height: number | null };
type Point = RecordPoint & { xy: ScenePoint };
export type CrownPoint = Omit<Point, "height">;

/** Local import only. An absent or incompatible comparison survey must never
 * prevent the map from showing the actual photographic outlines. */
export function treePoints(origin: Origin,
  file = path.join(process.cwd(), "data/vicmap/tree-urban-mooroolbark.sqlite")): Point[] {
  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(file, { readOnly: true });
    if (db.prepare("PRAGMA user_version").get()?.user_version !== 1) return [];
    const { lat, lon } = origin;
    const dy = (DETAIL_RADIUS+50)/111320, dx = dy/Math.cos(lat*Math.PI/180);
    const rows = db.prepare(`SELECT ufi,lon,lat,radius,height FROM tree
      WHERE lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?`).all(lon-dx,lon+dx,lat-dy,lat+dy) as (Origin & RecordPoint)[];
    return rows.map(row=>{
      const { dx, dy } = registration(row,lon,lat);
      return { ufi:row.ufi, radius:row.radius, height:row.height, xy:[dx,dy] };
    });
  } catch {
    return [];
  } finally { db?.close(); }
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
    if (!p?.height || p.height<1.5 || p.height>45) return tree;
    return { ...tree, vicmap: { ufi:p.ufi, height:p.height } };
  });
}
