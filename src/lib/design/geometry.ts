import { lerp, nearestOnSegment } from "../segment";
import type { Shape } from "../explorer/types";
import { pointInRoof, pointOnBoundary } from "../roof-annotations";
import { overlapArea } from "../roof-surface";
import { ringArea, type ScenePoint as XY } from "../scene-types";
import { regionRing, RegionError } from "../sites/region";
import type { Assessment, SiteGeometry } from "../sites/types";
import type { Proposal, RecordLine, Route, Utilities } from "./types";

export type { XY };
export type Bounds = { west: number; south: number; east: number; north: number };
export type Frame = ReturnType<typeof siteFrame>;

export function boundsOf(shapes: Shape[], padding = 0): Bounds {
  const points = shapes.flatMap(([ring]) => ring);
  const x = points.map(p => p[0]), y = points.map(p => p[1]);
  return { west: Math.min(...x) - padding, south: Math.min(...y) - padding,
    east: Math.max(...x) + padding, north: Math.max(...y) + padding };
}

// Use the register's scale for all area calculations, including for another
// address sharing this site. Never join assets using a nearby address pin.
export function siteFrame({ site, release }: Pick<Assessment,"site"|"release">) {
  const { lon, lat } = site.addresses[0];
  const { metresLon, metresLat } = release;
  const local = ([x,y]:number[]): XY => [(x-lon)*metresLon, (y-lat)*metresLat];
  const world = ([x,y]:XY): XY => [lon+x/metresLon, lat+y/metresLat];
  const project = (geometry: SiteGeometry): Shape[] => {
    const polygons = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
    return polygons.map(poly => poly.map(ring => ring.slice(0,-1).map(local)));
  };
  const layer = (name: string) => site.layers.filter(l => l.kind === name).flatMap(l => project(l.geometry));
  if (!site.lot) throw new Error("The district outline is missing.");
  const lots = project(site.lot);
  const paths = (record: RecordLine) => record.paths.map(route =>
    (route.type === "Point" ? [route.coordinates] : route.coordinates).map(local));
  return { local, world, project, origin: { lon, lat }, lots, site, paths, bounds: boundsOf(lots),
    buildings: layer("footprint"), planning: layer("planning"), study: layer("study"), strip: layer("strip"),
    paving: [...layer("path"), ...layer("crossing")] };
}

export { lerp, nearestOnSegment };
const EPS = 1e-7;
export const contains = (shapes: Shape[], p: XY) =>
  shapes.some(([outer,...holes]) => pointInRoof(p,outer,holes,EPS));
const boundary = (shapes: Shape[], p: XY) => shapes.some(poly => poly.some(ring => pointOnBoundary(p,ring,EPS)));

export function worldGeometry(frame:Frame, shapes:Shape[]): SiteGeometry | undefined {
  const coordinates = shapes.map(poly=>poly.map(ring=>[...ring,ring[0]].map(frame.world)));
  if (!coordinates.length) return;
  return coordinates.length===1 ? {type:"Polygon",coordinates:coordinates[0]} : {type:"MultiPolygon",coordinates};
}

export const shapeArea = (shapes:Shape[]) => shapes.reduce((sum,[ring,...holes])=>
  sum+ringArea(ring)-holes.reduce((a,g)=>a+ringArea(g),0),0);

function segmentDistance(p: XY, a: XY, b: XY) {
  const q = nearestOnSegment(p,a,b);
  return Math.hypot(p[0]-q[0],p[1]-q[1]);
}

// Split the segment at every outline edge, including collinear end points.
// Classifying each open interval handles courtyards and multiple crossings.
export function intersections(a: XY, b: XY, c: XY, d: XY): number[] {
  const dx = b[0]-a[0], dy = b[1]-a[1], ex = d[0]-c[0], ey = d[1]-c[1];
  const u = c[0]-a[0], v = c[1]-a[1], det = dx*ey-dy*ex;
  if (Math.abs(det)<1e-12) {
    const len = dx*dx+dy*dy;
    if (!len || Math.abs(u*dy-v*dx)>EPS*Math.sqrt(len)) return [];
    const p = (u*dx+v*dy)/len, q = ((u+ex)*dx+(v+ey)*dy)/len;
    const lo = Math.max(0, Math.min(p,q)), hi = Math.min(1,Math.max(p,q));
    return lo<=hi ? [lo,hi] : [];
  }
  const t = (u*ey-v*ex)/det, s = (u*dy-v*dx)/det;
  return t>=-1e-10 && t<=1+1e-10 && s>=-1e-10 && s<=1+1e-10 ? [Math.min(1,Math.max(0,t))] : [];
}

// The optional visitor lets the plan fit exactly the portions measured
// here, without drawing a chord across a gap, hole or boundary-only run.
export function relation(paths: XY[][], shapes: Shape[], visitInside?:(a:XY,b:XY)=>void) {
  let inside = false, touched = false, length = 0, distance = Infinity, line = false;
  const edges = shapes.flat().flatMap(ring => ring.map((a,i) => [a,ring[(i+1)%ring.length]] as const));
  for (const path of paths) {
    if (path.length===1) {
      const p = path[0];
      if (boundary(shapes,p)) touched = true;
      else if (contains(shapes,p)) inside = true;
      for (const [a,b] of edges) distance = Math.min(distance,segmentDistance(p,a,b));
    }
    for (let i=1; i<path.length; i++) {
      line = true;
      const a = path[i-1], b = path[i], span = Math.hypot(b[0]-a[0], b[1]-a[1]);
      const cuts = [0,1];
      for (const [c,d] of edges) {
        cuts.push(...intersections(a,b,c,d));
        if (!touched && !inside) distance = Math.min(distance, segmentDistance(a,c,d), segmentDistance(b,c,d),
          segmentDistance(c,a,b), segmentDistance(d,a,b));
      }
      if (cuts.length>2) touched = true;
      cuts.sort((x,y) => x-y);
      for (let j=1; j<cuts.length; j++) {
        const delta = span*(cuts[j]-cuts[j-1]);
        if (delta<EPS) continue;
        const mid = lerp(a,b,(cuts[j]+cuts[j-1])/2);
        if (boundary(shapes,mid)) touched = true;
        else if (contains(shapes,mid)) {
          inside = true;
          length += delta;
          visitInside?.(lerp(a,b,cuts[j-1]),lerp(a,b,cuts[j]));
        }
      }
    }
  }
  return { relation: inside ? "inside" : touched ? "boundary" : "nearby",
    insideM: line ? length : null, distanceM: inside || touched ? 0 : distance };
}

// Long regional assets can extend kilometres past the site. Return only
// portions inside the local window. Do not connect disjoint fragments.
export function clipRoutes(paths: XY[][], {west,south,east,north}: Bounds): Route[] {
  const result: Route[] = [];
  for (const path of paths) {
    if (path.length===1) {
      const [x,y] = path[0];
      if (x>=west && x<=east && y>=south && y<=north) result.push({ type:"Point", coordinates:[x,y] });
    }
    let previous: XY[] | undefined;
    for (let i=1;i<path.length;i++) {
      const a = path[i-1], b = path[i];
      let lo = 0, hi = 1;
      for (const [axis,min,max] of [[0,west,east],[1,south,north]]) {
        const delta = b[axis]-a[axis];
        if (!delta) {
          if (a[axis]<min || a[axis]>max) hi = -1;
        } else {
          const x = (min-a[axis])/delta, y = (max-a[axis])/delta;
          lo = Math.max(lo,Math.min(x,y));
          hi = Math.min(hi,Math.max(x,y));
        }
      }
      if (lo>=hi) { previous = undefined; continue; }
      if (!previous || lo>0) {
        previous = [lerp(a,b,lo)];
        result.push({ type:"LineString", coordinates:previous });
      }
      previous.push(lerp(a,b,hi));
      if (hi<1) previous = undefined;
    }
  }
  return result;
}

export function footprint(frame: Frame, polygon?: string, kind: "footprint" | "surface" = "footprint") {
  const ring = regionRing({ polygon });
  if (!ring) return;
  const points = ring.map(frame.local);
  const area = ringArea(points);
  if (area<0.01) throw new RegionError(`Draw a ${kind} of at least 0.01 m².`);
  const clip = overlapArea(points,[]);
  const measure = (shapes: Shape[]) => shapes.reduce((a,[outer,...holes]) => a + clip(outer,holes),0);
  if (points.some(p => !contains(frame.lots,p)) || Math.abs(area-measure(frame.lots))>1e-6) {
    throw new RegionError(`Keep the entire ${kind} inside the site, including edges and gaps.`);
  }
  return points;
}

function perimeter(points: XY[]) {
  let length = 0;
  const segments = points.map((a,i)=>{
    const b = points[(i+1)%points.length];
    const start = length;
    const span = Math.hypot(b[0]-a[0],b[1]-a[1]);
    length += span;
    return {a,b,start,span};
  });
  return {length,segments};
}

// Store distance along the sketch, never a detached map pin. Translating or
// reshaping the proposal then keeps the assumed downpipe on its perimeter.
export function roofOutlet(points: XY[] | undefined, percent?: number) {
  if (percent==null || !points?.length) return;
  const {length,segments} = perimeter(points);
  const target = percent===100 ? 0 : percent/100*length;
  for (const {a,b,start,span} of segments) {
    if (span>0 && target<=start+span) return {percent,point:lerp(a,b,(target-start)/span)};
  }
}

export function snapOutlet(points: XY[], p: XY) {
  const {length,segments} = perimeter(points);
  let best = Infinity, offset = 0;
  for (const {a,b,start,span} of segments) {
    if (!span) continue;
    const t = Math.max(0,Math.min(1,((p[0]-a[0])*(b[0]-a[0])+(p[1]-a[1])*(b[1]-a[1]))/(span*span)));
    const q = lerp(a,b,t);
    const distance = Math.hypot(p[0]-q[0],p[1]-q[1]);
    if (distance<best) { best=distance; offset=start+t*span; }
  }
  return length ? Math.round(offset/length*1000)/10 : 0;
}

export function screenProposal(frame: Frame, utilities: Utilities, points: XY[]): Proposal {
  const clip = overlapArea(points,[]), areaM2 = ringArea(points);
  const overlap = (shapes: Shape[], known: number | null | undefined) => {
    if (known==null) return null;
    const common = shapes.reduce((a,[outer,...holes]) => a+clip(outer,holes),0);
    return common<1e-7 ? 0 : areaM2-common<1e-7 ? areaM2 : common;
  };
  const buildingM2 = overlap(frame.buildings,frame.site.footprintM2);
  return {
    areaM2, buildingM2, newCoverM2: buildingM2==null ? null : areaM2-buildingM2,
    planningM2: overlap(frame.planning,frame.site.planningM2),
    studyM2: overlap(frame.study,frame.site.studyM2),
    contacts: utilities.records.flatMap(record => {
      const hit = relation(frame.paths(record),[[points]]);
      if (hit.relation==="nearby") return [];
      return [{ layer:record.layer, sourceId:record.sourceId, relation:hit.relation, insideM:hit.insideM }];
    }),
  };
}
