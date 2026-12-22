import type { LineString, MultiPolygon, Polygon, Position } from "geojson";
import { boundsOf, contains, intersections, lerp, type XY } from "../design/geometry";
import type { Ground } from "../elevation";
import type { Shape } from "../explorer/types";
import { localMercator } from "../local-mercator";
import { pointOnBoundary } from "../roof-annotations";

export type { XY };
export type GroundFrame = ReturnType<typeof groundFrame>;
export type Span = [number, number];

export const point = ([lon,lat]:Position) => ({lon,lat});
export const round = (n:number) => Math.round(n*1000)/1000;

// Use the surface, not a street or unit pin, to align the grid across alternate addresses.
export function groundFrame(lot:Polygon, buildings:(Polygon|MultiPolygon)[], getGround:(origin:ReturnType<typeof point>)=>Ground | undefined) {
  const {west,east,south,north} = boundsOf([lot.coordinates as Shape]);
  const origin = {lon:(west+east)/2, lat:(north+south)/2};
  const projection = localMercator(origin);
  const sample = getGround(origin);
  const local = ([lon,lat]:Position) => projection.project(lon,lat);
  const world = ([x,y]:XY) => projection.unproject(x,y);
  const polygon = (rings:Position[][]) => rings.map(ring=>ring.slice(0,-1).map(local));
  const lots = [polygon(lot.coordinates)];
  const footprints = buildings.flatMap(g=>g.type==="Polygon" ? [polygon(g.coordinates)] : g.coordinates.map(polygon));
  const bounds = boundsOf(lots);
  return { origin, local, world, polygon, lots, footprints, bounds, sample };
}

export function interior(shapes:Shape[], p:XY) {
  return shapes.some(poly=>contains([poly],p) && !poly.some(r=>pointOnBoundary(p,r,1e-7)));
}

// Return open-interior portions as fractions of AB. A tangent, a shared edge and a
// courtyard are not crossings. Merge adjacent pieces of overlapping footprints.
export function intervals(shapes:Shape[], a:XY, b:XY): Span[] {
  const cuts=[0,1];
  for(const poly of shapes) for(const ring of poly) {
    for(let i=0;i<ring.length;i++) cuts.push(...intersections(a,b,ring[i],ring[(i+1)%ring.length]));
  }
  cuts.sort((x,y)=>x-y);
  const spans:Span[]=[];
  for(let i=1;i<cuts.length;i++) {
    const lo=cuts[i-1], hi=cuts[i];
    if(hi-lo<1e-10 || !interior(shapes,lerp(a,b,(lo+hi)/2))) continue;
    const prev=spans.at(-1);
    if(prev && lo-prev[1]<1e-10) prev[1]=hi;
    else spans.push([lo,hi]);
  }
  return spans;
}

// Intersect finite provider segments only. Never extend a neighbouring road,
// or choose a distance on a line running along the section.
export function lineCuts(frame:GroundFrame,line:LineString,a:XY,b:XY) {
  const points=line.coordinates.map(frame.local);
  const hits:number[]=[];
  for(let i=1;i<points.length;i++) {
    const result=intersections(a,b,points[i-1],points[i]);
    if(result.length>1 && result[1]-result[0]>1e-8)return [];
    for(const t of result) if(!hits.some(prev=>Math.abs(prev-t)<1e-8))hits.push(t);
  }
  return hits.sort((p,q)=>p-q);
}
