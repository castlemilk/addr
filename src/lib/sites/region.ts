import { overlapArea } from "../roof-surface";
import { ringArea, type ScenePoint } from "../scene-types";
import type { Release, SiteGeometry, SiteQuery } from "./types";

const same = (a:ScenePoint,b:ScenePoint) => a[0]===b[0] && a[1]===b[1];
const point = (v:unknown):v is ScenePoint => Array.isArray(v) && v.length===2 &&
  v.every(Number.isFinite) && Math.abs(v[0])<=180 && Math.abs(v[1])<=90;
const turn = ([x,y]:ScenePoint,b:ScenePoint,c:ScenePoint) =>
  (b[0]-x)*(c[1]-y)-(b[1]-y)*(c[0]-x);

function simple(points:ScenePoint[]) {
  const n=points.length;
  for (let i=0;i<n;i++) {
    const a=points[i], b=points[(i+1)%n], prev=points[(i+n-1)%n];
    if (same(a,b)) return false;
    if (turn(prev,a,b)===0 && (prev[0]-a[0])*(b[0]-a[0])+(prev[1]-a[1])*(b[1]-a[1])>0) return false;
    for (let j=i+2;j<n;j++) {
      if (i===0 && j===n-1) continue;
      const c=points[j], d=points[(j+1)%n];
      if ([0,1].some(k=>Math.max(a[k],b[k])<Math.min(c[k],d[k]) || Math.max(c[k],d[k])<Math.min(a[k],b[k]))) continue;
      if (turn(a,b,c)*turn(a,b,d)<=0 && turn(c,d,a)*turn(c,d,b)<=0) return false;
    }
  }
  return true;
}

export class RegionError extends Error {}

/** Use the same geometry for API and map picks. No geocoder or address
 * centroid participates in the spatial predicate. */
export function regionRing({bbox,polygon}:Pick<SiteQuery,"bbox"|"polygon">):ScenePoint[]|null {
  if (bbox!=null && polygon!=null) throw new RegionError("Choose a bounding box or a polygon.");
  if (bbox!=null) {
    const parts=bbox.split(",").map(v=>v.trim());
    const [w,s,e,n]=parts.map(Number);
    if (parts.length!==4 || parts.some(v=>! /^-?(?:\d+(?:\.\d*)?|\.\d+)$/.test(v)) ||
        !point([w,s]) || !point([e,n]) || w>=e || s>=n) {
      throw new RegionError("Use west,south,east,north in WGS84 degrees.");
    }
    return [[w,s],[e,s],[e,n],[w,n]];
  }
  if (polygon==null) return null;
  let raw:unknown;
  try { raw=JSON.parse(polygon); } catch { throw new RegionError("Supply an array of longitude, latitude pairs."); }
  if (!Array.isArray(raw) || !raw.every(point)) throw new RegionError("Each vertex must be a WGS84 longitude, latitude pair.");
  if (raw.length && same(raw[0],raw[raw.length-1])) raw.pop();
  if (raw.length<3 || raw.length>64 || !simple(raw)) throw new RegionError("Draw a simple polygon with 3 to 64 vertices.");
  return raw;
}

/** Exact polygon area in the same metre frame as the offline index.
 * Reuse the triangulated drawing and preserve interior rings and islands.
 * Supply a known full area for rectangular selections to avoid triangulating
 * thousands of completely enclosed sites. */
export type Measure=(shape:SiteGeometry,full?:number)=>number;
export function spatialMeasure(values:SiteQuery,release:Release):Measure|null {
  const ring=regionRing(values);
  if (!ring) return null;
  const [west,south]=release.bounds;
  const local=([x,y]:number[]):ScenePoint=>[(x-west)*release.metresLon,(y-south)*release.metresLat];
  const xs=ring.map(p=>p[0]),ys=ring.map(p=>p[1]);
  const w=Math.min(...xs), e=Math.max(...xs), s=Math.min(...ys), n=Math.max(...ys);
  // A four-corner box has one canonical traversal regardless of how it
  // was entered, including polygon winding and starting corner.
  const rectangle=ring.length===4 && ring.every(([x,y])=>(x===w || x===e) && (y===s || y===n));
  const projected=(rectangle ? [[w,s],[e,s],[e,n],[w,n]] : ring).map(local);
  if (ringArea(projected)<1e-8) throw new RegionError("The selected area is empty.");
  const clip=overlapArea(projected,[]);
  const inside=([x,y]:number[])=>x>=w && x<=e && y>=s && y<=n;
  return (shape,full)=>{
    const polys=shape.type==="Polygon" ? [shape.coordinates] : shape.coordinates;
    if (full!=null && rectangle && polys.every(r=>r[0].every(inside))) return full;
    let result=0;
    for (const rings of polys) {
      const exterior=rings[0];
      if (exterior.every(([x])=>x<=w) || exterior.every(([x])=>x>=e) ||
          exterior.every(([,y])=>y<=s) || exterior.every(([,y])=>y>=n)) continue;
      const [outer,...holes]=rings.map(r=>r.slice(0,-1).map(local));
      result+=clip(outer,holes);
    }
    if (result<1e-8) return 0;
    return full!=null && Math.abs(result-full)<1e-7 ? full : result;
  };
}
