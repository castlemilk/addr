import { localMercator } from "../local-mercator";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { Json } from "./types";
import type { GetPropertyModelResponse, Measurements, RoofCatchment, RoofSunlight } from "../../gen/property/v1/evidence_pb";
import type { XY } from "./map";

export type RoofModel={
  uuid:string; sharedRoof:boolean; notes:string; origin:{lon:number;lat:number};
  measurements:PlainMessage<Measurements>; eaveHeightM:GetPropertyModelResponse["eaveHeightM"];
  catchment:Json<PlainMessage<RoofCatchment>>;
  sunlight?:Json<PlainMessage<RoofSunlight>> | null; terrain?:string|null;
  points:[number,number,number][];groups:{roof:number[];walls?:number[]};profile:string;source:string;
};

// Each catchment facet refers to the shared model's zero-based roof triangles.
type Mesh=Pick<RoofModel,"points"|"catchment"> & {groups:Pick<RoofModel["groups"],"roof">};
const trianglesOf=({groups}:Mesh,triangles:number[])=>triangles.map(t=>groups.roof.slice(3*t,3*t+3));

/** The edge of each coplanar face as loops of point indices. Shared, opposite edges
 * cancel. A face whose edges don't close comes back as its own triangles. */
export function facetLoops(model:Mesh):number[][][] {
  const {points,catchment}=model;
  return catchment.facets.map(({triangles})=>{
    const faces=trianglesOf(model,triangles);
    const edges=new Map<number,number[]>();
    for (const face of faces) face.forEach((a,j)=>{
      const b=face[(j+1)%3],reverse=b*points.length+a;
      if (!edges.delete(reverse)) edges.set(a*points.length+b,[a,b]);
    });
    const next=new Map<number,number[]>();
    for (const [a,b] of edges.values()) {
      const ends=next.get(a)??[];
      ends.push(b);
      next.set(a,ends);
    }
    const loops:number[][]=[];
    for (const [start,ends] of next) while (ends.length) {
      const loop=[start];
      let at=ends.pop();
      while (at!=null && at!==start) {
        loop.push(at);
        at=next.get(at)?.pop();
      }
      if (at==null) return faces;
      loops.push(loop);
    }
    return loops;
  });
}

// Project the mesh once and index it for both the inspector and the map.
export function roofPaths(model:RoofModel,project:(point:XY)=>XY,outline=false) {
  const projected=model.points.map(([east,north])=>project([east,north]).join(","));
  const path=(loop:number[])=>"M"+loop.map(k=>projected[k]).join("L")+"Z";
  // Keep the triangle seams for catchment inspection, but contour the whole
  // coplanar face for the sunlight map.
  const loops=outline ? facetLoops(model) : model.catchment.facets.map(f=>trianglesOf(model,f.triangles));
  return loops.map(face=>face.map(path).join(""));
}

export function roofLonLat({lon,lat}:RoofModel["origin"]) {
  const frame=localMercator({lon,lat});
  return ([x,y]:XY):XY=>frame.unproject(x,y);
}

export function roofStudy(query:Pick<URLSearchParams,"get">) {
  const hours=query.get("sunHours")??"";
  return {
    sun:query.get("roofStudy")==="sun",
    season:query.get("roofSeason")==="summer" ? "summer" as const : "winter" as const,
    trees:query.get("roofTrees")!=="off",
    min:/^[1-9]$/.test(hours) ? Number(hours) : 4,
  };
}

// A URL can keep a selected facet across views, but it must never be reused
// for another address just because that roof also has an eleventh facet.
export function facetKey(uuid:string|undefined,index:number) {
  return uuid && index>0 ? uuid+":"+(index+1) : null;
}

export function facetIndex(uuid:string|undefined,param:string|null) {
  if (!uuid || !param?.startsWith(uuid+":")) return 0;
  const n=param.slice(uuid.length+1);
  return /^[1-9]\d*$/.test(n) ? Number(n)-1 : 0;
}

export function studyLink({sun,season,trees,min}:ReturnType<typeof roofStudy>,facet?:string|null) {
  const p=new URLSearchParams();
  if (facet) p.set("roofFacet",facet);
  if (!sun) return facet ? "&"+p : "";
  p.set("roofStudy","sun");
  if (season==="summer") p.set("roofSeason","summer");
  if (!trees) p.set("roofTrees","off");
  if (min!==4) p.set("sunHours",String(min));
  return "&"+p;
}

// The colour encodes the mean over the whole face. The area at the threshold
// comes from the histogram so a partly shaded facet can qualify in part.
export const sunStops=["#294774","#317b92","#55b2a5","#e4c776","#ffa638"];
export function ramp(stops:string[],share:number) {
  const position=Math.max(0,Math.min(1,share))*(stops.length-1);
  const step=Math.min(stops.length-2,Math.floor(position));
  const channels=(i:number)=>[1,3,5].map(k=>parseInt(stops[i].slice(k,k+2),16));
  const to=channels(step+1);
  return "rgb("+channels(step).map((v,i)=>Math.round(v+(to[i]-v)*(position-step))).join(" ")+")";
}
export const sunColour=(hours:number)=>ramp(sunStops,hours/9);

export function sunAssessment(model:RoofModel|undefined,{season,trees,min}:ReturnType<typeof roofStudy>) {
  const light=model?.sunlight;
  if (!model || !light || light.unavailable || !light.facets.length ||
      light.facets.length!==model.catchment?.facets.length) return;
  const rows=light.facets.map((facet,index)=>{
    const measure=(period:typeof facet.summer)=>{
      if (!period || period.areaM2.length!==19 || period.withoutTreesM2.length!==19) return;
      const sum=(bins:number[])=>bins.slice(min*2).reduce((a,b)=>a+b,0);
      const bins=trees ? period.areaM2 : period.withoutTreesM2;
      return {on:period.hours,off:period.withoutTreesHours,
        hours:trees ? period.hours : period.withoutTreesHours,
        area:sum(bins),gain:bins[min*2-1],drop:min===9 ? undefined : bins[min*2],
        treeLoss:Math.max(0,sum(period.withoutTreesM2)-sum(period.areaM2))};
    };
    const summer=measure(facet.summer),winter=measure(facet.winter);
    if (!summer || !winter) return;
    const chosen=season==="summer" ? summer : winter;
    return {index,facet,summer,winter,...chosen,colour:sunColour(chosen.hours)};
  });
  const planes=rows.filter(row=>row!=null);
  if (planes.length!==light.facets.length) return;
  return {planes,light,total:planes.reduce((a,b)=>a+b.area,0),loss:planes.reduce((a,b)=>a+b.treeLoss,0),
    gain:planes.reduce((a,b)=>a+b.gain,0),drop:min===9 ? undefined : planes.reduce((a,b)=>a+(b.drop??0),0)};
}

export const facetColour=(index:number,active:number)=>index===active ?
  "#006c63" : ["#89bdba","#a4cdc9","#7dabaf","#c2dcd8"][index%4];
