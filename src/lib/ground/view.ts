import type { Feature, FeatureCollection, LineString, Polygon, Position } from "geojson";
import { localMercator } from "../local-mercator";
import { propertyPath } from "../property-links";
import type { Centre } from "../elevation";
import type { Entry, GroundQuery, Incoming, Profile, SectionReport } from "./types";

export type GroundOptions = {
  section:boolean; runoff:boolean; frontage?:number; alongPercent?:number; excessMm?:number; marginM?:number;
  upstream?:boolean; groundVersion?:string; groundSample?:number; entry?:number;
};

export const clearGround = {
  section:null,runoff:null,frontage:null,alongPercent:null,excessMm:null,marginM:null,upstream:null,groundVersion:null,groundSample:null,entry:null,
};
export const enabled = (o:GroundOptions) => o.section || o.runoff;

export function groundOptions(params:Pick<URLSearchParams,"get">,restore=true):GroundOptions {
  const section=params.get("section")==="1",runoff=params.get("runoff")==="1";
  if(!restore || !(section || runoff))return {section,runoff};
  const num=(key:string)=>{
    const raw=params.get(key);
    return raw==null ? undefined : raw.trim() ? Number(raw) : NaN;
  };
  return {section,runoff,...(runoff && params.get("upstream")==="1" ? {upstream:true} : {}),frontage:num("frontage"),alongPercent:num("alongPercent"),excessMm:num("excessMm"),
    marginM:num("marginM"),groundSample:num("groundSample"),entry:num("entry"),groundVersion:params.get("groundVersion") ?? undefined};
}

export function groundChanges(o:GroundOptions):Record<keyof GroundOptions,string|null> {
  const changes:Record<keyof GroundOptions,string|null>={...clearGround};
  if(enabled(o))for(const k of Object.keys(changes) as (keyof GroundOptions)[]) {
    const v=o[k];
    if(v!=null && v!==false)changes[k]=v===true ? "1" : String(v);
  }
  return changes;
}

export function groundLink(base:string,o:GroundOptions) {
  const p=new URLSearchParams();
  for(const [k,v] of Object.entries(groundChanges(o)))if(v!=null)p.set(k,v);
  return base+(p.size ? (base.includes("?") ? "&" : "?")+p : "");
}

export function groundQuery(o:GroundOptions,report?:SectionReport):Omit<GroundQuery,"key"> {
  const query:Omit<GroundQuery,"key">={includeMap:true};
  if(o.runoff && o.upstream)query.includeUpstream=true;
  const frontage=report?.frontage ?? o.frontage;
  if(frontage!=null)query.frontage=frontage;
  const percent=report?.alongPercent ?? o.alongPercent;
  if(percent!=null)query.alongPercent=percent;
  const excess=report?.runoff?.excessMm ?? o.excessMm;
  if(excess!=null)query.excessMm=excess;
  const margin=report?.runoff?.marginM ?? o.marginM;
  if(margin!=null)query.marginM=margin;
  const version=report?.version ?? o.groundVersion;
  if(version!=null)query.version=version;
  return query;
}

export function groundUrl(uuid:string,o:GroundOptions) {
  const params=new URLSearchParams();
  for(const [k,v] of Object.entries(groundQuery(o)))params.set(k,String(v));
  return propertyPath("groundSection",uuid)+"?"+params;
}

export const markName=(kind:string)=>({
  road:"Road centreline",strip:"Estimated nature strip",path:"Possible footpath",crossing:"Possible driveway",
  trail:"Mapped trail",front:"Front boundary",building:"Building footprint",opposite:"Far boundary",
} as Record<string,string>)[kind] ?? kind;

export const stopName=(stop:string)=>({
  building:"Building footprint",exit:"Lot exit",low:"Flat or low point",tie:"Equal slopes",
} as Record<string,string>)[stop] ?? stop;

export function preferredSample(section:Profile,index?:number) {
  if(index!=null && section.samples[index])return index;
  const mark=(kind:string)=>section.marks.find(m=>m.kind===kind)?.sample;
  return mark("building") ?? mark("front") ?? 0;
}

export function areaRange(runoff:Incoming,building=false) {
  if(!runoff.shifts.length || (building && runoff.toBuildingL==null))return;
  const base=building ? runoff.entries.reduce((sum,e)=>sum+(e.stop==="building" ? e.areaM2 : 0),0) : runoff.contributingM2;
  const trials=runoff.shifts.map(s=>building ? s.toBuildingM2 : s.contributingM2);
  const areas=[base,...trials.filter(n=>n!=null)];
  if(areas.length===1+runoff.shifts.length)return [Math.min(...areas),Math.max(...areas)] as const;
}

export const lonLat=({lon,lat}:Centre):[number,number]=>[lon,lat];
export const sectionLine=({samples}:Profile):LineString=>({type:"LineString",coordinates:samples.map(lonLat)});

// Focus only the finite study area. A provider road can extend for kilometres.
export function groundBounds(collection:FeatureCollection) {
  let west=Infinity,east=-Infinity,south=Infinity,north=-Infinity;
  for(const {geometry,properties} of collection.features) {
    if(!["lot","strip","section","route","source","upstream"].includes(properties?.kind))continue;
    const line=geometry.type==="LineString" ? geometry.coordinates :
      geometry.type==="Polygon" ? geometry.coordinates[0] : [];
    for(const [lon,lat] of line) {
      west=Math.min(west,lon);
      east=Math.max(east,lon);
      south=Math.min(south,lat);
      north=Math.max(north,lat);
    }
  }
  if(west<east && south<north)return [west,south,east,north] as const;
}

// Arrows run along projected screen segments, so they still point downhill
// after the user rotates the map. Keep the two ends clear for the markers.
export function directionArrows(points:[number,number][]) {
  let d="",along=0,next=35;
  for(let i=1;i<points.length;i++) {
    const [x,y]=points[i-1],dx=points[i][0]-x,dy=points[i][1]-y;
    const len=Math.hypot(dx,dy);
    // A steeply pitched camera can project points near the horizon far
    // outside the canvas. Never iterate over unbounded screen distances.
    if(!Number.isFinite(len) || len>32768) {
      along=0;
      next=35;
      continue;
    }
    if(!len)continue;
    const u=dx/len,v=dy/len;
    while(along+len>=next) {
      const a=x+(next-along)*u,b=y+(next-along)*v;
      d+=`M${a-5*u+4*v} ${b-5*v-4*u}L${a+u} ${b+v}L${a-5*u-4*v} ${b-5*v+4*u}`;
      next+=68;
    }
    along+=len;
  }
  return d;
}

export function entryTotals(e:Entry,r:Incoming) {
  const cells=e.cells+(e.additionalCells ?? 0);
  const areaM2=cells*r.stepM*r.stepM;
  return {cells,areaM2,litres:areaM2*r.excessMm};
}

// Groups of adjacent cells in each row keep the exact surface area and entry
// assignment while reducing feature counts in both the plan and MapLibre.
export function runoffCells(r:Incoming) {
  const grid=r.grid;
  const rows:Feature<Polygon|LineString,{kind:"source"|"cutoff"|"upstream";id:number;rank:number}>[]=[];
  const ranks=new Map(r.entries.map((e,i)=>[e.id,i+1]));
  if(!grid)return rows;
  const {entryIds:ids,cols,west,north}=grid;
  const {unproject}=localMercator(grid.origin);
  function run(row:number,col:number,cells:number,id:number,kind:"source"|"upstream") {
    const x=west+col*r.stepM,y=north-row*r.stepM;
    const right=x+cells*r.stepM,bottom=y-r.stepM;
    const rank=ranks.get(id)!;
    const a=unproject(x,y),b=unproject(x,bottom),c=unproject(right,bottom),d=unproject(right,y);
    rows.push({type:"Feature",properties:{kind,id,rank},geometry:{type:"Polygon",coordinates:[[a,b,c,d,a]]}});
    return {a,b,c,d,rank};
  }
  for(const {row,firstCol,cells,entryId} of r.upstream?.runs ?? [])run(row,firstCol,cells,entryId,"upstream");
  for(let i=0;i<ids.length;) {
    const start=i,id=ids[i++];
    if(id<=0)continue;
    while(i%cols && ids[i]===id)i++;
    const {a,b,c,d,rank}=run(Math.floor(start/cols),start%cols,i-start,id,"source");
    // Mark only the exposed sides of contributing cells on the inside of
    // the collar. Neither the edge of the lot nor a sink is a window cut.
    const edge=(p:Position,q:Position)=>rows.push({type:"Feature",properties:{kind:"cutoff",id,rank},
      geometry:{type:"LineString",coordinates:[p,q]}});
    const row=Math.floor(start/cols);
    if(start%cols===1)edge(a,b);
    if(i%cols===cols-1)edge(c,d);
    if(row===1)edge(a,d);
    if(row===grid.rows-2)edge(b,c);
  }
  return rows;
}

export function groundFeatures(report:SectionReport,options:GroundOptions):FeatureCollection {
  const {section,runoff}=report;
  const features:Feature[]=report.features.filter(f=>options.section || f.kind==="lot" || f.kind==="building")
    .map(({geometry,...properties})=>({type:"Feature",geometry,properties}));
  if(options.section && section) {
    features.push({type:"Feature",geometry:sectionLine(section),properties:{kind:"section",start:section.start}});
    section.samples.forEach((p,sample)=>{
      const marks=section.marks.filter(m=>m.sample===sample).map(m=>m.kind);
      features.push({type:"Feature",geometry:{type:"Point",coordinates:lonLat(p)},
        properties:{kind:"sample",sample,marks:marks.join(","),distanceM:p.distanceM,groundAhd:p.groundAhd ?? null}});
    });
  }
  if(options.runoff && runoff) {
    features.push(...runoffCells(runoff));
    for(const [index,{trace,entry,end,...properties}] of runoff.entries.entries()) {
      const rank=index+1;
      if(trace)features.push({type:"Feature",geometry:trace,properties:{kind:"route",rank,...properties}});
      for(const [kind,p] of [["entry",entry],["stop",end]] as const)
        features.push({type:"Feature",geometry:{type:"Point",coordinates:lonLat(p)},properties:{kind,rank,...properties}});
    }
  }
  return {type:"FeatureCollection",features};
}
