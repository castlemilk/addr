import type { DatabaseSync } from "node:sqlite";
import { ELEVATION_SOURCE } from "../elevation";
import { elevationSamples } from "../elevation-store";
import type { Release } from "../sites/types";
import type { RecordLine, Utilities } from "./types";
import type { XY } from "./geometry";

// These fields stay inside the reader. Only the outcome of a consistency
// check is returned. GDA2020 alone does not specify a vertical datum.
const fields:Record<string,readonly string[]>={
  yvw_sewer_access:["COVER_LEVEL"],
  yvw_sewer_branches:["SURF_LEV_AT_BR_EP","INVERT_LEVEL_OF_BR","DEPTH_TO_BR_EP_IL"],
  yvw_sewer_pipes:["UPSTREAM_INVERT","DOWNSTREAM_INVERT","ESTIMATED_UPSTREAM_DEPTH","ESTIMATED_DOWNSTREAM_DEPTH"],
};
const matchM=.01,sourceTolerance=.02,terrainLimitM=5;

export function levelColumns(layer:string) {
  return fields[layer] ? ["cut_to_window",...fields[layer]] : [];
}

type Raw=Record<string,unknown>;
type Access={at:XY;id:string;level:number};
type Nearby=(point:XY)=>Access[];
type Sample={at:XY;level:number};
type Status="single"|"agrees"|"disagrees"|"missing"|"nonpositive"|"clipped"|"unmatched"|"ambiguous";
type Probe={source:Status;samples?:Sample[];alternatives?:boolean};
type Check=NonNullable<RecordLine["levelCheck"]>;
type Method=NonNullable<Utilities["levelMethod"]>;
export type LevelInput={layer:string;paths:XY[][];row:Raw};

function value(raw:unknown) {
  if (typeof raw==="number") return raw;
  if (typeof raw!=="string" || !raw.trim()) return NaN;
  return Number(raw);
}

function missing(values:number[]):Probe|undefined {
  if (!values.every(Number.isFinite)) return {source:"missing"};
  if (values.some(v=>v<=0)) return {source:"nonpositive"};
}

// Two rounded inputs and one rounded output may differ by 0.015.
// Allow two hundredths, including floating point noise at the boundary.
const agrees=(sum:number,total:number)=>Math.abs(sum-total)<=sourceTolerance+1e-9;

export function probeLevels({layer,row,paths}:LevelInput,nearby:Nearby):Probe {
  if (row.cut_to_window===1) return {source:"clipped"};
  if (paths.length!==1 || !paths[0].length || !fields[layer]) return {source:"missing"};
  const line=paths[0],start=line[0],end=line[line.length-1];
  const values=fields[layer].map(k=>value(row[k]));
  const problem=missing(values);
  if (problem) return problem;
  if (layer==="yvw_sewer_access") return {source:"single",samples:[{at:start,level:values[0]}]};
  if (line.length<2) return {source:"missing"};
  if (layer==="yvw_sewer_branches") {
    const [surface,invert,depth]=values;
    if (!agrees(invert+depth,surface)) return {source:"disagrees"};
    // Branch end ordering is unverified. Do not pick whichever end fits best.
    return {source:"agrees",alternatives:true,samples:[{at:start,level:surface},{at:end,level:surface}]};
  }

  const first=nearby(start),last=nearby(end);
  if (first.length>1 || last.length>1) return {source:"ambiguous"};
  if (!first.length || !last.length) return {source:"unmatched"};
  const a=first[0],b=last[0];
  if (a.id===b.id) return {source:"ambiguous"};
  const invalid=missing([a.level,b.level]);
  if (invalid) return invalid;
  const [up,down,upDepth,downDepth]=values;
  const aligns=(one:Access,two:Access)=>agrees(up+upDepth,one.level) && agrees(down+downDepth,two.level);
  if (!aligns(a,b) && !aligns(b,a)) return {source:"disagrees"};
  return {source:"agrees",samples:[a,b]};
}

export function checkLevels(probe:Probe,ground?:(number|null)[]):Check {
  const {source:sourceStatus,samples,alternatives}=probe;
  let terrainStatus="not_checked";
  if (samples?.length) {
    terrainStatus="unavailable";
    if (ground?.length===samples.length && ground.every(n=>n!=null && Number.isFinite(n))) {
      const outside=samples.filter((s,i)=>Math.abs(ground[i]!-s.level)>terrainLimitM).length;
      terrainStatus=!outside ? "within_limit" : alternatives && outside<samples.length ? "mixed" : "outside_limit";
    }
  }
  return {sourceStatus,terrainStatus,review:sourceStatus==="disagrees" || sourceStatus==="nonpositive" ||
    terrainStatus==="outside_limit" || terrainStatus==="mixed"};
}

export function screenLevels(db:DatabaseSync,items:LevelInput[],release:Pick<Release,"elevation"|"metresLon"|"metresLat">,
  readPaths:(bytes:Uint8Array)=>XY[][]) {
  if (!items.length) return;
  const {metresLon,metresLat,elevation}=release;
  const access=db.prepare(`SELECT a.geom,a.source_id,a.COVER_LEVEL
    FROM rtree_yvw_sewer_access_geom r JOIN yvw_sewer_access a ON a.gpkg_rowid=r.id
    WHERE r.maxx>=? AND r.minx<=? AND r.maxy>=? AND r.miny<=?`);
  const dx=matchM/metresLon,dy=matchM/metresLat;
  const nearby:Nearby=([lon,lat])=>{
    const result:Access[]=[];
    for (const row of access.iterate(lon-dx,lon+dx,lat-dy,lat+dy)) {
      if (!(row.geom instanceof Uint8Array)) continue;
      const at=readPaths(row.geom)[0][0];
      if (Math.hypot((at[0]-lon)*metresLon,(at[1]-lat)*metresLat)<=matchM) {
        result.push({id:String(row.source_id),at,level:value(row.COVER_LEVEL)});
      }
    }
    return result;
  };
  const probes=items.map(item=>probeLevels(item,nearby));
  const points=probes.flatMap(p=>p.samples?.map(s=>s.at)??[]);
  const levels=elevation ? elevationSamples(points,elevation)?.heights : undefined;
  let cursor=0;
  const checks=probes.map(probe=>{
    const start=cursor;
    cursor+=probe.samples?.length??0;
    return checkLevels(probe,levels?.slice(start,cursor));
  });
  const method:Method={matchM,sourceTolerance,terrainLimitM,elevationVersion:levels ? elevation : "",terrainUrl:ELEVATION_SOURCE,
    note:"The comparison assumes metres AHD. Source units and vertical datum are unverified. Historical terrain may have changed. This check cannot establish asset depth, direction, connectivity or clearance."};
  return {method,checks};
}
