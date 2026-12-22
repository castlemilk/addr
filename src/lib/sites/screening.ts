import type { Position } from "geojson";
import type { Release,SiteGeometry,SiteQuery,SiteRecordJson } from "./types";

type Lot={id:number;lot:SiteGeometry;record:SiteRecordJson};
type Screening=NonNullable<SiteRecordJson["screening"]>;
export const districtSal="21755";
export const screeningNote="Screening only. Depth is rectangular-equivalent lot area divided by the longest mapped frontage. Remaining area excludes only the supported footprint. Two named roads suggest a corner. Combinations require 2 m of exact shared edges between non-overlapping sites. Verify title, access and approvals.";

function measures(s:SiteRecordJson):Screening {
  const named=s.frontages.filter(v=>v.road?.trim() && v.lengthM>0);
  const longest=named.length ? Math.max(...named.map(v=>v.lengthM)) : null;
  const roads=new Set(named.map(v=>v.road.trim().toUpperCase()));
  const footprint=s.footprintM2;
  return {
    depthM:longest ? s.lotM2/longest : null,
    longestFrontageM:longest,
    cornerCandidate:roads.size ? roads.size>1 : null,
    coveragePercent:footprint==null ? null : Math.min(100,100*footprint/s.lotM2),
    remainingM2:footprint==null ? null : Math.max(0,s.lotM2-footprint),
    adjoining:[],
  };
}

// Source vertices are shared in this cadastral extract. Do not snap near
// misses, bridge gaps, infer joins across a road, or combine nested outlines.
// Segments with different intermediate vertices are conservatively omitted.
export function screenSites(entries:Lot[],scale:Pick<Release,"metresLon"|"metresLat">) {
  const edges=new Map<string,Lot[]>();
  const pairs=new Map<Lot,Map<Lot,number>>();
  const key=([x,y]:Position)=>x+","+y;
  for (const site of entries) {
    site.record.screening=measures(site.record);
    const rings=site.lot.type==="Polygon" ? [site.lot.coordinates[0]] : site.lot.coordinates.map(p=>p[0]);
    for (const ring of rings) for (let i=1;i<ring.length;i++) {
      const a=ring[i-1],b=ring[i],start=key(a),end=key(b);
      if (start===end) continue;
      const edge=start<end ? start+"/"+end : end+"/"+start;
      const previous=edges.get(edge);
      if (!previous) {edges.set(edge,[site]);continue;}
      if (previous.includes(site)) continue;
      for (const other of previous) {
        if (site.record.overlappingIds.includes(other.id)) continue;
        const adjacent=pairs.get(site)??new Map<Lot,number>();
        const length=Math.hypot((a[0]-b[0])*scale.metresLon,(a[1]-b[1])*scale.metresLat);
        adjacent.set(other,(adjacent.get(other)??0)+length);
        pairs.set(site,adjacent);
      }
      previous.push(site);
    }
  }
  for (const [a,others] of pairs) for (const [b,sharedM] of others) {
    if (sharedM<2) continue;
    const combinedM2=a.record.lotM2+b.record.lotM2;
    a.record.screening!.adjoining.push({id:b.id,label:b.record.addresses[0].name,sharedM,combinedM2});
    b.record.screening!.adjoining.push({id:a.id,label:a.record.addresses[0].name,sharedM,combinedM2});
  }
  for (const {record} of entries) record.screening!.adjoining.sort((a,b)=>b.combinedM2-a.combinedM2 || a.id-b.id);
}

export function meetsScreening(s:SiteRecordJson,q:SiteQuery) {
  const metrics=s.screening;
  const atLeast=(value?:number|null,min?:number)=>min==null || (value!=null && value>=min);
  const atMost=(value?:number|null,max?:number)=>max==null || (value!=null && value<=max);
  return atLeast(s.lotM2,q.minLotM2) && atMost(s.lotM2,q.maxLotM2) &&
    atLeast(metrics?.longestFrontageM,q.minFrontageM) && atLeast(metrics?.depthM,q.minDepthM) &&
    atMost(s.gradePercent,q.maxGrade) && atMost(metrics?.coveragePercent,q.maxCoveragePercent) &&
    atLeast(metrics?.remainingM2,q.minRemainingM2) && atLeast(metrics?.adjoining[0]?.combinedM2,q.minCombinedM2) &&
    (!q.corner || metrics?.cornerCandidate===(q.corner==="candidate"));
}
