import type { PlainMessage } from "@bufbuild/protobuf";
import type { LineString, MultiPolygon, Polygon } from "geojson";
import type {
  GetSiteAssessmentResponse, QuerySitesRequest, QuerySitesResponse, SiteOutline, SiteRecord, SiteRelease, SiteTotals,
} from "../../gen/property/v1/sites_pb";

// Vanguard emits null for unavailable wrappers and native arrays for
// google.protobuf.ListValue. The same wire types drive the reader and the UI.
export type Json<T> = T extends (infer V)[] ? Json<V>[] : T extends object
  ? { [K in keyof T]: Json<T[K]> | (undefined extends T[K] ? null : never) }
  : T;
export type SiteQuery = PlainMessage<QuerySitesRequest>;
export const heatFilters=["heatScope","minHeatC","blockTreesBelow","heatBlock"] as const;
export const drainageFilters=["catchmentCode","catchmentSplit","waterLayer"] as const;
export const developmentFilters=["salCode","minLotM2","maxLotM2","minFrontageM","minDepthM","maxGrade",
  "maxCoveragePercent","minRemainingM2","corner","minCombinedM2","heritage","zoneCode"] as const;
export const filters=[...developmentFilters,"streetName","flood","building","ground","minGrade","minPhotoPercent","photoReview","sewerReview","utilityLayer","utilityInset",
  "hydroLayer","maxHydroDistanceM",
  ...heatFilters,...drainageFilters,"maxWaterDistanceM","canopyBelow","strip","minStripWidth","review","bbox","polygon","planningCode","minControlPercent"] as const;
export const clearFilters=Object.fromEntries(filters.map(key=>[key,null]));

// Only carry editable filters back from a comparison or inspection. Never follow a URL
// from a query string or reuse page cursors from another result set.
export function selectionFilters(source:SiteQuery|Pick<URLSearchParams,"get">) {
  const result=new URLSearchParams();
  for (const key of filters) {
    const value="get" in source ? source.get(key) : source[key];
    if (value!=null && value!=="") result.set(key,String(value));
  }
  return result;
}

export const streetLabel=(name:string)=>name.trim().replace(/\s+/g," ").toUpperCase();

export function matchingAddress(site:SiteRecordJson,name?:string) {
  const street=name && streetLabel(name);
  return (street && site.addresses.find(a=>a.streetName===street)) || site.addresses[0];
}

export type SiteGeometry = Polygon | MultiPolygon;
export type SiteRecordJson = Omit<Json<PlainMessage<SiteRecord>>, "lot"|"layers"|"trails"> & {
  lot?: SiteGeometry;
  layers: { kind:string; geometry:SiteGeometry }[];
  trails: LineString[];
};
export type Release = Json<PlainMessage<SiteRelease>>;
export type Outline = Json<PlainMessage<SiteOutline>>;
export type Totals = Json<PlainMessage<SiteTotals>>;
export type SiteResults = Omit<Json<PlainMessage<QuerySitesResponse>>, "results"|"release"|"totals"> & {
  results: SiteRecordJson[];
  release: Release;
  totals: Totals;
};
export type LineMatch=SiteResults["utilityMatches"][string];
export type LineIndex=NonNullable<SiteResults["utilityIndex"]>;
export type LineOption=LineIndex["options"][number];
export const insetGroup=(match:LineMatch)=>match.insetLines==null ? "unavailable" : match.insetLines>0 ? "retained" : "below";
export function crossingSummary({lines,insetLines}:LineMatch) {
  const count=lines===1 ? "1 line" : lines+" lines";
  return count+" · "+(insetLines==null ? "Inset unavailable" : insetLines+" retained");
}
export type HeatIndex=NonNullable<SiteResults["heatIndex"]>;
export type HeatBlock=SiteResults["heatBlocks"][number];
export type SiteHeat=NonNullable<SiteRecordJson["heat"]>;
export type HeatReading=NonNullable<SiteHeat["block"]>;
export function byHeat(q:SiteQuery|Pick<URLSearchParams,"get">) {
  return heatFilters.some(k=>"get" in q ? !!q.get(k) : q[k]!=null);
}

export function meetsHeat({block,coveragePercent,shares}:SiteHeat,q:SiteQuery) {
  if ((q.heatScope==="mapped" && !block) || (q.heatScope==="unmapped" && block)) return false;
  if (q.heatScope==="multiple" && shares.length<2) return false;
  if (q.heatScope==="partial" && !(coveragePercent>0 && coveragePercent<100)) return false;
  if (q.minHeatC!=null && (!block || block.excessC<q.minHeatC)) return false;
  if (q.blockTreesBelow!=null && (!block || block.treePercent>=q.blockTreesBelow)) return false;
  return !q.heatBlock || q.heatBlock===block?.code;
}

export type DrainageIndex=NonNullable<SiteResults["drainageIndex"]>;
export type DrainageMatch=SiteResults["drainageMatches"][string];
export type HydroMatch=SiteResults["hydroMatches"][string];
export type WaterMatch=DrainageMatch | HydroMatch;
export function byDrainage(q:SiteQuery|Pick<URLSearchParams,"get">) {
  return drainageFilters.some(k=>"get" in q ? !!q.get(k) : !!q[k]);
}
export function meetsCatchments(parts:DrainageMatch["catchments"],q:SiteQuery) {
  return (!q.catchmentCode || parts.some(p=>p.code===q.catchmentCode && p.percent>0)) &&
    (!q.catchmentSplit || (parts[1]?.percent??0)>(q.catchmentSplit==="aboveOne" ? 1 : 0));
}
export type SewerMatch=SiteResults["sewerMatches"][string];
export function sewerLocations({inside,boundary,nearby}:Pick<SewerMatch,"inside"|"boundary"|"nearby">) {
  return [inside && inside+" inside",boundary && boundary+" at the edge",nearby && nearby+" nearby"].filter(Boolean).join(" · ");
}
export type Assessment = Omit<Json<PlainMessage<GetSiteAssessmentResponse>>, "site"|"release"> & {
  site: SiteRecordJson;
  release: Release;
};

/** Match an exact verified address. A neighbour or a second unit on the same
 * outline cannot supply this address's local correction. */
export function sitePin(site:Pick<SiteRecordJson,"addresses">,uuid:string) {
  return site.addresses.find(a=>a.uuid===uuid || a.local?.uuid===uuid);
}

export function siteModelKey({site,uuid}:Pick<Assessment,"site"|"uuid">) {
  return sitePin(site,uuid)?.local?.uuid??uuid;
}

/** The reference population stays fixed when the user filters or draws a region. */
export function stripComparisons(widths:(number|null|undefined)[]) {
  const measured=widths.filter((v):v is number=>v!=null && Number.isFinite(v)).sort((a,b)=>a-b);
  const ranks=new Map<number,NonNullable<SiteRecordJson["stripComparison"]>>();
  const n=measured.length;
  if (n) {
    const medianM=(measured[Math.floor((n-1)/2)]+measured[Math.floor(n/2)])/2;
    measured.forEach((w,i)=>{
      if (!ranks.has(w)) ranks.set(w,{medianM,measuredSites:n,atLeastAsWide:n-i});
    });
  }
  return ranks;
}

export const positive = (value:number|null|undefined):value is number => value!=null && value>0;

export function studyBuilding(site:SiteRecordJson) {
  if (!positive(site.studyM2)) return "";
  if (site.studyBuildingM2==null) return "studyUnknown";
  return site.studyBuildingM2>0 ? "studyHit" : "studyMiss";
}

export function category(planning:number|null|undefined,study:number|null|undefined) {
  if (study==null || planning==null) return "incomplete";
  if (planning>0 && study>0) return "both";
  return planning>0 ? "planningOnly" : study>0 ? "studyOnly" : "neither";
}
