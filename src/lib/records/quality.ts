import type { PlainMessage } from "@bufbuild/protobuf";
import type { QualityAddress, QualityDifference, QueryPropertyQualityRequest } from "../../gen/property/v1/record_pb";
import { addressByKey, addressDetails } from "../address-details";
import { credit } from "../explorer/display";
import { EvidenceError } from "../explorer/evidence-error";
import { areaSnapshot } from "../explorer/index-read";
import { mainRoof, sourceRoofRecords } from "../explorer/property";
import { DISTRICT } from "../explorer/street";
import { type AreaRow, type Metric, METRICS } from "../explorer/types";
import { propertyRoof } from "../property-roof";
import { fingerprint } from "./identity";
import { identityFor, links, type LinkIndex } from "./links";

export type QualityQuery = PlainMessage<QueryPropertyQualityRequest>;
type Row = PlainMessage<QualityAddress>;
type Difference = PlainMessage<QualityDifference>;

// This tests the exact active roof selection, including its registered faces.
// Stored nominal heights and nearest building guesses do not describe that model.
async function roofComparisons(index:LinkIndex,signal:AbortSignal) {
  const saved=await sourceRoofRecords();
  const pairs=new Map<string,Difference>();
  for (const roof of saved) {
    if (roof.boundary_source!=="crm") continue;
    const local=addressByKey(roof.address_id);
    if ("error" in local || local.address.full_address!==roof.full_address) continue;
    const peer=index.get(local.address.uuid)?.identity.peer;
    if (!peer) continue;
    const district=addressByKey(peer.uuid);
    if ("error" in district) continue;
    const [a,b]=await Promise.all([local,district].map(async ({address,district})=>{
      signal.throwIfAborted();
      const {mapping}=await addressDetails(address,true,district);
      const selected=propertyRoof(address,saved,mapping?.aerialRoof,mapping?.outlines);
      return mainRoof(address,selected)?.height;
    }));
    if (a!=null && b!=null) {
      pairs.set(local.address.uuid,{key:"roof.height",local:a,district:b,unit:"m"});
    }
  }
  return pairs;
}

const valueOf = (r:Row)=>r.value ?? r.peerValue;
export function fences(values:number[]) {
  // Linear interpolation, quartiles at (n - 1) * p. Avoid unreliable small or
  // constant groups and never treat missing values as an observed zero.
  if (values.length<20) return;
  const sorted=values.slice().sort((a,b)=>a-b);
  const q=(p:number)=>{
    const at=(sorted.length-1)*p, i=Math.floor(at);
    return sorted[i]+(sorted[i+1]-sorted[i])*(at-i);
  };
  const a=q(.25),b=q(.75);
  if (a===b) return;
  const margin=1.5*(b-a);
  return {lower:a-margin,upper:b+margin};
}

export function combineRows(local:AreaRow[],district:AreaRow[],index:LinkIndex,metric:Metric,heights:Map<string,Difference>) {
  const peers=new Map(district.map(r=>[r.uuid,r]));
  const build=(a:AreaRow,localRecord:boolean):Row=>{
    const {name,uuid,lat,lon}=a;
    const identity=identityFor(a,index);
    const other=identity.peer && localRecord ? peers.get(identity.peer.uuid) : undefined;
    const linked=other && identityFor(other,index).peer?.uuid===uuid && a.siteGroup &&
      a.siteGroup===other.siteGroup && a.siteGroup===identity.siteGroup ? other : undefined;
    const incomplete=identity.state==="linked" && !linked;
    const differences:Difference[]=[];
    if (linked) {
      peers.delete(linked.uuid);
      const roof=heights.get(uuid);
      if (roof && Math.round(roof.local*1000)!==Math.round(roof.district*1000)) differences.push(roof);
      if (a.value!=null && linked.value!=null && a.value!==linked.value) {
        differences.push({key:"metric."+metric,unit:METRICS[metric][1],local:a.value,district:linked.value});
      }
    }
    return {name,uuid,lat,lon,groupId:incomplete ? fingerprint(["address",uuid]) : identity.groupId,
      state:incomplete?"review":identity.state,reason:incomplete?"index_mismatch":identity.reason,
      value:a.value ?? undefined,peerUuid:linked?.uuid,peerName:linked?.name,peerValue:linked?.value ?? undefined,
      siteGroup:!incomplete && identity.state!=="review" ? a.siteGroup : undefined,differences,outlier:false};
  };
  const rows=local.map(r=>build(r,true));
  for (const row of peers.values()) rows.push(build(row,false));
  return rows;
}

export function comparisonCounts(rows:Row[],metric:Metric,heights?:Map<string,Difference>) {
  const selected={key:"metric."+metric,compared:0,conflicts:0};
  const roofs={key:"roof.height",compared:0,conflicts:0};
  for (const row of rows) {
    if (!row.peerUuid) continue;
    if (row.value!=null && row.peerValue!=null) selected.compared++;
    if (heights?.has(row.uuid)) roofs.compared++;
    for (const difference of row.differences) {
      if (difference.key===selected.key) selected.conflicts++;
      if (difference.key===roofs.key) roofs.conflicts++;
    }
  }
  return heights ? [selected,roofs] : [selected];
}

export async function qualitySources(suburb:string,metric:Metric,signal:AbortSignal) {
  if (suburb==="ALL" || suburb===DISTRICT || !Object.hasOwn(METRICS,metric)) {
    throw new EvidenceError(422,"Choose one installed suburb and a catalogue metric.");
  }
  const mooroolbark=suburb==="MOOROOLBARK";
  const [area,district]=await Promise.all([areaSnapshot(metric,suburb,true),mooroolbark ? areaSnapshot(metric,DISTRICT,true) : null]);
  if (!area) throw new EvidenceError(404,"No data for this suburb.");
  signal.throwIfAborted();
  const index=mooroolbark ? links() : new Map();
  return {area,district,index,mooroolbark};
}

export async function qualityReport(request:QualityQuery,signal:AbortSignal) {
  const {offset=0,limit=50,signal:filter="all"}=request;
  const suburb=(request.suburb ?? "MOOROOLBARK").trim().toUpperCase();
  const metric=(request.metric ?? "width") as Metric;
  const {area,district,index,mooroolbark}=await qualitySources(suburb,metric,signal);
  const notes=["Source values only. Missing means neither linked register has this measurement. A single address is the unit of comparison.",
    "Unusual values lie outside 1.5 times the interquartile range beyond either quartile. The test needs 20 readings and a non-zero spread. A flag requests review."];
  let heights:Map<string,Difference>|undefined;
  if (mooroolbark) {
    try {
      heights=await roofComparisons(index,signal);
      notes.push("Disagreements compare this metric and the height of selected roofs with saved CRM outlines, where both registers have a value.");
    } catch {
      signal.throwIfAborted();
      notes.push("Roof height comparison unavailable. Only the selected metric was compared.");
    }
  }
  const rows=combineRows(area.rows,district?.rows ?? [],index,metric,heights ?? new Map());
  const comparisons=comparisonCounts(rows,metric,heights);
  const bounds=fences(rows.flatMap(r=>valueOf(r) ?? []));
  let linked=0,review=0,missing=0,conflicts=0,outliers=0;
  const matches=rows.filter(row=>{
    const v=valueOf(row);
    if (bounds && v!=null && (v<bounds.lower || v>bounds.upper)) row.outlier=true;
    if (row.state==="linked") linked++;
    if (row.state==="review") review++;
    if (row.differences.length) conflicts++;
    if (v==null) missing++;
    if (row.outlier) outliers++;
    return filter==="all" || row.state===filter || (filter==="conflict" && row.differences.length>0) ||
      (filter==="missing" && v==null) || (filter==="outlier" && row.outlier);
  });
  const version=fingerprint([suburb,metric,filter,notes,comparisons,rows]);
  if (request.version && request.version!==version) throw new EvidenceError(422,"Quality sources changed. Restart the comparison.");
  const [label,unit]=METRICS[metric];
  const end=offset+limit;
  return {version,suburb,suburbs:area.suburbs.map(r=>r.name).filter(name=>name && name!==DISTRICT),metric,label,unit,
    addresses:rows.length,records:rows.length+linked,linked,review,missing,outliers,conflicts,comparisons,...bounds,
    page:{offset,limit,total:matches.length,nextOffset:end<matches.length?end:null},rows:matches.slice(offset,end),notes,attribution:credit};
}
