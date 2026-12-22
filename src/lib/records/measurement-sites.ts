import type { PlainMessage } from "@bufbuild/protobuf";
import type { MeasurementSite, QueryMeasurementSitesRequest } from "../../gen/property/v1/record_pb";
import { credit } from "../explorer/display";
import { measurementCoverage } from "../explorer/index-read";
import { EvidenceError } from "../explorer/evidence-error";
import { METRICS, type Metric } from "../explorer/types";
import { fingerprint } from "./identity";
import { combineRows, qualitySources } from "./quality";
import { sampleFields, strata, type Stratum } from "./sampling";
import type { QualityRow } from "./signals";

export type MeasurementSitesQuery=PlainMessage<QueryMeasurementSitesRequest>;
type Candidate=PlainMessage<MeasurementSite> & {stratum:Stratum};

export async function measurementAreas(signal:AbortSignal) {
  const areas=await measurementCoverage(sampleFields,signal);
  return {areas,attribution:credit,notes:[
    "Each count covers distinct mapped outlines with a numeric reading, including zero. Repeated units and register aliases count once.",
    "Coverage precedes identity review, selection by site condition and any private exclusions. Use measurement sites to plan visits."]};
}

export function sampleSites(target:QualityRow[],grades:QualityRow[],aerial:QualityRow[]) {
  const indexed=(rows:QualityRow[])=>new Map(rows.map(r=>[r.groupId,r]));
  const slopes=indexed(grades),photos=indexed(aerial);
  const changed=()=>new EvidenceError(422,"The address groups changed. Prepare the list again.");
  if (grades.length!==target.length || aerial.length!==target.length || slopes.size!==target.length ||
    photos.size!==target.length || indexed(target).size!==target.length) throw changed();
  const sites=new Map<string,QualityRow[]>(),seen=new Set<string>();
  for (const row of target) {
    for (const id of [row.uuid,row.peerUuid]) {
      if (!id) continue;
      if (seen.has(id)) throw changed();
      seen.add(id);
    }
    for (const table of [slopes,photos]) {
      const other=table.get(row.groupId);
      if (!other || row.uuid!==other.uuid || row.peerUuid!==other.peerUuid || row.siteGroup!==other.siteGroup ||
        row.state!==other.state || row.lat!==other.lat || row.lon!==other.lon) throw changed();
    }
    const id=row.siteGroup;
    if (!id || (row.state!=="linked" && row.state!=="single")) continue;
    const group=sites.get(id) ?? [];
    group.push(row);sites.set(id,group);
  }
  const buckets:Record<Stratum,Candidate[]>={shared:[],partial:[],flat:[],slope:[]};
  // Site hashes are independent of values, insertion order and street numbers.
  // Register aliases count as one address. A second unit makes it a shared lot.
  for (const siteGroup of [...sites.keys()].sort()) {
    const addresses=sites.get(siteGroup)!;
    const chosen=addresses.filter(r=>r.value!=null || (r.peerUuid && r.peerValue!=null))
      .sort((a,b)=>a.groupId.localeCompare(b.groupId,"en"))[0];
    if (!chosen) continue;
    const g=slopes.get(chosen.groupId)!,a=photos.get(chosen.groupId)!;
    const grade=g.value ?? g.peerValue;
    const stratum=addresses.length>1 ? "shared" : a.value==null && a.peerValue==null ? "partial"
      : grade==null ? null : grade<=2 ? "flat" : grade>=8 ? "slope" : null;
    if (!stratum) continue;
    const uuid=chosen.value!=null ? chosen.uuid : chosen.peerUuid;
    const name=chosen.value!=null ? chosen.name : chosen.peerName;
    if (!uuid || !name) throw changed();
    const members=addresses.flatMap(r=>r.peerUuid ? [r.uuid,r.peerUuid] : [r.uuid]).sort();
    buckets[stratum].push({siteGroup,uuid,name,members,stratum});
  }
  const counts=Object.fromEntries(strata.map(s=>[s,buckets[s].length]));
  const rows:Candidate[]=[];
  for (let i=0;i<Math.max(...Object.values(counts));i++) {
    for (const key of strata) if (buckets[key][i]) rows.push(buckets[key][i]);
  }
  return {rows,counts};
}

export async function measurementSites(request:MeasurementSitesQuery,signal:AbortSignal) {
  const {offset=0,limit=12}=request;
  const suburb=(request.suburb ?? "MOOROOLBARK").trim().toUpperCase();
  const metric=(request.metric ?? "width") as Metric;
  if (!sampleFields.includes(metric)) throw new EvidenceError(422,"Choose a supported site measurement.");
  const read=async (key:Metric)=>{
    const {area,district,index}=await qualitySources(suburb,key,signal);
    return combineRows(area.rows,district?.rows ?? [],index,key,new Map());
  };
  const [target,grades,aerial]=await Promise.all([read(metric),read("grade"),read("aerialRoof")]);
  signal.throwIfAborted();
  const {rows,counts}=sampleSites(target,grades,aerial);
  const version=fingerprint([suburb,metric,rows]);
  if (request.version && request.version!==version) throw new EvidenceError(422,"Measurement sites changed. Restart the selection.");
  const [label,unit]=METRICS[metric],end=offset+limit;
  return {version,suburb,metric,label,unit,counts,page:{offset,limit,total:rows.length,nextOffset:end<rows.length?end:null},
    rows:rows.slice(offset,end),attribution:credit,notes:[
      "One representative per resolved lot with a source measurement. Exclude prior checks locally using every member UUID.",
      "Shared lots come first in classification, then sites without an aerial roof measurement. Other sites have grades up to 2% or at least 8%.",
      "Groups alternate in stable site order. This sample tests selected conditions and cannot establish suburb-wide accuracy."]};
}
