import type { PlainMessage } from "@bufbuild/protobuf";
import type { ListMeasurementAreasResponse, QueryMeasurementSitesResponse } from "../../gen/property/v1/record_pb";
import { draftKey } from "../annotations/drafts";
import { propertyOperation } from "../property-links";
import { eligibleTarget, reviewStatusKnown, siteIdentity } from "./benchmark";
import { createPlans, loadChecks, propertyDrafts, type VisitDetails } from "./checks";
import { loadRecord } from "./client";
import { metricDimension } from "./dimensions";
import { deviceCopy, recordWorkspace, sameWorkspace, type Workspace } from "./device";
import { measurementDrafts } from "./measurement-drafts";
import { sampleFields, samplingOperation, strata, type SampleField, type Stratum } from "./sampling";
import { checkId, type FieldCheck } from "./types";

export { sampleFields, type SampleField } from "./sampling";
const perGroup=3;
export const defaultArea="MOOROOLBARK";
const schema="addr-field-list-v1";
const hash=(s:unknown)=>typeof s==="string" && /^[0-9a-f]{32}$/.test(s);
const uuid=(s:unknown)=>typeof s==="string" && /^(?:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|vicmap-addr-[1-9]\d{0,14})$/.test(s);
type Pin={site:string;uuid:string};
type Target=Pin & {version:string};
export type Visit=Target & {name:string};
export type FieldList={metric:SampleField; suburb:string; visits:Visit[]};
export type MeasurementArea=PlainMessage<ListMeasurementAreasResponse>["areas"][number];
type Transfer={schema:typeof schema;metric:SampleField;targets:Target[]};
type Progress=(text:string)=>void;

export async function loadMeasurementAreas(signal:AbortSignal) {
  const operation=propertyOperation("measurementAreas");
  const response=await fetch(operation.path,{cache:"no-store",signal:AbortSignal.any([signal,AbortSignal.timeout(30000)])});
  if (!response.ok) throw new Error("Field measurement coverage is unavailable.");
  const {areas}:PlainMessage<ListMeasurementAreasResponse>=await response.json();
  if (!Array.isArray(areas) || areas.some(area=>typeof area?.suburb!=="string" || !area.suburb.trim() || !area.counts ||
    !Object.keys(area.counts).length || Object.entries(area.counts).some(([metric,n])=>
      !sampleFields.includes(metric as SampleField) || !Number.isSafeInteger(n) || n<=0)) ||
    new Set(areas.map(a=>a.suburb)).size!==areas.length) throw new Error("Incomplete measurement coverage. Refresh and try again.");
  return areas;
}

function invalid():never {
  throw new Error("Invalid field list. Open a file downloaded from Model accuracy.");
}
function keys(value:unknown,expected:string) {
  return value && typeof value==="object" && Object.keys(value).sort().join(",")===expected;
}

export function readTransfer(input:unknown):Transfer {
  const file=input as Transfer;
  if (!keys(file,"metric,schema,targets") || file.schema!==schema || !sampleFields.includes(file.metric) ||
    !Array.isArray(file.targets) || !file.targets.length || file.targets.length>perGroup*strata.length) invalid();
  const sites=new Set<string>(),addresses=new Set<string>(),versions=new Set<string>();
  for (const t of file.targets) {
    if (!keys(t,"site,uuid,version") || !hash(t.site) || !hash(t.version) || !uuid(t.uuid) ||
      sites.has(t.site) || addresses.has(t.uuid) || versions.has(t.version)) invalid();
    sites.add(t.site);addresses.add(t.uuid);versions.add(t.version);
  }
  return file;
}

// The field copy carries opaque links only. Re-resolve every address and
// measurement against addr on import. Never send notes or estimates in it.
export function transfer(list:FieldList):Transfer {
  return readTransfer({schema,metric:list.metric,targets:list.visits.map(({site,uuid,version})=>({site,uuid,version}))});
}

function validateList(list:FieldList) {
  if (!keys(list,"metric,suburb,visits") || typeof list.suburb!=="string" || !list.suburb.trim() || list.suburb.length>80 ||
    !Array.isArray(list.visits) || list.visits.some(v=>!keys(v,"name,site,uuid,version") || typeof v.name!=="string" || !v.name || v.name.length>512)) invalid();
  transfer(list);
  return list;
}

export function inspectFieldList() {
  return deviceCopy("field-list",raw=>validateList(JSON.parse(raw)));
}

export function savedFieldList():FieldList|undefined {
  const {value,damaged}=inspectFieldList();
  if (damaged) throw new Error("Resolve the unreadable field list in Model accuracy first.");
  return value;
}

function assertList(previous?:FieldList) {
  if (JSON.stringify(previous)!==JSON.stringify(savedFieldList())) throw new Error("The field list changed in another tab. Reload first.");
}
export function keepFieldList(next:FieldList|undefined,previous?:FieldList) {
  assertList(previous);
  const key=draftKey("field-list");
  if (next) localStorage.setItem(key,JSON.stringify(validateList(next)));
  else localStorage.removeItem(key);
}

// Eligibility from private checks and drafts stays on this device. Only ask
// for another page when an excluded lot can still be replaced in its group.
export async function selectSites(metric:SampleField,omit:Set<string>,signal:AbortSignal,suburb=defaultArea) {
  const seen=new Set<string>(),sites=new Set<string>();
  const targets:Pin[]=[];
  const used={shared:0,partial:0,flat:0,slope:0};
  const accepted={...used};
  const limit=perGroup*strata.length;
  const params=new URLSearchParams({suburb,metric,limit:String(limit)});
  const incomplete=()=>new Error("Incomplete field list. Start again with the current register.");
  type Report=PlainMessage<QueryMeasurementSitesResponse>;
  let first:Report|undefined;
  for (;;) {
    signal.throwIfAborted();
    const response=await fetch(samplingOperation.path+"?"+params,{cache:"no-store",signal:AbortSignal.any([signal,AbortSignal.timeout(45000)])});
    if (!response.ok) throw new Error(response.status===422 ? "The register changed. Prepare the list again." : "Measurement sites are unavailable. Reconnect and try again.");
    const batch:Report=await response.json();
    first ??= batch;
    const {page,rows,counts}=batch;
    if (!hash(batch.version) || first.version!==batch.version || batch.suburb!==suburb || batch.metric!==metric ||
      !page || page.offset!==sites.size || page.limit!==limit || !Number.isSafeInteger(page.total) || page.total<sites.size ||
      !counts || strata.some(s=>!Number.isSafeInteger(counts[s]) || counts[s]<0 || first?.counts[s]!==counts[s]) ||
      strata.reduce((n,s)=>n+counts[s],0)!==page.total || !Array.isArray(rows) ||
      rows.length!==Math.min(limit,page.total-sites.size)) throw incomplete();
    for (const row of rows) {
      const s=row.stratum as Stratum;
      if (!strata.includes(s) || ++used[s]>counts[s] || !hash(row.siteGroup) || sites.has(row.siteGroup) ||
        !Array.isArray(row.members) || !row.members.includes(row.uuid)) throw incomplete();
      sites.add(row.siteGroup);
      for (const id of row.members) {
        if (!uuid(id) || seen.has(id)) throw incomplete();
        seen.add(id);
      }
      if (accepted[s]<perGroup && !row.members.some(id=>omit.has(id))) {
        targets.push({site:row.siteGroup,uuid:row.uuid});
        accepted[s]++;
      }
    }
    if (!strata.some(s=>accepted[s]<perGroup && used[s]<counts[s])) break;
    if (page.nextOffset!==sites.size || sites.size>=page.total) throw incomplete();
    params.set("offset",String(sites.size));
    params.set("version",batch.version);
  }
  if (!targets.length) throw new Error("No eligible sites remain. Check the quality map or choose another measurement.");
  return targets;
}

async function visitSource(metric:SampleField,t:Pin & {version?:string},signal:AbortSignal,geometry:boolean) {
  const record=await loadRecord(t.uuid,AbortSignal.any([signal,AbortSignal.timeout(30000)]),false,geometry,metricDimension[metric]);
  const field=record.readings.find(r=>r.key==="metric."+metric);
  if (!reviewStatusKnown(record)) throw new Error("Review status unavailable. Reconnect and try again.");
  if (siteIdentity(record)!==t.site || record.address.uuid!==t.uuid || !field || !eligibleTarget(field) ||
    field.applied || field.reviewed || (t.version && t.version!==field.version)) {
    throw new Error("A site or its measurement changed. Prepare a fresh field list.");
  }
  return {address:record.address,field};
}

export async function prepareFieldList(metric:SampleField,checks:FieldCheck[],input:Transfer|undefined,signal:AbortSignal,progress:Progress,suburb=defaultArea) {
  const workspace=recordWorkspace();
  const check=()=>{
    signal.throwIfAborted();
    if (!sameWorkspace(workspace)) throw new Error("Workspace changed. Reopen Model accuracy.");
  };
  let targets:(Pin & {version?:string})[];
  if (input) {
    const file=readTransfer(input);
    metric=file.metric;
    targets=file.targets;
    suburb="";
  } else {
    check();progress("Choosing sites…");
    const omit=new Set([...checks.map(c=>c.source.uuid),...propertyDrafts().map(d=>d.item.source.uuid),...measurementDrafts().map(d=>d.uuid)]);
    targets=await selectSites(metric,omit,signal,suburb);
  }
  const visits:Visit[]=[];
  for (const t of targets) {
    check();progress("Checking site "+(visits.length+1)+" of "+targets.length);
    const {address,field}=await visitSource(metric,t,signal,false);
    check();
    const area=address.suburb?.trim().toUpperCase();
    if (!area || (suburb && suburb!==area)) throw new Error("Use a field list for a single suburb.");
    suburb=area;
    visits.push({uuid:t.uuid,site:t.site,version:field.version,name:address.name});
  }
  // Mix the four strata and keep the fieldworker's copy free of group labels.
  visits.sort((a,b)=>a.name.localeCompare(b.name,"en-AU",{numeric:true}));
  const list={metric,suburb,visits};
  transfer(list);
  return list;
}

export async function assignVisits(list:FieldList,selected:Set<string>,details:VisitDetails,
  workspace:Workspace,signal:AbortSignal,progress:Progress,saved:(item:FieldCheck)=>void) {
  const current=()=>{
    signal.throwIfAborted();
    if (!sameWorkspace(workspace)) throw new Error("Workspace changed. Reload the original workspace before continuing.");
    assertList(list);
  };
  current();
  const targets=transfer(list).targets.filter(t=>selected.has(t.version));
  if (!targets.length || targets.length!==selected.size) throw new Error("Choose sites from the current field list.");
  const pending=[];
  // A list or queue can be hours old. Check every selection including its
  // original geometry before creating the first plan. Save only fresh sources.
  for (const target of targets) {
    current();
    progress("Checking site "+(pending.length+1)+" of "+targets.length);
    const source=await visitSource(list.metric,target,signal,true);
    if (source.address.suburb?.trim().toUpperCase()!==list.suburb ||
      source.address.name!==list.visits.find(v=>v.version===target.version)?.name) throw new Error("Address changed. Reopen the field list.");
    pending.push(source);
  }
  current();
  const taken=new Set((await loadChecks(signal)).map(c=>c.id));
  current();
  if (targets.some(t=>taken.has(checkId(t)))) throw new Error("Some sites have new checks. Reload to see the latest assignments.");
  let done=0;
  progress("Saving plans…");
  await createPlans(pending,details,receipt=>{
    saved(receipt);
    progress("Saved "+(++done)+" of "+pending.length);
  },current);
}
