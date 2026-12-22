import { matchesSource } from "./snapshot";
import { checkId, factAdapter, factProject, valueError, type FieldCheck, type PropertyRecord, type Reading } from "./types";

// Compare reproducible property-level quantities. Repeated feature names,
// historical surveys and statutory designations are not physical targets.
const targets=new Set(["roof.height","roof.area","roof.width","roof.length",
  ...["strip","frontage","width","remaining","green","dark","paths","crossings","grade","relief","elevation",
    "lot","buildings","built","aerialRoof","savedRoof","crowns","canopy","solar","pool"].map(k=>"metric."+k)]);
export function eligibleTarget(field:Pick<Reading,"key"|"kind"|"original">) {
  return targets.has(field.key) && (field.kind==="number" || field.kind==="integer") &&
    typeof field.original==="string" && !valueError({kind:field.kind},field.original);
}
export function siteIdentity(record:PropertyRecord) {
  const id=record.identity;
  if (!id || (id.state!=="linked" && id.state!=="single")) return;
  return id.siteGroup;
}

type Reference={
  uuid:string; site:string; key:string; label:string; unit:string; dimension:string; kind:string;
  version:string; revision:number; method:string; observedOn:string; measured:number; baseline:number;
};
type Sample={schema:"addr-holdout-v1"; name:string; date:string; rows:Reference[]};
export type Baseline=Sample & {sha256:string};
export type Sources=Map<string,PropertyRecord>;
export type Exclusion={uuid:string;key:string;reason:string};
export type Score=Reference & {current:number;currentVersion:string};

function bound(item:FieldCheck) {
  const {source,metadata:m}=item;
  return item.projectId===factProject && item.adapter===factAdapter && item.status==="approved" &&
    item.tags.includes("holdout") && m?.independent===true && m.share===false && !m.application &&
    (m.method==="site" || m.method==="survey") && m.action==="correct" && !!m.evidence?.trim() &&
    item.id===checkId(source) && item.revision>=2 && eligibleTarget(source) && !valueError(source,m.value);
}
const keyFor=(r:Pick<Reference,"site"|"key">)=>r.site+"/"+r.key;

// A later site measurement may have a different address UUID or model version.
// Reconcile all approved measurements for the same physical target on each run.
function duplicateTargets(checks:FieldCheck[],sources:Sources) {
  const seen=new Set<string>();
  const duplicates=new Set<string>();
  for (const item of checks) {
    if (!bound(item)) continue;
    const record=sources.get(item.source.uuid);
    const site=record && siteIdentity(record);
    if (!site) continue;
    const target=keyFor({site,key:item.source.key});
    if (seen.has(target)) duplicates.add(target);
    seen.add(target);
  }
  return duplicates;
}
// A source-only service cannot apply corrections. If an enabled reader
// fails, the absence of review data tells us nothing about prior sharing.
export function reviewStatusKnown({fieldwork}:PropertyRecord) {
  return fieldwork==="connected" || fieldwork==="disabled";
}
const unknownReview="Review status unavailable";
function truth(item:FieldCheck,site:string):Reference {
  const {source,metadata:m}=item;
  const {uuid,key,label,unit,dimension,kind,version}=source;
  return {uuid,site,key,label,unit,dimension,kind,version,revision:item.revision,method:m.method,observedOn:m.observedOn,
    measured:Number(m.value),baseline:Number(source.original)};
}
function omit(item:FieldCheck,reason:string):Exclusion {
  return {uuid:item.source.uuid,key:item.source.key,reason};
}
function same(a:Reference,b:Reference) {
  return Object.keys(a).length===Object.keys(b).length &&
    (Object.keys(a) as (keyof Reference)[]).every(k=>a[k]===b[k]);
}

// Refuse ambiguous truth instead of picking a unit or double-counting a
// building represented in two registers. A group never straddles samples.
export function collectReferences(held:FieldCheck[],sources:Sources) {
  const duplicates=duplicateTargets(held,sources);
  const rows:Reference[]=[];
  const excluded:Exclusion[]=[];
  for (const item of held) {
    if (!bound(item)) {excluded.push(omit(item,"Needs independent approval"));continue;}
    const record=sources.get(item.source.uuid);
    if (!record) {excluded.push(omit(item,"Address unavailable"));continue;}
    if (!reviewStatusKnown(record)) {excluded.push(omit(item,unknownReview));continue;}
    const site=siteIdentity(record);
    if (!site) {excluded.push(omit(item,"Unresolved site"));continue;}
    const row=record.readings.find(r=>r.key===item.source.key);
    if (!row || !matchesSource(record.address,row,item.source)) {
      excluded.push(omit(item,"Source has changed"));continue;
    }
    if (row.applied || row.reviewed) {excluded.push(omit(item,"Already shared or applied"));continue;}
    const entry=truth(item,site);
    if (duplicates.has(keyFor(entry))) {excluded.push(omit(item,"Duplicate site and field"));continue;}
    rows.push(entry);
  }
  rows.sort((a,b)=>keyFor(a).localeCompare(keyFor(b),"en"));
  return {rows,excluded};
}

async function checksum(sample:Sample) {
  const bytes=new TextEncoder().encode(JSON.stringify(sample));
  const hash=await crypto.subtle.digest("SHA-256",bytes);
  return Array.from(new Uint8Array(hash),byte=>byte.toString(16).padStart(2,"0")).join("");
}
export async function freezeBaseline(name:string,rows:Reference[]):Promise<Baseline> {
  if (!rows.length || !name.trim() || name.trim().length>100) throw new Error("A baseline needs a release name and at least one approved measurement.");
  const data:Sample={schema:"addr-holdout-v1",name:name.trim(),date:new Date().toISOString(),rows};
  return {...data,sha256:await checksum(data)};
}
const hash32=(s:unknown)=>typeof s==="string" && /^[a-f0-9]{32}$/.test(s);
const label=(s:unknown,size:number)=>typeof s==="string" && s.length<=size;
export async function openBaseline(input:unknown):Promise<Baseline> {
  const data=input as Baseline;
  const fail=()=>new Error("Invalid or changed baseline. Open the original Fieldwork benchmark JSON.");
  if (data?.schema!=="addr-holdout-v1" || !label(data.name,100) || !data.name.trim() || !label(data.date,40) ||
    !Number.isFinite(Date.parse(data.date)) || !Array.isArray(data.rows) || !data.rows.length || data.rows.length>50000) throw fail();
  const {schema,name,date,rows,sha256}=data;
  const seen=new Set<string>();
  for (const row of rows) {
    if (!row || !label(row.uuid,80) || !/^(?:[a-f0-9-]{36}|vicmap-addr-[1-9]\d{0,14})$/.test(row.uuid) ||
      !hash32(row.site) || !hash32(row.version) || !targets.has(row.key) || !label(row.label,180) ||
      !label(row.dimension,40) || !label(row.unit,60) || !["integer","number"].includes(row.kind) ||
      !["site","survey"].includes(row.method) || !label(row.observedOn,10) || !Number.isSafeInteger(row.revision) ||
      row.revision<2 || !Number.isFinite(row.measured) || !Number.isFinite(row.baseline) || seen.has(keyFor(row))) throw fail();
    seen.add(keyFor(row));
  }
  if (await checksum({schema,name,date,rows})!==sha256) throw fail();
  return {schema,name,date,rows,sha256};
}

// Reconfirm the frozen approval in this workspace. Changes to the source model
// are expected. A changed truth, unit, site or missing output is a coverage loss.
export function compareBaseline(input:Baseline,checks:FieldCheck[],sources:Sources) {
  const items=new Map(checks.map(item=>[item.id,item]));
  const duplicates=duplicateTargets(checks,sources);
  const scores:Score[]=[],excluded:Exclusion[]=[];
  for (const ref of input.rows) {
    const {uuid,key}=ref;
    const reject=(reason:string)=>excluded.push({uuid,key,reason});
    const item=items.get(checkId(ref));
    if (!item || !bound(item) || !same(truth(item,ref.site),ref)) {reject("Approval changed or unavailable");continue;}
    const record=sources.get(uuid);
    if (!record) {reject("Address unavailable");continue;}
    if (!reviewStatusKnown(record)) {reject(unknownReview);continue;}
    if (duplicates.has(keyFor(ref))) {reject("Duplicate site and field");continue;}
    if (siteIdentity(record)!==ref.site) {reject("Site changed or ambiguous");continue;}
    const row=record.readings.find(field=>field.key===key);
    if (!row || !eligibleTarget(row)) {reject("No current estimate");continue;}
    if (row.unit!==ref.unit || row.label!==ref.label || row.kind!==ref.kind || row.dimension!==ref.dimension) {
      reject("Measurement definition changed");continue;
    }
    if (row.applied || row.reviewed) {reject("Already shared or applied");continue;}
    scores.push({...ref,current:Number(row.original),currentVersion:row.version});
  }
  return {scores,excluded,summary:summarise(scores)};
}

function stats(errors:number[]) {
  const absolute=errors.map(Math.abs).sort((a,b)=>a-b);
  const mean=(a:number[])=>a.reduce((n,v)=>n+v/a.length,0);
  return {mae:mean(absolute),bias:mean(errors),p90:absolute[Math.ceil(.9*errors.length)-1]};
}
export function summarise(scores:Score[]) {
  const groups=new Map<string,Score[]>();
  for (const row of scores) {
    const id=JSON.stringify([row.key,row.unit]);
    const list=groups.get(id) ?? [];
    list.push(row);groups.set(id,list);
  }
  return [...groups.values()].map(group=>{
    const {key,label,unit}=group[0];
    const before=stats(group.map(s=>s.baseline-s.measured));
    const after=stats(group.map(s=>s.current-s.measured));
    return {key,label,unit,count:group.length,changed:group.filter(s=>s.version!==s.currentVersion).length,
      before,after,delta:after.mae-before.mae};
  });
}
