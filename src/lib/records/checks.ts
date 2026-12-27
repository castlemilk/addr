import { api, connectionSettings, getConnectionGeneration } from "../annotations/api";
import { decodeDraft, draftKey, type LocalDraft } from "../annotations/drafts";
import { normaliseItem, type Item, type ReviewStatus } from "../annotations/model";
import { loadRecord } from "./client";
import { deviceCopy, deviceIds, scanCopies } from "./device";
import { recordShape } from "./shape";
import { readMeasurement } from "./measurement-drafts";
import { checkId, factAdapter, factProject, suburbAdapter, suburbProject, sourceFor, type FieldCheck, type Observation, type Reading,
  type RecordAddress, valueError } from "./types";

export function localDay(date = new Date()) {
  return [date.getFullYear(), String(date.getMonth()+1).padStart(2,"0"),String(date.getDate()).padStart(2,"0")].join("-");
}

export const tagValue = (item: Item, name: string) => item.tags?.find(t => t.startsWith(name+":"))?.slice(name.length+1) || "";
/** A follow-up day as people write it, the same way round as the date a check was saved. */
export const dayOf = (day: string) => /^\d{4}-\d\d-\d\d$/.test(day) ? new Date(day+"T00:00:00").toLocaleDateString("en-AU") : day;
export function setTag(item: Item, name: string, value: string) {
  const tags = item.tags.filter(t => !t.startsWith(name+":"));
  if (value) tags.push(name+":"+value);
  return tags;
}
export const overdue = (item: Item) => !item.tags.includes("closed") && !!tagValue(item,"due") && tagValue(item,"due") <= localDay();
// The server keeps this tag while a check waits for its editor, and drops it once the observation changes or is decided.
const sentBackTag = "review:sent-back";
export const sentBack = (item?: {status?:ReviewStatus;tags?:string[]}) => item?.status === "in_review" && !!item.tags?.includes(sentBackTag);
export const markSentBack = (item: Item) => [...item.tags.filter(tag => tag !== sentBackTag),sentBackTag];
export const clearSentBack = (item: Item) => item.tags.filter(tag => tag !== sentBackTag);
/** The status a person sees. A returned check is still in review on the server. */
export const shownStatus = (item?: {status?:ReviewStatus;tags?:string[]}) => sentBack(item) ? "sent_back" : item?.status;
export function statusLabel(status?: ReviewStatus,tags:string[] = []) {
  if (status === "unreviewed" && tags.includes("closed")) return "Closed";
  if (sentBack({status,tags})) return "Sent back";
  return status ? {in_review:"In review",approved:"Approved",rejected:"Rejected",unreviewed:"Planned"}[status] : "Unchecked";
}
export function newCheck(address: RecordAddress, field: Reading): FieldCheck {
  const source = sourceFor(address,field);
  const title = [address.name,field.subject,field.label].join(" · ");
  return {id:checkId(field),adapter:factAdapter,projectId:factProject,source,revision:0,title,tags:[],status:"unreviewed",notes:"",
    metadata:{action:field.original == null ? "correct" : "confirm",value:field.original ?? "",method:"site",share:false,
      observedOn:localDay(),evidence:""},annotations:[]};
}
export function assignment(brief=""): Observation {
  return {action:"plan",share:false,observedOn:"",method:"",value:"",evidence:"",brief};
}
export type CheckDraft = LocalDraft & {item:FieldCheck};

export function propertyCopy(id:string) {
  return deviceCopy(id,raw=>{
    const draft=decodeDraft(id,raw) as CheckDraft;
    const {adapter,projectId,source,title,tags,notes,metadata,annotations}=draft.item;
    // Drafts may be incomplete observations. Check the shape needed for
    // editing without rejecting a blank field or unsubmitted value.
    if (adapter!==factAdapter || projectId!==factProject || typeof title!=="string" ||
      !/^fact-[a-f0-9]{32}$/.test(id) || id!==checkId(source) || !Number.isSafeInteger(draft.baseRevision) ||
      draft.baseRevision<0 || typeof draft.savedAt!=="string" || !Number.isFinite(Date.parse(draft.savedAt)) ||
      typeof source.key!=="string" || typeof source.uuid!=="string" || typeof source.address!=="string" ||
      !metadata || !["plan","confirm","correct","flag"].includes(metadata.action) ||
      ![metadata.value,metadata.method,metadata.evidence,metadata.observedOn,notes].every(v=>typeof v==="string") ||
      typeof metadata.share!=="boolean" || (metadata.brief!==undefined && typeof metadata.brief!=="string") ||
      (metadata.reference!==undefined && (!metadata.reference ||
        ![metadata.reference.id,metadata.reference.title,metadata.reference.projectId].every(v=>typeof v==="string") ||
        !Number.isSafeInteger(metadata.reference.revision))) ||
      !Array.isArray(tags) || tags.some(t=>typeof t!=="string") || annotations.length>1 ||
      annotations.some(a=>!recordShape(a?.geometry))) throw new Error("Incomplete property draft.");
    return draft;
  });
}

export function inspectPropertyDrafts() {
  try {return scanCopies("fact-",propertyCopy);}
  catch {return null;}
}
export function propertyDrafts() {
  return inspectPropertyDrafts()?.drafts ?? [];
}
export function hasPropertyDraft(id:string) {
  return localStorage.getItem(draftKey(id))!==null;
}

// The ID alone reserves a field, even when a damaged copy cannot be parsed.
export function reservedDraftIds() {
  try {
    const ids=new Set(deviceIds("fact-"));
    for (const id of deviceIds("measurement-")) ids.add(checkId({version:id.slice("measurement-".length)}));
    return ids;
  } catch {return null;}
}

// Never follow a new connection halfway through a queue read or a two-step first save.
function assertCurrent(generation:number, signal?:AbortSignal) {
  signal?.throwIfAborted();
  if (generation !== getConnectionGeneration()) throw new Error("The Fieldwork connection changed. Reload the page.");
}

export const loadSuburbChecks=(signal:AbortSignal)=>readChecks(signal,suburbProject,suburbAdapter);
export const loadChecks=(signal:AbortSignal,uuid?:string)=>readChecks(signal,factProject,factAdapter,uuid);
async function readChecks(signal:AbortSignal,project:string,adapter:string,uuid?:string) {
  const generation = getConnectionGeneration();
  const checks: FieldCheck[] = [];
  const seen = new Set<string>();
  let cursor = "";
  do {
    if (seen.has(cursor)) throw new Error("The queue could not be loaded completely. Refresh and try again.");
    seen.add(cursor);
    const page = await api.items(project,cursor,"",uuid ? 75 : 250,
      {tag:uuid ? "address:"+uuid : undefined, adapter,summary:!uuid && project===factProject});
    assertCurrent(generation,signal);
    for (const item of page.items) {
      if (item.adapter === adapter && item.projectId === project && (!uuid || item.source.uuid === uuid)) {
        checks.push(normaliseItem(item) as FieldCheck);
      }
    }
    cursor = page.nextCursor || "";
  } while (cursor);
  return checks.sort((a,b) => (b.updatedAt ?? "").localeCompare(a.updatedAt ?? ""));
}

/** Whole approved checks. The queue's summaries leave out what was recorded and whether it was applied. */
export async function loadApproved(signal:AbortSignal) {
  const generation=getConnectionGeneration();
  const checks:FieldCheck[]=[],seen=new Set<string>();
  let cursor="";
  do {
    if (seen.has(cursor)) throw new Error("The approved checks could not be loaded completely. Try again.");
    seen.add(cursor);
    const page=await api.items(factProject,cursor,"",75,{adapter:factAdapter,status:"approved"});
    assertCurrent(generation,signal);
    checks.push(...page.items.filter(item=>item.adapter===factAdapter && item.projectId===factProject).map(item=>normaliseItem(item) as FieldCheck));
    cursor=page.nextCursor || "";
  } while (cursor);
  return checks.sort((a,b)=>(b.updatedAt ?? "").localeCompare(a.updatedAt ?? ""));
}

async function ensureProject(generation:number,project=factProject) {
  const {projects} = await api.projects();
  assertCurrent(generation);
  if (projects.some(p => p.id === project)) return;
  try {
    await api.saveProject(project===suburbProject ? {id:suburbProject,name:"Suburb data",description:"Private evidence by locality, field and release."} : {id:factProject,name:"Property data",description:"Address readings and observations for human review."});
  } catch (error) {
    assertCurrent(generation);
    if (!(await api.projects()).projects.some(p => p.id === project)) throw error;
  }
}

async function writeCheck(draft: FieldCheck, status: ReviewStatus, generation:number) {
  assertCurrent(generation);
  const result = await api.saveItem({...draft,status});
  assertCurrent(generation);
  if (result.item.id !== draft.id || result.item.revision <= draft.revision) {
    throw new Error("Save receipt did not match this revision. Refresh before retrying.");
  }
  return normaliseItem(result.item) as FieldCheck;
}

export async function saveCheck(draft: FieldCheck, status: ReviewStatus, beforeWrite?:()=>void) {
  const generation = getConnectionGeneration();
  if (!draft.revision) await ensureProject(generation,draft.adapter===suburbAdapter ? suburbProject : factProject);
  beforeWrite?.();
  return writeCheck(draft,status,generation);
}

export type VisitDetails = {owner:string;due:string;brief:string};

export function assignmentIssue(owner:string, due:string) {
  return owner.trim() || due ? "" : "Choose an owner or a due date.";
}

// Use one create-only path for several fields at one address and for one field
// across a list of addresses. Report receipts individually so retries can skip them.
type PlanSource={address:RecordAddress;field:Reading};
export async function createPlans(sources:PlanSource[],details:VisitDetails,saved:(item:FieldCheck)=>void,
  checkScope:()=>void) {
  const generation=getConnectionGeneration();
  const ready=(plan:FieldCheck)=>{
    checkScope();
    assertCurrent(generation);
    if (hasPropertyDraft(plan.id) || readMeasurement(plan.source.version)) {
      throw new Error(plan.source.label+" has a local draft. Remove it from the visit and review the draft first.");
    }
  };
  if (!sources.length) throw new Error("Select at least one field.");
  const pending=sources.map(({address,field})=>{
    const check=newCheck(address,field);
    check.metadata=assignment(details.brief.trim());
    check.tags=setTag(check,"owner",details.owner.trim());
    check.tags=setTag(check,"due",details.due);
    const issue=checkIssue(check);
    if (issue) throw new Error(issue);
    ready(check);
    return check;
  });
  if (new Set(pending.map(item=>item.id)).size!==pending.length) throw new Error("A field appears twice in this visit.");
  await ensureProject(generation);
  for (const plan of pending) {
    ready(plan);
    const receipt=await writeCheck(plan,"unreviewed",generation);
    checkScope();
    saved(receipt);
  }
}

export async function planVisit(address:RecordAddress,fields:Reading[],details:VisitDetails,live:boolean,
  saved:(item:FieldCheck)=>void) {
  const generation=getConnectionGeneration();
  const server=connectionSettings().url;
  const current=()=>{
    assertCurrent(generation);
    if (server!==connectionSettings().url) throw new Error("The workspace changed. Reload the page.");
  };
  if (live) {
    const latest=await loadRecord(address.uuid,AbortSignal.timeout(30000),false,false);
    const versions=new Map(latest.readings.map(f=>[f.key,f.version]));
    const stale=fields.find(f=>versions.get(f.key)!==f.version);
    if (stale || latest.address.uuid!==address.uuid) {
      throw new Error((stale?.label || "This address")+" changed. Reload the property and compare the source before planning.");
    }
  }
  return createPlans(fields.map(field=>({address,field})),details,saved,current);
}

export function checkIssue(item: FieldCheck) {
  const m = item.metadata;
  if (m.action === "plan") {
    return m.closed ? "" : assignmentIssue(tagValue(item,"owner"),tagValue(item,"due"));
  }
  if (m.action !== "flag") {
    const problem = valueError(item.source,m.value);
    if (problem) return problem;
  }
  if (!m.observedOn || m.observedOn > localDay()) return "Choose an observation date no later than today.";
  if (!m.evidence.trim()) return "Describe what you checked and where the reading came from.";
  return "";
}
