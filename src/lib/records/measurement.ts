import { api } from "../annotations/api";
import { sameWorkspace, type Workspace } from "./device";
import { normaliseItem } from "../annotations/model";
import { eligibleTarget, reviewStatusKnown, siteIdentity } from "./benchmark";
import { checkIssue, hasPropertyDraft, newCheck, saveCheck, setTag } from "./checks";
import { loadRecord } from "./client";
import { evaluationUrl } from "./evaluation";
import { matchesSource } from "./snapshot";
import { checkId, factAdapter, factProject, type FieldCheck, type PropertyRecord, type Reading } from "./types";

export type Measurement = {value:string; method:"site"|"survey"; observedOn:string; evidence:string};

export function measureUrl(uuid:string,version?:string,site?:string) {
  const params=new URLSearchParams({measure:uuid});
  if (version) params.set("target",version);
  if (site) params.set("site",site);
  return evaluationUrl+"&"+params;
}

// The queue contains summaries. They may identify a plan but must never be
// sent back to the service as an edit, even if the revision is unchanged.
export function openMeasurementPlan(item:FieldCheck) {
  return item.adapter===factAdapter && item.projectId===factProject && item.id===checkId(item.source) &&
    item.status==="unreviewed" && item.tags.includes("plan") && !item.tags.includes("closed") &&
    eligibleTarget(item.source);
}

export function measurementOptions(record:PropertyRecord,checks:FieldCheck[]) {
  if (!reviewStatusKnown(record) || !siteIdentity(record)) return [];
  const known=new Map(checks.map(c=>[c.id,c]));
  return record.readings.filter(row=>{
    if (!eligibleTarget(row) || row.reviewed || row.applied || hasPropertyDraft(checkId(row))) return false;
    const item=known.get(checkId(row));
    return !item || (openMeasurementPlan(item) && item.source.uuid===record.address.uuid && item.source.key===row.key);
  });
}

export async function submitMeasurement(record:PropertyRecord,field:Reading,plan:FieldCheck|undefined,
  input:Measurement,scope:Workspace,checkDraft:()=>void) {
  const current=()=>{
    if (!sameWorkspace(scope)) throw new Error("Workspace changed. Reopen this measurement in its original workspace.");
    if (hasPropertyDraft(checkId(field))) throw new Error("Another draft exists for this field. Resolve it before submitting.");
    checkDraft();
  };
  current();
  const {address}=record;
  const site=siteIdentity(record);
  if (!site || !measurementOptions(record,plan ? [plan] : []).includes(field)) {
    throw new Error("This field is no longer available for independent measurement.");
  }
  const note={action:"correct",method:input.method,observedOn:input.observedOn,
    value:input.value,evidence:input.evidence,share:false,independent:true} as const;
  let item=newCheck(address,field);
  const problem=checkIssue({...item,metadata:note});
  if (problem) throw new Error(problem);
  if (plan) {
    const {item:response}=await api.item(plan.id);
    current();
    const full=normaliseItem(response) as FieldCheck;
    if (full.summary || full.revision!==plan.revision || full.id!==checkId(field) ||
      !openMeasurementPlan(full) || full.metadata.action!=="plan" || full.metadata.closed ||
      !matchesSource(address,field,full.source)) {
      throw new Error("This assignment changed. Check the latest plan before recording a measurement.");
    }
    item=full;
  }
  // Revalidate the complete field, including its geometry, immediately before
  // the conditional write. A missing reader cannot establish eligibility.
  const latest=await loadRecord(address.uuid,AbortSignal.timeout(30000),false,true,field.dimension);
  current();
  if (!reviewStatusKnown(latest)) throw new Error("Review status unavailable. Reconnect before submitting.");
  if (latest.address.uuid!==address.uuid || siteIdentity(latest)!==site ||
    !latest.readings.some(row=>row.key===field.key && !row.reviewed && !row.applied && matchesSource(latest.address,row,item.source))) {
    throw new Error("The property or measurement has changed. Reload to check the current source.");
  }
  return saveCheck({...item,metadata:note,tags:setTag(item,"due","")},"in_review",current);
}
