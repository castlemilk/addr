import { api, getConnectionGeneration } from "../annotations/api";
import { normaliseItem } from "../annotations/model";
import { collectReferences, compareBaseline, freezeBaseline, type Baseline, type Exclusion, type Sources } from "./benchmark";
import { loadChecks } from "./checks";
import { loadRecord } from "./client";
import type { FieldCheck } from "./types";

export const evaluationUrl="?properties=1&benchmark=1";
type Callback=(finished:number,total:number)=>void;
export type Result={
  baseline:Baseline;
  comparison:ReturnType<typeof compareBaseline>;
  release:string;
  date:string;
};
export async function evaluate(baseline:Baseline|undefined,release:string,signal:AbortSignal,progress:Callback) {
  const generation=getConnectionGeneration();
  const check=()=>{
    signal.throwIfAborted();
    if (generation!==getConnectionGeneration()) throw new Error("The workspace changed. Reload before comparing.");
  };
  if (!release.trim()) throw new Error("Give this release a name.");
  // Looking up only frozen item IDs would miss a later observation for
  // the same site under its second register or another source version.
  const wanted=baseline && new Set(baseline.rows.map(row=>row.key));
  const held=async()=>{
    const all=await loadChecks(signal);
    check();
    return all.filter(item=>item.tags.includes("holdout") && (!wanted || wanted.has(item.source.key)));
  };
  const records=await held();
  const sources:Sources=new Map();
  const items:FieldCheck[]=[];
  const sites=[...new Set(records.filter(i=>i.status==="approved").map(i=>i.source.uuid))];
  const total=sites.length+records.length;
  let done=0;
  progress(0,total);
  // Use a bounded number of requests. Read selected checks only, without
  // exporting the workspace or sending private measurements to addr.
  for (const summary of records) {
    check();
    const {item}=await api.item(summary.id);
    check();
    if (item.id!==summary.id || item.revision!==summary.revision) throw new Error("A held-out check changed. Run the comparison again.");
    items.push(normaliseItem(item) as FieldCheck);
    progress(++done,total);
  }
  for (const uuid of sites) {
    check();
    try {
      const record=await loadRecord(uuid,AbortSignal.any([signal,AbortSignal.timeout(30000)]));
      if (uuid===record.address.uuid) sources.set(uuid,record);
    } catch {check();}
    progress(++done,total);
  }
  const stamp=(list:FieldCheck[])=>list.map(item=>item.id+"/"+item.revision).sort().join(",");
  if (stamp(await held())!==stamp(records)) throw new Error("A held-out check changed. Run the comparison again.");
  const excluded:Exclusion[]=[];
  if (!baseline) {
    const fresh=collectReferences(items,sources);
    excluded.push(...fresh.excluded);
    if (!fresh.rows.length) return {excluded};
    baseline=await freezeBaseline(release,fresh.rows);
  }
  check();
  const comparison=compareBaseline(baseline,items,sources);
  const result:Result={baseline,comparison,release:release.trim(),date:new Date().toISOString()};
  return {result,excluded};
}
