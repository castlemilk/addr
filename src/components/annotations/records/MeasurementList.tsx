"use client";

import { useState } from "react";
import { ArrowRight, Download, Trash2 } from "lucide-react";
import { downloadJson } from "../../../lib/annotations/drafts";
import { addressParts } from "../../../lib/explorer/display";
import { dayOf, tagValue } from "../../../lib/records/checks";
import { recordWorkspace, sameWorkspace } from "../../../lib/records/device";
import { measureUrl, openMeasurementPlan } from "../../../lib/records/measurement";
import { clearMeasurementCopy, scanMeasurementDrafts, type MeasurementDraft } from "../../../lib/records/measurement-drafts";
import type { FieldCheck } from "../../../lib/records/types";
import CopyRecovery from "./CopyRecovery";

function localCopies() {
  try {return scanMeasurementDrafts();} catch {return null;}
}

export default function MeasurementList({checks}:{checks:FieldCheck[]}) {
  const [scope]=useState(recordWorkspace);
  const [copies,setCopies]=useState(localCopies);
  const drafts=copies?.drafts;
  const [error,setError]=useState("");
  const plans=checks.filter(item=>openMeasurementPlan(item) && !drafts?.some(row=>row.version===item.source.version))
    .sort((a,b)=>(tagValue(a,"due") || "z").localeCompare(tagValue(b,"due") || "z") || a.title.localeCompare(b.title));
  if (drafts && !drafts.length && !copies.damaged.length && !plans.length && !error) return null;
  function discard(d:MeasurementDraft) {
    if (!window.confirm("Remove this unsent measurement from this device? The assignment stays in Fieldwork.")) return;
    try {
      if (!sameWorkspace(scope)) throw new Error();
      clearMeasurementCopy(d);
      setCopies(localCopies());setError("");
    } catch {
      setError("The workspace or draft changed. Reload before removing it.");
    }
  }
  return <section className="pb-list" aria-label="Independent measurement work">
    {(!drafts || error) && <p className="pr-error" role="alert">{error || "Could not load saved measurements on this device."}</p>}
    {copies?.damaged.map(copy=><CopyRecovery key={copy.key} {...{copy,scope}} onRemove={()=>{setCopies(localCopies());setError("");}}/>)}
    {!!drafts?.length && <>
      <h2>Unsent measurements <small>{drafts.length}</small></h2>
      {drafts.map(d=><div className="pb-job" key={d.version}>
        <a href={measureUrl(d.uuid,d.version,d.site)}><span><strong>{addressParts(d.address).street}</strong><small>{addressParts(d.address).place} · {d.label}</small></span><ArrowRight size={15}/></a>
        <button className="fw-icon-button" aria-label={"Download private measurement for "+d.address}
          onClick={()=>downloadJson(d,"private-measurement-"+d.version.slice(0,10)+".json")}><Download size={16}/></button>
        <button className="fw-icon-button" aria-label={"Remove unsent measurement for "+d.address}
          onClick={()=>discard(d)}><Trash2 size={16}/></button>
      </div>)}
    </>}
    {!!plans.length && <>
      <h2>Open assignments <small>{plans.length}</small></h2>
      <p>Open a planned field without seeing the estimate. Only use this form if you can confirm the measurement is independent.</p>
      {plans.map(item=><div className="pb-job" key={item.id}>
        <a href={measureUrl(item.source.uuid,item.source.version)}>
          <span><strong>{addressParts(item.source.address).street}</strong><small>{addressParts(item.source.address).place} · {item.source.subject} · {item.source.label}</small></span>
          <span>{tagValue(item,"owner") || "Unassigned"}<small>{dayOf(tagValue(item,"due")) || "No date set"}</small></span>
          <ArrowRight size={16}/>
        </a>
      </div>)}
    </>}
  </section>;
}
