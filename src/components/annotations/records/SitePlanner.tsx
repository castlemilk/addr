"use client";

import { useEffect, useRef, useState } from "react";
import { Check, X } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { addressParts } from "../../../lib/explorer/display";
import { METRICS } from "../../../lib/explorer/types";
import { assignmentIssue, reservedDraftIds, type VisitDetails } from "../../../lib/records/checks";
import { assignVisits, type FieldList } from "../../../lib/records/field-list";
import type { Workspace } from "../../../lib/records/device";
import { checkId, type FieldCheck } from "../../../lib/records/types";
import AssignmentInputs from "./AssignmentInputs";

type Props={
  list:FieldList;
  checks:FieldCheck[];
  scope:Workspace;
  onBusy:(busy:boolean)=>void;
  saved:(item:FieldCheck)=>void;
  close:(count:number)=>void;
};

export default function SitePlanner({list,checks,scope,onBusy,saved,close}:Props) {
  const dialog=useRef<HTMLDialogElement>(null);
  const job=useRef<AbortController|null>(null);
  const [drafts]=useState(reservedDraftIds);
  const taken=new Set(checks.map(c=>c.id));
  const available=list.visits.filter(v=>drafts && !drafts.has(checkId(v)) && !taken.has(checkId(v)));
  const [chosen,setChosen]=useState(()=>new Set(available.map(v=>v.version)));
  const [details,setDetails]=useState<VisitDetails>({owner:"",due:"",brief:""});
  const [completed,setCompleted]=useState(0);
  const [error,setError]=useState("");
  const [progress,setProgress]=useState("");
  const saving=!!progress;
  const dirty=!!(details.owner || details.due) && !!chosen.size;

  useEffect(()=>{
    const node=dialog.current!;
    node.showModal();
    return ()=>{job.current?.abort();node.close();};
  },[]);
  useEffect(()=>{
    if (!dirty && !saving) return;
    const warn=(event:BeforeUnloadEvent)=>{event.preventDefault();event.returnValue="";};
    window.addEventListener("beforeunload",warn);
    return ()=>window.removeEventListener("beforeunload",warn);
  },[dirty,saving]);

  function cancel() {
    if (!job.current && (!dirty || window.confirm("Discard unsaved assignments? Saved plans will stay in the queue."))) close(completed);
  }
  async function submit() {
    if (job.current || !chosen.size) return;
    const issue=assignmentIssue(details.owner,details.due);
    if (issue) {setError(issue);return;}
    const controller=new AbortController();
    job.current=controller;
    setError("");setProgress("Checking sites…");onBusy(true);
    try {
      await assignVisits(list,chosen,details,scope,controller.signal,setProgress,check=>{
        saved(check);
        setCompleted(n=>n+1);
        setChosen(previous=>{
          const next=new Set(previous);
          next.delete(check.source.version);
          return next;
        });
      });
      close(completed+chosen.size);
    } catch (err) {
      if (!controller.signal.aborted) setError(apiError(err,"plan"));
    } finally {
      job.current=null;onBusy(false);setProgress("");
    }
  }

  return <dialog ref={dialog} className="pr-visit pb-assign" aria-labelledby="pb-assign-title" onCancel={e=>{e.preventDefault();cancel();}}>
    <div className="pr-table-title">
      <div><h2 id="pb-assign-title">Assign field visits</h2><small>{METRICS[list.metric][0]} · One plan per selected site</small></div>
      <button className="fw-icon-button" disabled={saving} onClick={cancel} aria-label="Close field assignments"><X size={18}/></button>
    </div>
    <div className="pr-visit-scroll">
      <div className="pr-editor">
        <fieldset className="pr-edit pr-assign" disabled={saving || !available.length}>
          <legend>Choose an owner or a due date. Sites with checks or local drafts are excluded.</legend>
          <AssignmentInputs {...details} onOwner={owner=>setDetails({...details,owner})} onDue={due=>setDetails({...details,due})}/>
        </fieldset>
      </div>
      {!!available.length && <div className="pr-visit-choose">
        <button className="fw-text-button" disabled={saving} onClick={()=>{
          setError("");setChosen(new Set(chosen.size===available.length ? [] : available.map(v=>v.version)));
        }}>{chosen.size===available.length ? "Clear selection" : "Select all"}</button>
      </div>}
      {!available.length && <p className="pr-empty">{drafts ? "Every site already has a check or local draft." : "Could not check local drafts. Reopen the list."}</p>}
      {available.map(({version,name})=>{
        const selected=chosen.has(version);
        const {street,place}=addressParts(name);
        return <button key={version} className="pr-visit-field" data-visit={version} disabled={saving} aria-pressed={selected} onClick={()=>{
          const next=new Set(chosen);
          if (selected) next.delete(version);else next.add(version);
          setChosen(next);setError("");
        }}><span className="pr-tick">{selected && <Check size={13}/>}</span><span><strong>{street}</strong><small>{place}</small></span></button>;
      })}
    </div>
    {error && <div role="alert" className="pr-error">{error}</div>}
    <footer>
      <div role="status"><strong>{progress || chosen.size+" selected"}</strong>{completed>0 && <small>{completed} saved</small>}</div>
      <button className="fw-button" disabled={saving} onClick={cancel}>Cancel</button>
      <button className="fw-button fw-primary" disabled={saving || !chosen.size} onClick={()=>void submit()}>{completed ? "Save remaining" : "Save plans"}</button>
    </footer>
  </dialog>;
}
