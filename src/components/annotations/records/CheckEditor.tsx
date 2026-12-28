"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowRight, Box, CalendarPlus, Check, ChevronLeft, ChevronRight, CornerUpLeft, Download, Flag, LockKeyhole, PencilLine, Save, X } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { matchesSource } from "../../../lib/records/snapshot";
import { usePropertyDraft } from "./usePropertyDraft";
import CopyRecovery from "./CopyRecovery";
import { downloadJson } from "../../../lib/annotations/drafts";
import { isDirty, sameEvidence, type ReviewStatus } from "../../../lib/annotations/model";
import { assignment as planDetails, checkIssue, clearSentBack, localDay, markSentBack, newCheck, saveCheck, sentBack, setTag, shownStatus, statusLabel, tagValue } from "../../../lib/records/checks";
import AssignmentInputs from "./AssignmentInputs";
import { loadRecord, recordQuery } from "../../../lib/records/client";
import { METRICS } from "../../../lib/explorer/types";
import { formatReading, methods, type FieldCheck, type Method, type Observation, type PropertyRecord, type Reading } from "../../../lib/records/types";
import EvidenceLink from "./EvidenceLink";
import AgentReviews from "../AgentReviews";
import CheckHistory from "./CheckHistory";
import CheckPlan from "./CheckPlan";
import Compare, { comparison } from "./Compare";
import ReviewStudio from "./ReviewStudio";
import { useAccess } from "../Teams";

type Props = {
  record:PropertyRecord; field:Reading; saved?:FieldCheck; previous:FieldCheck[]; dimension:string; live:boolean; blocked:boolean;
  onDirty:(dirty:boolean)=>void; onBusy:(busy:boolean)=>void; onSave:(value:FieldCheck)=>void;
  onSelect:(field:Reading)=>void; onPrevious?:()=>void; onNext?:()=>void; onArchive:(item:FieldCheck)=>void;
  reload:()=>void; onStale:(text:string)=>void;
};

export default function CheckEditor({record,field,saved,previous,dimension,live,blocked,onDirty,onBusy,onSave,onSelect,onPrevious,onNext,
  onArchive,reload,onStale}:Props) {
  const access=useAccess();
  const writable=access.edit && (access.review || !saved || (saved.status!=="approved" && saved.status!=="rejected"));
  const [original] = useState(() => saved || newCheck(record.address,field));
  const base = saved ?? original;
  const [draft,setDraft] = useState(base);
  const {scope,recovery,damaged,stale,localError,cache,beforeWrite,clearSaved,removed}=usePropertyDraft(base);
  const canRestore = recovery && matchesSource(record.address,field,recovery.item.source);
  const [studio,setStudio]=useState(false);
  const [drawing,setDrawing] = useState(false);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  const [message,setMessage] = useState("");
  const [serverConflict,setConflict] = useState(false);
  const conflict=serverConflict || stale;
  const pendingCopy=!!recovery || !!damaged;
  const [planVersion,setPlanVersion] = useState(0);
  const [edit,setEdit] = useState(writable && !saved);
  const [returning,setReturning] = useState(false);
  const scroll = useRef<HTMLDivElement>(null);
  const notes = useRef<HTMLTextAreaElement>(null);
  const submitting = useRef(false);
  const m = draft.metadata;
  const dirty = isDirty(base,draft);
  const planned = m.action === "plan";
  const metric = field.key.startsWith("metric.") ? field.key.slice(7) : "";
  const canCompare = live && !dirty && !drawing && !busy && !!record.address.suburb && Object.hasOwn(METRICS,metric);
  const prior = saved && saved.metadata.action !== "plan" ? saved.metadata : undefined;
  const tagChange = !!saved && dirty && !isDirty(base,{...draft,tags:base.tags});
  const saveStatus = planned ? "unreviewed" : tagChange ? base.status : "in_review";
  const returned = sentBack(saved);
  const reviewable = access.review && saved?.status === "in_review" && !returned && !edit;
  // A personal space has nobody to send a check to, and a held-out measurement can't be redone after a reviewer has seen it.
  const canReturn = reviewable && !!access.role && !m.independent;
  const actionList = [
    {id:"confirm",label:"Confirm",Icon:Check},{id:"correct",label:field.original != null ? "Correct" : "Add value",Icon:PencilLine},
    {id:"flag",label:"Flag",Icon:Flag},
  ] as const;

  // The form is below the measured plan. Going to it shows that the press did something, and the reason comes first.
  useEffect(() => {if (returning) notes.current?.focus();},[returning]);
  useEffect(() => {onBusy(busy);return () => onBusy(false);},[busy,onBusy]);
  useEffect(() => {onDirty(dirty || drawing);return () => onDirty(false);},[dirty,drawing,onDirty]);
  useEffect(() => {
    if (!dirty && !busy && !drawing) return;
    const warn = (event:BeforeUnloadEvent) => {event.preventDefault();event.returnValue="";};
    window.addEventListener("beforeunload",warn);
    return () => window.removeEventListener("beforeunload",warn);
  },[dirty,busy,drawing]);

  function update(change:Partial<FieldCheck>) {
    const next = {...draft,...change};
    setDraft(next);cache(next);setError("");setMessage("");
  }
  function meta(change:Partial<Observation>) {update({metadata:{...m,...change}});}
  function beginPlan() {
    update({metadata:planDetails()});
    setEdit(true);
  }
  function beginObservation() {
    const metadata = newCheck(record.address,field).metadata;
    if (prior) {
      metadata.action = "correct";
      metadata.value = "";
    }
    update({metadata,annotations:[],notes:"",tags:setTag(draft,"due","")});
    setPlanVersion(n=>n+1);
    setEdit(true);
    scroll.current?.scrollTo(0,0);
  }
  function restore() {
    if (!canRestore) return;
    const copy = recovery.item as FieldCheck;
    update({metadata:copy.metadata,annotations:copy.annotations,tags:copy.tags,notes:copy.notes});
    setEdit(true);
  }
  function reset() {
    if (!cache()) return;
    setDraft(base);setEdit(!saved);setReturning(false);setError("");setMessage("");
    setDrawing(false);setPlanVersion(n => n+1);
  }

  const save = useCallback(async (status:ReviewStatus,back?:"send"|"take") => {
    if (!writable || submitting.current || blocked || pendingCopy || drawing || conflict) return;
    const issue = checkIssue(draft);
    if (issue) {setError(issue);return;}
    if (status === "rejected" && !draft.notes.trim()) {setError("Give a reason in the review notes.");return;}
    if (back === "send") {
      if (!canReturn) return;
      if (!draft.notes.trim()) {setError("Say what needs to change.");return;}
      if (!tagValue(draft,"owner")) {setError("Choose who should change it.");return;}
    }
    if (back === "take" && !(returned && access.review)) return;
    if ((status === "approved" || status === "rejected") && !reviewable && !(tagChange && status===base.status)) return;
    setBusy(true);setMessage("");setError("");submitting.current=true;
    try {
      beforeWrite();
      if (live) {
        const latest = await loadRecord(record.address.uuid,AbortSignal.timeout(30000),false,false,field.dimension);
        if (!latest.readings.some(r => r.key === field.key && r.version === field.version)) {
          setConflict(true);
          onStale("The source changed for this field. Download your draft and reload the record to compare.");
          return;
        }
      }
      // The server clears the marker once the observation changes. Leave it off here too, for a server that doesn't know it yet.
      const answered=returned && (!sameEvidence(base.metadata,draft.metadata) || !sameEvidence(base.annotations,draft.annotations));
      const tags=back==="send" ? markSentBack(draft) : back==="take" || answered ? clearSentBack(draft) : draft.tags;
      const prepared=draft.metadata.application && status!=="approved"
        ? {...draft,tags,metadata:{...draft.metadata,application:undefined}} : {...draft,tags};
      const next = await saveCheck(prepared,status,beforeWrite);
      setDraft(next);setEdit(false);setReturning(false);onSave(next);
      setMessage(back === "send" ? "Sent back to "+tagValue(next,"owner") : back === "take" ? "Taken back for a decision" :
        next.metadata.action === "plan" ? (next.metadata.closed ? "Plan closed" : "Check planned") :
        tagChange && status===base.status ? "Follow-up updated" : next.status === "approved" ? (next.metadata.share ? "Approved · sharing selected" : "Approved · private") :
        next.status === "rejected" ? "Rejected · private" : "Saved for review");
      clearSaved();
      scroll.current?.scrollTo(0,0);
    } catch (err) {
      const reason = apiError(err);
      setError(reason);
      if (reason.includes("changed on the server")) setConflict(true);
    } finally {setBusy(false);submitting.current=false;}
  },[writable,blocked,pendingCopy,drawing,conflict,beforeWrite,clearSaved,draft,reviewable,live,record.address.uuid,field.key,field.version,field.dimension,onSave,onStale,base,tagChange,returned,canReturn,access.review]);

  useEffect(() => {
    const key = (e:KeyboardEvent) => {
      if (e.key.toLowerCase()==="s" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        if (!e.repeat && dirty && edit && !document.querySelector("dialog[open]")) void save(saveStatus);
      }
    };
    window.addEventListener("keydown",key);
    return () => window.removeEventListener("keydown",key);
  },[dirty,edit,save,saveStatus]);

  function reloadDraft() {
    if (!stale || !dirty || window.confirm("Reopen the saved copy? Unsaved edits in this tab will be lost. Download them first if you need them.")) reload();
  }
  const download=()=>downloadJson(draft,base.id+".json");
  const disabled = !writable || busy || blocked || pendingCopy || conflict;
  const canApply=access.review && !!saved && !edit && !dirty && !blocked && !conflict && !pendingCopy && saved.status==="approved" && m.action==="correct" && m.share;
  const owner = tagValue(draft,"owner"), due = tagValue(draft,"due");
  const assignment = <AssignmentInputs owner={owner} due={due} brief={m.brief} review={!planned && !returning}
    onOwner={value=>update({tags:setTag(draft,"owner",value)})}
    onDue={value=>update({tags:setTag(draft,"due",value)})}
    onBrief={planned ? value=>meta({brief:value}) : undefined}/>;
  return <>
    <div className="pr-editor-head">
      <div className="pr-eyebrow">{dimension} <ChevronRight size={13}/>{field.subject}</div>
      <div className="pr-table-title"><h2>{field.label}</h2>
        <span className="pr-status" data-status={dirty || drawing ? "draft" : shownStatus(saved)}>
          {blocked ? "Unknown" : dirty || drawing ? "Draft" : statusLabel(saved?.status,saved?.tags)}</span></div>
    </div>
    <div className="pr-editor" ref={scroll}>
      {damaged && <CopyRecovery copy={damaged} scope={scope} onRemove={removed}/>}
      {recovery && <div className="pr-warning" role="alert">
        <strong>{recovery.baseRevision === base.revision ? "Local draft available" : "Newer server revision"}</strong>
        <p>Draft from {new Date(recovery.savedAt).toLocaleString("en-AU")} · r{recovery.baseRevision}</p>
        {!canRestore ? <p>The draft describes a different source. Download it to compare before recording a new check.</p> :
          recovery.baseRevision !== base.revision && <p>Current r{base.revision}. Compare the two below before applying the draft as a new observation.</p>}
        <details><summary>Compare draft</summary>
          <p>Local · {String(recovery.item.metadata?.value || (recovery.item.metadata?.action==="plan" ? "Assignment" : "Flag"))} · {String(recovery.item.metadata?.evidence || recovery.item.metadata?.brief || "")}</p>
          <p>{saved ? <>Saved · {base.metadata.value || (base.metadata.action==="plan" ? "Assignment" : "Flag")} · {base.metadata.evidence || base.metadata.brief}</> : "No check saved"}</p>
        </details>
        <div className="pr-actions">
          <button className="fw-button" onClick={restore} disabled={!writable || blocked || conflict || !canRestore}>Restore draft</button>
          <button className="fw-button" disabled={conflict} onClick={reset}>Discard</button>
          <button className="fw-icon-button" aria-label="Download draft" onClick={()=>downloadJson(recovery.item,base.id+"-draft.json")}><Download size={15}/></button>
        </div>
      </div>}
      {returned && !dirty && <div className="pr-warning" role="note"><strong>Sent back{owner && " to "+owner}</strong>
        <p>{saved!.notes}</p><p>{writable ? "Change the observation, its evidence or its drawing, then save it. It goes back to a reviewer." :
          "An editor can change it and save it for another review."}</p></div>}
      {!!previous.length && <div className="pr-warning"><p>The source has changed. Check the new value before using an earlier observation.</p>
        {previous.map(old=><button className="fw-text-button" key={old.id} onClick={()=>onArchive(old)}>View {old.metadata.action === "plan" ? "earlier plan" : "check from "+old.metadata.observedOn}</button>)}</div>}
      {!planned && m.action==="correct" && comparison(field,m.value) ? <Compare field={field} value={m.value} draft={dirty}/> : <div className="pr-evidence">
        <div><span>Source</span><strong title={field.original}>{formatReading(field)}</strong></div>
        {!planned && (saved || m.action==="correct") && <div><span>{dirty ? "Draft" : "Observation"}</span><strong>{m.action === "flag" ? "Flagged" :
          m.value ? formatReading(field,m.value) : "—"}</strong></div>}
      </div>}
      <p className="pr-source">{field.source}</p>
      {canCompare && <a className="pr-reading-link" href={recordQuery()+"&"+new URLSearchParams({
        quality:"1",suburb:record.address.suburb,metric,focus:record.address.uuid,
      })}>Compare in suburb <ArrowRight size={14}/></a>}
      {live && <div className="ps-launch">
        <button type="button" className="fw-button" disabled={busy || drawing || pendingCopy || conflict} onClick={()=>setStudio(true)}>
          <Box size={15}/>{canApply ? m.application ? "Review & roll back" : "Preview & apply" : "Visual review"}
        </button>
        <span>{m.application ? m.application.peerUuid ? "Both registers" : "One register" :
          field.applied && field.applied.sourceUuid!==record.address.uuid ? "Applied from linked address" : "Aerial & 3D"}</span>
      </div>}
      {studio && <ReviewStudio {...{record,field,draft,canApply,setBusy,beforeWrite}} editable={writable && edit && !planned && !blocked && !conflict && !pendingCopy}
        close={()=>setStudio(false)} change={value=>{meta({action:"correct",value});setStudio(false);}}
        saved={(next,message)=>{setDraft(next);setEdit(false);onSave(next);setStudio(false);setMessage(message);setError("");}}/>}
      {m.independent && <p className="pr-warning">Independent measurement · reserved for model evaluation. Recording again removes it from future comparisons.</p>}
      {m.application && <p className="pr-help">Reopening or editing the observation also rolls back this correction.</p>}
      {edit && prior && <div className="pr-previous">
        <strong>Last saved · {prior.observedOn}</strong>
        <span>{prior.action==="flag" ? "Flagged" : formatReading(field,prior.value)}</span>
        {prior.share && saved?.status==="approved" && <p>Changing the observation pauses sharing until another approval.</p>}
      </div>}
      <div className="pr-section pr-plan-wrap">
        <CheckPlan key={planVersion} editable={edit && !disabled && !planned} {...{record,field,onSelect}} value={m.action === "flag" ? undefined : m.value} shape={draft.annotations[0]?.geometry} drawing={setDrawing}
          change={geometry => update({annotations:geometry ? [{...draft.annotations[0],id:"observation",labelId:"",geometry}] : []})}/>
      </div>
      {!planned && base.metadata.action==="plan" && base.metadata.brief && <p className="pr-compare">{base.metadata.brief}</p>}
      {planned ? edit ? <fieldset disabled={disabled} className="pr-section pr-edit pr-assign">
        <legend>Plan a check</legend>
        <p>Choose an owner or a due date. Record the observation when the check is done.</p>
        {assignment}
        {saved && <label className="pr-share"><input type="checkbox" checked={!!m.closed} onChange={e=>meta({closed:e.target.checked})}/>
          Close this plan without a reading</label>}
      </fieldset> : <div className="pr-section">
        <h3>{m.closed ? "Plan closed" : owner || "Unassigned"}{!m.closed && due && " · Due "+due}</h3>
        {m.brief && <p className="pr-note">{m.brief}</p>}
        <p className="pr-help">No observation recorded. This plan is private to Fieldwork.</p>
      </div> : edit ? <fieldset disabled={disabled} className="pr-section pr-edit">
        <legend>Observation</legend>
        <div className="pr-controls">
          {actionList.map(({id,label,Icon}) => <button type="button" key={id} aria-pressed={m.action === id}
            disabled={id==="confirm" && field.original == null} onClick={() => {
              if (id === m.action) return;
              meta({action:id,value:id==="confirm" ? field.original! : "",share:id==="flag" ? false : m.share});
            }}><Icon size={14}/>{label}</button>)}
        </div>
        {m.action === "correct" && <label>Observed value {field.unit && "("+field.unit+")"}
          {field.kind==="boolean" ? <select aria-label="Observed value" value={m.value} onChange={e=>meta({value:e.target.value})}>
            <option value="">Choose…</option><option value="true">Yes</option><option value="false">No</option></select> :
            <input aria-label="Observed value" value={m.value} type={field.kind==="text" ? "text" : "number"}
              step={field.kind==="integer"?1:"any"} maxLength={512} min={field.minimum} max={field.maximum}
              onChange={e=>meta({value:e.target.value})}/>}</label>}
        <div className="pr-pair"><label>Method<select value={m.method} onChange={e=>meta({method:e.target.value as Method})}>
          {Object.entries(methods).map(([id,label])=><option key={id} value={id}>{label}</option>)}</select></label>
          <label>Observed on<input type="date" value={m.observedOn} max={localDay()} onChange={e=>meta({observedOn:e.target.value})}/></label></div>
        <label><span>Evidence <small><LockKeyhole size={11}/> Private</small></span>
          <textarea aria-label="Evidence" maxLength={3000} rows={3} value={m.evidence} onChange={e=>meta({evidence:e.target.value})}
            placeholder={m.action === "flag" ? "What needs checking and why?" : "What did you check? Add a reference, time or measurement method."}/></label>
        <EvidenceLink key={m.reference?.id} value={m.reference} query={record.address.name.split(",")[0]} change={reference=>meta({reference})}/>
        <details className="pr-follow" open={!!(tagValue(base,"owner") || tagValue(base,"due"))}>
          <summary>Owner & follow-up</summary>
          {assignment}
        </details>
        {access.role && !live && !m.share ? <p className="pr-help">Saved within the team. This workspace has no connection to the addr property reader.</p> :
          m.action !== "flag" && <label className="pr-share"><input type="checkbox" checked={m.share} onChange={e=>meta({share:e.target.checked})}/>
          <span>Share in addr after approval<small>Shares the value, method, date and any drawn geometry via the map, API and MCP. Evidence and notes stay private.</small></span></label>}
      </fieldset> : !saved ? <div className="pr-section"><h3>No observation yet</h3>
        <p className="pr-help">An editor can plan this check or record a measurement.</p>
      </div> : <div className="pr-section">
        <h3>{m.action === "confirm" ? "Confirmed" : m.action === "flag" ? "Flagged" : "Observed"} · {m.method && methods[m.method]} · {m.observedOn}</h3>
        <p className="pr-note">{m.evidence}</p>
        {m.reference && <EvidenceLink value={m.reference} query=""/>}
        <p className="pr-help">{m.share ? "Sharing selected · only approved, current data can appear in addr." : "Private to this workspace."}</p>
        {(tagValue(draft,"owner") || tagValue(draft,"due")) && <p>Owner · {tagValue(draft,"owner") || "Unassigned"} · Review by {tagValue(draft,"due") || "unscheduled"}</p>}
        {writable && (saved?.status==="approved" || saved?.status==="rejected" || m.independent) && <button className="fw-button" disabled={disabled}
          onClick={beginObservation}><CalendarPlus size={15}/>Record again</button>}
      </div>}
      {saved && <div className="pr-section">
        {reviewable ? <label>Review notes<textarea ref={notes} aria-label="Review notes" rows={2} value={draft.notes} disabled={disabled}
          placeholder={canReturn ? "Required to send back or reject" : "Required if rejecting"} onChange={e=>update({notes:e.target.value})}/></label> :
          saved.notes && !returned && <p className="pr-note">Review · {saved.notes}</p>}
        {returning && canReturn && <fieldset disabled={disabled} aria-label="Send back to" className="pr-edit pr-assign"><h3>Who should change it?</h3>{assignment}
          <p>They’ll see your review notes and can change the check. It waits for them, and stays private until someone approves it.</p></fieldset>}
        <CheckHistory key={saved.revision} item={saved}/><AgentReviews item={draft}/>
      </div>}
      <details className="pr-details"><summary>Field details</summary><p>{field.key}</p><p>Source revision · {field.version}</p>
        {field.original != null && <p>Exact value · {field.original} {field.unit}</p>}<p>{record.address.uuid}</p></details>
    </div>
    <div className="pr-save">
      {(error || localError) && <p role="alert" className="pr-error">{localError || error}
        {localError && !conflict && !pendingCopy && dirty && <button className="fw-text-button" disabled={busy} onClick={()=>cache(draft)}>Retry local save</button>}
      </p>}
      <div className="pr-save-title">
        <span role="status">{blocked ? "Read only" : busy ? "Checking & saving…" : drawing ? "Finish drawing" : localError ? "Recovery unavailable" :
          dirty ? "Draft on device" : message || (saved ? "Saved · r"+saved.revision : "No check saved")}</span>
        <div><button className="fw-icon-button" title="Download private check" aria-label="Download private check" onClick={download}><Download size={14}/></button>
          <button className="fw-icon-button" aria-label="Previous field" disabled={!onPrevious || busy} onClick={onPrevious}><ChevronLeft size={15}/></button>
          <button className="fw-icon-button" aria-label="Next field" disabled={!onNext || busy} onClick={onNext}><ChevronRight size={15}/></button></div>
      </div>
      <div className="pr-buttons">
        {!writable ? <span className="pr-help">{access.edit ? "A reviewer can reopen this check." : "Viewer · read only"}</span> : conflict ? <>
          {stale && dirty && <button className="fw-button" onClick={download}><Download size={14}/>Download edits</button>}
          <button className="fw-button fw-primary" onClick={reloadDraft}>Reload to compare</button>
        </> : edit ? <>
          {!saved && !dirty && !drawing && !planned && <button className="fw-button" disabled={disabled} onClick={beginPlan}>
            <CalendarPlus size={15}/>Plan check</button>}
          {(dirty || saved || drawing) && <button className="fw-button" disabled={disabled} onClick={reset}>Cancel</button>}
          <button className="fw-button fw-primary" disabled={disabled || drawing || (!!saved && !dirty)}
            onClick={()=>void save(saveStatus)}><Save size={15}/>{planned ? "Save plan" : tagChange ? "Save follow-up" : "Save for review"}</button>
        </> : planned ? <>
          <button className="fw-button" disabled={disabled} onClick={()=>setEdit(true)}>Edit plan</button>
          <button className="fw-button fw-primary" disabled={disabled} onClick={beginObservation}>Record observation</button>
        </> : <>
          {returning && canReturn ? <><button className="fw-button" disabled={busy} onClick={()=>{update({tags:base.tags});setReturning(false);}}>Cancel</button>
            <button className="fw-button fw-primary" disabled={disabled} onClick={()=>void save("in_review","send")}><CornerUpLeft size={14}/>Send back</button></> : <>
          {!m.independent && <button className={returned ? "fw-button fw-primary" : "fw-button"} disabled={disabled} onClick={()=>{setEdit(true);setMessage("");}}><PencilLine size={14}/>{returned ? "Change it" : "Edit"}</button>}
          {returned ? access.review && <button disabled={disabled} className="fw-button" onClick={()=>void save("in_review","take")}>Take it back</button> :
            reviewable ? <>{canReturn && <button disabled={disabled} className="fw-button" onClick={()=>{setReturning(true);setError("");}}>Send back</button>}
            <button disabled={disabled} className="fw-button" onClick={()=>void save("rejected")}><X size={14}/>Reject</button>
            <button disabled={disabled} className="fw-button fw-primary" onClick={()=>void save("approved")}><Check size={14}/>Approve</button></> :
            access.review && <button disabled={disabled} className="fw-button" onClick={()=>void save("in_review")}>Reopen review</button>}</>}
        </>}
      </div>
    </div>
  </>;
}
