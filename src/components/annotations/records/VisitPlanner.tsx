"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, CalendarPlus, Check, ChevronRight, Search, X } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { assignmentIssue, planVisit, reservedDraftIds } from "../../../lib/records/checks";
import { sourceMatches } from "../../../lib/records/client";
import { checkId, formatReading, type FieldCheck, type PropertyRecord } from "../../../lib/records/types";
import AssignmentInputs from "./AssignmentInputs";

type Props = {
  record:PropertyRecord; live:boolean; checks:FieldCheck[]; gaps?:string;
  save:(check:FieldCheck)=>void; close:(firstKey?:string)=>void;
};

export default function VisitPlanner({record,live,checks,save,close,gaps}:Props) {
  const {address,readings,dimensions} = record;
  const dialog = useRef<HTMLDialogElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const writing = useRef(false);
  const [query,setQuery] = useState("");
  const [dimension,setDimension] = useState(gaps && gaps!=="all" ? gaps : "");
  const [missing,setMissing] = useState(!!gaps);
  const [limit,setLimit] = useState(60);
  const [drafts] = useState(reservedDraftIds);
  const [chosen,setChosen] = useState(new Set<string>());
  const [details,setDetails] = useState({owner:"",due:"",brief:""});
  const [review,setReview] = useState(false);
  const [completed,setCompleted] = useState<string[]>([]);
  const [saving,setSaving] = useState(false);
  const [attempted,setAttempted] = useState(false);
  const [saveError,setSaveError] = useState("");
  const issue = assignmentIssue(details.owner,details.due);
  const error = (attempted && issue) || saveError;
  const names = useMemo(()=>new Map(dimensions.map(d=>[d.id,d.name])),[dimensions]);
  const available = useMemo(()=>{
    const taken = new Set(checks.map(c=>c.id));
    // Put site measurements before repeated mapped features. On a large
    // property there can be hundreds of individual crown or panel readings.
    return readings.filter(r=>drafts && !taken.has(checkId(r)) && !drafts.has(checkId(r)))
      .sort((a,b)=>Number(b.key.startsWith("observed."))-Number(a.key.startsWith("observed.")));
  },[readings,checks,drafts]);
  const selected = available.filter(r=>chosen.has(r.key));
  const shown = review ? selected : available.filter(r=>(!dimension || r.dimension===dimension) &&
    (!missing || r.original==null) && sourceMatches(r,query));
  const pending = selected.length;
  const scope = new Set(selected.map(r=>r.dimension)).size;
  const dirty = pending>0 || !!(details.owner || details.due || details.brief);

  useEffect(()=>{
    const node = dialog.current!;
    node.showModal();
    return ()=>node.close();
  },[]);
  useEffect(()=>{
    if (!dirty && !saving) return;
    const warn = (event:BeforeUnloadEvent)=>{event.preventDefault();event.returnValue="";};
    window.addEventListener("beforeunload",warn);
    return ()=>window.removeEventListener("beforeunload",warn);
  },[dirty,saving]);
  function cancel() {
    if (!writing.current && (!dirty || window.confirm("Discard unsaved visit selections? Saved checks will stay in the queue."))) close();
  }
  function resetList() {
    setLimit(60);
    list.current?.scrollTo(0,0);
  }
  function toggle(key:string) {
    const next = new Set(chosen);
    if (next.has(key)) next.delete(key); else next.add(key);
    setChosen(next);setSaveError("");
    if (!next.size) {setAttempted(false);setReview(false);}
  }
  async function submit() {
    if (writing.current || !pending) return;
    setAttempted(true);setSaveError("");
    if (issue) return;
    writing.current = true;
    setSaving(true);
    try {
      await planVisit(address,selected,details,live,check=>{
        save(check);
        setCompleted(before=>[...before,check.source.key]);
        setChosen(before=>{ const next = new Set(before);next.delete(check.source.key);return next; });
      });
      close(completed[0] || selected[0].key);
    } catch (failure) {
      setSaveError(apiError(failure,"plan"));
    } finally {writing.current=false;setSaving(false);}
  }
  return <dialog className="pr-visit" ref={dialog} aria-labelledby="visit-title" onCancel={e=>{e.preventDefault();cancel();}}>
    <div className="pr-table-title">
      <div><h2 id="visit-title">{review ? "Assign checks" : "Plan a visit"}</h2><small>{address.name}</small></div>
      <button className="fw-icon-button" disabled={saving} onClick={cancel} aria-label="Close visit planner"><X size={18}/></button>
    </div>
    {!review && <div className="pr-visit-choose">
      <p>Choose fields across dimensions. Saved checks and local drafts are excluded.</p>
      <div className="pr-tools">
        <label className="pr-input"><Search size={16}/><input type="search" aria-label="Find visit fields"
          placeholder="Find a field or feature" value={query} onChange={e=>{setQuery(e.target.value);resetList();}}/></label>
        <select value={dimension} aria-label="Visit dimension" onChange={e=>{setDimension(e.target.value);resetList();}}>
          <option value="">All dimensions</option>
          {dimensions.map(d=><option key={d.id} value={d.id}>{d.name}</option>)}
        </select>
      </div>
      <div className="pr-table-title">
        <label><input type="checkbox" checked={missing} onChange={e=>{setMissing(e.target.checked);resetList();}}/>Missing source only</label>
        <small>{shown.length} available</small>
      </div>
    </div>}
    <div ref={list} className="pr-visit-scroll" key={String(review)}>
      {review && <div className="pr-editor">
        <fieldset className="pr-edit pr-assign" disabled={saving}>
          <legend>Choose an owner or due date for these checks.</legend>
          <AssignmentInputs {...details} onOwner={owner=>setDetails({...details,owner})}
            onDue={due=>setDetails({...details,due})} onBrief={brief=>setDetails({...details,brief})}/>
        </fieldset>
      </div>}
      {!shown.length && <div className="pr-empty"><h3>{!drafts ? "Could not check local drafts. Reload to retry." : available.length ? "No matching fields" : "No unchecked fields available"}</h3>
        {available.length>0 && <button className="fw-button" onClick={()=>{setQuery("");setDimension("");setMissing(false);resetList();}}>Clear filters</button>}</div>}
      {shown.slice(0,review ? undefined : limit).map(field=>
        <button className="pr-visit-field" key={field.key} data-visit-field={field.key}
          aria-pressed={chosen.has(field.key)} disabled={saving} onClick={()=>toggle(field.key)}>
          {!review && <span className="pr-tick">{chosen.has(field.key) && <Check size={14}/>}</span>}
          <span><strong>{field.label}</strong><small>{names.get(field.dimension)} · {field.subject}</small></span>
          <span>{field.original==null ? "Missing" : formatReading(field)}</span>
          {review && <X aria-label="Remove" size={15}/>}
        </button>)}
      {!review && limit<shown.length && <button className="fw-button pr-more" onClick={()=>setLimit(n=>n+60)}>Show more fields</button>}
    </div>
    {error && <p className="pr-error" role="alert">{error}</p>}
    <footer>
      <div role="status">{!!completed.length && <strong>{completed.length} saved · </strong>}
        {pending} selected{scope>0 && <small>{scope} {scope===1?"dimension":"dimensions"}</small>}</div>
      {review && <button className="fw-button" disabled={saving} onClick={()=>{setReview(false);setAttempted(false);setSaveError("");resetList();}}>
        <ArrowLeft size={15}/>Back</button>}
      <button className="fw-button fw-primary" disabled={!pending || saving} onClick={()=>{
        if (!review) {setReview(true);return;}
        void submit();
      }}>{review ? <><CalendarPlus size={15}/>{saving ? "Saving…" : completed.length ? "Save remaining" : "Save plans"}</> : <>Continue<ChevronRight size={15}/></>}</button>
    </footer>
  </dialog>;
}
