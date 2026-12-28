"use client";

import { useContext,useEffect,useRef,useState } from "react";
import { X } from "lucide-react";
import { apiError,getConnectionGeneration } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import { sameEvidence,type ReviewStatus } from "../../../lib/annotations/model";
import { localDay,saveCheck,statusLabel } from "../../../lib/records/checks";
import { recordQuery } from "../../../lib/records/client";
import { formatReading,methods,suburbAdapter,suburbProject,valueError,type FieldCheck,type Observation } from "../../../lib/records/types";
import type { ReviewRow } from "../../../lib/suburbs/quality";
import { AccountContext } from "../Teams";
import CheckHistory from "./CheckHistory";
import EvidenceLink from "./EvidenceLink";

export function reviewFor(row:ReviewRow):FieldCheck {
  const {source}=row;
  return {adapter:suburbAdapter,projectId:suburbProject,source,id:"suburb-"+source.version,revision:0,
    title:[source.address,source.label,source.subject].join(" · "),tags:[],notes:"",status:"in_review",annotations:[],
    metadata:{action:source.original==null?"correct":"confirm",value:source.original??"",method:"record",
      observedOn:"",evidence:"",share:false}};
}

export default function SuburbReview({item,row,version,blocked,saved,close}:{
  item:FieldCheck;row?:ReviewRow;version:string;blocked:boolean;saved:(item:FieldCheck)=>void;close:()=>void;
}) {
  const role=useContext(AccountContext)?.workspace.role;
  const [generation]=useState(getConnectionGeneration);
  const [draft,setDraft]=useState(item);
  const [message,setMessage]=useState("");
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [unsent,setUnsent]=useState(false);
  const dialog=useRef<HTMLDialogElement>(null);
  const {source,metadata:m}=draft;
  const dirty=!sameEvidence(item,draft);
  const stale=version!==source.release || (!!row && !sameEvidence(row.source,source));
  const reviewer=role!=="viewer" && role!=="editor";
  const editable=!stale && !blocked && role!=="viewer" && (reviewer || item.status==="in_review");
  const locked=!editable || busy;
  useEffect(()=>{
    const node=dialog.current!;
    node.showModal();
    return ()=>node.close();
  },[]);
  useEffect(()=>{
    if (!dirty && !busy) return;
    const prevent=(e:BeforeUnloadEvent)=>e.preventDefault();
    window.addEventListener("beforeunload",prevent);
    return ()=>window.removeEventListener("beforeunload",prevent);
  },[dirty,busy]);
  function dismiss() {
    if (!busy && (!dirty || window.confirm("Discard changes to this observation?"))) close();
  }
  function change(patch:Partial<Observation>) {
    setDraft({...draft,metadata:{...m,...patch}});
    setMessage("");setError("");
  }
  async function save(status:ReviewStatus) {
    if (locked) return;
    setError("");setMessage("");
    if (m.action!=="flag") {
      const error=valueError(source,m.value);
      if (error) {setError(error);return;}
    }
    if (!m.evidence.trim() || !m.observedOn) {setError("Enter the date and supporting evidence.");return;}
    if (m.observedOn>localDay()) {setError("Choose an observation date no later than today.");return;}
    if (status==="rejected" && !draft.notes.trim()) {setError("Record the reason in review notes.");return;}
    setBusy(true);
    try {
      if (generation!==getConnectionGeneration()) throw Error("Connection changed. Reopen this workspace.");
      // The public release can switch while the reviewer has a dialog open.
      const response=await fetch("/api/suburbs/quality?"+new URLSearchParams({version,q:source.uuid.slice(4)}),{cache:"no-store"});
      if (!response.ok) throw Error("Could not confirm this release. Reload before saving.");
      if (generation!==getConnectionGeneration()) throw Error("Connection changed. Reopen this workspace.");
      const record=await saveCheck(draft,status);
      saved(record);setDraft(record);setUnsent(false);
      setMessage("Saved revision "+record.revision+" · "+statusLabel(record.status));
    } catch (e) { setError(apiError(e,"read")+" Your changes are only in this window. Download them before you close it.");setUnsent(true); }
    finally {setBusy(false);}
  }
  return <dialog className="sq-dialog" aria-label="Suburb observation" ref={dialog} onCancel={e=>{e.preventDefault();dismiss();}}>
    <header><div><small>{source.address} · {source.subject}</small><h2>{source.label}</h2></div>
      <button className="fw-icon-button" disabled={busy} aria-label="Close observation" onClick={dismiss}><X size={18}/></button></header>
    <section>
      <div className="sq-source"><strong>{formatReading(source)}</strong><p>{source.source}</p>
        <small>Release {String(source.release).slice(0,10)} · {item.revision ? statusLabel(item.status)+" · r"+item.revision : "New observation"}</small>
        {row && <div><a href={row.link} target="_blank" rel="noreferrer">Open suburb</a>
          {row.property && <a href={recordQuery(row.property)} target="_blank" rel="noreferrer">Check property</a>}</div>}
      </div>
      <p>{stale ? "This reading belongs to a different source. Open the current queue to start a fresh observation." :
        "Private to this workspace. Approval marks this reading as verified here. Published data stays unchanged."}</p>
      <fieldset disabled={locked}>
        <div className="sq-fields"><label>Finding<select value={m.action} onChange={e=>{
          const action=e.target.value as Observation["action"];
          change({action,value:action==="flag" ? "" : action==="confirm" ? source.original! : m.value});
        }}>
          {source.original!=null && <option value="confirm">Confirm source</option>}
          <option value="correct">Propose correction</option><option value="flag">Flag for follow-up</option>
        </select></label>
        {m.action!=="flag" && <label>Reading {source.unit && "("+source.unit+")"}<input disabled={m.action==="confirm"}
          maxLength={512} value={m.value} onChange={e=>change({value:e.target.value})}/></label>}</div>
        <div className="sq-fields"><label>Observation date<input type="date" max={localDay()} value={m.observedOn}
          onChange={e=>change({observedOn:e.target.value})}/></label>
          <label>Method<select value={m.method} onChange={e=>change({method:e.target.value as Observation["method"]})}>
            {Object.entries(methods).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></label></div>
        <label>Supporting evidence<textarea rows={3} value={m.evidence} maxLength={3000}
          onChange={e=>change({evidence:e.target.value})} placeholder="Which record or observation supports this finding?"/></label>
        <EvidenceLink value={m.reference} query={source.address.split(",")[0]} change={locked ? undefined : reference=>change({reference})}/>
        <label>Review notes<textarea rows={2} value={draft.notes} onChange={e=>setDraft({...draft,notes:e.target.value})}/></label>
      </fieldset>
      {item.revision>0 && <CheckHistory key={item.revision} item={item} restore={locked ? undefined : prior=>{
        setDraft({...item,metadata:prior.metadata,annotations:prior.annotations,notes:prior.notes});
        setMessage("Revision "+prior.revision+" is in the editor. Save it for a new review.");setError("");
      }}/>}
      {message && <p role="status">{message}</p>}{error && <p className="pr-error" role="alert">{error}</p>}
    </section>
    {editable && <footer>
      {unsent && dirty && <button className="fw-button" disabled={busy} onClick={()=>downloadJson(draft,item.id+"-changes.json")}>Download changes</button>}
      <button className="fw-button fw-primary" disabled={busy || (!dirty && item.status==="in_review" && !!item.revision)}
        onClick={()=>save("in_review")}>{!dirty && item.status!=="in_review" ? "Reopen review" : "Save for review"}</button>
      {reviewer && item.revision>0 && item.status==="in_review" && <>
        <button className="fw-button" disabled={busy || dirty || m.action==="flag"} onClick={()=>save("approved")}>Approve</button>
        <button className="fw-button" disabled={busy || !sameEvidence(item.metadata,draft.metadata)} onClick={()=>save("rejected")}>Reject</button>
      </>}
    </footer>}
  </dialog>;
}
