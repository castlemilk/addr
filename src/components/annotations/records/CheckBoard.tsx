"use client";

import { useEffect, useState } from "react";
import { ArrowLeft, ChevronRight, RotateCw } from "lucide-react";
import { api, apiError } from "../../../lib/annotations/api";
import { sameEvidence } from "../../../lib/annotations/model";
import { currentAgentReview, latestAgentReviews } from "../../../lib/annotations/agent-reviews";
import { loadChecks, sentBack, shownStatus, statusLabel, tagValue } from "../../../lib/records/checks";
import { loadRecord, recordQuery } from "../../../lib/records/client";
import { indexChecks } from "../../../lib/records/coverage";
import { checkId, factAdapter, formatReading, methods, type FieldCheck, type PropertyRecord } from "../../../lib/records/types";
import CheckEditor from "./CheckEditor";
import Compare from "./Compare";
import "./board.css";

const street=(item:FieldCheck)=>item.source.address.split(",")[0];
const when=(time:string)=>new Date(time).toLocaleString("en-AU",{day:"numeric",month:"short",hour:"numeric",minute:"2-digit"});
export const boardQuery=(id:string)=>"?"+new URLSearchParams({properties:"1",check:id});

type Change=Awaited<ReturnType<typeof api.history>>["changes"][number];
/** One line for each saved revision, in the words of what changed. */
function told(doc:FieldCheck,before?:FieldCheck) {
  const m=doc.metadata;
  if (before?.metadata?.application && !m.application) return "Rolled back";
  if (m.application && !before?.metadata?.application) return m.application.peerUuid ? "Applied to both registers" : "Applied to addr";
  if (m.action==="plan") return m.closed ? "Plan closed" : before?.metadata?.action==="plan" ? "Plan changed" : "Handed out";
  if (doc.status==="approved") return before?.status==="approved" ? "Follow-up changed" : "Approved";
  if (doc.status==="rejected") return "Turned down";
  if (sentBack(doc) && !sentBack(before)) return "Sent back"+(tagValue(doc,"owner") && " to "+tagValue(doc,"owner"));
  if (sentBack(doc)) return "Follow-up changed";
  if (sentBack(before) && sameEvidence(before!.metadata,m) && sameEvidence(before!.annotations,doc.annotations)) return "Taken back to decide";
  if (before && before.status!=="in_review" && before.status!=="unreviewed") return "Opened again";
  return m.action==="flag" ? "Flagged" : `Recorded ${formatReading(doc.source,m.value)}`;
}

function Timeline({item}:{item:FieldCheck}) {
  const [rows,setRows]=useState<Change[]>();
  const [more,setMore]=useState(false);
  const [error,setError]=useState("");
  useEffect(()=>{
    let current=true;
    async function read() {
      const all:Change[]=[];
      let cursor="0";
      // Fifty revisions to a page. The full record keeps the rest.
      for (let page=0;page<4;page++) {
        const result=await api.history(item.projectId,item.id,cursor);
        all.push(...result.changes.filter(c=>c.kind==="item" && c.id===item.id && c.document));
        if (!result.hasMore || !result.nextCursor || result.nextCursor===cursor) return {all,more:false};
        cursor=result.nextCursor;
      }
      return {all,more:true};
    }
    read().then(result=>{if (current) {setRows(result.all.reverse());setMore(result.more);}},
      failure=>{if (current) setError(apiError(failure,"read"));});
    return ()=>{current=false;};
  },[item.projectId,item.id]);
  return <section><h2>History</h2>
    {error ? <p role="alert">{error}</p> : !rows ? <p role="status">Reading the history…</p> :
      <ol>{rows.map((change,index)=>{const doc=change.document as FieldCheck;
        return <li key={change.revision}><strong>{told(doc,rows[index+1]?.document as FieldCheck|undefined)}</strong>
          <small>{change.actorName || change.actor}, {when(change.timestamp)}</small>{doc.notes && doc.notes!==(rows[index+1]?.document as FieldCheck|undefined)?.notes && <p>{doc.notes}</p>}</li>;})}</ol>}
    {more && <p>Earlier changes are in the full record.</p>}
  </section>;
}

const verdict={approved:"agrees",rejected:"disagrees",needs_adjustment:"would change it",uncertain:"isn’t sure"};
function SecondLook({item}:{item:FieldCheck}) {
  const reviews=latestAgentReviews(item);
  if (!reviews.length) return null;
  return <section className="rb-second"><h2>An assistant’s second look</h2>{reviews.map(review=><div key={review.id} data-doubt={review.decision!=="approved" || undefined}>
    <strong>{review.reviewer} {verdict[review.decision]}</strong><p>{review.notes}</p>
    {!currentAgentReview(review,item) && <p>This looked at an earlier version of the check.</p>}</div>)}
    <p>It’s a suggestion. A person decides.</p></section>;
}

/** The queue beside the open check. It's the same list as the table, in the same order. */
export function BoardList({rows,total,chosen,choose,children}:{rows:FieldCheck[];total:number;chosen:string;choose:(id:string)=>void;children:React.ReactNode}) {
  return <section className="rb-list" aria-label="Readings">
    <div className="rb-tools">{children}</div>
    <ul>{rows.map(item=>{const due=item.tags.includes("closed") ? "" : tagValue(item,"due");
      return <li key={item.id}><button type="button" aria-current={item.id===chosen || undefined} onClick={()=>choose(item.id)}>
        <span><strong>{item.source.label}</strong><small>{street(item)}</small></span>
        <span><span className="pr-status" data-status={shownStatus(item)}>{statusLabel(item.status,item.tags)}</span>{due && <small>{new Date(due+"T00:00:00").toLocaleDateString("en-AU",{day:"numeric",month:"short"})}</small>}</span></button></li>;})}</ul>
    {total>rows.length && <p>{total-rows.length} more in the table.</p>}
    {!rows.length && <p>Nothing else matches this filter.</p>}
  </section>;
}

type PanelProps={
  check:FieldCheck; live:boolean; blocked:boolean; previous?:string; next?:string;
  choose:(id:string)=>void; back:()=>void; leave:(href:string)=>void;
  onDirty:(value:boolean)=>void; onBusy:(value:boolean)=>void; onSaved:(item:FieldCheck)=>void;
};
type Loaded={record?:PropertyRecord;checks:FieldCheck[];error?:string};

export function CheckPanel({check,live,blocked,previous,next,choose,back,leave,onDirty,onBusy,onSaved}:PanelProps) {
  const [loaded,setLoaded]=useState<Loaded>();
  const [round,setRound]=useState(0);
  const [notice,setNotice]=useState<{id:string;text:string}>();
  const stale=notice?.id===check.id ? notice.text : "";
  const uuid=check.source.uuid;
  useEffect(()=>{
    const controller=new AbortController();
    const {signal}=controller;
    // The queue holds summaries. Read what was recorded, and the address it was recorded against.
    Promise.all([loadChecks(signal,uuid),live ? loadRecord(uuid,signal) : undefined]).then(([checks,record])=>{
      if (!signal.aborted) setLoaded({checks,record});
    },failure=>{
      if (!signal.aborted) setLoaded({checks:[],error:failure instanceof Error ? apiError(failure,"read") : "This check couldn’t be opened."});
    });
    return ()=>controller.abort();
  },[uuid,live,round]);
  const reload=()=>{setLoaded(undefined);setNotice(undefined);setRound(n=>n+1);};
  const full=loaded?.checks.find(item=>item.id===check.id);
  const record=loaded?.record;
  const field=record?.readings.find(row=>checkId(row)===check.id);
  const index=record && indexChecks(record,loaded.checks);
  const saved=field && index?.current.get(check.id);
  const whole=recordQuery(uuid,check.source.key)+"&item="+encodeURIComponent(check.id);
  const others=(loaded?.checks ?? []).filter(item=>item.id!==check.id && item.adapter===factAdapter).slice(0,8);
  function update(item:FieldCheck) {
    setLoaded(now=>now && {...now,checks:[item,...now.checks.filter(old=>old.id!==item.id)]});
    onSaved(item);
  }
  const m=full?.metadata;
  return <>
    <section className="rb-check" aria-label="The check">
      <div className="rb-bar"><button type="button" className="fw-text-button" onClick={back}><ArrowLeft size={15}/>All readings</button>
        <span>{street(check)}</span>{live && <button type="button" className="fw-text-button" onClick={()=>leave(whole)}>Everything at this address<ChevronRight size={15}/></button>}</div>
      {stale && <p className="pr-warning" role="alert">{stale}<button type="button" className="fw-text-button" onClick={reload}>Reload</button></p>}
      {!loaded ? <div className="pr-empty pr-loading" role="status"><RotateCw size={21}/>Opening the check…</div> :
        loaded.error || !full ? <div className="pr-empty" role="alert"><h2>Couldn’t open this check</h2><p>{loaded.error || "It’s no longer saved in this workspace."}</p>
          <button type="button" className="fw-button" onClick={reload}>Try again</button></div> :
        field && index ? <CheckEditor key={field.version+":"+round} {...{record:record!,field,saved,live,onDirty,onBusy}} previous={index.outdated.filter(item=>item.source.key===field.key)}
          blocked={blocked || index.conflicts.has(check.id)} dimension={record!.dimensions.find(d=>d.id===field.dimension)?.name ?? field.dimension}
          onSave={update} reload={reload} onStale={text=>setNotice({id:check.id,text})} onSelect={row=>leave(recordQuery(uuid,row.key))} onArchive={()=>leave(whole)}
          onPrevious={previous ? ()=>choose(previous) : undefined} onNext={next ? ()=>choose(next) : undefined}/> :
        <div className="rb-saved"><p className="pr-eyebrow">{full.source.subject}</p><div className="pr-table-title"><h1>{full.source.label}</h1>
          <span className="pr-status" data-status={shownStatus(full)}>{statusLabel(full.status,full.tags)}</span></div>
          <p className="pr-warning">{live ? "addr’s reading has changed since this was saved, so it can’t be decided here. Open the address to check the new reading." :
            "addr’s own data isn’t on this page. To record or decide, open this address’s record from addr."}</p>
          {full.metadata.action==="correct" && <Compare field={full.source} value={full.metadata.value}/>}
          {m && (m.action==="plan" ? <p>{m.brief || "Nothing has been recorded yet."}</p> : <dl className="rb-facts">
            <div><dt>addr</dt><dd>{formatReading(full.source)}</dd></div>
            <div><dt>Recorded</dt><dd>{m.action==="flag" ? "Flagged" : formatReading(full.source,m.value)}</dd></div>
            <div><dt>How</dt><dd>{m.method ? methods[m.method] : "Not said"}</dd></div><div><dt>When</dt><dd>{m.observedOn}</dd></div>
            <div><dt>Evidence</dt><dd>{m.evidence}</dd></div></dl>)}
          {live && <button type="button" className="fw-button fw-primary" onClick={()=>leave(whole)}>Open the address</button>}
        </div>}
    </section>
    <aside className="rb-aside" aria-label="History and other checks">
      {full && <SecondLook item={full}/>}
      <Timeline key={check.id+(full?.revision ?? check.revision)} item={full ?? check}/>
      {!!others.length && <section><h2>Also at this address</h2><ul>{others.map(item=><li key={item.id}><button type="button" onClick={()=>choose(item.id)}>
        <strong>{item.source.label}</strong><small>{statusLabel(item.status,item.tags)}</small></button></li>)}</ul></section>}
    </aside>
  </>;
}
