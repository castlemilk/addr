"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowRight, CalendarPlus, ClipboardList, Download, FileUp } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import { addressParts, nice } from "../../../lib/explorer/display";
import { METRICS } from "../../../lib/explorer/types";
import { loadChecks, shownStatus, statusLabel } from "../../../lib/records/checks";
import { defaultArea, inspectFieldList, keepFieldList, loadMeasurementAreas, prepareFieldList, readTransfer, sampleFields, transfer,
  type MeasurementArea, type SampleField, type FieldList } from "../../../lib/records/field-list";
import { recordWorkspace, sameWorkspace } from "../../../lib/records/device";
import { measureUrl } from "../../../lib/records/measurement";
import { checkId, type FieldCheck } from "../../../lib/records/types";
import CopyRecovery from "./CopyRecovery";
import SitePlanner from "./SitePlanner";

function current() {
  try {return inspectFieldList();} catch {return null;}
}

export default function FieldListPanel({checks,params,onBusy,saved}:{
  checks:FieldCheck[];params:URLSearchParams;onBusy:(busy:boolean)=>void;saved:(item:FieldCheck)=>void;
}) {
  const [scope]=useState(recordWorkspace);
  const [initial]=useState(current);
  const [damaged,setDamaged]=useState(initial?.damaged);
  const [list,setList]=useState<FieldList|undefined>(initial?.value);
  const requestedField=sampleFields.find(key=>key===params.get("metric"));
  const requestedArea=params.get("suburb")?.trim().toUpperCase();
  const linked=!!requestedField && !!requestedArea;
  const [metric,setMetric]=useState<SampleField>(requestedField ?? list?.metric ?? "width");
  const [suburb,setSuburb]=useState(requestedArea || list?.suburb || defaultArea);
  const panel=useRef<HTMLElement>(null);
  const [areas,setAreas]=useState<MeasurementArea[]>();
  const [areaError,setAreaError]=useState("");
  const [attempt,retry]=useState(0);
  const [error,setError]=useState("");
  const [assigning,setAssigning]=useState(false);
  const [receipt,setReceipt]=useState("");
  const [progress,setProgress]=useState("");
  const job=useRef<AbortController|null>(null);
  const file=useRef<HTMLInputElement>(null);
  const busy=!!progress;
  const selected=areas?.find(a=>a.suburb===suburb) ?? areas?.[0];
  const options=sampleFields.filter(field=>selected?.counts[field]);
  const field=options.includes(metric) ? metric : options[0];
  useEffect(()=>{
    if (linked) panel.current?.scrollIntoView({block:"start"});
  },[linked]);
  useEffect(()=>{
    if (!initial || damaged || list || areas) return;
    const controller=new AbortController();
    void loadMeasurementAreas(controller.signal).then(result=>{
      if (!controller.signal.aborted) setAreas(result);
    }).catch(err=>{
      if (!controller.signal.aborted) setAreaError(apiError(err,"read"));
    });
    return ()=>controller.abort();
  },[attempt,list,areas,damaged,initial]);
  useEffect(()=>()=>{job.current?.abort();job.current=null;},[]);
  function save(next?:FieldList) {
    if (!sameWorkspace(scope)) throw new Error("Workspace changed. Reload before changing the list.");
    keepFieldList(next,list);
    setList(next);setError("");setReceipt("");
    if (next) {setMetric(next.metric);setSuburb(next.suburb);}
    else if (linked) {setMetric(requestedField);setSuburb(requestedArea);}
  }
  async function prepare(upload?:File) {
    if (job.current || (!upload && (!selected || !field))) return;
    const controller=new AbortController();
    job.current=controller;
    setError("");setProgress(upload ? "Opening field list…" : "Checking the queue…");
    try {
      if (upload && upload.size>32768) throw new Error("Choose a field list smaller than 32 KB.");
      const input=upload ? readTransfer(JSON.parse(await upload.text())) : undefined;
      controller.signal.throwIfAborted();
      if (!sameWorkspace(scope)) throw new Error("Workspace changed. Reopen Model accuracy.");
      const latest=input ? checks : await loadChecks(controller.signal);
      if (!sameWorkspace(scope)) throw new Error("Workspace changed. Reopen Model accuracy.");
      const next=await prepareFieldList(field ?? metric,latest,input,controller.signal,setProgress,selected?.suburb);
      if (!controller.signal.aborted) save(next);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof SyntaxError ? "Open a field list JSON from Model accuracy." : apiError(err,"read"));
    } finally {
      if (job.current===controller) {setProgress("");job.current=null;}
    }
  }
  const byId=new Map(checks.map(c=>[c.id,c]));
  const visits=list?.visits.map(v=>({...v,item:byId.get(checkId(v))}));
  const measured=visits?.filter(v=>v.item?.tags.includes("holdout") && v.item.status!=="rejected").length;
  return <section ref={panel} id="field-list" className="pb-round" aria-label="Field list">
    <div className="pr-table-title">
      <h2><ClipboardList size={18}/>{list ? METRICS[list.metric][0]+" · "+nice(list.suburb) : "Prepare a field list"}</h2>
      {list && <span className="pb-count">{measured} of {list.visits.length} recorded</span>}
    </div>
    {!initial ? <p role="alert" className="pr-error">Couldn’t open this device’s storage. Check browser settings and reload.</p> :
      damaged ? <CopyRecovery {...{copy:damaged,scope}} onRemove={()=>setDamaged(undefined)}/> :
      list ? <>
      {linked && (requestedArea!==list.suburb || requestedField!==list.metric) &&
        <p className="pr-warning">You opened {METRICS[requestedField][0]} in {nice(requestedArea)}. This device already has a different list. Download and remove it before preparing another.</p>}
      <p>Open a site to record a private measurement. Confirm access and independence first. This list stays on this device.</p>
      <div className="pb-stops">
        {visits?.map(({uuid,site,name,version,item},index)=>{
          const {street,place}=addressParts(name);
          const open=!item || (item.tags.includes("plan") && !item.tags.includes("closed"));
          const text=<><span className="pb-number">{index+1}</span>
            <span><strong>{street}</strong><small>{place}</small></span>
            {item && <span className="pr-status" data-status={shownStatus(item)}>{statusLabel(item.status,item.tags)}</span>}
            {open && <ArrowRight size={15} aria-hidden/>}</>;
          return open ? <a href={measureUrl(uuid,version,site)} key={version}>{text}</a> : <div key={version}>{text}</div>;
        })}
      </div>
      <div className="pb-list-actions">
        {visits?.some(v=>!v.item) && <button className="fw-button" onClick={()=>{setReceipt("");setAssigning(true);}}><CalendarPlus size={15}/>Assign visits</button>}
        <button className="fw-button" onClick={()=>downloadJson(transfer(list),"field-list-"+list.metric+".json")}><Download size={14}/>Download field list</button>
        <button className="fw-text-button" onClick={()=>{
          if (window.confirm("Remove this list from this device? All measurements, assignments and drafts will stay.")) {
            try {save();} catch (err) {setError(apiError(err,"read"));}
          }
        }}>Remove list</button>
      </div>
      {receipt && <p role="status">{receipt}</p>}
      {assigning && <SitePlanner {...{list,checks,scope,onBusy,saved}} close={count=>{
        setAssigning(false);setReceipt(count ? count+(count===1 ? " plan saved." : " plans saved.") : "");
      }}/>}
    </> : <>
      <p>Prepare up to 12 distinct sites on this device. Assign visits separately to someone who hasn’t seen the estimates.</p>
      {areaError ? <p role="alert" className="pr-error">{areaError} <button className="fw-text-button"
        onClick={()=>{setAreaError("");retry(n=>n+1);}}>Retry coverage</button></p> :
        !areas ? <p role="status">Checking coverage…</p> : !selected && <p>No sites with supported measurements are installed.</p>}
      {selected && linked && suburb===requestedArea && metric===requestedField && (selected.suburb!==suburb || field!==metric) &&
        <p className="pr-warning">The requested coverage is unavailable. Check the suburb and measurement below.</p>}
      <div className="pb-list-actions">
        {selected && <>
          <label>Suburb<select aria-label="Field list suburb" value={selected.suburb} disabled={busy} onChange={event=>{
            setSuburb(event.target.value);setError("");
          }}>{areas?.map(a=><option key={a.suburb} value={a.suburb}>{nice(a.suburb)}</option>)}</select></label>
          <label>Measurement<select aria-label="Field list measurement" value={field} disabled={busy} onChange={event=>{
            setMetric(event.target.value as SampleField);setError("");
          }}>{options.map(key=><option key={key} value={key}>{METRICS[key][0]}</option>)}</select></label>
          <button className="fw-button" disabled={busy || !field} onClick={()=>void prepare()}>Prepare list</button>
        </>}
        <input hidden type="file" ref={file} accept=".json,application/json" aria-label="Import field list" onChange={event=>{
          const input=event.target.files?.[0];event.target.value="";
          if (input) void prepare(input);
        }}/>
        <button className="fw-text-button" disabled={busy} onClick={()=>file.current?.click()}><FileUp size={15}/>Open field list</button>
      </div>
      {selected && field && <small className="pb-coverage">{selected.counts[field].toLocaleString("en-AU")} mapped {selected.counts[field]===1 ? "lot has" : "lots have"} source data before eligibility checks.</small>}
    </>}
    {progress && <p role="status">{progress} <button className="fw-text-button" onClick={()=>job.current?.abort()}>Stop</button></p>}
    {error && <p className="pr-error" role="alert">{error}</p>}
    <details>
      <summary>How sites are chosen</summary>
      <p>Take up to three lots in each group, in this order. First come lots with multiple addresses,
        then lots without a registered aerial roof reading, then sites with a mapped slope of 2% or less
        and finally sites at 8% or more. These are sampling criteria. They do not describe measured conditions.</p>
      <p>The order within groups uses a stable lot identifier. New lists skip known work in this workspace.
        Downloads keep only the field and source identifiers. Opening a list checks each site against current sources.
        The sample cannot establish suburb-wide accuracy or prove that a site was excluded from training.</p>
    </details>
  </section>;
}
