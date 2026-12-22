"use client";

import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Box, Check, Layers2, RotateCcw, X } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { addressParts, format } from "../../../lib/explorer/display";
import { applicationEffect, effects } from "../../../lib/records/application";
import { saveCheck } from "../../../lib/records/checks";
import { loadRecord } from "../../../lib/records/client";
import { checkApplication, heightField, readModel, readPartner, type ReviewModel } from "../../../lib/records/studio";
import { formatReading, valueError, type FieldCheck, type PropertyRecord, type Reading } from "../../../lib/records/types";
import AerialPanel from "./AerialPanel";
import "./studio.css";

const ModelPanel=lazy(()=>import("./ModelPanel"));
const sourceName=(record:PropertyRecord)=>record.address.uuid.startsWith("vicmap-addr-") ? "Vicmap" : "Local register";

function useModel(record:PropertyRecord|undefined,trial:number|undefined,retry:number) {
  const [result,setResult]=useState<{key:string;model?:ReviewModel;error?:string}>();
  const uuid=record?.address.uuid;
  const row=record && heightField(record);
  const key=JSON.stringify([uuid,row?.version,trial,retry]);
  useEffect(()=>{
    if (!uuid) return;
    const controller=new AbortController();
    const signal=AbortSignal.any([controller.signal,AbortSignal.timeout(25000)]);
    const timer=setTimeout(()=>{
      readModel(uuid,row,signal,trial).then(model=>{
        if (!controller.signal.aborted) setResult({key,model});
      },err=>{
        if (!controller.signal.aborted) setResult({key,error:err instanceof Error ? err.message : "3D unavailable."});
      });
    },trial==null ? 0 : 320);
    return ()=>{clearTimeout(timer);controller.abort();};
  },[key,uuid,row,trial]);
  return result?.key===key ? result : undefined;
}

type Props={
  record:PropertyRecord; field:Reading; draft:FieldCheck; editable:boolean; canApply:boolean; beforeWrite:()=>void;
  close:()=>void; change:(value:string)=>void; saved:(item:FieldCheck,message:string)=>void;
  setBusy:(busy:boolean)=>void;
};

function Measures({model,trial}:{model:ReviewModel;trial?:ReviewModel}) {
  const pairs=[
    ["Peak","m",model.measurements.peakM,trial?.measurements.peakM],
    ["Eaves","m",model.eaveHeightM,trial?.eaveHeightM],
    ["Volume","m³",model.measurements.volumeM3,trial?.measurements.volumeM3],
    ["Footprint","m²",model.measurements.planM2,trial?.measurements.planM2],
    ["Mean pitch","°",model.measurements.pitchDegrees,trial?.measurements.pitchDegrees],
  ] as const;
  return <dl className="ps-measures">{pairs.map(([label,unit,original,proposed])=>{
    const delta=proposed==null ? 0 : proposed-original;
    return <div key={label}><dt>{label}</dt><dd>{format(proposed ?? original,unit,2)}</dd>
      {trial && <small>{Math.abs(delta)<.0001 ? "Unchanged" : (delta>0 ? "+" : "")+format(delta,unit,2)}</small>}</div>;
  })}</dl>;
}

function Value({field,value,change}:{field:Reading;value:string;change:(v:string)=>void}) {
  const yesNo=field.kind==="boolean";
  return <label>Proposed value{field.unit && " ("+field.unit+")"}
    {yesNo ? <select value={value} onChange={e=>change(e.target.value)} aria-label="Proposed value">
      <option value="">Choose…</option><option value="true">Yes</option><option value="false">No</option></select> :
      <input type={field.kind==="text" ? "text" : "number"} value={value} min={field.minimum} max={field.maximum}
        aria-label="Proposed value" step={field.kind==="integer" ? 1 : "any"} maxLength={512} onChange={e=>change(e.target.value)}/>}
  </label>;
}

export default function ReviewStudio({record,field,draft,editable,canApply,beforeWrite,close,change,saved,setBusy}:Props) {
  const dialog=useRef<HTMLDialogElement>(null);
  const locked=useRef(false);
  const [busy,working]=useState(false);
  const [error,setError]=useState("");
  const [retry,setRetry]=useState(0);
  const [alternate,setAlternate]=useState(false);
  const [peer,setPeer]=useState<PropertyRecord>();
  const [linkError,setLinkError]=useState("");
  const [linkAttempt,retryLink]=useState(0);
  const [showSource,setShowSource]=useState(false);
  const m=draft.metadata;
  const rolling=!!m.application && canApply;
  const [paired,setPaired]=useState(!!m.application?.peerUuid);
  const [value,setValue]=useState(m.action==="correct" ? m.value : "");
  const issue=valueError(field,value);
  const roof=field.key==="roof.height";
  const correction=editable || m.action==="correct";
  const changed=correction && !!value && value!==field.original;
  const preview=roof && changed && !issue ? Number(value) : undefined;
  const linked=roof && !!record.identity?.peer;
  const original=useModel(record,undefined,retry);
  const trial=useModel(preview!=null ? record : undefined,preview,retry);
  const other=useModel(peer,undefined,retry);
  const otherTrial=useModel(preview!=null && (paired || alternate) ? peer : undefined,preview,retry);
  const compare=alternate && peer;
  const base=compare ? other : original;
  const next=compare ? otherTrial : trial;
  const usePreview=!!next?.model && !showSource;
  const current=usePreview ? next?.model : base?.model;
  const effect=applicationEffect(field,value);
  const peerIssue=linkError || (peer && (heightField(peer)?.reviewed || peer.fieldwork!=="connected" || heightField(peer)?.original==null)
    ? "The other register needs a separate review." : "");
  const pending=roof && (!original?.model || !trial?.model || (paired && (!peer || !!peerIssue || !otherTrial?.model || !other?.model)));
  const title=addressParts(record.address.name);
  useEffect(()=>{
    const node=dialog.current!;
    node.showModal();
    return ()=>node.close();
  },[]);
  useEffect(()=>{
    if (!linked) return;
    const controller=new AbortController();
    readPartner(record,AbortSignal.any([controller.signal,AbortSignal.timeout(25000)])).then(result=>{
      if (!controller.signal.aborted) setPeer(result);
    },()=>{
      if (!controller.signal.aborted) setLinkError("The linked record could not be verified.");
    });
    return ()=>controller.abort();
  },[linked,record,linkAttempt]);

  async function commit() {
    if (locked.current || !canApply || (!rolling && (issue || pending || !changed))) return;
    locked.current=true;working(true);setBusy(true);setError("");
    const signal=AbortSignal.timeout(45000);
    try {
      const application=rolling ? undefined : await checkApplication(record,field,draft,paired ? peer : undefined,signal);
      const receipt=await saveCheck({...draft,metadata:{...m,application}},"approved",beforeWrite);
      // The save is durable even if the independent reader subsequently fails.
      let verified=false;
      try {
        const targets=[record.address.uuid,application?.peerUuid ?? m.application?.peerUuid].filter((s):s is string=>!!s);
        const results=await Promise.all(targets.map(uuid=>loadRecord(uuid,signal,false,false,field.dimension)));
        verified=results.every(result=>{
          const row=result.readings.find(r=>r.key===field.key);
          return result.fieldwork==="connected" && !!row && (rolling ? !row.applied :
            row.applied?.revision===receipt.revision && row.applied.sourceVersion===field.version);
        });
      } catch { /* Preserve the successful receipt and report a verification gap. */ }
      saved(receipt,verified ? rolling ? "Rolled back · approval retained" : paired ? "Applied to both sources" : "Applied to addr" :
        "Revision saved · refresh to verify in addr");
    } catch (reason) {
      setError(apiError(reason));
    } finally {working(false);setBusy(false);locked.current=false;}
  }

  const failure=base?.error || next?.error || (paired && (otherTrial?.error || other?.error));
  return <dialog ref={dialog} className="ps-dialog" aria-labelledby="ps-title"
    onCancel={e=>{e.preventDefault();if (!busy) close();}}>
    <header><div><div className="pr-eyebrow">Visual review · {field.subject}</div>
      <h2 id="ps-title">{title.street} <span>{title.place}</span></h2></div>
      <button className="fw-icon-button" aria-label="Close visual review" disabled={busy} onClick={close}><X size={19}/></button>
    </header>
    <div className="ps-body">
      <div className="ps-views">
        <section><h3><Layers2/> Registered aerial <span>North up</span></h3>
          <AerialPanel {...{record,peer,field}} geometry={draft.annotations[0]?.geometry}/></section>
        <section><h3><Box/> 3D roof <span>{current?.source}</span></h3>
          <div className="ps-scene">
            {current ? <Suspense fallback={<p className="ps-placeholder">Opening 3D…</p>}>
              <ModelPanel model={current} original={usePreview ? base?.model : undefined}/>
            </Suspense> : <p className="ps-placeholder" role="status">{base?.error || "Loading the source model…"}</p>}
            {preview!=null && !next && <div className="ps-image-note" role="status">Checking peak…</div>}
          </div>
          <div className="ps-legend">
            <button aria-pressed={!usePreview} onClick={()=>setShowSource(true)}><i/>Original</button>
            {preview!=null && <button aria-pressed={usePreview} disabled={!next?.model}
              onClick={()=>setShowSource(false)}><i style={{borderColor:"#54f1be"}}/>{rolling ? "Applied" : "Proposed"}</button>}
            {peer && <select aria-label="3D source" value={compare?"peer":"own"} onChange={e=>setAlternate(e.target.value==="peer")}>
              <option value="own">{sourceName(record)}</option><option value="peer">{sourceName(peer)}</option></select>}
          </div>
        </section>
      </div>
      {base?.model && <Measures model={base.model} trial={usePreview ? next?.model : undefined}/>}
      {failure && <p role="alert" className="pr-warning">{failure} <button className="fw-text-button" disabled={busy}
        onClick={()=>setRetry(n=>n+1)}>Retry model</button></p>}
      <div className="ps-change">
        <div><small>{field.label} · {sourceName(record)}</small><strong>{formatReading(field)}</strong></div>
        {editable ? <Value field={field} value={value} change={v=>{setValue(v);setShowSource(false);}}/> :
          <div><small>{rolling ? "Saved correction" : "Observation"}</small>
            <strong>{correction ? formatReading(field,m.value) : m.action==="confirm" ? "Confirmed" : "No correction"}</strong></div>}
        <div className="ps-impact">{correction ? effects[effect] : field.source}
          {editable && value && issue && <p className="pr-error">{issue}</p>}
          {current?.profile==="illustrative" && <p>Only the footprint is supported. The profile is illustrative.</p>}
        </div>
      </div>
      {linked && <div className="ps-peer">
        {canApply && !rolling && <input type="checkbox" id="ps-pair" checked={paired} disabled={busy || !peer || !!peerIssue}
          onChange={e=>{setPaired(e.target.checked);setError("");}}/>}
        <label htmlFor="ps-pair">{canApply && !rolling ? "Also apply to " : "Linked to "}{peer ? sourceName(peer) : "the second register"}
          {peer && heightField(peer) && " · "+formatReading(heightField(peer)!)}
          <small>{rolling ? (paired ? "Rollback covers both registers." : "This change covers only the selected source.") :
            peerIssue || (peer ? "Same unit and property. Each roof keeps its own shape." : "Checking the address match…")}</small>
        </label>
        {linkError && <button type="button" className="fw-text-button" disabled={busy}
          onClick={()=>{setLinkError("");retryLink(n=>n+1);}}>Retry link</button>}
      </div>}
    </div>
    <footer>
      <p role={error ? "alert" : "status"} className={error?"pr-error":""}>{error || (busy ? "Verifying the current readings…" :
        rolling ? "Restore the original and retain this approval." : canApply ? "Visible in addr, API and MCP until rolled back or the source changes." :
        editable ? "Draft only. Add evidence and submit from the editor." : "Only shared, approved corrections can be applied.")}</p>
      {editable ? <button className="fw-button fw-primary" disabled={!!issue || !changed || (roof && !trial?.model)}
        onClick={()=>change(value)}><Check size={16}/>Use in draft</button> :
        canApply ? <button className="fw-button fw-primary" disabled={busy || (!rolling && (!!issue || !changed || pending))} onClick={()=>void commit()}>
          {rolling ? <RotateCcw size={15}/> : <Check size={16}/>}{rolling ? "Roll back" : paired ? "Apply to both" : "Apply to addr"}</button> :
          <button className="fw-button" onClick={close}>Done</button>}
    </footer>
  </dialog>;
}
