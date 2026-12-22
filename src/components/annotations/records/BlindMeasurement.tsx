"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, LockKeyhole } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import { addressParts } from "../../../lib/explorer/display";
import { reviewStatusKnown, siteIdentity } from "../../../lib/records/benchmark";
import { localDay, tagValue } from "../../../lib/records/checks";
import { loadRecord, recordQuery } from "../../../lib/records/client";
import { evaluationUrl } from "../../../lib/records/evaluation";
import { recordWorkspace, sameWorkspace, type Workspace } from "../../../lib/records/device";
import { measurementOptions, measureUrl, submitMeasurement, type Measurement } from "../../../lib/records/measurement";
import { checkMeasurementCopy, clearMeasurementCopy, readMeasurement, saveMeasurementCopy, type MeasurementDraft } from "../../../lib/records/measurement-drafts";
import { checkId, type FieldCheck, type PropertyRecord, type Reading } from "../../../lib/records/types";

type Props={uuid:string; checks:FieldCheck[]; target:string|null; site:string|null; onBusy:(value:boolean)=>void};

const guidance:Record<string,string>={
  "metric.width":"Measure from the lot to the road edge. For multiple sides, divide their total strip area by the total length of the same frontages. Note each side.",
  "metric.frontage":"Add the lengths of straight lot edges along named roads. Record each edge separately in the evidence.",
  "metric.strip":"Measure the area between the lot and road edge, including paths and crossings. Note which sides you covered.",
  "metric.buildings":"Count distinct building footprints across the whole lot. A building serving several addresses counts once.",
  "metric.crowns":"Count tree crowns with centres inside the lot. Record how you located each centre.",
  "metric.canopy":"Record the percentage of the lot under canopy, including overhangs. Count overlapping areas once and note your method.",
};

function Entry({record,field,plan,scope,onBusy,onSaved,onRisk}:{
  record:PropertyRecord; field:Reading; plan?:FieldCheck; scope:Workspace; onBusy:Props["onBusy"]; onRisk:(risk:boolean)=>void; onSaved:(value:FieldCheck)=>void;
}) {
  const {address}=record;
  const site=siteIdentity(record)!;
  const revision=plan?.revision ?? 0;
  const [initial]=useState(()=>{
    try { return {draft:readMeasurement(field.version)}; }
    catch { return {error:"This device could not read its saved copy. Check browser storage before recording."}; }
  });
  const copy=useRef(initial.draft);
  const match=!initial.draft || (initial.draft.site===site && initial.draft.uuid===address.uuid && initial.draft.revision===revision);
  const [input,setInput]=useState<Measurement>(()=>initial.draft && match ?
    {value:initial.draft.value,evidence:initial.draft.evidence,method:initial.draft.method,observedOn:initial.draft.observedOn} :
    {value:"",evidence:"",method:"site",observedOn:localDay()});
  const [independent,setIndependent]=useState(false);
  const [error,setError]=useState("");
  const [saving,setSaving]=useState(false);
  const [storageError,setStorageError]=useState(initial.error || "");
  const [stored,setStored]=useState(!!initial.draft && match);
  const lock=useRef(false);
  const changed=!!(input.value || input.evidence);
  const atRisk=changed && !!storageError;
  const owner=plan && tagValue(plan,"owner");
  const due=plan && tagValue(plan,"due");

  useEffect(()=>{
    onRisk(atRisk);
    return ()=>onRisk(false);
  },[atRisk,onRisk]);

  useEffect(()=>{
    const recheck=()=>{
      try {
        if (!sameWorkspace(scope)) throw new Error("Workspace changed. Download your copy before leaving.");
        checkMeasurementCopy(field.version,copy.current);
      } catch (err) {
        setStored(false);
        setStorageError(apiError(err,"read"));
      }
    };
    window.addEventListener("storage",recheck);
    return ()=>window.removeEventListener("storage",recheck);
  },[field.version,scope]);

  useEffect(()=>{
    if (!atRisk && !saving) return;
    const warn=(e:BeforeUnloadEvent)=>{e.preventDefault();e.returnValue="";};
    window.addEventListener("beforeunload",warn);
    return ()=>window.removeEventListener("beforeunload",warn);
  },[atRisk,saving]);

  function snapshot(value:Measurement):MeasurementDraft {
    return {...value,uuid:address.uuid,address:address.name,label:field.label,version:field.version,
      site,revision,savedAt:new Date().toISOString()};
  }
  function edit(patch:Partial<Measurement>) {
    const next={...input,...patch};
    setInput(next);setError("");setIndependent(false);
    try {
      if (!sameWorkspace(scope)) throw new Error("Reopen the original workspace to keep recording.");
      if (next.value || next.evidence) {
        const update=snapshot(next);
        saveMeasurementCopy(update,copy.current);
        copy.current=update;
      } else if (copy.current) {
        clearMeasurementCopy(copy.current);
        copy.current=undefined;
      }
      setStorageError("");setStored(!!copy.current);
    } catch (err) {
      setStored(false);
      setStorageError(err instanceof Error && err.name==="Error" ? err.message : "Could not save on this device. Download this reading before leaving.");
    }
  }
  async function submit() {
    if (!match || !independent || lock.current || storageError) return;
    lock.current=true;setSaving(true);onBusy(true);setError("");
    try {
      const saved=await submitMeasurement(record,field,plan,input,scope,()=>checkMeasurementCopy(field.version,copy.current));
      if (copy.current && sameWorkspace(scope)) {
        try {clearMeasurementCopy(copy.current);} catch { /* Keep a newer copy made in another tab. */ }
      }
      onSaved(saved);
    } catch (err) {setError(apiError(err));}
    finally {setSaving(false);onBusy(false);lock.current=false;}
  }

  return <>
    {plan && <p className="pb-assignee">Planned check · {owner || "Unassigned"}{due && " · Due "+due}</p>}
    {guidance[field.key] && <p id="pb-method">{guidance[field.key]}</p>}
    {initial.draft && !match && <p className="pr-error" role="alert">The site or assignment changed. Your private draft is still available under Model accuracy. Check the plan before continuing.</p>}
    {match && !initial.error && <>
      <fieldset disabled={saving} className="pb-inputs">
        <label>Measured value {field.unit && "("+field.unit+")"}<input aria-label="Independent value" type="number" inputMode={field.kind==="integer" ? "numeric" : "decimal"}
          aria-describedby={guidance[field.key] ? "pb-method" : undefined} min={field.minimum} max={field.maximum} step={field.kind==="integer"?1:"any"} value={input.value} onChange={e=>edit({value:e.target.value})}/></label>
        <label>Method<select value={input.method} onChange={e=>edit({method:e.target.value==="survey" ? "survey" : "site"})}>
          <option value="site">Site visit</option><option value="survey">Survey</option></select></label>
        <label>Measured on<input type="date" max={localDay()} value={input.observedOn} onChange={e=>edit({observedOn:e.target.value})}/></label>
        <label className="pb-wide">Private evidence<textarea aria-label="Measurement evidence" maxLength={3000} value={input.evidence}
          placeholder="Instrument, reference points and conditions" onChange={e=>edit({evidence:e.target.value})}/></label>
        <label className="pb-wide pb-attest"><input type="checkbox" checked={independent} onChange={e=>setIndependent(e.target.checked)}/>
          I measured this independently of addr and reserved this site for evaluation, outside model training.</label>
      </fieldset>
      {stored && <p role="status">{initial.draft ? "Draft recovered" : "Draft saved"} on this device. Only submission sends it to Fieldwork.</p>}
      <button disabled={saving || !independent || !input.value || !input.evidence.trim() || !!storageError} className="fw-button fw-primary"
        onClick={()=>void submit()}>{saving ? "Saving…" : "Submit measurement"}</button>
    </>}
    {(error || storageError) && <p className="pr-error" role="alert">{storageError || error}</p>}
    {atRisk && <div className="pb-controls">
      <button className="fw-button" onClick={()=>downloadJson(snapshot(input),"private-measurement.json")}>Download my copy</button>
      <button className="fw-button" onClick={()=>edit({})}>Retry local save</button>
    </div>}
  </>;
}

export default function BlindMeasurement({uuid,checks,target,site,onBusy}:Props) {
  const [scope]=useState(recordWorkspace);
  const [record,setRecord]=useState<PropertyRecord>();
  const [version,setVersion]=useState(target ?? "");
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [risk,setRisk]=useState(false);
  const [saved,setSaved]=useState<FieldCheck>();
  const [attempt,retry]=useState(0);
  useEffect(()=>{
    const controller=new AbortController();
    void loadRecord(uuid,AbortSignal.any([controller.signal,AbortSignal.timeout(30000)])).then(data=>{
      if (controller.signal.aborted) return;
      if (!sameWorkspace(scope)) throw new Error("Workspace changed. Reopen this measurement.");
      if (data.address.uuid!==uuid || !siteIdentity(data)) throw new Error("Check the property match and parcel first. This address has no confirmed site.");
      if (site && siteIdentity(data)!==site) throw new Error("The lot has changed. Prepare a new field list before measuring.");
      if (!reviewStatusKnown(data)) throw new Error("Review status unavailable. Reconnect before measuring.");
      setRecord(data);
    }).catch(err=>{if (!controller.signal.aborted) setError(apiError(err,"read"));});
    return ()=>controller.abort();
  },[uuid,scope,attempt,site]);
  const available=useMemo(()=>record ? measurementOptions(record,checks) : [],[record,checks]);
  const field=available.find(row=>row.version===version);
  const plan=field && checks.find(item=>item.id===checkId(field));
  const address=record && addressParts(record.address.name);
  return <section className="pb-blind" aria-label="Independent measurement">
    <div className="pr-eyebrow"><LockKeyhole size={14}/> Private measurement</div>
    <h1>{address?.street || (error ? "Couldn’t open measurement" : "Checking the address…")}</h1>
    {address?.place && <p>{address.place}</p>}
    {error && <p className="pr-error" role="alert">{error} <button className="fw-text-button" onClick={()=>{setError("");retry(n=>n+1);}}>Try again</button></p>}
    {saved ? <><p role="status">Saved for review. Approval is required before this can enter a benchmark.</p>
      <a className="fw-button fw-primary" href={recordQuery(uuid,saved.source.key)}>Open for review <ArrowRight size={15}/></a></> :
      record && (version && !field ? <p className="pr-error" role="alert">This exact field is unavailable. Check for a changed source, closed plan, existing observation or draft.</p> :
      available.length ? <>
        <p>Estimates and previous notes stay hidden.</p>
        <label className="pb-field">Measurement<select disabled={busy || !!target} aria-label="Independent field" value={field?.key ?? ""} onChange={e=>{
          if (risk && !window.confirm("This reading has no current saved copy. Discard these changes and switch fields?")) return;
          const selected=available.find(row=>row.key===e.target.value);
          setVersion(selected?.version ?? "");
          window.history.replaceState(window.history.state,"",measureUrl(uuid,selected?.version,selected && siteIdentity(record)));
        }}><option value="">Select a field</option>{available.map(row=>
          <option key={row.version} value={row.key}>{row.subject} · {row.label} {row.unit && "("+row.unit+")"}</option>)}</select></label>
        {field && <Entry key={field.version} {...{record,field,plan,scope}} onSaved={setSaved} onRisk={setRisk} onBusy={value=>{onBusy(value);setBusy(value);}}/>}
      </> : <p>No unused measurement is available at this address.</p> )}
    <a className="fw-text-button" href={evaluationUrl}>Back to accuracy</a>
  </section>;
}
