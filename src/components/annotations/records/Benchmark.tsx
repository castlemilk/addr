"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { Check, Download, FileUp, Ruler, Scale } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import { openBaseline, type Baseline, type Exclusion } from "../../../lib/records/benchmark";
import { recordQuery } from "../../../lib/records/client";
import { evaluate, type Result } from "../../../lib/records/evaluation";
import type { FieldCheck } from "../../../lib/records/types";
import { useAccess } from "../Teams";
import BlindMeasurement from "./BlindMeasurement";
import MeasurementList from "./MeasurementList";
import FieldListPanel from "./FieldListPanel";
import "./benchmark.css";

function num(n:number) {
  return n.toLocaleString("en-AU",{maximumFractionDigits:3});
}
function Scores({run,comparison}:{run:Result;comparison:boolean}) {
  const {summary,scores,excluded}=run.comparison;
  const sites=new Set(scores.map(s=>s.site)).size;
  const changed=scores.filter(s=>s.currentVersion!==s.version).length;
  const largest=[...scores].sort((a,b)=>Math.abs(b.current-b.measured)-Math.abs(a.current-a.measured));
  return <div className="pb-report">
    <div className="pr-table-title">
      <div><h2>{comparison ? run.baseline.name+" → "+run.release : "Baseline · "+run.baseline.name}</h2>
        <p>{scores.length} of {run.baseline.rows.length} measurements · {sites} {sites===1 ? "site" : "sites"}
          {comparison && " · "+changed+" updated estimates"}</p></div>
      <button className="fw-button" onClick={()=>downloadJson(comparison ? run : run.baseline,
        (comparison ? "comparison-" : "holdout-")+run.baseline.sha256.slice(0,12)+".json")}>
        <Download size={14}/>{comparison ? "Export comparison" : "Download baseline"}</button>
    </div>
    {comparison && !changed && !!scores.length && <p className="pr-warning">No source revision changed. This run repeats the baseline.</p>}
    {!!excluded.length && <p className="pr-warning">Coverage changed. Both error columns use only the matching measurements.</p>}
    {scores.length===0 ? <p className="pr-warning">No measurements matched. Error is unknown.</p> : <>
      <div className="pb-metrics">
        {summary.map(({key,label,unit,count,before,after,delta})=>{
          const max=Math.max(before.mae,after.mae,Number.EPSILON);
          return <details key={key+"-"+unit}>
            <summary><strong>{key.startsWith("roof.") ? "Selected roof · " : ""}{label} {unit && "("+unit+")"}
              <small>n = {count}</small></strong>
              <span>Mean absolute error <b>{num(before.mae)}</b><i><i style={{width:before.mae/max*100+"%"}}/></i></span>
              {comparison && <><span>Current error <b>{num(after.mae)}</b><i><i style={{width:after.mae/max*100+"%"}}/></i></span>
                <span>Change <b data-trend={Math.sign(delta)}>{delta>0?"+":""}{num(delta)}</b></span></>}
            </summary>
            <p>Mean signed error {num(before.bias)}{comparison && " → "+num(after.bias)}. 90th percentile absolute error {num(before.p90)}
              {comparison && " → "+num(after.p90)}. Positive bias means overestimation.</p>
            {largest.filter(row=>row.key===key && row.unit===unit).map(row=><a className="pb-sample" key={row.version}
              href={recordQuery(row.uuid,key)+"&item=fact-"+row.version}>
              <span>Site {row.site.slice(0,8)} · {row.method} · {row.observedOn}</span>
              <strong>Measured {num(row.measured)} · Estimate {num(row.baseline)}{comparison && " → "+num(row.current)}</strong></a>)}
          </details>;
        })}
      </div>
      <p>Errors use the original estimates and stay in each measurement’s unit. Lower absolute error is better.
        {sites<10 && " This small sample describes the measured sites only."}</p>
    </>}
    <small className="pb-digest">Baseline SHA-256 · {run.baseline.sha256}</small>
  </div>;
}

export default function Benchmark({checks,params,lookup,onBusy,saved}:{
  checks:FieldCheck[];saved:(item:FieldCheck)=>void;params:URLSearchParams;lookup:ReactNode;onBusy:(busy:boolean)=>void;
}) {
  const measure=params.get("measure"),target=params.get("target"),site=params.get("site");
  const {edit}=useAccess();
  const holdouts=checks.filter(item=>item.tags.includes("holdout"));
  const approved=holdouts.filter(item=>item.status==="approved");
  const [baseline,setBaseline]=useState<Baseline>();
  const [name,setName]=useState("");
  const [error,setError]=useState("");
  const [progress,setProgress]=useState("");
  const [opening,setOpening]=useState(false);
  const [result,setResult]=useState<Result>();
  const [excluded,setExcluded]=useState<Exclusion[]>([]);
  const file=useRef<HTMLInputElement>(null);
  const job=useRef<AbortController|null>(null);
  useEffect(()=>()=>job.current?.abort(),[]);
  const busy=!!progress || opening;
  function clear() {
    setResult(undefined);setError("");setExcluded([]);setName("");setBaseline(undefined);
  }
  async function run() {
    if (job.current) return;
    const control=new AbortController();
    job.current=control;
    setResult(undefined);setError("");setProgress("Checking approvals…");setExcluded([]);
    try {
      const {result,excluded}=await evaluate(baseline,name,control.signal,(n,total)=>setProgress(`Checking ${n} of ${total}`));
      if (control.signal.aborted) return;
      setResult(result);setExcluded([...excluded,...(result?.comparison.excluded ?? [])]);
      if (!result) setError("No eligible measurements. Check approvals, sites and source versions.");
    } catch (e) {if (!control.signal.aborted) setError(apiError(e,"read"));}
    finally {setProgress("");job.current=null;}
  }
  return <section className="pr-home pb" aria-label="Model accuracy">
    {measure && edit ? <BlindMeasurement key={measure} uuid={measure} {...{checks,target,site,onBusy}}/> : <>
      <div className="pr-home-title"><div><h1>Model accuracy</h1>
        <p>Compare releases against the same independent field measurements.</p></div>
        <span className="pb-count"><Check size={14}/>{approved.length} approved · {holdouts.length} recorded</span></div>
      <div className="pb-actions">
        <section><h2><Ruler size={18}/> Measure without an estimate</h2>
          <p>Choose an address. Record a site or survey reading before looking at the model. These measurements stay private.</p>
          {edit ? lookup : <p>Ask a team editor to record a measurement.</p>}
        </section>
        <section><h2><Scale size={18}/>{baseline ? "Compare with "+baseline.name : "Freeze a baseline"}</h2>
          <p>{baseline ? baseline.rows.length+" frozen measurements · "+new Date(baseline.date).toLocaleDateString("en-AU") :
            "Save current estimates against approved measurements. Reopen the file after the next release."}</p>
          <div className="pb-controls">
            <input type="text" aria-label="Release name" placeholder={baseline ? "New release name" : "Release name"}
              maxLength={100} value={name} onChange={e=>setName(e.target.value)} disabled={busy}/>
            <button className="fw-button fw-primary" disabled={busy || !name.trim() || (!baseline && !approved.length)}
              onClick={()=>void run()}>{baseline ? "Compare" : "Freeze"}</button>
          </div>
          <div className="pr-actions">
            <input hidden type="file" accept=".json,application/json" ref={file} onChange={async e=>{
              const source=e.target.files?.[0];e.target.value="";
              if (!source) return;
              clear();setOpening(true);
              try {
                if (source.size>16*1024*1024) throw new Error("Open a benchmark file smaller than 16 MB.");
                setBaseline(await openBaseline(JSON.parse(await source.text())));
              } catch (err) {setError(err instanceof SyntaxError ? "Choose a valid benchmark JSON." : apiError(err,"read"));}
              finally {setOpening(false);}
            }}/>
            <button className="fw-text-button" disabled={busy} onClick={()=>file.current?.click()}><FileUp size={14}/> Open baseline</button>
            {baseline && <button className="fw-text-button" disabled={busy} onClick={clear}>New baseline</button>}
          </div>
        </section>
      </div>
      {opening && <p role="status">Checking baseline…</p>}
      {progress && <p role="status">{progress} <button className="fw-text-button" onClick={()=>job.current?.abort()}>Stop</button></p>}
      {error && <p className="pr-error" role="alert">{error}</p>}
      {result && <Scores run={result} comparison={!!baseline}/>}
      {excluded.length>0 && <details className="pb-excluded" open>
        <summary>{excluded.length} excluded</summary>
        {excluded.map((item,i)=><a key={i} href={recordQuery(item.uuid,item.key)}>{item.key} · {item.reason}</a>)}
      </details>}
      {edit && <MeasurementList checks={checks}/>}
      {edit && <FieldListPanel {...{checks,params,onBusy,saved}}/>}
      <div className="pb-truth">
        <h2>Held-out measurements</h2>
        {!holdouts.length && <p>No independent measurements yet. Ordinary approvals, applied corrections and agent assessments are excluded.</p>}
        {holdouts.map(check=><a key={check.id} href={recordQuery(check.source.uuid,check.source.key)+"&item="+check.id}>
          <strong>{check.source.address}</strong><span>{check.source.subject} · {check.source.label}</span>
          <span className="pr-status" data-status={check.status}>{check.status==="in_review" ? "In review" : check.status==="approved" ? "Approved" : "Rejected"}</span></a>)}
      </div>
      <details className="pb-about"><summary>Selection, privacy and limits</summary>
        <p>Each approved measurement must match its source and a resolved site. Duplicate site and field combinations are excluded.
          Changed approvals and missing estimates are reported separately. Historical and official readings are outside this comparison.</p>
        <p>Independence relies on the measurer’s declaration. This tool cannot verify external training datasets.
          Files contain address IDs, measurements and revision numbers. Keep them private. The checksum detects accidental edits.</p>
      </details>
    </>}
  </section>;
}
