"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Download, FileJson, MapPin, RotateCw, Search, X } from "lucide-react";
import { changeQuery, mapLink } from "../../lib/explorer/display";
import { FIELDWORK_URL } from "../../lib/fieldwork-url";
import { loadRecord, recordQuery, sourceMatches } from "../../lib/records/client";
import { distanceLabel, modelEntries, nearestEntry, waterEntry } from "../../lib/records/locations";
import { formatReading, methods, type Method, type PropertyRecord } from "../../lib/records/types";
import { downloadJson } from "../../lib/annotations/drafts";
import styles from "./record.module.css";

export default function RecordDialog({uuid,initial,field,feature}:{uuid:string;initial?:string;field?:string;feature?:string}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [request,setRequest] = useState(0);
  const [result,setResult] = useState<{data?:PropertyRecord;error?:string}>({});
  const [query,setQuery] = useState("");
  const [dimension,setDimension] = useState(initial === "survey" ? "trees" : initial === "overview" ? "" : initial || "");
  const [scope,setScope] = useState(field ? "field" : feature ? "feature" : "all");
  const close = () => changeQuery({record:null,recordField:null,recordFeature:null},true);
  useEffect(() => {
    const dialog = ref.current;
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    dialog?.showModal();
    return () => {dialog?.close(); document.body.style.overflow=previous;};
  },[]);
  useEffect(() => {
    const controller = new AbortController();
    loadRecord(uuid,controller.signal).then(data => {
      if (!controller.signal.aborted) setResult({data});
    },error => {
      if (!controller.signal.aborted) setResult({error:error instanceof Error ? error.message : "This record is unavailable."});
    });
    return () => controller.abort();
  },[uuid,request]);
  const refresh = () => {setResult({});setRequest(n=>n+1);};
  const {data,error} = result;
  const rows = data?.readings.filter(row => (!dimension || row.dimension === dimension) &&
    (scope === "field" ? row.key === field : scope === "feature" ? row.key.startsWith(feature+".") : scope === "reviewed" ? !!row.reviewed : scope === "gaps" ? row.original == null : true) &&
    sourceMatches(row,query));
  const reviewed = data?.readings.filter(row => row.reviewed) ?? [];
  const water = reviewed.find(row => row.key === waterEntry)?.reviewed;
  const match = water && data && nearestEntry(modelEntries(data.readings),water.value,water.geometry);
  const here = FIELDWORK_URL.startsWith("/");
  return <dialog ref={ref} className={styles.dialog} aria-labelledby="record-title" onCancel={e => {e.preventDefault();close();}}>
    <header>
      <div><h2 id="record-title">Property record</h2>{data && <p>{data.address.name}</p>}</div>
      <button type="button" aria-label="Refresh property record" onClick={refresh}><RotateCw size={16}/></button>
      <button type="button" aria-label="Close property record" onClick={close}><X size={19}/></button>
    </header>
    {error ? <div className={styles.empty} role="alert"><p>{error}</p><button onClick={refresh}>Retry</button></div> :
      !data ? <p className={styles.empty} role="status">Loading property fields…</p> : <>
        <div className={styles.intro}>
          <p><strong>{data.readings.length} fields</strong> across {data.dimensions.length} dimensions
            {data.fieldwork === "connected" ? ` · ${reviewed.length} shared ${reviewed.length===1 ? "check" : "checks"}` : " · Fieldwork reader "+data.fieldwork}</p>
          <a href={FIELDWORK_URL+recordQuery(uuid,scope==="field" ? field : scope==="feature" ? rows?.[0]?.key : undefined)} className={styles.primary}>Maintain in Fieldwork <ArrowUpRight size={15}/></a>
        </div>
        <div className={styles.tools}>
          <label><Search size={15}/><input aria-label="Find property data" type="search" placeholder="Find a reading" value={query} onChange={e=>setQuery(e.target.value)}/></label>
          <select aria-label="Data dimension" value={dimension} onChange={e=>setDimension(e.target.value)}>
            <option value="">All dimensions</option>{data.dimensions.map(d=><option key={d.id} value={d.id}>{d.name} ({d.total})</option>)}
          </select>
          <select aria-label="Reading status" value={scope} onChange={e=>setScope(e.target.value)}>
            {field && <option value="field">Selected field</option>}
            {feature && <option value="feature">Selected feature</option>}
            <option value="all">All fields</option><option value="reviewed">Shared checks</option><option value="gaps">Missing source</option>
          </select>
        </div>
        <div className={styles.scroll}>
          {!rows?.length ? <div className={styles.empty} role="status"><p>{scope==="reviewed" && data.fieldwork!=="connected" ?
            "Shared checks are unavailable on this service." : "No matching fields."}</p>
            <button onClick={()=>{setQuery("");setDimension("");setScope("all");}}>Show all fields</button></div> :
            <table>
              <thead><tr><th>Field</th><th>Source reading</th><th>Fieldwork check</th><th>Review</th></tr></thead>
              <tbody>{rows.map(row => <tr key={row.key}>
                <th scope="row">{row.label}<small>{row.subject} · {data.dimensions.find(d=>d.id===row.dimension)?.name}</small></th>
                <td><span title={row.original}>{formatReading(row)}</span><small>{row.source}</small></td>
                <td>{row.reviewed ? <><strong>{formatReading(row,row.reviewed.value)}</strong>
                  <small>{row.applied ? (row.applied.sourceUuid===data.address.uuid ? "Applied" : "Applied from linked source") : row.reviewed.confirmed ? "Confirmed" : "Observed"} · {methods[row.reviewed.method as Method]} · {row.reviewed.observedOn}</small>
                  {row.key===waterEntry && match && <small>{distanceLabel(match.metres)} from the nearest modelled entry · {match.field.subject}</small>}
                  {(row.reviewed.geometry || row.geometry) && <a href={mapLink(data)+"&checks=1&checkField="+encodeURIComponent(row.key)+
                    (row.key===waterEntry && match ? "&runoff=1&upstream=1&entry="+match.id : "")}><MapPin size={13}/>View on map</a>}
                </> : <span aria-label="No shared reading">—</span>}</td>
                <td><a href={FIELDWORK_URL+recordQuery(uuid,row.key)} aria-label={`Check ${row.subject} ${row.label} in Fieldwork`}>
                  Check <ArrowUpRight size={13}/></a></td>
              </tr>)}</tbody>
            </table>}
        </div>
        <footer className={styles.foot}>
          <div><button type="button" onClick={()=>downloadJson(data,"addr-"+data.address.id+"-record.json")}><FileJson size={15}/>Full record JSON</button>
            <a href={mapLink(data)+"&checks=1"}><MapPin size={14}/>Map checks</a>
            <a href={data.address.uuid.startsWith("vicmap-") ? "/explore?addressUuid="+uuid : mapLink(data)+"&crm=1"} hidden={uuid.startsWith("vicmap-")}>
              Address CRM <ArrowUpRight size={14}/></a>
            <span>{rows?.length} {rows?.length===1 ? "result" : "results"}</span>
          </div>
          <details><summary><Download size={13}/>Sources & reuse</summary>
            {!here && <p>For standalone Fieldwork, download the full record JSON and choose Open record in Property data.</p>}
            {data.notes.map((note,i) => <p key={i}>{note}</p>)}<p>{data.attribution}</p><p>Record revision · {data.version}</p>
          </details>
        </footer>
      </>}
  </dialog>;
}
