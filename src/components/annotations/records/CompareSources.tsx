"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Check, Link2, Search, X } from "lucide-react";
import { addressParts, format } from "../../../lib/explorer/display";
import { compareReadings } from "../../../lib/records/comparison";
import { recordQuery, loadRecord, sourceMatches } from "../../../lib/records/client";
import { linkReasons } from "../../../lib/records/signals";
import { checkId, formatReading, type PropertyRecord, type Reading } from "../../../lib/records/types";
import { loadChecks, statusLabel } from "../../../lib/records/checks";
import { indexChecks } from "../../../lib/records/coverage";

type Props={record:PropertyRecord; selected:string; blocked:boolean; close:()=>void; pick:(key:string)=>void};
type Loaded = {
  peer:PropertyRecord; matches:ReturnType<typeof compareReadings>;
  checked?:ReturnType<typeof indexChecks>["current"];
};
const sourceName=(id:string)=>id.startsWith("vicmap-addr-") ? "Vicmap" : "Local register";

export default function CompareSources({record,selected,blocked,close,pick}:Props) {
  const ref=useRef<HTMLDialogElement>(null);
  const link=record.identity!;
  const [query,setQuery]=useState("");
  const [show,setShow]=useState("changes");
  const [limit,setLimit]=useState(40);
  const [retry,setRetry]=useState(0);
  const [state,setState]=useState<{data?:Loaded;error?:string}>({});
  const {data,error}=state;
  useEffect(()=>{
    const node=ref.current!;
    node.showModal();
    return ()=>node.close();
  },[]);
  useEffect(()=>{
    const uuid=link.peer?.uuid;
    if (!uuid || link.state!=="linked") return;
    const controller=new AbortController();
    const {signal}=controller;
    async function read(key:string) {
      const [peer,checks]=await Promise.all([
        loadRecord(key,signal),
        blocked ? undefined : loadChecks(signal,key).catch(()=>undefined),
      ]);
      const matches=compareReadings(record,peer);
      const checked=checks ? indexChecks(peer,checks).current : undefined;
      if (!signal.aborted) setState({data:{peer,matches,checked}});
    }
    read(uuid).catch(error=>{
      if (!signal.aborted) setState({error:error.message || "Comparison unavailable."});
    });
    return ()=>controller.abort();
  },[record,link,blocked,retry]);

  const rows=data?.matches.filter(r=>(show==="all" || (show==="changes" ? r.difference || r.left.key===selected : data.checked?.has(checkId(r.right))))
    && (sourceMatches(r.left,query) || sourceMatches(r.right,query)))
    .sort((a,b)=>Number(b.left.key===selected)-Number(a.left.key===selected) || Number(b.difference)-Number(a.difference)) ?? [];
  const chosen=addressParts(record.address.name);
  const value=(row:Reading)=><><strong>{formatReading(row)}</strong>
    {row.applied && <small>In use · {formatReading(row,row.applied.value)}</small>}</>;
  return <dialog ref={ref} className="pq-compare" onCancel={e=>{e.preventDefault();close();}} aria-labelledby="compare-title">
    <header><div><h2 id="compare-title">{chosen.street}</h2><small>{chosen.place}</small></div>
      <button className="fw-icon-button" onClick={close} aria-label="Close source comparison"><X size={18}/></button></header>
    <div className="pq-explain"><Link2 size={16}/><div><strong>{link.peer?"Linked address":"Check identity"}</strong>
      <p>{linkReasons[link.reason] || "Check the street, unit and lot before combining evidence."}</p></div></div>
    {!link.peer ? <p className="pq-summary">Source records and their checks stay separate. Open the map to inspect the pin and parcel.</p> :
      error ? <div className="pr-empty" role="alert"><p>{error}</p>
        <button className="fw-button" onClick={()=>{setState({});setRetry(n=>n+1);}}>Retry comparison</button></div> :
      !data ? <div className="pr-empty" role="status">Reading the second register…</div> : <>
        <div className="pq-registers">
          {[record,data.peer].map((r,i)=><div key={r.address.uuid}>
            <h3>{sourceName(r.address.uuid)}</h3><p>{r.address.name}</p>
            {i===0 ? <small><Check size={13}/> Current record</small> :
              <a href={recordQuery(r.address.uuid,data.matches.some(row=>row.right.key===selected) ? selected : undefined)}>
                Open {sourceName(r.address.uuid)} <ArrowUpRight size={14}/></a>}
          </div>)}
        </div>
        <div className="pq-summary">
          <strong>{data.matches.filter(r=>r.difference).length} different</strong> · {data.matches.filter(r=>r.both).length} fields with readings in both sources.
          <p>Each side keeps its own evidence. Only fields with matching keys, units and types are compared.</p>
        </div>
        <div className="pr-tools">
          <label className="pr-input"><Search size={15}/><input type="search" placeholder="Find a field" aria-label="Search source comparison"
            value={query} onChange={e=>{setQuery(e.target.value);setLimit(40);}}/></label>
          <select value={show} aria-label="Compare fields" onChange={e=>{setShow(e.target.value);setLimit(40);}}>
            <option value="changes">Selection & differences</option>
            <option value="all">All matching fields</option>
            <option value="checked" disabled={!data.checked}>Checks on other record</option>
          </select>
        </div>
        {!data.checked && <div className="pr-warning">Checks for the second register are unavailable.</div>}
        <div className="pq-pairs">
          <div className="pq-pair pq-columns"><span>Field</span><span>{sourceName(record.address.uuid)}</span><span>{sourceName(data.peer.address.uuid)}</span></div>
          {rows.slice(0,limit).map(({left,right,difference,delta})=>{
            const checked=data.checked?.get(checkId(right));
            return <div className="pq-pair" key={left.key} data-pair={left.key} data-changed={difference}>
              <div><strong>{left.label}</strong><small>{left.subject}</small>
                {difference && <span>{delta!=null ? format(delta,left.unit,3)+" apart" : "Different values"}</span>}</div>
              <button onClick={()=>pick(left.key)}>{value(left)}<small>{left.source}</small></button>
              <a href={recordQuery(data.peer.address.uuid,right.key)}>{value(right)}<small>{right.source}</small>
                {checked && <em>{statusLabel(checked.status,checked.tags)}</em>}</a>
            </div>;
          })}
          {rows.length===0 && <p className="pq-summary">No matching fields in this view.</p>}
          {limit<rows.length && <button className="fw-button" onClick={()=>setLimit(n=>n+50)}>Show more</button>}
        </div>
        <footer>Select a value to open the exact reading in that register.</footer>
      </>}
  </dialog>;
}
