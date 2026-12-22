"use client";

import { useEffect, useMemo, useState } from "react";
import { ArrowRight, CheckCheck, ChevronRight, Download, MapPin, RotateCw, Search } from "lucide-react";
import { downloadJson } from "../../../lib/annotations/drafts";
import { addressParts, format, nice } from "../../../lib/explorer/display";
import { METRICS, type AreaRow, type Metric } from "../../../lib/explorer/types";
import { recordQuery } from "../../../lib/records/client";
import { evaluationUrl } from "../../../lib/records/evaluation";
import { sampleFields } from "../../../lib/records/sampling";
import { useAccess } from "../Teams";
import { type FieldCheck } from "../../../lib/records/types";
import { linkReasons, palette, readQuality, signalLabels, signalsFor,
  type QualityPin, type Report, type Signal } from "../../../lib/records/signals";
import AreaMap from "../../explorer/AreaMap";
import { useSourceScan } from "./useSourceScan";
import "./quality.css";

const signals=Object.keys(signalLabels) as Signal[];
const sortNames=new Intl.Collator("en-AU",{numeric:true});
const count=(n:number)=>n.toLocaleString("en-AU");
const order=(s:Signal[])=>s.length ? signals.indexOf(s[0]) : signals.length;
const label=(s:Signal)=>s==="all" ? "Other" : signalLabels[s];

export default function QualityDashboard({checks,blocked,params,refresh}:{
  checks:FieldCheck[]; blocked:boolean; params:URLSearchParams; refresh:()=>void;
}) {
  const suburb=(params.get("suburb") || "MOOROOLBARK").toUpperCase();
  const metric=params.get("metric") || "width";
  const [response,setResponse]=useState<{data?:Report;error?:string;progress?:number}>({});
  useEffect(()=>{
    const controller=new AbortController();
    readQuality(suburb,metric,controller.signal,(n,total)=>{
      if (!controller.signal.aborted) setResponse({progress:total?n/total:1});
    }).then(data=>{
      if (!controller.signal.aborted) setResponse({data});
    },error=>{
      if (!controller.signal.aborted) setResponse({error:error.message || "Source unavailable."});
    });
    return ()=>controller.abort();
  },[suburb,metric]);
  return <div className="pr-home-scroll pq">
    {response.error ? <div className="pr-empty" role="alert"><h2>Couldn’t load this comparison</h2>
      <p>{response.error}</p><button className="fw-button" onClick={refresh}>Retry</button>
      <a href={recordQuery()+"&quality=1"}>Open Mooroolbark</a></div> :
      !response.data ? <div className="pr-empty pr-loading" role="status"><h2>Checking {nice(suburb)}</h2>
        <p>Matching address and lot records…</p><progress max={1} value={response.progress}/></div> :
      <Results data={response.data} checks={checks} blocked={blocked} params={params} refresh={refresh}/>}
  </div>;
}

function ComparisonScope({data}:{data:Report}) {
  const comparisons=data.comparisons ?? [];
  return <div className="pq-scope" aria-label="Disagreements by measurement">
    {comparisons.map(({key,conflicts,compared})=><span key={key}>
      <strong>{key==="roof.height" ? "Roof height on saved outlines" : data.label}</strong>
      {compared ? count(conflicts)+(conflicts===1 ? " conflict in " : " conflicts in ")+count(compared)+(compared===1 ? " pair" : " pairs") :
        "No pairs with both readings"}
    </span>)}
    {!comparisons.length ? <span>Comparison counts unavailable</span> :
      data.suburb==="MOOROOLBARK" && !comparisons.some(c=>c.key==="roof.height") &&
      <span>Roof height comparison unavailable</span>}
  </div>;
}

function Results({data,checks,blocked,params,refresh}:{
  data:Report; checks:FieldCheck[]; blocked:boolean; params:URLSearchParams;refresh:()=>void;
}) {
  const {rows,suburb,unit,label:heading,metric}=data;
  const {edit}=useAccess();
  const canPlan=edit && !blocked && sampleFields.some(field=>field===metric) &&
    rows.some(r=>r.siteGroup && r.state!=="review" && (r.value!=null || r.peerValue!=null));
  const [query,setQuery]=useState(params.get("q") ?? "");
  const start=params.get("signal") as Signal;
  const [filter,setFilter]=useState<Signal>(signals.includes(start) ? start : "all");
  const [picked,setPicked]=useState(params.get("focus") ?? "");
  const [limit,setLimit]=useState(40);
  const scoped=useMemo(()=>{
    const pins=new Set(rows.flatMap(row=>row.peerUuid?[row.uuid,row.peerUuid]:[row.uuid]));
    return checks.filter(c=>pins.has(c.source.uuid));
  },[rows,checks]);
  const {progress,scan,running,failed}=useSourceScan(scoped);
  const byAddress=useMemo(()=>{
    const map=new Map<string,FieldCheck[]>();
    for (const check of scoped) {
      const id=check.source.uuid;
      if (!map.has(id)) map.set(id,[]);
      map.get(id)!.push(check);
    }
    return map;
  },[scoped]);
  const pins=useMemo(()=>rows.map((row,id)=>({
    id,uuid:row.uuid,name:row.name,lat:row.lat,lon:row.lon,surface:null,value:row.value ?? row.peerValue ?? null,
    row,...signalsFor(row,byAddress,progress?.results),
  })).sort((a,b)=>order(a.signals)-order(b.signals) || sortNames.compare(a.name,b.name)),[rows,byAddress,progress]);
  const counts=useMemo(()=>{
    const counts={all:0,conflict:0,review:0,linked:0,stale:0,verified:0,missing:0,outlier:0};
    for(const p of pins){counts.all++;for(const s of p.signals) counts[s]++;}
    return counts;
  },[pins]);
  const matches=useMemo(()=>{
    const words=query.toLowerCase().trim().split(/\s+/);
    return pins.filter(pin=>(filter==="all" || pin.signals.includes(filter)) &&
      words.every(w=>(pin.name+" "+(pin.row.peerName || "")).toLowerCase().includes(w)));
  },[query,pins,filter]);
  const selected=picked ? matches.find(pin=>pin.uuid===picked || pin.row.peerUuid===picked) : matches[0];
  const currentSignal=(p:typeof pins[number])=>filter==="all" ? p.signals[0] ?? "all" : filter;
  const visible=matches.slice(0,limit);
  if (selected && !visible.includes(selected)) visible.unshift(selected);
  const verified=!!progress && !running && !progress.stopped;
  const marker=(pin:AreaRow)=>palette[currentSignal(pin as typeof pins[number])];
  const conflict=(pin:typeof pins[number])=>currentSignal(pin)==="conflict" ? pin.row.differences[0] : undefined;
  const caption=(raw:AreaRow)=>{
    const pin=raw as typeof pins[number];
    const diff=conflict(pin);
    if (diff) return format(Math.abs(diff.district-diff.local),diff.unit,3)+" apart";
    return undefined;
  };
  function url(change:Record<string,string>) {
    const p=new URLSearchParams({properties:"1",quality:"1",suburb,metric,signal:filter,q:query,focus:picked,...change});
    for (const [k,v] of [...p]) if (!v || k==="signal" && v==="all") p.delete(k);
    return "?"+p;
  }
  function choose(signal:Signal,term="",uuid="") {
    setFilter(signal);setQuery(term);setPicked(uuid);setLimit(40);
    window.history.replaceState(null,"",url({signal,q:term,focus:uuid}));
  }
  const change=(change:Record<string,string>)=>window.location.assign(url({signal:"all",focus:"",q:"",...change}));
  return <section className="pq-report" aria-label="Property data quality">
    <div className="pr-home-title">
      <div><h1>Data quality</h1><p>{count(data.records)} register entries · {count(data.linked)} linked pairs · {count(data.addresses)} address rows</p></div>
      <div className="pr-actions">
        <label>Suburb<select value={suburb} onChange={e=>change({suburb:e.target.value})}>
          {data.suburbs.map(s=><option key={s} value={s}>{nice(s)}</option>)}</select></label>
        <label>Measurement<select value={metric} onChange={e=>change({metric:e.target.value,focus:picked})}>
          {(Object.keys(METRICS) as Metric[]).map(m=><option key={m} value={m}>{METRICS[m][0]}</option>)}</select></label>
        <button className="fw-icon-button" title="Reload quality report" aria-label="Reload quality report" onClick={refresh}><RotateCw size={16}/></button>
      </div>
    </div>
    <div className="pq-signals" role="group" aria-label="Filter address rows">
      {(["all","conflict","review","outlier","missing","linked","stale","verified"] as Signal[]).map(s=>{
        const unknown=(s==="verified" || s==="stale") && (blocked || (!!scoped.length && !verified));
        return <button key={s} aria-pressed={s===filter} data-filter={s} onClick={()=>choose(s)}>
          <span><i style={{background:palette[s]}}/>{signalLabels[s]}</span>
          <strong>{unknown ? "—" : count(counts[s])}{!unknown && failed>0 && (s==="stale" || s==="verified") && "+"}</strong>
        </button>;
      })}
    </div>
    <div className="pq-checks">
      <CheckCheck size={17}/><span>{blocked?"Workspace checks unavailable.":!scoped.length?"No Fieldwork checks for these addresses yet.":!progress ?
        "Check the current sources to find changed readings and verified addresses." :
        (running?"Checking ":progress.stopped?"Stopped at ":"Checked ")+count(progress.checked)+" of "+count(progress.total)+" source records"+
        (failed?" · "+failed+" unavailable":"")}</span>
      {!!scoped.length && !blocked && <button className="fw-text-button" onClick={scan}>{running?"Stop scan":"Check sources"}</button>}
      {canPlan && <a className="pr-reading-link" href={evaluationUrl+"&"+new URLSearchParams({suburb,metric})+"#field-list"}>
        Plan field visits <ArrowRight size={14}/></a>}
      <details><summary>How to read this</summary><div>
        {filter!=="conflict" && <ComparisonScope data={data}/>}
        {data.notes.map(note=><p key={note}>{note}</p>)}
        {data.lower!=null && data.upper!=null && <p>The usual range for {heading.toLowerCase()} is {format(data.lower,unit,3)} to {format(data.upper,unit,3)}.</p>}
        <p>Verified means at least one current approved reading, including private checks. Changed means a check no longer matches its source.
          These two counts cover checked records only, across all dimensions. A plus sign means some addresses were unavailable. Filters can overlap. The map colours each address by its first matching signal.</p>
        <p>{data.attribution}</p></div>
      </details>
    </div>
    <div className="pq-body">
      <div className="pq-left">
        <AreaMap rows={pins} matches={matches} selected={selected} unit={unit} marker={marker} caption={caption} onSelect={p=>choose(filter,query,p.uuid)}/>
        {selected && <Detail key={selected.uuid+"-"+currentSignal(selected)} pin={selected} focus={picked} unit={unit} metric={metric} heading={heading} filter={currentSignal(selected)}/>}
        {picked && !selected && <div className="pq-detail" role="status">
          <div><p>The requested address is missing from these results.</p>
            <button className="fw-button" onClick={()=>choose("all")}>Show all addresses</button></div>
        </div>}
      </div>
      <div className="pq-right">
        <div className="pr-input"><Search size={16}/><input placeholder="Find a street or unit" aria-label="Find a street or unit"
          type="search" value={query} onChange={e=>choose(filter,e.target.value)}/></div>
        <div className="pr-table-title"><h2>{count(matches.length)} {filter==="all"?"addresses":signalLabels[filter].toLowerCase()}</h2>
          <button className="fw-icon-button" title="Download matching source rows" aria-label="Download matching source rows" disabled={!matches.length}
            onClick={()=>downloadJson({version:data.version,suburb,metric,unit,filter,query,attribution:data.attribution,notes:data.notes,
              rows:matches.map(p=>p.row)},"fieldwork-"+suburb.toLowerCase()+"-"+metric+"-"+filter+".json")}><Download size={16}/></button>
        </div>
        {filter==="conflict" && <ComparisonScope data={data}/>}
        <div className="pq-list" key={filter+query}>
          {visible.map(pin=><button key={pin.uuid} data-quality-id={pin.uuid} aria-current={selected?.uuid===pin.uuid} onClick={()=>{
              choose(filter,query,pin.uuid);
              if (window.matchMedia("(max-width:855px)").matches) document.querySelector(".pq-left")?.scrollIntoView({block:"start"});
            }}>
            <i style={{background:marker(pin)}}/><span><strong>{addressParts(pin.name).street}</strong>
              <small>{conflict(pin) ? (pin.row.differences[0].key==="roof.height" ? "Roof height" : heading) : label(currentSignal(pin))}
                {pin.row.peerUuid && currentSignal(pin)!=="linked" ? " · Linked":""}</small></span>
            <span>{caption(pin) ?? format(pin.value,unit,2)}</span><ChevronRight size={15}/>
          </button>)}
          {!matches.length && <div className="pr-empty"><p>{(filter==="stale"||filter==="verified") && scoped.length && !verified ?
            "Check sources to see these addresses." : "No matching addresses."}</p>
            <button className="fw-button" onClick={()=>choose("all")}>Clear filters</button></div>}
          {limit<matches.length && <button className="fw-button" onClick={()=>setLimit(n=>n+60)}>More addresses</button>}
        </div>
      </div>
    </div>
    <small>{data.attribution}</small>
  </section>;
}

function Detail({pin,focus,heading,unit,metric,filter}:{
  pin:QualityPin & ReturnType<typeof signalsFor>; focus:string;heading:string;unit:string;metric:string;filter:Signal;
}) {
  const {row,stale,approved}=pin;
  const [target,pick]=useState("");
  const issue=filter==="conflict" ? row.differences.find(d=>d.key===target) ?? row.differences[0] : undefined;
  const checks=filter==="verified" ? approved : filter==="stale" ? stale : [];
  const [selected,setSelected]=useState("");
  const check=checks.find(item=>item.id===selected) ?? checks[0];
  const identity=filter==="review";
  const peerOnly=row.value==null && row.peerValue!=null;
  const preferPeer=focus===row.peerUuid || (!issue && peerOnly);
  const source=check?.source.uuid ?? (preferPeer && row.peerUuid ? row.peerUuid : pin.uuid);
  const key=check?.source.key || issue?.key || "metric."+metric;
  return <div className="pq-detail">
    <div><h2><MapPin size={16}/>{addressParts(pin.name).street}</h2>
      <a className="fw-button fw-primary" href={recordQuery(source,key)+(check?"&item="+encodeURIComponent(check.id):issue || identity?"&compare=1":"")}>
        {issue ? "Compare sources" : identity ? "Check address match" : "Open reading"}<ArrowRight size={15}/></a></div>
    {issue && row.differences.length>1 && <label className="pq-target">Compare
      <select value={issue.key} onChange={e=>pick(e.target.value)}>
        {row.differences.map(d=><option key={d.key} value={d.key}>{d.key==="roof.height" ? "Roof height" : heading}</option>)}
      </select>
    </label>}
    {issue && <p className="pq-diff">{issue.key==="roof.height"?"Roof height":heading} · {format(issue.local,issue.unit,3)} local and {format(issue.district,issue.unit,3)} Vicmap</p>}
    {check && (checks.length>1 ? <label className="pq-target">
      {filter==="verified" ? "Approved" : "Source changed"} · {checks.length} checks
      <select aria-label="Choose a property check" value={check.id} onChange={e=>setSelected(e.target.value)}>
        {checks.map(item=><option key={item.id} value={item.id} data-reading={item.source.key}>
          {item.source.subject} · {item.source.label} · {item.source.uuid.startsWith("vicmap-addr-") ? "Vicmap" : "Local"} · r{item.revision}
        </option>)}
      </select>
    </label> : <p>{check.source.label} · {filter==="verified" ? "Approved" : "Source changed"}</p>)}
    <p>{heading} · {pin.value==null ? "No source reading" : format(pin.value,unit,3)}
      {row.peerUuid && (peerOnly ? " · Vicmap only" : row.value!=null && row.peerValue==null ? " · Local only" : "")}
      {row.outlier && " · Unusual for this suburb"}</p>
    {focus && (source!==focus || key!=="metric."+metric) &&
      <a className="pr-reading-link" href={recordQuery(focus,"metric."+metric)}>Open {heading.toLowerCase()} <ArrowRight size={14}/></a>}
    <small>{linkReasons[row.reason]}</small>
  </div>;
}
