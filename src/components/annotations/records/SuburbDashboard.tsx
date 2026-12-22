"use client";

import { useEffect,useMemo,useState } from "react";
import { ChevronRight,RotateCw } from "lucide-react";
import { useEvidence } from "../../../lib/evidence-client";
import { statusLabel } from "../../../lib/records/checks";
import { formatReading,type FieldCheck } from "../../../lib/records/types";
import { sameEvidence } from "../../../lib/annotations/model";
import { indicators,queues,isEstimated,type Dashboard,type Indicator,type Queue,type ReviewRow } from "../../../lib/suburbs/quality";
import { context,date,number } from "../../../lib/suburbs/format";
import { measures,states,type Release } from "../../../lib/suburbs/types";
import Atlas from "../../suburbs/Atlas";
import { Failure,Loading } from "../../suburbs/MapNotice";
import SuburbReview,{reviewFor} from "./SuburbReview";
import "../../../app/suburbs/suburbs.css";
import "./suburb-quality.css";

const keys=Object.keys(indicators) as Indicator[];
function Freshness({release,refresh,checkedAt}:Pick<Dashboard,"release"|"refresh"|"checkedAt">) {
  const checked=Date.parse(checkedAt);
  return <details className="sq-fresh">
    <summary>Sources and freshness · {release.sources.length} inputs · {release.version.slice(0,10)}</summary>
    <p>Built {new Date(release.createdAt).toLocaleString("en-AU")}. Age on {date(checkedAt)} uses the last day of the recorded period. A source version alone has no observation date.</p>
    {refresh && <p>Last operation · {refresh.action} · {refresh.success ? "succeeded" : "failed"} · {new Date(refresh.at).toLocaleString("en-AU")} · {number(refresh.durationSeconds,1)} s</p>}
    <div className="sq-table"><table><thead><tr><th>Source</th><th>Vintage</th><th>Age</th><th>Records</th></tr></thead>
      <tbody>{release.sources.map(s=>{
        const v=s.vintage;
        const d=/^\d{4}$/.test(v) ? Date.parse(v+"-12-31") : /^\d{4}-\d{2}$/.test(v) ?
          Date.UTC(+v.slice(0,4),+v.slice(5),0) : /^\d{4}-\d\d-\d\d$/.test(v) ? Date.parse(v) : NaN;
        return <tr key={s.id}><td>{s.attribution}<small>{s.licence}</small></td><td>{v}</td>
          <td>{Number.isFinite(d) ? d>checked ? "Open period" : number(Math.floor((checked-d)/86400000))+" days" : "Unknown"}</td><td>{number(s.count)}</td></tr>;
      })}</tbody></table></div>
  </details>;
}

function MapPanel({release,measure,state,checks,pick,selected}:{
  release:Release;measure:Indicator;state:string;checks:FieldCheck[];pick:(code:string)=>void;selected:string;
}) {
  const coverage=useMemo(()=>{
    const verified=new Set<string>();
    for (const {source,status,metadata} of checks) {
      if (source.release===release.version && source.key===measure && status==="approved" && metadata.action!=="flag")
        verified.add(source.uuid.slice(4));
    }
    return {verified,estimated:isEstimated(measure)};
  },[checks,measure,release.version]);
  return <section className="sq-panel">
    <div className="su su-atlas sq-map"><Atlas version={release.version} state={state}
      selection={new URLSearchParams({measure,state,version:release.version}).toString()}
      measure={measure} view={null} coverage={coverage} onChange={()=>{}} onPick={r=>pick(r[0])} highlight={selected}/></div>
    <p>{context[measure]}. Measured covers published observations. Estimated covers modelled or spatially derived values. Verified shows approvals for this indicator in your workspace.</p>
  </section>;
}

function useDebounced(value:string) {
  const [current,set]=useState(value);
  useEffect(()=>{const id=setTimeout(()=>set(value),220);return ()=>clearTimeout(id);},[value]);
  return current;
}

export default function SuburbDashboard({initial,refresh,blocked,itemId}:{
  initial:FieldCheck[];refresh:()=>void;blocked:boolean;itemId:string|null;
}) {
  const [checks,setChecks]=useState(initial);
  const [measure,setMeasure]=useState<Indicator>("planning");
  const [queue,setQueue]=useState<Queue>("coverage");
  const [state,setState]=useState("");
  const [text,setText]=useState("");
  const [offset,setOffset]=useState(0);
  const [selected,setSelected]=useState<{item:FieldCheck;row?:ReviewRow}|null>(()=>{
    const item=initial.find(c=>c.id===itemId);
    return item ? {item} : null;
  });
  const [privateMode,setPrivate]=useState(false);
  const [status,setStatus]=useState("");
  const q=useDebounced(text.trim());
  const url="/api/suburbs/quality?"+new URLSearchParams({measure,queue,state,q,offset:String(offset)});
  const result=useEvidence<Dashboard>(url,undefined,{pinnedUrl:request=>request,preview:()=>true});
  const data=result.data??result.preview;
  const indexed=useMemo(()=>new Map(checks.map(c=>[c.id,c])),[checks]);
  const filter=(type:Queue)=>{setQueue(type);setOffset(0);setPrivate(false);};
  const pick=(code:string)=>{setText(code);filter("coverage");};
  const saved=(item:FieldCheck)=>{
    setChecks(old=>[item,...old.filter(c=>c.id!==item.id)]);
    setSelected(old=>old && {...old,item});
  };
  if (!data) return <div className="pr-empty">{result.error ? <Failure message={result.error} retry={result.retry}/> : <Loading/>}</div>;
  const {release}=data;
  const total=release.geographicLocalities;
  const privateRows=checks.filter(c=>(!status || c.status===status) && (!state || c.source.address.endsWith(", "+state))
    && [c.source.address,c.source.uuid,c.source.subject,c.source.label].join(" ").toLowerCase().includes(q.toLowerCase()));
  const count=privateMode ? privateRows.length : data.total;
  return <div className="pr-home-scroll"><div className="sq">
    <div className="pr-home-title"><div><h1>Suburb evidence</h1>
      <p>{number(total)} localities · {number(release.addresses)} addresses · released {date(release.createdAt)}</p></div>
      <button className="fw-button" onClick={()=>{result.retry();refresh();}}><RotateCw size={14}/> Refresh</button></div>
    {data.refresh && !data.refresh.success && <p className="pr-error" role="alert">Last {data.refresh.action} failed. Check the ingestion log. Active release {release.version.slice(0,10)}.</p>}
    <Freshness release={release} refresh={data.refresh} checkedAt={data.checkedAt}/>
    <div className="sq-counters" aria-label="Missing data across Australia">
      {keys.map(key=><button key={key} aria-pressed={measure===key} onClick={()=>{
        setMeasure(key);setState("");setText("");filter("missing");
      }}><span>{measures[key]}</span><strong>{number(total-release.coverage[key])}</strong><small>missing nationally</small></button>)}
    </div>
    <div className="sq-filter">
      <label>Map indicator<select value={measure} onChange={e=>{setMeasure(e.target.value as Indicator);setOffset(0);}}>
        {keys.map(key=><option key={key} value={key}>{measures[key]}</option>)}</select></label>
      <label>State<select value={state} onChange={e=>{setState(e.target.value);setOffset(0);}}>
        <option value="">Australia</option>{states.map(k=><option key={k}>{k}</option>)}</select></label>
      <label>Find locality<input type="search" value={text} maxLength={100} placeholder="Name or SAL code" onChange={e=>{setText(e.target.value);setOffset(0);}}/></label>
      <label>Review queue<select value={privateMode ? "private" : queue} onChange={e=>{
        if (e.target.value==="private") {setPrivate(true);setOffset(0);} else filter(e.target.value as Queue);
      }}>{Object.entries(queues).map(([k,label])=><option value={k} key={k}>{label}{["coverage","missing"].includes(k) ? "" : " ("+number(data.issues[k]??0)+")"}</option>)}
        <option value="private">Workspace checks ({checks.length})</option></select></label>
    </div>
    <div className="sq-body">
      <MapPanel release={release} measure={measure} state={state} checks={checks} selected={q} pick={pick}/>
      <section className="sq-panel sq-list">
        <header><h2>{privateMode ? "Workspace checks" : queues[queue]} · {number(count)}</h2>
          {privateMode ? <select aria-label="Review status" value={status} onChange={e=>{setStatus(e.target.value);setOffset(0);}}>
            <option value="">All statuses</option>{["in_review","approved","rejected"].map(k=>
              <option key={k} value={k}>{k==="in_review" ? "In review" : k}</option>)}</select> :
            <button className="fw-text-button" onClick={()=>{setText("");setPrivate(true);setOffset(0);}}>Workspace checks ({checks.length})</button>}
        </header>
        {result.error ? <Failure message={result.error} retry={result.retry}/> : result.pending || text.trim()!==q ? <Loading/> :
          count===0 ? <p>{privateMode ? "No checks here yet. Choose a public reading to record an observation." :
          queue==="comparable" ? "No authorised comparison sales for this selection." : "No matches. Try another queue or clear the locality filter."}</p> :
          <div className="sq-rows">{(privateMode ? privateRows.slice(offset,offset+20).map(item=>({item,row:undefined as ReviewRow|undefined})) : data.rows.map(row=>{
            const draft=reviewFor(row);
            return {item:indexed.get(draft.id)??draft,row};
          })).map(({item,row})=>{
            const s=row?.source??item.source;
            const current=s.release===release.version && sameEvidence(s,item.source);
            const approved=current && item.status==="approved" && item.metadata.action!=="flag";
            return <button key={item.id} onClick={()=>setSelected({item,row})}>
              <span><strong>{s.address}</strong><small>{s.subject} · {s.label}</small></span>
              <span>{formatReading(s,approved ? item.metadata.value : s.original)}
                <small>{!current ? "Source changed" : item.revision ? statusLabel(item.status) : "Check reading"}</small></span><ChevronRight size={14}/>
            </button>;
          })}</div>}
        {count>20 && <footer>
          <button className="fw-button" disabled={!offset || result.pending} onClick={()=>setOffset(offset-20)}>Previous</button>
          {offset+1}–{Math.min(offset+20,count)} of {number(count)}
          <button className="fw-button" disabled={offset+20>=count || result.pending} onClick={()=>setOffset(offset+20)}>Next</button></footer>}
      </section>
    </div>
    {selected && <SuburbReview {...selected} key={selected.item.id} version={release.version} blocked={blocked} saved={saved} close={()=>setSelected(null)}/>}
  </div></div>;
}
