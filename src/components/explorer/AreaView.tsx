import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowUpRight, ArrowRight, ChevronLeft, ChevronRight, Download, Search } from "lucide-react";
import { addressParts, byAddress, changeQuery, comparisonLink, credit, csv, download, format, nice, uniqueSites } from "@/lib/explorer/display";
import { DISTRICT } from "@/lib/explorer/street";
import { METRICS, type Area, type AreaRow, type Metric } from "@/lib/explorer/types";
import AreaMap from "./AreaMap";

const pageSize=15;
const reset = { page:null, range:null, pin:null };
function filter(params: Record<string,string | null>) {
  changeQuery({ page:null,pin:null,...params },true);
}
function median(sorted:number[]) {
  const i=Math.floor(sorted.length/2);
  return sorted.length ? (sorted[i]+sorted[Math.max(0,sorted.length-1-i)])/2 : null;
}

function distribution(rows:AreaRow[], discrete:boolean) {
  const sorted=rows.map(r=>r.value!).sort((a,b)=>a-b);
  if (!sorted.length) return { average:null, groups:[] };
  const high=sorted[Math.floor(sorted.length*.92)];
  const step = high>0 ? 10**Math.floor(Math.log10(high/4)) : 1;
  const suggested=step*([1,1.5,2,2.5,3,4,5,6,8,10].find(n=>n*step>=high/4) ?? 1);
  const width = discrete ? Math.max(1,Math.ceil(suggested)) : suggested;
  const groups = Array.from({length:5},(_,i)=>({
    low:i*width,high:i===4 ? Infinity : (i+1)*width,count:0,
  }));
  for (const value of sorted) groups[Math.max(0,Math.min(4,Math.floor(value/width)))].count++;
  return { average:median(sorted),groups:groups.filter(group=>group.count>0) };
}

type Selection = (selected:AreaRow | undefined)=>void;
function Results({ data,onSelection }: {data:Area; onSelection:Selection}) {
  const { rows,metric,suburb,otherArea }=data;
  const [name,unit,note]=METRICS[metric];
  const params = useSearchParams();
  const [text,setText]=useState(params.get("q") ?? "");
  const query=params.get("q") ?? "";
  useEffect(()=>{
    if (text===query) return;
    const timer=setTimeout(()=>filter({q:text}),180);
    return ()=>clearTimeout(timer);
  },[text,query]);
  const order=params.get("sort") ?? "highest";
  const [highlight,setHighlight]=useState<number>();
  const missing=params.get("missing")==="1";
  const group=params.get("group")!=="0";
  const pin=Number(params.get("pin") ?? params.get("address"));
  const sites=useMemo(()=>uniqueSites(rows,metric),[rows,metric]);
  const { average,groups }=useMemo(()=>distribution(sites,!unit),[sites,unit]);
  const bucket=missing ? -1 : groups.findIndex(g=>String(g.low)===params.get("range"));
  const max=Math.max(1,...groups.map(g=>g.count));
  const addresses=byAddress(metric);
  const filtered=useMemo(()=>{
    const term=query.trim().toLowerCase(), range=groups[bucket];
    const matched=rows.filter(r=>{
      if (!r.name.toLowerCase().includes(term)) return false;
      if (r.value===null) return missing;
      return !range || (r.value>=range.low && r.value<range.high);
    });
    return (group && !missing ? uniqueSites(matched,metric) : matched).sort((a,b)=>{
      if (order==="street") return a.name.localeCompare(b.name,"en-AU",{numeric:true});
      if (a.value===null || b.value===null) return Number(a.value===null)-Number(b.value===null);
      return (order==="highest" ? b.value-a.value : a.value-b.value) || a.id-b.id;
    });
  },[query,rows,bucket,groups,missing,order,group,metric]);
  const current=Math.floor(Number(params.get("page")));
  const page=current>0 && current<=Math.ceil(filtered.length/pageSize) ? current-1 : 0;
  const selected=filtered.find(r=>r.id===highlight) ?? filtered.find(r=>r.id===pin) ?? filtered[page*pageSize];
  useEffect(()=>onSelection(selected),[selected,onSelection]);
  const prefix = addresses ? "addresses" : "sites";
  const choose=(r:AreaRow)=>{
    setHighlight(undefined);
    filter({pin:String(r.id),page:String(1+Math.floor(filtered.findIndex(a=>a.id===r.id)/pageSize))});
  };
  const csvRows=()=>download(csv([["Address UUID","Address","Latitude","Longitude",name+(unit ? " ("+unit+")" : ""),"Definition","Attribution"],
    ...filtered.map(r=>[r.uuid,r.name,r.lat,r.lon,r.value,note,credit])]),"addr-"+suburb.toLowerCase()+"-"+metric+".csv","text/csv;charset=utf-8");
  return <>
    <div className="ex-board ex-comparison" data-metric={metric}>
      <section className="ex-insights">
        <div className="ex-kicker">{format(sites.length)} {prefix} with data</div>
        <h2>{average==null ? "No measurements" : <>{format(average,unit)} <span>median</span></>}</h2>
        {groups.length>0 ? <div className="ex-hist" role="group" aria-label="Filter by measurement">
          {groups.map(({low,high,count},i)=><button type="button" key={low} aria-pressed={bucket===i} onClick={()=>{
            setHighlight(undefined);filter({range:i===bucket ? null : String(low),missing:null});
          }}>
            <span>{high===Infinity ? format(low,unit,2)+"+" : !unit ? high-low===1 ? format(low) : format(low)+"–"+format(high-1)
              : low===0 ? "Under "+format(high,unit,2) : format(low,"",2)+"–<"+format(high,unit,2)}</span>
            <span className="ex-track"><i style={{width:count/max*100+"%"}}/></span><b>{format(count)}</b>
          </button>)}
        </div> : <div className="ex-none">
          <p>None of the {format(rows.length)} addresses in this area have a recorded value for this measurement.</p>
          {otherArea && <Link className="ex-text" href={"/explore?view=area&suburb="+otherArea.suburb+"&metric="+metric}>
            View {format(otherArea.count)} {otherArea.count===1 ? "address" : "addresses"} {otherArea.suburb==="ALL" ? "across local suburbs" : "in Mooroolbark · Local"}
            <ArrowRight size={16} aria-hidden/>
          </Link>}
        </div>}
        <p className="ex-note">{note} {!addresses && "Shared sites count once in the chart."}</p>
        {bucket>=0 && <button type="button" className="ex-text" onClick={()=>filter({range:null})}>Clear range</button>}
      </section>
      <AreaMap rows={rows} matches={filtered} unit={unit} selected={selected} onSelect={choose}/>
    </div>
    <div className="ex-meta">
      {selected ? <Link href={comparisonLink(selected,metric)} className="ex-text">
        {addressParts(selected.name).street} · {format(selected.value,unit)} <ArrowUpRight size={15}/></Link> :
        <span>No feature selected</span>}
      <p>{format(rows.filter(r=>r.value!=null).length)} of {format(rows.length)} addresses have this measurement.</p>
    </div>
    <section className="ex-records" aria-label="Address matches">
      <div className="ex-section-head"><h2>Matches <span>{format(filtered.length)}</span></h2>
        <button type="button" className="ex-btn" disabled={!filtered.length} onClick={csvRows}><Download size={16}/>CSV</button>
      </div>
      <div className="ex-filters">
        <label className="ex-filter"><Search size={16}/><input type="search" aria-label="Filter addresses" placeholder="Filter by street or address" value={text}
          onChange={e=>{setHighlight(undefined);setText(e.target.value);}}/></label>
        <select value={order} aria-label="Sort addresses" onChange={e=>filter({sort:e.target.value})}>
          <option value="highest">Highest first</option><option value="lowest">Lowest first</option><option value="street">Address order</option>
        </select>
        {!addresses && <label><input type="checkbox" checked={group && !missing} disabled={missing}
          onChange={e=>filter({group:e.target.checked ? null : "0"})}/>Group shared sites</label>}
        <label><input type="checkbox" checked={missing} onChange={e=>filter({missing:e.target.checked ? "1" : null,range:null})}/>Include missing</label>
      </div>
      {filtered.slice(page*pageSize,(page+1)*pageSize).map(r=>
        <Link key={r.id} className="ex-result" data-active={selected?.id===r.id} href={comparisonLink(r,metric)}
          prefetch={false} onMouseEnter={()=>setHighlight(r.id)} onFocus={()=>setHighlight(r.id)} onMouseLeave={()=>setHighlight(undefined)} onBlur={()=>setHighlight(undefined)}>
          <span>{addressParts(r.name).street}</span><span>{addressParts(r.name).place}</span>
          <b>{r.value==null ? "Unknown" : format(r.value,unit)}</b><ArrowRight size={16} aria-hidden/>
        </Link>)}
      {!filtered.length && <p className="ex-note">No matches. Try another filter or include addresses without this measurement.</p>}
      {filtered.length>pageSize && <div className="ex-pager">
        <button type="button" disabled={!page} className="ex-btn" onClick={()=>filter({page:String(page)})}><ChevronLeft size={16}/>Previous</button>
        <span>{page+1} / {Math.ceil(filtered.length/pageSize)}</span>
        <button type="button" className="ex-btn" disabled={(page+1)*pageSize>=filtered.length} onClick={()=>filter({page:String(page+2)})}>Next<ChevronRight size={16}/></button>
      </div>}
    </section>
  </>;
}

export default function AreaView({ metric, suburb, onSelection }: {metric:Metric; suburb:string; onSelection:Selection}) {
  const [data,setData]=useState<Area>();
  const [failure,setFailure]=useState("");
  const [attempt,setAttempt]=useState(0);
  useEffect(()=>{
    const controller=new AbortController();
    void fetch("/api/explore/area?"+new URLSearchParams({ metric,suburb }), {signal:controller.signal,cache:"no-store"})
      .then(async response=>{
        const area=await response.json();
        if (!response.ok) throw Error(area.error);
        if (!controller.signal.aborted) setData(area);
      }).catch(error=>{if (!controller.signal.aborted) setFailure(error.message || "Comparison unavailable.");});
    return ()=>{controller.abort();onSelection(undefined);};
  },[metric,suburb,attempt,onSelection]);
  return <>
    <div className="ex-title"><div><h1>Compare properties</h1>
      <p>Filter the map by measurement, then open an address to see its sources.</p></div></div>
    <div className="ex-filters ex-selects">
      <label>Area <select value={suburb.toUpperCase()} onChange={e=>changeQuery({...reset,suburb:e.target.value,q:null})}>
        <option value="ALL">All local suburbs</option>
        <option value={DISTRICT}>Mooroolbark · Vicmap district</option>
        {(data?.suburbs ?? [{name:suburb,count:0}]).filter(s=>s.name!==DISTRICT && s.name!=="ALL").map(s=><option key={s.name} value={s.name}>
          {nice(s.name)}{s.name==="MOOROOLBARK" && " · Local"}
        </option>)}
      </select></label>
      <label>Measurement <select value={metric} onChange={e=>changeQuery({...reset,metric:e.target.value})}>
        {Object.entries(METRICS).map(([key,[label]])=><option key={key} value={key}>{label}</option>)}
      </select></label>
    </div>
    {data ? <Results data={data} onSelection={onSelection}/> : failure ? <section className="ex-message" role="alert">
      <p>{failure}</p><button type="button" className="ex-btn" onClick={()=>{setFailure("");setAttempt(n=>n+1);}}>Retry</button>
      <Link href="/explore?view=area&suburb=MOOROOLBARK">Mooroolbark</Link></section> :
      <div className="ex-busy" role="status">Loading the comparison…<section/></div>}
  </>;
}
