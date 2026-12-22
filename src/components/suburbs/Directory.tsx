"use client";

import { useRef,useState } from "react";
import Link from "next/link";
import Discuss from "../community/Discuss";
import { ArrowRight, Check, ChevronRight, MapPinned, Plus, SlidersHorizontal, X } from "lucide-react";
import { useEvidence } from "@/lib/sites/client";
import { context,count,metric,number,period } from "@/lib/suburbs/format";
import { amend,overviewKeys,searchKeys,searchUrl,suburbPath,subset,type Patch } from "@/lib/suburbs/links";
import { field,measures,states,type MapRow,type Measure,type Release,type Results,type Suburb } from "@/lib/suburbs/types";
import Atlas from "./Atlas";
import { Failure,Loading,Pages,SearchBox,Shell,Sources,useQuery } from "./Common";
import Compare,{codesFrom,toggleCode} from "./Comparison";
import { SaveButton } from "./Saved";
import type { View } from "./MapFrame";

function Filters({apply,measure}:{apply:(p:Patch)=>void;measure:Measure}) {
  const {params}=useQuery();
  return <form className="su-filters" onSubmit={e=>{
    e.preventDefault();
    const values=new FormData(e.currentTarget);
    apply(Object.fromEntries(["min","max","postcode","coverage","sort"].map(k=>[k,String(values.get(k)??"")])));
  }}>
    <label>Minimum<input name="min" type="number" step="any" placeholder="Any" defaultValue={params.get("min")??""}/></label>
    <label>Maximum<input name="max" type="number" step="any" placeholder="Any" defaultValue={params.get("max")??""}/></label>
    <label>Postcode<input name="postcode" inputMode="numeric" placeholder="Any" pattern="[0-9]{4}" maxLength={4} defaultValue={params.get("postcode")??""}/></label>
    <label>Coverage<select name="coverage" defaultValue={params.get("coverage")??""}>
      <option value="">All localities</option><option value="installed">With addresses</option><option value="profile">Profiles only</option>
      <option value="measured">Known {measures[measure].toLowerCase()}</option><option value="missing">Unknown {measures[measure].toLowerCase()}</option>
    </select></label>
    <label>Order<select name="sort" defaultValue={params.get("sort")??""}>
      <option value="">Highest first</option><option value="ascending">Lowest first</option><option value="name">Name A–Z</option>
    </select></label>
    <button className="su-button su-primary">Apply</button>
    <button type="button" className="su-text" onClick={()=>apply({min:null,max:null,coverage:null,postcode:null,sort:null,bbox:null})}>Clear</button>
  </form>;
}

function Row({s,measure,selected,link,toggle,disabled,show}:{s:Suburb;measure:Measure;selected:boolean;link:string;
  toggle:()=>void;disabled:boolean;show:(s?:string)=>void}) {
  return <li className="su-row" onMouseEnter={()=>show(s.salCode)} onMouseLeave={()=>show()} onFocus={()=>show(s.salCode)} onBlur={()=>show()}>
    <button className="su-select" title="Add to comparison" aria-label={"Compare "+s.name+" "+s.state} aria-pressed={selected}
      onClick={toggle} disabled={disabled&&!selected}>{selected ? <Check size={15}/> : <Plus size={15}/>}</button>
    <Link prefetch={false} href={link}><span className="su-name">{s.name}<small>{s.state} {s.postcodes[0]}{s.addresses>0 && <b> · {count(s.addresses,"address","addresses")}</b>}</small></span>
      <span className="su-value">{metric(measure,s[field[measure]])}
        {s.price!=null && ["price","growth"].includes(measure) && <small>{period(s)}</small>}</span><ChevronRight size={16}/></Link>
  </li>;
}

export default function Directory({release}:{release:Release}) {
  const {params,change}=useQuery();
  const view=useRef<View|null>(null);
  const list=useRef<HTMLUListElement>(null);
  const [hover,highlight]=useState<string>();
  const state=params.get("state")?.toUpperCase()??"";
  const raw=params.get("measure")??"population";
  const measure=Object.hasOwn(measures,raw) ? raw as Measure : "population";
  const active=["min","max","coverage","postcode","sort"].filter(k=>params.has(k)).length;
  const [filters,setFilters]=useState(!!active);
  const [compare,setCompare]=useState(false);
  const codes=codesFrom(params.get("compare"));
  const setCodes=(next:string[])=>change({compare:next.join(",")});
  const selection=amend(subset(params,searchKeys),{version:release.version,measure,state});
  const data=useEvidence<Results>(searchUrl(amend(new URLSearchParams(selection),{offset:params.get("offset"),limit:25})));
  const from=subset(params,overviewKeys).toString();
  const pick=params.get("pick");
  const selected=useEvidence<Results>(pick ? searchUrl(new URLSearchParams({q:pick,version:release.version,limit:"1"})) : undefined);
  const chosen=selected.data?.results[0];
  const link=(s:Suburb)=>suburbPath(s,from,codes.join(","));
  const move=(patch:Patch)=>{
    change({offset:null,pick:null,...patch});
    list.current?.scrollTo(0,0);
  };
  const choose=(v:MapRow)=>change({pick:v[0]});
  const matches=data.data;
  const saved=amend(subset(params,overviewKeys),{offset:null,pick:null,compare:null});
  const savedName=[params.get("q"),state||"Australia",measures[measure],params.get("min")&&"from "+params.get("min"),
    params.get("max")&&"to "+params.get("max"),params.get("coverage"),params.get("postcode")].filter(Boolean).join(" · ");
  return <Shell><main className="su-width su-home">
    <div className="su-title">
      <div><h1>Explore suburbs</h1>
        <p>Compare {number(release.geographicLocalities)} localities across Australia. Browse properties in {number(release.coverage.installed)} of them.</p></div>
      <div className="su-actions">
        <Discuss includeUpdates place={state||"AU"} label={"Discuss "+(state||"Australia")}/>
        <SaveButton item={{id:"search:"+saved,kind:"search",label:savedName,query:saved.toString()}}/>
        <button className="su-button su-primary" aria-expanded={compare} onClick={()=>setCompare(!compare)}>
          {compare ? "Close comparison" : "Compare"+(codes.length ? " ("+codes.length+")" : "")}</button>
      </div>
    </div>
    {compare && <Compare version={release.version} codes={codes} change={setCodes} from={from}/>}
    <div className="su-tools">
      <SearchBox label="Search suburbs" value={params.get("q")??""} placeholder="Suburb, postcode or SAL code"
        onChange={q=>move({q,bbox:null})}/>
      <label className="su-control"><span>State</span>
        <select aria-label="State" value={state} onChange={e=>move({state:e.target.value,map:null,bbox:null})}>
          <option value="">Australia</option>{states.map(s=><option key={s}>{s}</option>)}</select></label>
      <label className="su-control"><span>Colour by</span>
        <select aria-label="Colour by" value={measure} onChange={e=>move({measure:e.target.value,min:null,max:null})}>
          {Object.entries(measures).map(([value,text])=><option key={value} value={value}>{text}</option>)}</select></label>
      <button className="su-button" aria-expanded={filters} onClick={()=>setFilters(!filters)}><SlidersHorizontal size={15}/>Filters{active?" · "+active:""}</button>
    </div>
    {filters && <Filters apply={move} measure={measure} key={["min","max","postcode","coverage","sort",measure].map(k=>params.get(k)).join("/")}/>}
    <div className="su-discovery">
      <div className="su-list">
        <div className="su-list-head"><strong aria-live="polite">{matches ? count(matches.page.total,"locality","localities") : "Localities"}</strong><span>{measures[measure]}</span></div>
        {data.pending && <Loading text="Finding suburbs…"/>}
        {data.error && <Failure message={data.error} retry={data.retry}/>}
        {matches && !matches.results.length && <div className="su-blank"><h3>No matching localities</h3>
          <p>Try a different name, a wider area or fewer filters.</p><Link className="su-button" href="/suburbs">Reset search</Link></div>}
        <ul ref={list}>{matches?.results.map(s=><Row key={s.salCode} s={s} link={link(s)} measure={measure}
          selected={codes.includes(s.salCode)} toggle={()=>setCodes(toggleCode(codes,s.salCode))}
          show={highlight} disabled={codes.length===6}/>)}</ul>
        {matches && <Pages page={matches.page} go={offset=>{change({offset});list.current?.scrollTo(0,0);}}/>}
      </div>
      <div className="su-atlas">
        <Atlas state={state} measure={measure} view={params.get("map")} selection={selection.toString()} version={release.version}
          highlight={hover||pick||undefined} onPick={choose} onChange={(v,initial)=>{view.current=v;if (!initial) change({map:v.map});}}/>
        <button className="su-area" onClick={()=>move({bbox:params.has("bbox") ? null : view.current?.bounds})}>
          {params.has("bbox") ? <><X size={14}/>Clear map area</> : <><MapPinned size={15}/>Search this area</>}
        </button>
        {selected.pending && <div className="su-progress"><Loading text="Opening locality…"/></div>}
        {selected.error && <div className="su-progress"><Failure message={selected.error} retry={selected.retry}/></div>}
        {chosen && <div className="su-chosen"><button className="su-icon" aria-label="Close selection" onClick={()=>change({pick:null})}><X size={16}/></button>
          <h3>{chosen.name}</h3><p>{chosen.state} {chosen.postcodes[0]} · {metric(measure,chosen[field[measure]])} {measures[measure].toLowerCase()}</p>
          <Link href={link(chosen)} className="su-text">Open suburb <ArrowRight size={15}/></Link>
        </div>}
      </div>
    </div>
    <div className="su-summary"><p>{context[measure]}{matches && " · "+number(matches.measured)+" with data"}</p>
      <p>Postcodes approximate ABS Postal Areas. Address coverage is partial.</p></div>
    <Sources release={release}/>
  </main></Shell>;
}
