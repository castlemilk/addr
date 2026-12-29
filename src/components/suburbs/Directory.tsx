"use client";

import { Fragment,useEffect,useRef,useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import { publicSite } from "@/lib/public/mode";
import { Discuss } from "@/components/public/held";
import { ArrowDown, ArrowRight, Check, ChevronRight, Landmark, MapPinned, Plus, SlidersHorizontal, X } from "lucide-react";
import { useEvidence } from "@/lib/evidence-client";
import { context,count,metric,number,period } from "@/lib/suburbs/format";
import { amend,nearUrl,overviewKeys,searchKeys,searchUrl,suburbPath,subset,type Patch } from "@/lib/suburbs/links";
import { field,measures,publicMeasures,stateNames,states,type MapRow,type Measure,type Near,type Release,type Results,type Suburb } from "@/lib/suburbs/types";
import { landscapeSrc } from "@/lib/community/landscapes";
import Atlas from "./Atlas";
import { Failure,Loading,Pages,SearchBox,Section,Shell,Sources,useQuery } from "./Common";
import Compare,{codesFrom,toggleCode} from "./Comparison";
import { Figure,Share } from "./Figures";
import Masthead from "./Masthead";
import Print from "./Print";
import { SaveButton } from "./Saved";
import shared from "./figures.module.css";
import ui from "./directory.module.css";
import type { View } from "./MapFrame";

const choices=(publicSite ? publicMeasures : Object.keys(measures)) as readonly Measure[];

const drawn=["min","max","postcode","coverage","sort"];
function Filters({apply,measure}:{apply:(p:Patch)=>void;measure:Measure}) {
  const {params}=useQuery();
  return <form className="su-filters" onSubmit={e=>{
    e.preventDefault();
    // The boxes are drawn again with what was applied, so the button keeps the focus.
    (e.nativeEvent as SubmitEvent).submitter?.focus();
    const values=new FormData(e.currentTarget);
    apply(Object.fromEntries(["min","max","postcode","coverage","sort"].map(k=>[k,String(values.get(k)??"")])));
  }}>
    <Fragment key={drawn.map(k=>params.get(k)).join("/")}><label>Minimum<input name="min" type="number" step="any" placeholder="Any" defaultValue={params.get("min")??""}/></label>
    <label>Maximum<input name="max" type="number" step="any" placeholder="Any" defaultValue={params.get("max")??""}/></label>
    <label>Postcode<input name="postcode" inputMode="numeric" placeholder="Any" pattern="[0-9]{4}" maxLength={4} defaultValue={params.get("postcode")??""}/></label>
    <label>Coverage<select name="coverage" defaultValue={params.get("coverage")??""}>
      <option value="">All localities</option>{!publicSite && <><option value="installed">With addresses</option><option value="profile">Profiles only</option></>}
      <option value="measured">Known {measures[measure].toLowerCase()}</option><option value="missing">Unknown {measures[measure].toLowerCase()}</option>
    </select></label>
    <label>Order<select name="sort" defaultValue={params.get("sort")??""}>
      <option value="">Highest first</option><option value="ascending">Lowest first</option><option value="name">Name A–Z</option>
    </select></label></Fragment>
    <button className="su-button su-primary">Apply</button>
    <button type="button" className="su-text" onClick={()=>apply({min:null,max:null,coverage:null,postcode:null,sort:null,bbox:null})}>Clear</button>
  </form>;
}

function Row({s,measure,most,selected,link,toggle,disabled,show}:{s:Suburb;measure:Measure;most:number;selected:boolean;link:string;
  toggle:()=>void;disabled:boolean;show:(s?:string)=>void}) {
  const value=s[field[measure]];
  return <li className={"su-row "+ui.row} onMouseEnter={()=>show(s.salCode)} onMouseLeave={()=>show()} onFocus={()=>show(s.salCode)} onBlur={()=>show()}>
    <button className="su-select" title="Add to comparison" aria-label={"Compare "+s.name+" "+s.state} aria-pressed={selected}
      onClick={toggle} disabled={disabled&&!selected}>{selected ? <Check size={15}/> : <Plus size={15}/>}</button>
    <Link prefetch={false} href={link}><Print s={s}/><span className="su-name">{s.name}<small>{s.state} {s.postcodes[0]}{s.addresses>0 && <b> · {count(s.addresses,"address","addresses")}</b>}</small></span>
      <span className="su-value">{metric(measure,value)}
        {value!=null && most>0 && <i aria-hidden data-below={value<0} style={{width:Math.max(3,Math.abs(value)/most*100)+"%"}}/>}
        {s.price!=null && ["price","growth"].includes(measure) && <small>{period(s)}</small>}</span><ChevronRight size={16}/></Link>
  </li>;
}

/** The first few answers right under the box, so a search doesn’t end with a scroll to the list. */
function Quick({matches,near,link}:{matches?:Results;near?:Near;link:(s:Suburb)=>string}) {
  const found=matches?.results.slice(0,5) ?? [],close=matches && !found.length ? near?.suburbs ?? [] : [],councils=near?.councils ?? [];
  if (!found.length && !close.length && !councils.length) return null;
  const row=(s:Suburb)=><li key={s.salCode}><Link prefetch={false} href={link(s)}><Print s={s}/><span><strong>{s.name}</strong><small>{[s.state,s.postcodes[0]].filter(Boolean).join(" ")}</small></span><ArrowRight size={16} aria-hidden/></Link></li>;
  // Keeps the box in use while a row is pressed, because the rows close once it isn’t.
  return <div className={ui.quick} onMouseDown={event=>event.preventDefault()}>
    {close.length>0 && <p>Nothing has that name. Did you mean:</p>}
    <ul aria-label="Quick matches">{[...found,...close].map(row)}{councils.map(c=><li key={c.path}><Link prefetch={false} href={c.path}>
      <Landmark size={22} aria-hidden/><span><strong>{c.name}</strong><small>Council, {c.state}</small></span><ArrowRight size={16} aria-hidden/></Link></li>)}</ul>
    {matches && matches.page.total>found.length && found.length>0 && <a href="#list">All {number(matches.page.total)} matches<ArrowDown size={16} aria-hidden/></a>}
  </div>;
}

/** Each state by its own print, with how many localities it has. */
function States({state,counts,choose}:{state:string;counts:Release["states"];choose:(state:string)=>void}) {
  return <div className={ui.states} role="group" aria-label="Choose a state">{["",...states].map(code=>{
    const total=code ? counts[code] : undefined;
    return <button key={code} type="button" aria-pressed={state===code} aria-label={code ? stateNames[code as keyof typeof stateNames] : "All of Australia"} onClick={()=>choose(code)}>
      <span><Image alt="" src={landscapeSrc(code||"AU")} fill sizes="160px"/></span><strong>{code||"All"}</strong>
      <small>{code ? (total==null ? "" : number(total)) : "Australia"}</small></button>;
  })}</div>;
}

export default function Directory({release}:{release:Release}) {
  const {params,change}=useQuery();
  const view=useRef<View|null>(null);
  const list=useRef<HTMLUListElement>(null);
  const [hover,highlight]=useState<string>();
  const state=states.find(s=>s===params.get("state")?.toUpperCase())??"";
  const raw=params.get("measure")??"population";
  const measure=choices.some(m=>m===raw) ? raw as Measure : "population";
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
  const matches=data.data,q=params.get("q") ?? "";
  const near=useEvidence<Near>(q.length>2 && !/\d/.test(q) ? nearUrl(q) : undefined).data;
  // Enter opens the suburb once its name leaves no doubt. Two suburbs with one name stay a choice.
  const router=useRouter(),entered=useRef("");
  const enter=(term:string,list?:Results)=>{
    entered.current=term;
    if (!term || !list || term!==q) return;
    entered.current="";
    const [first,second]=list.results,same=(s?:Suburb)=>s?.name.toLowerCase()===term.toLowerCase();
    if (first && (list.page.total===1 || (same(first) && !same(second)))) router.push(link(first));
    else if (!first && !near?.suburbs.length && near?.councils.length===1) router.push(near.councils[0].path);
  };
  const latest=useRef(enter);
  useEffect(()=>{latest.current=enter;});
  useEffect(()=>{if (entered.current) latest.current(entered.current,matches);},[matches,near]);
  const saved=amend(subset(params,overviewKeys),{offset:null,pick:null,compare:null});
  // Moving the map isn’t a new search, though a saved one opens where the map was.
  const savedId="search:"+amend(new URLSearchParams(saved),{map:null});
  const savedName=[params.get("q"),state||"Australia",measures[measure],params.get("min")&&"from "+params.get("min"),
    params.get("max")&&"to "+params.get("max"),params.get("coverage"),params.get("postcode")].filter(Boolean).join(" · ");
  const go=(code:string)=>move({state:code,map:null,bbox:null});
  const place=Object.hasOwn(stateNames,state) ? stateNames[state as keyof typeof stateNames] : undefined;
  const most=Math.max(0,...(matches?.results??[]).map(s=>Math.abs(s[field[measure]]??0)));
  const localities=place ? release.states[state] : release.geographicLocalities;
  return <Shell search={false}><main className={"su-width su-home "+ui.page}>
    <Masthead scene={place ? state : "AU"} title={place??"Every suburb in Australia"}
      text={<>{localities==null ? "Suburbs, towns and localities" : count(localities,"suburb, town and locality","suburbs, towns and localities")}, each with its own page.</>}
      trail={place ? [["Australia","/suburbs"]] : []}>
      <div className={ui.search}><SearchBox label="Search suburbs" value={params.get("q")??""} placeholder="Suburb, postcode or council"
        onChange={q=>move({q,bbox:null})} onEnter={term=>enter(term,matches)}/>
        {q && <Quick matches={matches} near={near} link={link}/>}
        {q && <a className={ui.found} href="#list">{data.error ? "Search isn’t working. See more" : !matches ? "Searching…" :
          matches.page.total ? count(matches.page.total,"match","matches")+". See the list" : "No matches. Change the search"}<ArrowDown size={16} aria-hidden/></a>}</div>
      <div className="su-actions">
        <button className="su-button su-primary" aria-expanded={compare} onClick={()=>setCompare(!compare)}>
          {compare ? "Close comparison" : "Compare"+(codes.length ? " ("+codes.length+")" : "")}</button>
        {!publicSite && <SaveButton item={{id:savedId,kind:"search",label:savedName,query:saved.toString()}}/>}
        <Discuss includeUpdates place={state||"AU"} label={"Discuss "+(state||"Australia")}/>
      </div>
    </Masthead>
    <States state={state} counts={release.states} choose={go}/>
    {codes.length>0 && !compare && <div className={ui.chosen} role="region" aria-label="Suburbs to compare">
      <span role="status">{count(codes.length,"suburb")} chosen{codes.length<2 && ". Add another"}</span>
      <button type="button" disabled={codes.length<2} onClick={()=>{setCompare(true);requestAnimationFrame(()=>document.getElementById("comparison")?.scrollIntoView({block:"start"}));}}>Compare</button>
      <button type="button" onClick={()=>setCodes([])}>Clear</button></div>}
    {compare && <div id="comparison"><Compare version={release.version} codes={codes} change={setCodes} from={from}/></div>}
    <div className={"su-tools "+ui.tools}>
      <label className="su-control"><span>State</span>
        <select aria-label="State" value={state} onChange={e=>go(e.target.value)}>
          <option value="">Australia</option>{states.map(s=><option key={s}>{s}</option>)}</select></label>
      <label className="su-control"><span>Colour by</span>
        <select aria-label="Colour by" value={measure} onChange={e=>move({measure:e.target.value,min:null,max:null})}>
          {choices.map(value=><option key={value} value={value}>{measures[value]}</option>)}</select></label>
      <button className="su-button" aria-expanded={filters} onClick={()=>setFilters(!filters)}><SlidersHorizontal size={15}/>Filters{active?" · "+active:""}</button>
    </div>
    {filters && <Filters apply={move} measure={measure}/>}
    <div className={"su-discovery "+ui.discovery}>
      <div className="su-list" id="list">
        <div className="su-list-head"><strong aria-live="polite">{matches ? count(matches.page.total,"locality","localities") : "Localities"}</strong><span>{measures[measure]}</span></div>
        {data.pending && <Loading text="Finding suburbs…"/>}
        {data.error && <Failure message={data.error} retry={data.retry}/>}
        {matches && !matches.results.length && <div className="su-blank"><h3>No matching localities</h3>
          {near?.suburbs.length || near?.councils.length ? <ul className={ui.meant}>
            {near.suburbs.map(s=><li key={s.salCode}>Did you mean <Link prefetch={false} href={link(s)}>{s.name}, {s.state}</Link>?</li>)}
            {near.councils.map(c=><li key={c.path}><Link prefetch={false} href={c.path}>{c.name}</Link> is a council in {c.state}.</li>)}</ul> :
            <p>Try a different name, a wider area or fewer filters.</p>}<Link className="su-button" href="/suburbs">Reset search</Link></div>}
        <ul ref={list}>{matches?.results.map(s=><Row key={s.salCode} s={s} link={link(s)} measure={measure} most={most}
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
          <Print s={chosen}/><h3>{chosen.name}</h3><p>{chosen.state} {chosen.postcodes[0]} · {metric(measure,chosen[field[measure]])} {measures[measure].toLowerCase()}</p>
          <Link href={link(chosen)} className="su-text">Open suburb <ArrowRight size={15}/></Link>
        </div>}
      </div>
    </div>
    <p className="su-meta">{context[measure]}. Postcodes approximate ABS Postal Areas.</p>
    <Section title="How much is known">
      <div className={shared.pair}>
        <div><h3>{measures[measure]}</h3>
          {matches && matches.page.total>0 && matches.measured>0 ? <Share label={"Localities with "+measures[measure].toLowerCase()} rest="have none yet"
            parts={[["of "+count(matches.page.total,"locality","localities")+(matches.page.total===1 ? " has" : " have")+" a figure",matches.measured/matches.page.total*100]]}/> :
            <p className="su-note">{data.pending ? "Counting…" : data.error ? "The count couldn’t be read." : matches?.page.total ? "No locality in this list has a figure." : "No localities to count."}</p>}
          {matches && <p className="su-meta">{number(matches.measured)} with data. A place without a figure stays grey on the map.</p>}</div>
        {!publicSite && <div className={ui.known}><Figure value={number(release.coverage.installed)} label="localities with addresses to browse" note={"Of "+number(release.geographicLocalities)+". Address coverage is partial."}/></div>}
      </div>
    </Section>
    <Sources release={release}/>
  </main></Shell>;
}
