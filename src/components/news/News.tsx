"use client";

import Link from "next/link";
import { ArrowRight,ArrowUpRight,MapPin,Newspaper } from "lucide-react";
import { useRead } from "../community/client";
import { deadline } from "../community/Sources";
import BriefLink from "../brief/BriefLink";
import When from "../brief/When";
import PlaceSearch from "../public/PlaceSearch";
import { Failure,Loading,Pages,SearchBox,Shell,useQuery } from "../suburbs/Common";
import Masthead from "../suburbs/Masthead";
import { updatesUrl,type Place } from "@/lib/community/model";
import { count } from "@/lib/suburbs/format";
import { categories,creditLine,eventDay,levels,pageSize,stages,type Entry,type Publisher,type Scope,type Updates } from "@/lib/updates/model";
import styles from "../brief/brief.module.css";
import ui from "./news.module.css";

const calendar=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"Australia/Sydney"});
const day=(value:number|string)=>calendar.format(new Date(value));
const area=({level,label}:Scope)=>level==="country" ? "All of Australia" : level==="council" ? label+" council area" : label;

function Timing({item}:{item:Entry}) {
  const event=eventDay(item);
  if (item.closesOn) {
    const [verb]=deadline(item).split(" ");
    return <When day={item.closesOn} label={verb} act={verb==="Closes"}/>;
  }
  if (event) return <When day={event} label={item.updatedOn ? "Updated" : item.registeredOn && !item.publishedOn ? "Registered" : item.issuedOn && !item.publishedOn ? "Issued" : "Published"}/>;
  return item.reviewedOn ? <When day={item.reviewedOn} label="Reviewed"/> : <When day={item.firstSeen} label="First seen"/>;
}

function Story({item,from}:{item:Entry;from?:Publisher}) {
  return <article>
    <Timing item={item}/>
    <div>
      <div className={styles.meta}><span><MapPin size={15} aria-hidden/>{item.scopes.slice(0,2).map(area).join(", ")}{item.scopes.length>2 && " and "+(item.scopes.length-2)+" more"}</span>
        <span>{categories[item.category]}</span>{item.withdrawn && <span>Withdrawn</span>}</div>
      <h3><a href={item.url} target="_blank" rel="noreferrer">{item.title} <ArrowUpRight size={19} aria-label="Open original"/></a></h3>
      {item.summary && <p>{item.summary}</p>}
      {item.stage && <span className={styles.stage}>{stages[item.stage]}</span>}
      <div className={styles.source}><span>{item.publisher ?? from?.name}</span>{item.reference && <span>{item.reference}</span>}
        {item.effectiveOn && <span>Starts {day(item.effectiveOn)}</span>}{item.reviewedOn && <span>Reviewed by addr {day(item.reviewedOn)}</span>}</div>
      {from?.credit && <p className={ui.credit}>{creditLine(from.credit,eventDay(item)?.slice(0,4),from.success)}</p>}
    </div>
  </article>;
}

function Sources({sources}:{sources:Publisher[]}) {
  return <details className={styles.credits}><summary>Where this comes from · {count(sources.length,"source")}</summary>
    {sources.map(source=><div key={source.id}><a href={source.url} target="_blank" rel="noreferrer">{source.name} <ArrowUpRight size={14} aria-hidden/></a>
      <p>{source.credit && creditLine(source.credit,undefined,source.success)+" "}{source.success ? (source.manual ? "Chosen links, added " : "Last checked ")+day(source.success)+"." : "Not checked yet."}
        {source.failed && " The latest check didn’t work, so this may be behind."}</p></div>)}</details>;
}

/** News for one place, or for the whole country. Reading only: there is nothing to post or reply to. */
export default function News({place,scene,trail}:{place:Place;scene:string;trail:Place[]}) {
  const {params,change}=useQuery();
  const query=new URLSearchParams({place:place.key});
  for (const key of ["q","kind","scope","sort","offset"]) if (params.get(key)) query.set(key,params.get(key)!);
  const {data,error,pending,reload}=useRead<Updates>("/api/updates?"+query,true);
  const local=place.level!=="country",suburb=place.level==="suburb";
  const filter=(patch:Record<string,string|null>)=>change({offset:null,...patch});
  const filtered=["q","kind","scope"].some(key=>params.get(key));
  const from=(item:Entry)=>data?.sources.find(source=>source.id===item.source);
  return <Shell active="News" briefPlace={suburb ? place.key : undefined} search={false}><main className={"su-width "+styles.page}>
    <div className={styles.tools}><div className={styles.title}><Newspaper size={24} aria-hidden/>News</div><PlaceSearch destination="news"/></div>
    <Masthead id="news-title" scene={scene} sal={suburb ? place.key : undefined} title={local ? "News for "+place.label : "News across Australia"}
      text="Notices, rules and housing figures from the people who publish them. Every item links to the original."
      trail={local ? [["Australia","/news"],...trail.filter(p=>p.level==="state" && p.key!==place.key).map(p=>[p.label,updatesUrl(p.key)] as [string,string])] : []}>
      {suburb && <div className="su-actions"><BriefLink place={place.key}/></div>}
    </Masthead>
    <div className={"su-tools "+ui.tools}>
      <SearchBox label="Search news" placeholder="Search news" value={params.get("q")??""} onChange={q=>filter({q})}/>
      <label className="su-control"><span>Type</span><select value={params.get("kind")??""} onChange={e=>filter({kind:e.target.value})}>
        <option value="">All types</option>{Object.entries(categories).map(([key,name])=><option key={key} value={key}>{name}</option>)}</select></label>
      <label className="su-control"><span>Area</span><select value={params.get("scope")??""} onChange={e=>filter({scope:e.target.value})}>
        <option value="">Everything that covers it</option>
        {(["country","state","council","suburb"] as const).filter(level=>data?.counts[level]).map(level=><option key={level} value={level}>{levels[level]} ({data!.counts[level]})</option>)}</select></label>
      {local && <label className="su-control"><span>Order</span><select value={params.get("sort")??""} onChange={e=>filter({sort:e.target.value})}>
        <option value="">Closest first</option><option value="latest">Latest first</option></select></label>}
    </div>
    {pending && !data && <Loading text="Opening the news…"/>}
    {error && <Failure message={error} retry={reload}/>}
    {data && <section aria-label="News" className={styles.notices} aria-busy={pending}>
      <p className={styles.scope} role="status">{count(data.total,"item")}{filtered && <> · <button type="button" className="su-text" onClick={()=>filter({q:null,kind:null,scope:null})}>Clear filters</button></>}</p>
      {data.partial.length>0 && <p className={styles.scope}>{place.label} is in more than one council area: {data.partial.map(c=>c.label).join(" and ")}. Check which one covers your address.</p>}
      {data.results.map(item=><Story key={item.id} item={item} from={from(item)}/>)}
      {!data.results.length && <div className={styles.empty}><p>{filtered ? "Nothing matches. Try fewer filters." : data.sources.length ? "Nothing has been published for this area yet." : "News isn’t available right now. Try again later."}</p>
        {local && <Link className="su-text" href="/news" prefetch={false}>News across Australia <ArrowRight size={16}/></Link>}</div>}
      <Pages page={{offset:data.offset,limit:pageSize,total:data.total,nextOffset:data.offset+pageSize<data.total ? data.offset+pageSize : undefined}}
        go={next=>{change({offset:next||null},undefined,true);document.querySelector("#news-title")?.scrollIntoView();}}/>
      {data.sources.length>0 && <Sources sources={data.sources}/>}
    </section>}
  </main></Shell>;
}
