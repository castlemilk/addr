"use client";

import Link from "next/link";
import { useState } from "react";
import { ArrowUpRight, BookOpen, Building2, CalendarDays, Check, ChevronRight, CircleAlert, Construction,
  ChartNoAxesCombined, History as HistoryIcon, Landmark, Leaf, MapPin, MessageCircle, MessagesSquare, Newspaper, Radio,
  Scale, TrainFront, TrendingUp, X } from "lucide-react";
import { current, threadUrl, updatesUrl, type DiscussionLink, type UpdatePage } from "@/lib/community/model";
import { postFromUpdate } from "@/lib/community/dialogue";
import { categories, creditLine, levels, pageSize, stages,
  type Entry, type History, type Publisher, type Scope, type Update } from "@/lib/updates/model";
import { count, number } from "@/lib/suburbs/format";
import { Failure, Loading, Pages, SearchBox, useQuery } from "../suburbs/Common";
import { Modal, useRead, useSession } from "./client";
import { FeedTabs, YourTabs } from "./Places";
import { ThreadLink } from "./Messages";
import { deadline } from "./Sources";
import { DraftButton } from "./Voices";

const icons={news:Newspaper,data:ChartNoAxesCombined,legislation:Scale,planning:Building2,market:TrendingUp,works:Construction,
  council:Landmark,transport:TrainFront,environment:Leaf,consultation:MessagesSquare};
const dateFormat=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"Australia/Sydney"});
const date=(value:string|number)=>dateFormat.format(new Date(value));
const scopeName=(scope:Scope)=>scope.level==="country" ? "National" : scope.label;

function Attribution({source,entry}:{source:Publisher;entry:Entry}) {
  const year=(entry.publishedOn??entry.updatedOn??"").slice(0,4);
  return <div className="up-attribution">
    <a href={source.url} target="_blank" rel="noreferrer">{source.name}<ArrowUpRight size={14}/></a>
    {source.credit && <p>{creditLine(source.credit,year,source.success)}</p>}
    {source.success && <p>Last imported {date(source.success)}</p>}
  </div>;
}

function Status({source}:{source:Publisher}) {
  if (source.failed) return <span className="up-warning">Refresh failed{source.success ? " · Last success "+date(source.success) : ""}</span>;
  return <span className={source.stale?"up-warning":undefined}>
    {source.success ? (source.manual?"Selected links · ":"Checked ")+date(source.success) : "Awaiting first import"}
    {source.skipped>0 && " · "+source.skipped+" skipped"}
  </span>;
}

function Sources({sources,selected,choose,close}:{
  sources:Publisher[];selected:string;choose:(id:string)=>void;close:()=>void;
}) {
  const [term,search]=useState("");
  const shown=sources.filter(source=>source.name.toLowerCase().includes(term.toLowerCase()));
  return <Modal title="Update sources" close={close}>
    <p className="co-fine">Choose a source to filter these updates. Local coverage varies. Skipped entries had uncertain locations, dates or links.</p>
    {sources.length>10 && <SearchBox label="Find a publisher" value={term} onChange={search} placeholder="Find a publisher or feed"/>}
    <div className="up-sources">
      <button onClick={()=>choose("")} aria-pressed={!selected}>All sources{!selected && <Check size={16}/>}</button>
      {!shown.length && <p className="co-fine">No matching sources for this place.</p>}
      {shown.map(source=><div key={source.id}>
        <button onClick={()=>choose(source.id)} aria-pressed={selected===source.id}>
          <strong>{source.name}</strong>{selected===source.id && <Check size={16}/>}
          <Status source={source}/>
        </button>
        <a className="su-icon" href={source.url} aria-label={"Open "+source.name} target="_blank" rel="noreferrer"><ArrowUpRight size={17}/></a>
      </div>)}
    </div>
  </Modal>;
}

function Scopes({items,full=false}:{items:Scope[];full?:boolean}) {
  const visible=full ? items : items.slice(0,2);
  return <div className="up-scopes">
    {visible.map(place=>place.level==="council" ?
      <span key={place.key}><MapPin size={14} aria-hidden/>{place.label} council area</span> :
      <Link key={place.key} prefetch={false} href={updatesUrl(place.key)}><MapPin size={14} aria-hidden/>{scopeName(place)}</Link>)}
    {visible.length<items.length && <span>+{items.length-visible.length} more</span>}
  </div>;
}

function Dates({entry,full=false}:{entry:Update;full?:boolean}) {
  return <>
    {entry.stage && !(entry.stage==="registered" && entry.registeredOn) && <span>{stages[entry.stage]}</span>}
    {entry.effectiveOn && <span>Effective {date(entry.effectiveOn)}</span>}
    {entry.closesOn && <span>{deadline(entry)}</span>}
    {full && <>
      {entry.registeredOn && <span>Registered {date(entry.registeredOn)}</span>}
      {entry.issuedOn && <span>Issued {date(entry.issuedOn)}</span>}
      {entry.publishedOn && <span>Published {date(entry.publishedOn)}</span>}
      {entry.updatedOn && <span>Updated {date(entry.updatedOn)}</span>}
      {entry.reviewedOn && <span>Reviewed by addr {date(entry.reviewedOn)}</span>}
    </>}
  </>;
}

function Revisions({entry}:{entry:Entry}) {
  const result=useRead<History>("/api/updates?history="+entry.id);
  if (result.error) return <Failure message={result.error} retry={result.reload}/>;
  if (!result.data) return <Loading text="Loading history…"/>;
  return <div className="up-history">
    <h3><HistoryIcon size={16}/>Earlier versions</h3>
    {result.data.filter(r=>r.revision<entry.revision).map(({update,revision,changed})=><div key={revision}>
      <p>Version {revision} · Saved {date(changed)}</p>
      <strong>{update.title}</strong>
      {update.summary && <p>{update.summary}</p>}
      <div className="up-meta"><Dates entry={update} full/></div>
      <Scopes items={update.scopes} full/>
    </div>)}
  </div>;
}

function Details({entry,source,close}:{entry:Entry;source?:Publisher;close:()=>void}) {
  return <Modal title="Update details" close={close}>
    <div className="up-detail">
      <h3>{entry.title}</h3>
      {entry.summary && <p>{entry.summary}</p>}
      <Scopes items={entry.scopes} full/>
      {entry.match==="headline" && <p>The headline names this suburb. Check the council article for the area affected.</p>}
      {entry.match==="project" && <p>The council tagged this project with one locality. Check the project page for the exact site.</p>}
      {entry.match==="permit" && <p>The location is the closest confirmed match in the property register. Use the council reference to check the exact site.</p>}
      {entry.publisher && <strong>{entry.publisher}</strong>}
      <div className="up-meta">
        {entry.reference && <strong>{entry.reference}</strong>}
        <Dates entry={entry} full/>
        {entry.withdrawn && entry.stage!=="withdrawn" && <span>Withdrawn in another feed</span>}
        <span>First seen {date(entry.firstSeen)}</span>
      </div>
      {entry.category==="legislation" && <p>Registration, publication and commencement can fall on different dates. Check the provisions in the original legislation.</p>}
      <a href={entry.url} className="su-button su-primary" target="_blank" rel="noreferrer">Open original<ArrowUpRight size={16}/></a>
      {source && <Attribution entry={entry} source={source}/>}
      {entry.revision>1 && <Revisions entry={entry}/>}
    </div>
  </Modal>;
}

function Item({entry,source,discuss,link,draftable}:{entry:Entry;source?:Publisher;discuss:boolean;link?:DiscussionLink;draftable:boolean}) {
  const {startPost}=useSession();
  const [open,show]=useState(false);
  const Icon=icons[entry.category];
  const stamp=entry.updatedOn ? "Updated "+date(entry.updatedOn) : entry.registeredOn ?
    "Registered "+date(entry.registeredOn) : entry.issuedOn ? "Issued "+date(entry.issuedOn) :
    entry.publishedOn ? date(entry.publishedOn) : "First seen "+date(entry.firstSeen);
  const publisher=entry.publisher??source?.name;
  const prompt=postFromUpdate(entry,publisher);
  return <article className="up-item" data-kind={entry.category}>
    <div className="up-icon" aria-hidden><Icon size={20} strokeWidth={1.9}/></div>
    <div className="up-copy">
      <div className="up-meta"><strong>{entry.category==="council"?"Council":categories[entry.category]}</strong>
        <span>{stamp}</span>{entry.match==="headline" && <span>Suburb mentioned</span>}<Dates entry={entry}/>
        {entry.withdrawn && entry.stage!=="withdrawn" && <span>Withdrawn in another feed</span>}</div>
      <h2><a href={entry.url} target="_blank" rel="noreferrer">{entry.title} <ArrowUpRight size={17} aria-label="Open original"/></a></h2>
      {entry.summary && <p className="up-summary">{entry.summary}</p>}
      <div className="up-origin">{publisher}{entry.reference && <span> · {entry.reference}</span>}</div>
      <div className="up-bottom">
        <Scopes items={entry.scopes}/>
        <div className="up-actions">
          <button className="co-action" onClick={()=>show(true)}>{entry.revision>1 ?
            <><HistoryIcon size={15}/>{entry.revision} versions</> : <><BookOpen size={15}/>Details</>}</button>
          {link ? <ThreadLink className="co-action" url={threadUrl(link.id)}><MessageCircle size={15}/>
            Join discussion · {count(link.replies,"reply","replies")}</ThreadLink> : discuss && !entry.withdrawn && <>
            <button className="co-action" onClick={()=>startPost(prompt)}><MessageCircle size={15}/>Discuss</button>
            {draftable && <DraftButton prompt={prompt}/>}
          </>}
        </div>
      </div>
    </div>
    {open && <Details entry={entry} source={source} close={()=>show(false)}/>}
  </article>;
}

export function UpdateSources({page}:{page:UpdatePage}) {
  const {params,change}=useQuery();
  const [showSources,open]=useState(false);
  if (!page.feed.sources.length) return null;
  return <>
    <button className="su-button" onClick={()=>open(true)}><Radio size={16}/>Sources</button>
    {showSources && <Sources sources={page.feed.sources} selected={params.get("source")??""} close={()=>open(false)}
      choose={id=>{change({source:id,offset:null});open(false);}}/>}
  </>;
}

export default function Updates({page}:{page:UpdatePage}) {
  const {params,change}=useQuery();
  const place=current(page.location.trail);
  const {results,partial,councils,counts,total,offset,sources}=page.feed;
  const following=params.get("following")==="1";
  const source=params.get("source")??"",q=params.get("q")??"";
  const scope=params.get("scope")??"all",kind=params.get("kind")??"";
  const local=following || place.level!=="country";
  const filtered=!!(q || scope!=="all" || kind || source || offset);
  const publisher=(id:string)=>sources.find(s=>s.id===id);
  const filter=(patch:Record<string,string|null>)=>change({offset:null,...patch});
  const reset=()=>filter({q:null,kind:null,scope:null,source:null,sort:null});
  const go=(next:number)=>{
    change({offset:next||null},undefined,true);
    document.querySelector(".co-feed-tabs")?.scrollIntoView({block:"start"});
  };
  const emptyFollowing=following && !page.following.length;
  const failed=sources.filter(s=>s.failed);
  const stale=sources.some(s=>s.stale);
  const available=sources.length>0;
  const here=following ? "Followed places only" : "This "+place.level+" only";
  return <section className="co-feed" aria-label="Updates">
    {following && <div className="co-title"><h1>Following</h1><UpdateSources page={page}/></div>}
    {following && page.me && <YourTabs view="following"/>}
    <FeedTabs following={following}/>
    {following && page.following.length>0 && <div className="co-interest">
      {page.following.map(p=><Link key={p.key} href={updatesUrl(p.key)} prefetch={false}>{p.label}<ChevronRight size={14}/></Link>)}
    </div>}
    <div className="co-stream up-stream">
      {(available || filtered) && <>
        <div className="up-filters">
          <SearchBox label="Search updates" value={q} placeholder="Search updates" onChange={value=>filter({q:value})}/>
          <select className="su-input" aria-label="Update type" value={kind} onChange={e=>filter({kind:e.target.value})}>
            <option value="">All types</option>
            {Object.entries(categories).map(([value,label])=><option key={value} value={value}>{label}</option>)}
          </select>
          <select className="su-input" aria-label="Location scope" value={scope} onChange={e=>filter({scope:e.target.value==="all"?null:e.target.value})}>
            <option value="all">All levels</option>
            {local && <>
              <option value="here">{here}</option>
              {(following || place.level!=="property") && <option value="within">Within this area</option>}
            </>}
            {Object.entries(levels).map(([value,label])=><option key={value} value={value}>{label} ({counts[value as keyof typeof levels]??0})</option>)}
            {councils.length>0 && <optgroup label="Council areas">
              {councils.map(c=><option key={c.key} value={c.key}>{c.label}</option>)}
            </optgroup>}
            {scope.startsWith("LGA:") && !councils.some(c=>c.key===scope) && <option value={scope}>{scope}</option>}
          </select>
        </div>
        <div className="up-count">
          <span aria-live="polite">{number(total)} {total===1?"update":"updates"}</span>
          {source && <button onClick={()=>filter({source:null})}>{publisher(source)?.name??"Source"}<X size={13}/></button>}
          {!!filtered && <button onClick={reset}>Clear filters</button>}
          {local && <select aria-label="Sort updates" value={params.get("sort")??"local"}
            onChange={e=>filter({sort:e.target.value==="local"?null:e.target.value})}>
            <option value="local">Closest first</option>
            <option value="latest">Latest first</option>
          </select>}
        </div>
      </>}
      {failed.length>0 && <div className="up-alert" role="status"><CircleAlert size={16}/>
        <span>{failed.length===1?"One source couldn’t refresh.":failed.length+" sources couldn’t refresh."} Saved updates are still shown.{" "}
          Check Sources for details.</span></div>}
      {stale && !failed.length && <div className="up-alert"><CircleAlert size={16}/>
        <span>Some feeds haven’t been checked in the past day. Check Sources for details.</span></div>}
      {partial.length>0 && !following && results.some(r=>r.scopes.some(s=>s.level==="council")) &&
        <div className="up-alert"><MapPin size={16}/>
          <span>{page.location.trail[2]?.label} overlaps {partial.map(c=>c.label).join(" and ")}. Check which council covers your address.</span></div>}
      {results.map(entry=><Item key={entry.id} entry={entry} source={publisher(entry.source)}
        link={page.links[entry.id]} discuss={!following} draftable={page.draftable.includes(entry.id)}/>)}
      {!results.length && <div className="co-empty">
        <CalendarDays size={30}/>
        <h2>{emptyFollowing?"No places followed":filtered?"No matching updates":available?"No updates here yet":"No sources connected yet"}</h2>
        {filtered ? <button className="su-button" onClick={reset}>Clear filters</button> :
          emptyFollowing ? <Link href={updatesUrl("AU")} className="su-button">Browse places</Link> :
          <p>News, public notices and legislation will appear here when sources have updates for this area.</p>}
      </div>}
      {<Pages page={{offset,limit:pageSize,total,nextOffset:offset+pageSize<total ? offset+pageSize : undefined}} go={go}/>}
    </div>
  </section>;
}
