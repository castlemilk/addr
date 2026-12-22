"use client";

import { useState } from "react";
import { ArrowUpRight, ChevronRight, Paperclip, X } from "lucide-react";
import { citation, type Citation } from "@/lib/community/model";
import { publisherDay, categories, pageSize, type Updates } from "@/lib/updates/model";
import { Failure, Loading, Pages, SearchBox } from "../suburbs/Common";
import { Modal, useRead } from "./client";

const formatter=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"Australia/Sydney"});
const date=(value:string|number)=>formatter.format(new Date(value));
function stamp(source:Citation) {
  if (source.updatedOn) return "Updated "+date(source.updatedOn);
  if (source.publishedOn) return date(source.publishedOn);
  if (source.registeredOn) return "Registered "+date(source.registeredOn);
  if (source.issuedOn) return "Issued "+date(source.issuedOn);
  if (source.reviewedOn) return "Reviewed by addr "+date(source.reviewedOn);
  return "First seen "+date(source.firstSeen);
}

export function deadline({url,closesOn}:Pick<Citation,"url"|"closesOn">) {
  if (!closesOn) return "";
  return (closesOn<publisherDay(url)?"Closed ":"Closes ")+date(closesOn);
}

export function SourceList({sources,remove,mode}:{
  sources:Citation[];remove?:(index:number)=>void;mode?:"posted"|"preview";
}) {
  if (!sources.length) return null;
  return <div className="co-references">
    {mode && <h3><Paperclip size={15}/>{sources.length===1?"Source":"Sources"}{mode==="posted" && " when posted"}</h3>}
    {sources.map((source,i)=>{
      const location=source.scopes.slice(0,2).map(area=>area.level==="council" ? area.label+" council area" : area.label).join(" · ");
      return <div className="co-reference" key={source.id}>
        <div>
          <span className="co-cite-meta">{source.publisher} · {stamp(source)}
            {source.observation?.measure==="weeklyRent" && " · "+(source.reference??"XLSX")}</span>
          <a href={source.url} target="_blank" rel="noreferrer">{source.title} <ArrowUpRight size={14} aria-label="Open original"/></a>
          {!remove && source.summary && (source.observation || mode) && <p>{source.summary}</p>}
          {!source.observation && <small>{location}{source.scopes.length>2?" +"+(source.scopes.length-2)+" more":""}
            {(remove || mode) && source.closesOn && " · "+deadline(source)}</small>}
          {source.withdrawn ? <strong>Withdrawn since this was posted</strong> :
            source.changedSincePost && <strong>The source has changed. Check the original for the latest version.</strong>}
        </div>
        {remove && <button type="button" className="su-icon" aria-label={"Remove source "+source.title}
          onClick={()=>remove(i)}><X size={15}/></button>}
      </div>;
    })}
    {mode && sources.some(s=>s.category==="consultation") &&
      <p>Replies here are public discussion. Use the original consultation to submit formal feedback.</p>}
  </div>;
}

export function PickSource({place,sources,select,close}:{
  place:string;sources:Citation[];select:(source:Citation)=>void;close:()=>void;
}) {
  const [q,search]=useState("");
  const [kind,choose]=useState("");
  const [offset,go]=useState(0);
  const query=new URLSearchParams({place,q,offset:String(offset)});
  if (kind) query.set("kind",kind);
  const {data,error,reload}=useRead<Updates>("/api/updates?"+query);
  const choices=data?.results.filter(item=>!item.withdrawn && !sources.some(s=>s.url===item.url));
  return <Modal title="Attach an update" close={close}>
    <div className="co-source-search">
      <SearchBox label="Search sources" placeholder="Search updates for this place" value={q} onChange={v=>{search(v);go(0);}}/>
      <select aria-label="Source category" className="su-input" value={kind} onChange={e=>{choose(e.target.value);go(0);}}>
        <option value="">All types</option>
        {Object.entries(categories).map(([value,label])=><option value={value} key={value}>{label}</option>)}
      </select>
    </div>
    {error ? <Failure message={error} retry={reload}/> : !data ? <Loading text="Loading sources…"/> :
      <>
        <div className="co-places co-source-options" key={query.toString()}>
          {!choices?.length && <p>No available updates on this page.</p>}
          {choices?.map(item=>{
            const source=citation(item,data.sources.find(s=>s.id===item.source)?.name);
            return <button type="button" key={source.id} onClick={()=>select(source)}>
              <span><small>{source.publisher} · {stamp(source)}</small>{source.title}</span><ChevronRight size={15}/>
            </button>;
          })}
        </div>
        <Pages page={{offset,limit:pageSize,total:data.total,nextOffset:offset+pageSize<data.total ? offset+pageSize : undefined}} go={go}/>
      </>}
  </Modal>;
}
