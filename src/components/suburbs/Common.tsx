"use client";

import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, ArrowRight, Bookmark, Check, ChevronLeft, ChevronRight, House, MapPinned, MessagesSquare, Newspaper, Scan, Search, Tag, X } from "lucide-react";
import { briefUrl } from "@/lib/brief/model";
import { daylightFonts } from "@/lib/daylight-fonts";
import { useHomeCount } from "@/lib/homes/client";
import WeeklyAlert from "../brief/WeeklyAlert";
import { AddrMark } from "../shell/AddrMark";
import SiteFooter from "../shell/SiteFooter";
import { useEvidence } from "@/lib/sites/client";
import { amend, searchUrl, type Patch } from "@/lib/suburbs/links";
import { date, number } from "@/lib/suburbs/format";
import { locationPath, type Release,type Results,type Suburb } from "@/lib/suburbs/types";

export function useQuery() {
  const params=useSearchParams();
  // Re-read the latest URL in handlers. A late map movement must not roll back
  // a filter change or a new selection made while the view was animating.
  const change=useCallback((patch:Patch,hash?:string,push=false)=>{
    const url=new URL(window.location.href);
    amend(url.searchParams,patch);
    if (hash!=null) url.hash=hash;
    if (url.href===window.location.href) return;
    if (push) window.history.pushState(null,"",url);
    else window.history.replaceState(null,"",url);
  },[]);
  return {params,change};
}

export function Shell({children,active="Suburbs",tools,briefPlace}:{
  children:ReactNode;active?:string;tools?:ReactNode;briefPlace?:string;
}) {
  const brief=briefPlace ? briefUrl(briefPlace) : "/brief";
  const report=active==="Property",homes=useHomeCount();
  const links=[
    ["Suburbs","/suburbs",MapPinned],["Site explorer","/explore?view=sites",Scan],
    ["Property",report && briefPlace ? "#overview" : "/?open=report#search",House],
    ...(homes || active==="Homes" ? [["Homes","/homes",Tag] as const] : []),
    ["Local brief",brief,Newspaper],["Community","/community",MessagesSquare],
  ] as const;
  return <><div className={(active==="Community"?"su su-community ":report?"su su-property ":"su ")+daylightFonts}>
    <header className="su-head"><div className="su-width">
      <Link className="su-brand" href="/" aria-label="addr home"><AddrMark size={28}/>addr</Link>
      <nav aria-label="Property tools">
        {links.map(([text,url,Icon])=>
          <Link key={text} data-tool={text} aria-current={active===text ? "page" : undefined} href={url} prefetch={false}>
            {active!=="Community" && <Icon size={16} aria-hidden/>}{text}
          </Link>)}
      </nav>
      {report && tools}
      <Link className="su-saved" prefetch={false} href="/reports" aria-current={active==="Saved"?"page":undefined} aria-label="Saved places and searches"><Bookmark size={16}/><span>Saved</span></Link>
      {!report && tools}
    </div></header>
    {active!=="Weekly digest" && <WeeklyAlert/>}
    {children}
  </div><SiteFooter/></>;
}
import { Loading,Failure } from "./MapNotice";
export { Loading,Failure };

export function SearchBox({value,label,onChange,placeholder,delay=240}:{
  value:string;label:string;onChange:(v:string)=>void;placeholder:string;delay?:number;
}) {
  const [term,setTerm]=useState(value);
  const input=useRef<HTMLInputElement>(null);
  const timer=useRef<ReturnType<typeof setTimeout>|undefined>(undefined);
  const [last,setLast]=useState(value);
  if (value!==last) {setLast(value);setTerm(value);}
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  const submit=(v:string)=>{clearTimeout(timer.current);onChange(v.trim());};
  return <form className="su-search" role="search" aria-label={label} onSubmit={e=>{e.preventDefault();submit(term);}}>
    <Search size={17} aria-hidden/><input type="search" ref={input} aria-label={label} maxLength={128}
      value={term} placeholder={placeholder} autoComplete="off" onChange={e=>{
        const v=e.target.value;
        setTerm(v);
        clearTimeout(timer.current);
        timer.current=setTimeout(()=>submit(v),delay);
      }}/>
    {!!term && <button type="button" className="su-icon" aria-label={"Clear "+label.toLowerCase()} onClick={()=>{
      setTerm("");submit("");input.current?.focus();
    }}><X size={15}/></button>}
  </form>;
}

export function Pages({page,go}:{page:Results["page"];go:(offset:number)=>void}) {
  const {offset,limit,nextOffset,total}=page;
  if (offset===0 && !nextOffset) return null;
  return <div className="su-pages">
    <button aria-label="Previous page" className="su-icon" disabled={!offset} onClick={()=>go(Math.max(0,offset-limit))}><ChevronLeft size={18}/></button>
    <span>{offset<total ? number(offset+1)+"–"+number(Math.min(total,offset+limit))+" of "+number(total) : "End of results"}</span>
    <button aria-label="Next page" className="su-icon" disabled={nextOffset==null} onClick={()=>go(nextOffset??0)}><ChevronRight size={18}/></button>
  </div>;
}

export function Back({href,children}:{href:string;children:ReactNode}) {
  return <Link href={href} prefetch={false} className="su-back"><ArrowLeft size={15}/>{children}</Link>;
}
export function Facts({rows}:{rows:[string,ReactNode][]}) {
  return <dl className="su-facts">{rows.map(([text,v])=><div key={text}><dt>{text}</dt><dd>{v??"—"}</dd></div>)}</dl>;
}

export function Section({title,id,children,action}:{title:string;id?:string;children:ReactNode;action?:ReactNode}) {
  return <section className="su-section" id={id}><div className="su-section-title"><h2>{title}</h2>{action}</div>{children}</section>;
}

export function Sources({release}:{release:Release}) {
  return <details className="su-sources">
    <summary>Sources and coverage · snapshot {date(release.createdAt)}</summary>
    <p>{number(release.geographicLocalities)} geographic localities · {number(release.sourceEntries)} address records · {number(release.linkedPairs)} linked pairs.</p>
    <div className="su-table-wrap"><table><thead><tr><th>Source</th><th>Vintage</th><th>Records</th><th>Terms</th></tr></thead>
      <tbody>{release.sources.map(s=><tr key={s.id}>
        <td>{/^https?:\/\//.test(s.url) ? <a target="_blank" rel="noreferrer" href={s.url}>{s.attribution}</a> : s.attribution}</td>
        <td>{s.vintage||"Unrecorded"}</td><td>{number(s.count)}</td><td>{s.licence}</td></tr>)}</tbody>
    </table></div>
    <p>Snapshot SHA-256 <code>{release.version}</code></p>
  </details>;
}

export function PlacePicker({exclude,choose}:{exclude:string[];choose:(s:Suburb)=>void}) {
  const [term,setTerm]=useState("");
  const {data,pending,error,retry}=useEvidence<Results>(term ? searchUrl(new URLSearchParams({q:term,limit:"12"})) : undefined);
  const matches=data?.results.filter(s=>!exclude.includes(s.salCode));
  return <div className="su-picker">
    <SearchBox value={term} label="Find a suburb to compare" placeholder="Add a suburb or postcode" onChange={setTerm}/>
    {pending && <Loading text="Searching…"/>}
    {error && <Failure message={error} retry={retry}/>}
    {matches && (matches.length ? <div className="su-matches">
      {matches.map(s=><button key={s.salCode} onClick={()=>{choose(s);setTerm("");}}>
        {s.name} · {s.state} {s.postcodes[0]} <ArrowRight size={16}/></button>)}
    </div> : <p>No other localities match.</p>)}
  </div>;
}

export function PlaceRow({s,checked,toggle,disabled}:{s:Suburb;checked:boolean;toggle:()=>void;disabled:boolean}) {
  return <div className="su-near"><Link prefetch={false} href={locationPath(s)}>{s.name} <small>{s.state} {s.postcodes[0]}</small></Link>
    <button className="su-button su-small" disabled={disabled&&!checked} aria-pressed={checked} onClick={toggle}>{checked ? <><Check size={14}/>Added</> : "Compare"}</button></div>;
}
