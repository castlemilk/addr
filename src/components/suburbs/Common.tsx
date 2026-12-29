"use client";

import { Children, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, ArrowRight, Check, ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import { briefUrl } from "@/lib/brief/model";
import { daylightFonts } from "@/lib/daylight-fonts";
import WeeklyAlert from "../brief/WeeklyAlert";
import { publicSite } from "@/lib/public/mode";
import { SiteFooter } from "@/components/public/shell";
import SiteHeader,{ type Page } from "../shell/SiteHeader";
import { useEvidence } from "@/lib/evidence-client";
import { amend, nearUrl, searchUrl, type Patch } from "@/lib/suburbs/links";
import { date, number } from "@/lib/suburbs/format";
import { locationPath, type Near,type Release,type Results,type Suburb } from "@/lib/suburbs/types";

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
  const here=(active==="Weekly digest" && !publicSite ? "Local brief" : active) as Page;
  return <><div className={(active==="Community"?"su su-community ":active==="Property"?"su su-property ":"su ")+daylightFonts}>
    <SiteHeader active={here} tools={tools} brief={briefPlace ? briefUrl(briefPlace) : undefined}/>
    {active!=="Weekly digest" && <WeeklyAlert/>}
    {children}
  </div><SiteFooter/></>;
}
import { Loading,Failure } from "./MapNotice";
export { Loading,Failure };

export function SearchBox({value,label,onChange,placeholder,delay=240,onEnter}:{
  value:string;label:string;onChange:(v:string)=>void;placeholder:string;delay?:number;onEnter?:(v:string)=>void;
}) {
  const [term,setTerm]=useState(value);
  const input=useRef<HTMLInputElement>(null);
  const timer=useRef<ReturnType<typeof setTimeout>|undefined>(undefined);
  const [last,setLast]=useState(value);
  // The trimmed term comes back as the value. Keep the space someone has just typed between two words.
  if (value!==last) {setLast(value);if (value!==term.trim()) setTerm(value);}
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  const submit=(v:string)=>{clearTimeout(timer.current);onChange(v.trim());};
  return <form className="su-search" role="search" aria-label={label} onSubmit={e=>{e.preventDefault();submit(term);onEnter?.(term.trim());}}>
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

/** One part of a page. A tone fills the width of the page behind it. A split puts its first child under the heading and the next beside both. */
export function Section({title,id,children,action,tone,split}:{title:string;id?:string;children:ReactNode;action?:ReactNode;tone?:"tint"|"sky";split?:boolean}) {
  const heading=<div className="su-section-title"><h2>{title}</h2>{action}</div>;
  const [first,...rest]=split ? Children.toArray(children) : [];
  return <section className="su-section" id={id} data-tone={tone} data-split={split}>{split ? <><div>{heading}{first}</div>{rest}</> : <>{heading}{children}</>}</section>;
}

export function Sources({release}:{release:Release}) {
  return <details className="su-sources">
    <summary>Sources and coverage · snapshot {date(release.createdAt)}</summary>
    <p>{number(release.geographicLocalities)} geographic localities{!publicSite && " · "+number(release.sourceEntries)+" address records · "+number(release.linkedPairs)+" linked pairs"}.</p>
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
  const near=useEvidence<Near>(matches && !matches.length && !data?.results.length ? nearUrl(term) : undefined).data?.suburbs.filter(s=>!exclude.includes(s.salCode)) ?? [];
  return <div className="su-picker">
    <SearchBox value={term} label="Find a suburb to compare" placeholder="Add a suburb or postcode" onChange={setTerm}/>
    {pending && <Loading text="Searching…"/>}
    {error && <Failure message={error} retry={retry}/>}
    {matches && (matches.length || near.length ? <div className="su-matches">
      {!matches.length && <p>Did you mean:</p>}
      {(matches.length ? matches : near).map(s=><button key={s.salCode} onClick={()=>{choose(s);setTerm("");}}>
        {s.name} · {s.state} {s.postcodes[0]} <ArrowRight size={16}/></button>)}
    </div> : <p>No other localities match.</p>)}
  </div>;
}

export function PlaceRow({s,checked,toggle,disabled}:{s:Suburb;checked:boolean;toggle:()=>void;disabled:boolean}) {
  return <div className="su-near"><Link prefetch={false} href={locationPath(s)}>{s.name} <small>{s.state} {s.postcodes[0]}</small></Link>
    <button className="su-button su-small" disabled={disabled&&!checked} aria-pressed={checked} onClick={toggle}>{checked ? <><Check size={14}/>Added</> : "Compare"}</button></div>;
}
