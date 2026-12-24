"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { ArrowRight, Bookmark, BookmarkCheck, CalendarDays, CheckCheck, ChevronDown, Clock3, Newspaper, RefreshCw } from "lucide-react";
import { weeklyUrl } from "@/lib/brief/week";
import { briefUrl, changes, versions, type Brief } from "@/lib/brief/model";
import { originalLandscape } from "@/lib/community/landscapes";
import { current, placeLabel } from "@/lib/community/model";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { count } from "@/lib/suburbs/format";
import { useRead } from "../community/client";
import { publicSite } from "@/lib/public/mode";
import { AddressSearch } from "@/components/public/held";
import { Failure, Loading, Shell } from "../suburbs/Common";
import Masthead from "../suburbs/Masthead";
import { isPlace, useShortlist, type SavedItem } from "../suburbs/Saved";
import { date, Highlights } from "./Highlights";
import { recordVisit } from "./Pilot";
import styles from "./brief.module.css";

type List=ReturnType<typeof useShortlist>;

function Edition({data,list,example,reload,pending}:{
  data:Brief;list:List;example:boolean;reload:()=>void;pending:boolean;
}) {
  const {location,highlights,conversations}=data;
  const {trail}=location;
  const place=current(trail),suburb=trail[2];
  const kind=place.level==="street" || place.level==="suburb" ? place.level : "address";
  const item:SavedItem={kind,id:place.key,label:placeLabel(trail)};
  const saved=list.items.find(v=>v.id===item.id);
  const available=!!highlights && !!conversations && !pending;
  const items=versions(data,saved?.review);
  const labels=changes(saved?.review,items);
  const n=Object.keys(labels).length;
  const baseline=available ? saved?.review?.at : undefined;
  useEffect(()=>recordVisit(baseline,n ? "changed" : "returned"),[baseline,n]);
  const removed=saved?.review ? Object.keys(saved.review.versions).filter(k=>!Object.hasOwn(items,k)).length : 0;
  const records=highlights ? [...highlights.news,...highlights.housing] : [];
  const lastImport=Math.max(0,...records.map(r=>r.checked??0));
  const scope=kind==="address" ? "property" : kind;
  return <>
    <Masthead id="brief-title" scene={location.landscape} sal={suburb.key}
      title={"What’s changing "+(kind==="address" ? "at " : kind==="street" ? "on " : "in ")+place.label}
      text={"Local notices"+(publicSite ? " and housing figures" : ", housing figures and what neighbours are asking")+", each with its source and date."}
      path={<div className={styles.locality}>
        {example && !saved && <span>Example</span>}
        {place.level!=="suburb" && <Link href={briefUrl(suburb.key)} prefetch={false}>{suburb.label}, </Link>}
        {trail[1].key}
      </div>}>
      <div className={styles.actions}>
        <button type="button" className="su-button su-primary" aria-pressed={!!saved}
          title={saved ? "Remove from Saved" : "Save in this browser"} disabled={pending}
          onClick={()=>list.toggle(item,available ? items : undefined)}>
          {saved ? <BookmarkCheck size={17}/> : <Bookmark size={17}/>}{saved ? "Saved" : "Save "+scope}
        </button>
        <Link href={location.evidence} prefetch={false}>{location.description} <ArrowRight size={15}/></Link>
      </div>
    </Masthead>
    <div className={styles.review}>
      <div role="status">
        {!saved ? "Save in this browser to see what changes next time." :
          !available ? "Saved in this browser. Reload the full brief to check for changes." :
          !saved.review ? "Mark this brief as reviewed to spot changes next time." :
          <><strong>{n ? count(n,"new or updated item") : removed ? "Highlights changed" : "No changes in these highlights"}</strong> since your review on {date(saved.review.at)}.
            {!!removed && " "+count(removed,"item")+" no longer featured."}</>}
      </div>
      {saved && available && (!saved.review || !!n || !!removed) && <button className="su-text" onClick={()=>list.review(item.id,items)}>
        <CheckCheck size={17}/>Mark reviewed
      </button>}
      {!!lastImport && <a className={styles.asOf+(records.some(r=>r.stale) ? " "+styles.late : "")} href="#brief-sources"
        onClick={()=>document.getElementById("brief-sources")?.setAttribute("open","")}>
        <Clock3 size={14} aria-hidden/>Last import {date(lastImport)}
      </a>}
      <button className={styles.refresh} disabled={pending} onClick={reload} title="Reload local brief" aria-label="Reload local brief">
        <RefreshCw size={16}/>
      </button>
    </div>
    {list.error && <p role="alert">{list.error}</p>}
    {!highlights && <Failure message="Local notices and housing figures are unavailable. Try reloading the archive." retry={reload}/>}
    {!conversations && <Failure message="Couldn’t check local discussions. Your saved review hasn’t changed." retry={reload}/>}
    <Highlights brief={data} labels={available ? labels : {}} review={saved?.review}/>
  </>;
}

function Reader({list}:{list:List}) {
  const params=useSearchParams();
  const router=useRouter();
  const places=list.items.filter(isPlace);
  // Pin this tab's starting place. Removing a save or opening another tab
  // must not silently change the address someone is reading.
  const [initial]=useState(()=>places[0]?.id);
  const key=params.get("place")??initial??(publicSite ? originalLandscape : SAMPLE_ADDRESS.uuid);
  const example=!params.has("place") && !initial;
  const {data,pending,error,reload}=useRead<Brief>("/api/brief?"+new URLSearchParams({place:key}));
  return <>
    <div className={styles.tools}>
      <div className={styles.title}><Newspaper size={24} aria-hidden/>Local brief</div>
      <Link prefetch={false} href={weeklyUrl} className={styles.weekly}><CalendarDays size={16} aria-hidden/>Weekly digest</Link>
      {places.length>0 && <label className={styles.picker}>
        <Bookmark size={15} aria-hidden/><span>Saved</span> ({places.length})<ChevronDown size={15} aria-hidden/>
        <select aria-label="Open saved place" value={places.some(v=>v.id===key) ? key : ""}
          onChange={e=>router.push(briefUrl(e.currentTarget.value))}>
          <option value="" disabled>Choose a saved place</option>
          {places.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}
        </select>
      </label>}
      <AddressSearch key={key} destination="brief" initialQuery={params.get("q")??""}/>
    </div>
    {pending && !data && <div className={styles.pending}><Loading text="Opening local brief…"/></div>}
    {error && <Failure message={error} retry={reload}/>}
    {data && <Edition key={key} data={data} example={example} list={list} pending={pending} reload={reload}/>}
  </>;
}

export default function LocalBrief() {
  const list=useShortlist();
  const place=useSearchParams().get("place");
  return <Shell active="Local brief" briefPlace={place??undefined}><main className={"su-width "+styles.page}>
    {list.ready ? <Reader list={list}/> : <div className={styles.pending}><Loading text="Opening local brief…"/></div>}
  </main></Shell>;
}
