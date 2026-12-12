"use client";

import { useEffect, useId, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Building2, Crosshair, LoaderCircle, MapPin, Search, X } from "lucide-react";
import { geoClient } from "@/lib/connect-client";
import { addressPartsForLookup, combineMatches, coordinateQuery, type Location, type Match } from "@/lib/address-matches";
import { addressLabel } from "@/lib/location-lookup";
import { isDistrictAddress } from "@/lib/explorer/street";
import type { AddressSelection } from "@/lib/geo-engine";
import styles from "./AddressSearch.module.css";

type SearchProps = {
  location?: Location | null;
  onSelect?: AddressSelection;
  dark?: boolean;
  initialQuery?: string;
};
type Results = { term:string; results:Match[]; failed?:boolean; invalid?:boolean };

async function lookup(term:string, location:Location | null | undefined, signal:AbortSignal):Promise<Results> {
  const point=coordinateQuery(term);
  if (point==="invalid") return {term,results:[],invalid:true};
  if (point) return {term,results:[{...point,id:0,type:"place",title:"Show this point on the map",subtitle:point.lat+", "+point.lon}]};
  const params = new URLSearchParams({q:term});
  if (location) {
    params.set("lat",String(location.lat));
    params.set("lon",String(location.lon));
  }
  if (!term) params.set("suggest","1");
  const register = fetch("/api/explore/search?"+params,{signal})
    .then(async response=>response.ok ? (await response.json()).results as Match[] : null).catch(()=>null);
  // An exact numbered entry uses the checked register immediately. Also search
  // the place index for names and for a possible typo when a number isn't found.
  const numbered=/^(?:(?:unit|suite|lot|apt)\s*)?\d/i.test(term);
  const exact=await register;
  signal.throwIfAborted();
  if (!term) return {term,results:exact ?? [],failed:exact===null};
  if (numbered && exact?.length) return {term,results:exact};
  try {
    const response = await geoClient.search({
      query:term, latitude:location?.lat, longitude:location?.lon, limit:15,
    }, { signal,timeoutMs:2200 });
    const other:Match[]=response.results.map(r=>({
      type:r.type==="address" ? "address" : "place",id:Number(r.id),title:r.title,subtitle:r.subtitle,
      lat:r.latitude,lon:r.longitude,category:r.category,distance_meters:r.distanceMeters,
    }));
    const results=combineMatches(term,exact ?? [],other);
    return {term,results,failed:!results.length && exact===null};
  } catch {
    signal.throwIfAborted();
    if (exact?.length) return {term,results:exact};
    const response=await fetch("/api/search?"+params,{signal});
    if (!response.ok) throw Error("Search unavailable");
    return {term,results:(await response.json()).results};
  }
}

function resultUrl(result: Match) {
  const params = new URLSearchParams({ lat:String(result.lat),lon:String(result.lon) });
  if (result.type==="address") {
    params.set("address",String(result.id));
    if (result.uuid) params.set("addressUuid",result.uuid);
    params.set("addressName",result.title);
  }
  return "/map?"+params;
}

function Suggestion({ result, distances }: { result:Match; distances:boolean }) {
  const { preview, title, distance_meters:distance } = result;
  const address=result.type==="address";
  const {street,locality}=addressPartsForLookup(title);
  const Icon = address ? MapPin : result.id===0 ? Crosshair : Building2;
  const detail:string[]=[];
  if (result.ambiguous) detail.push((isDistrictAddress(result.uuid) ? "Vicmap " : "Local record ")+result.id);
  if (preview?.plotArea) detail.push(Math.round(preview.plotArea).toLocaleString("en-AU")+" m² site");
  if (result.sharedBoundary) detail.push("Shared lot outline");
  else if (preview?.stripWidth) detail.push(preview.stripWidth.toLocaleString("en-AU",{maximumFractionDigits:1})+" m strip");
  else if (preview?.trees) detail.push(preview.trees+(preview.trees===1 ? " crown" : " crowns"));
  if (preview?.grade!=null && !result.ambiguous && !result.sharedBoundary) detail.push(preview.grade.toFixed(1)+"% slope");
  return <>
    <span className={styles.plan} aria-hidden>
      {preview?.parcel ? <svg viewBox="0 0 52 52" focusable="false" data-preview="parcel">
        <path d={preview.parcel} fillRule="evenodd" fill="var(--lot)" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round"/>
        {preview.buildings && <path d={preview.buildings} fill="currentColor" fillRule="evenodd" opacity=".92"/>}
      </svg> : <Icon size={19}/>}
    </span>
    <span className={styles.identity}>
      <strong>{address ? street : title}</strong>
      <small>{address ? locality || result.subtitle : result.subtitle}</small>
      {detail.length>0 && <small className={styles.facts}>{detail.join(" · ")}</small>}
    </span>
    {distances && distance!=null && Number.isFinite(distance)
      ? <small className={styles.distance}>{distance>=1000 ? (distance/1000).toFixed(1)+" km" : Math.round(distance)+" m"}</small>
      : <ArrowRight size={16} aria-hidden className={styles.arrow}/>}
  </>;
}

export default function AddressSearch({ location, onSelect, dark, initialQuery = "" }: SearchProps) {
  const router = useRouter();
  const input = useRef<HTMLInputElement>(null);
  const listId = useId();
  const [query,setQuery] = useState(initialQuery);
  const [open,setOpen] = useState(Boolean(initialQuery));
  const [active,setActive] = useState(-1);
  const [search,setSearch] = useState<Results>();
  const [retry,setRetry] = useState(0);
  const waitingForEnter = useRef(false);
  const term=query.trim();
  const current=term===search?.term ? search : undefined;
  const results=current?.results ?? [];
  const busy=open && !current;
  const expanded=open && (!!term || results.length>0 || !!current?.failed);
  const hero=!onSelect;
  const needsChoice=!!results[0]?.ambiguous || !!results[0]?.suggestion;

  function dismiss() {
    waitingForEnter.current=false;
    setOpen(false);
    setActive(-1);
  }

  function choose(result: Match) {
    dismiss();
    input.current?.blur();
    if (!onSelect) {
      setQuery(result.type==="address" ? addressLabel(result.title) : result.title);
      router.push(resultUrl(result));
      return;
    }
    setQuery("");
    if (result.type==="address") onSelect(result.lat,result.lon,result.id,{name:result.title,uuid:result.uuid});
    else onSelect(result.lat,result.lon);
  }

  useEffect(()=>{
    if (!open) return;
    const controller=new AbortController();
    const timer=window.setTimeout(async ()=>{
      try {
        const response=await lookup(term,location,controller.signal);
        if (controller.signal.aborted) return;
        setSearch(response);
        const first=response.results[0];
        if (waitingForEnter.current && first && !first.ambiguous && !first.suggestion) choose(first);
      } catch {
        if (!controller.signal.aborted) setSearch({term,results:[],failed:true});
      } finally {
        if (!controller.signal.aborted) waitingForEnter.current=false;
      }
    },term ? 155 : 0);
    return ()=>{ clearTimeout(timer);controller.abort(); };
    // Selection belongs to the request that began for this text and location.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  },[term,location,open,retry]);

  useEffect(()=>{ if (initialQuery) input.current?.focus(); },[initialQuery]);
  useEffect(()=>{
    if (active>=0) document.getElementById(listId+"-"+active)?.scrollIntoView({block:"nearest"});
  },[active,listId]);

  function edit(value:string) {
    waitingForEnter.current=false;
    setQuery(value);
    if (value.trim()!==term) setSearch(undefined);
    setOpen(true);
    setActive(-1);
  }
  const guidance=!term ? (location ? "Nearby addresses" : "Explore a property")
    : results[0]?.ambiguous ? "Several records share this address. Choose a record."
    : results[0]?.suggestion ? "No exact match. Choose a similar result."
    : null;
  return <form role="search" aria-label="Property search"
    className={`${styles.search} ${hero ? styles.hero : ""} ${dark ? styles.dark : ""}`}
    onBlur={event=>{ if (!event.currentTarget.contains(event.relatedTarget)) dismiss(); }}
    onSubmit={event=>{
      event.preventDefault();
      input.current?.focus();
      setOpen(true);
      if (active>=0 && results[active]) choose(results[active]);
      else if (current?.failed) { setRetry(value=>value+1);setSearch(undefined); }
      else if (!term) return;
      else if (results.length && !needsChoice) choose(results[0]);
      else if (!current) waitingForEnter.current=true;
    }}>
    <div className={styles.field}>
      <Search size={hero ? 21 : 18} aria-hidden/>
      <input ref={input} type="text" autoComplete="off" spellCheck={false} enterKeyHint="search" maxLength={128}
        role="combobox" aria-label="Search for an address, place or coordinates" aria-autocomplete="list"
        aria-expanded={expanded} aria-controls={expanded ? listId : undefined}
        aria-activedescendant={expanded && active>=0 && results[active] ? listId+"-"+active : undefined}
        value={query} placeholder="Address, place or coordinates" onChange={event=>edit(event.target.value)}
        onFocus={()=>setOpen(true)} onClick={()=>setOpen(true)}
        onKeyDown={event=>{
          if (event.nativeEvent.isComposing) return;
          if (event.key==="Escape" && open) { event.preventDefault();event.stopPropagation();dismiss(); }
          if (event.key==="ArrowDown" || event.key==="ArrowUp") {
            event.preventDefault();
            setOpen(true);
            if (results.length) setActive(index=>event.key==="ArrowDown" ? (index+1)%results.length
              : index>0 ? index-1 : results.length-1);
          }
        }}/>
      {busy && <LoaderCircle size={17} className={styles.spinner} aria-hidden/>}
      {query && <button className={styles.clear} type="button" aria-label="Clear search"
        onClick={()=>{edit("");input.current?.focus();}}><X size={17}/></button>}
      {hero && <button type="submit" className={styles.submit} aria-label="Search properties">
        <span>Search</span><ArrowRight size={19}/></button>}
    </div>
    {expanded && <div className={styles.popup}>
      <div role="status" className={results.length ? (guidance ? styles.group : "sr-only") : styles.state}>
        {busy ? "Searching…" : current?.failed ? "Search is unavailable. Press Enter to retry."
          : current?.invalid ? "Enter valid latitude and longitude, in that order."
          : results.length ? guidance ?? results.length+" results. Use the arrow keys to choose."
          : "No matches. Try a street, suburb or latitude and longitude."}
      </div>
      <ul role="listbox" id={listId} aria-label="Matching addresses and places" aria-busy={busy}>
        {results.map((result,index)=><li role="option" key={result.type+"-"+(result.uuid ?? result.id)} id={listId+"-"+index}
          aria-selected={active===index} onMouseDown={event=>event.preventDefault()} onClick={()=>choose(result)}>
          <Suggestion result={result} distances={!!location}/>
        </li>)}
      </ul>
    </div>}
  </form>;
}
