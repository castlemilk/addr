"use client";

import { useEffect, useId, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Building2, Crosshair, Landmark, LoaderCircle, MapPin, RefreshCw, Search, X } from "lucide-react";
import { geoClient } from "@/lib/connect-client";
import { briefUrl } from "@/lib/brief/model";
import { communityAreas, communityMatches } from "@/lib/community/search";
import { placeUrl, type PlaceChoice } from "@/lib/community/model";
import { locationPath } from "@/lib/suburbs/types";
import { addressPartsForLookup, combineMatches, coordinateQuery, numberedAddress, pinPosition, type Location, type Match } from "@/lib/address-matches";
import { count } from "@/lib/suburbs/format";
import { addressLabel } from "@/lib/location-lookup";
import { isDistrictAddress } from "@/lib/explorer/street";
import { historyLink } from "@/lib/history/links";
import type { AddressSelection } from "@/lib/geo-engine";
import PlaceThumbnail from "../community/PlaceThumbnail";
import styles from "./AddressSearch.module.css";

type Choice = Match & { place?: PlaceChoice };
export type PropertyMode = "map" | "report" | "history";
type SearchProps = {
  location?: Location | null;
  onSelect?: AddressSelection;
  destination?: "community" | "brief";
  propertyMode?: PropertyMode;
  compact?: boolean;
  initialQuery?: string;
  initialMatches?: Choice[];
};
type Results = { term:string; results:Choice[]; failed?:boolean; invalid?:boolean };

async function lookup(term:string, location:Location | null | undefined, signal:AbortSignal, destination:SearchProps["destination"],addressOnly:boolean):Promise<Results> {
  const areas=destination==="community" && communityAreas(term);
  if (areas) return {term,results:communityMatches(areas)};
  const point=!destination && coordinateQuery(term);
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
  const numbered=numberedAddress(term);
  const exact=await register;
  signal.throwIfAborted();
  if (destination) {
    const matches=communityMatches(exact ?? []);
    if (destination==="community") return {term,results:matches,failed:exact===null};
    const results=matches.filter(m=>m.place.level!=="country" && m.place.level!=="state");
    // A state lookup returns examples beneath it. Removing the state from
    // this picker must not make Enter silently choose the first example.
    if (results.length && (matches[0].stateArea || (term && communityAreas(term)))) results[0].ambiguous=true;
    return {term,results,failed:exact===null};
  }
  // External place suggestions have no register identity. In the report and
  // photo pickers, surface a register outage with a retry instead of a false miss.
  if (!term || addressOnly) return {term,results:exact ?? [],failed:exact===null};
  if (exact?.length && (numbered || exact[0].locality || exact[0].stateArea || exact[0].council) && !exact[0].suggestion) return {term,results:exact};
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

function resultUrl(result: Choice, brief:boolean, mode?:PropertyMode) {
  if (result.type==="address" && result.uuid) {
    if (mode==="report") return "/reports/"+encodeURIComponent(result.uuid);
    if (mode==="history") return historyLink(result);
  }
  if (result.place) return brief ? briefUrl(result.place.key) : placeUrl(result.place.key);
  if (result.council) return result.council;
  if (result.stateArea) return "/suburbs?"+new URLSearchParams({state:result.stateArea});
  if (result.locality) {
    const {street}=result.locality;
    return locationPath(result.locality)+(street ? "?"+new URLSearchParams({street})+"#properties" : "");
  }
  const params = new URLSearchParams({ lat:String(result.lat),lon:String(result.lon) });
  if (result.type==="address") {
    params.set("address",String(result.id));
    if (result.uuid) params.set("addressUuid",result.uuid);
    params.set("addressName",result.title);
  }
  return "/map?"+params;
}

function Suggestion({ result, distances }: { result:Choice; distances:boolean }) {
  if (result.place) return <>
    <span className={styles.plan} aria-hidden><PlaceThumbnail place={result.place}/></span>
    <span className={styles.identity}>
      <strong>{result.place.label}</strong>
      <small>{result.subtitle}</small>
    </span>
    <ArrowRight size={16} aria-hidden className={styles.arrow}/>
  </>;
  const { preview, title, distance_meters:distance } = result;
  const address=result.type==="address";
  const {street,locality}=addressPartsForLookup(title);
  const Icon = address ? MapPin : result.council ? Landmark : result.id===0 ? Crosshair : Building2;
  const detail:string[]=[];
  const position=preview?.pinCheck;
  const compare=position && (result.ambiguous || position.relation==="outside");
  if (address && result.ambiguous) detail.push((isDistrictAddress(result.uuid) ? "Vicmap " : "Local record ")+result.id);
  if (!compare && preview?.plotArea) detail.push(Math.round(preview.plotArea).toLocaleString("en-AU")+" m² site");
  if (result.sharedBoundary) detail.push("Shared lot outline");
  else if (!compare && preview?.stripWidth) detail.push(preview.stripWidth.toLocaleString("en-AU",{maximumFractionDigits:1})+" m strip");
  else if (!compare && preview?.trees) detail.push(preview.trees+(preview.trees===1 ? " crown" : " crowns"));
  if (!compare && preview?.grade!=null && !result.ambiguous && !result.sharedBoundary) detail.push(preview.grade.toFixed(1)+"% slope");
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
      {compare && <small className={styles.position} data-pin-position={position.relation}>{pinPosition(position)}</small>}
    </span>
    {distances && distance!=null && Number.isFinite(distance)
      ? <small className={styles.distance}>{distance>=1000 ? (distance/1000).toFixed(1)+" km" : Math.round(distance)+" m"}</small>
      : <ArrowRight size={16} aria-hidden className={styles.arrow}/>}
  </>;
}

export default function AddressSearch({ location, onSelect, destination, propertyMode, compact, initialQuery = "", initialMatches }: SearchProps) {
  const router = useRouter();
  const community=destination==="community",brief=destination==="brief";
  const input = useRef<HTMLInputElement>(null);
  const listId = useId();
  const [query,setQuery] = useState(initialQuery);
  const [open,setOpen] = useState(Boolean(initialQuery));
  const [active,setActive] = useState(-1);
  const [search,setSearch] = useState<Results | undefined>(()=>initialMatches?.length ? {term:initialQuery,results:initialMatches} : undefined);
  const [retry,setRetry] = useState(0);
  const waitingForEnter = useRef(false);
  const term=query.trim();
  const current=term===search?.term ? search : undefined;
  const addressOnly=propertyMode==="report" || propertyMode==="history";
  // Keep the typed text and the register results when switching destinations.
  // A place, coordinate, or geocoder-only hit cannot identify a property report.
  const choices=(items:Choice[])=>addressOnly ? items.filter(item=>item.type==="address" && item.uuid) : items;
  const results=choices(current?.results ?? []);
  const busy=open && !current;
  const expanded=open && (!!term || results.length>0 || !!current?.failed);
  const hero=!onSelect && !compact;
  const Option=onSelect ? "div" : "a";
  const needsChoice=!!results[0]?.ambiguous || !!results[0]?.suggestion;

  function dismiss() {
    waitingForEnter.current=false;
    setOpen(false);
    setActive(-1);
  }

  function choose(result: Choice) {
    dismiss();
    input.current?.blur();
    if (!onSelect || result.locality || result.stateArea || result.council) {
      setQuery(result.type==="address" ? addressLabel(result.title) : result.title);
      router.push(resultUrl(result,brief,propertyMode));
      return;
    }
    setQuery("");
    if (result.type==="address") onSelect(result.lat,result.lon,result.id,{name:result.title,uuid:result.uuid});
    else onSelect(result.lat,result.lon);
  }

  useEffect(()=>{
    if (!open || (initialMatches && current?.results===initialMatches)) return;
    const controller=new AbortController();
    const timer=window.setTimeout(async ()=>{
      try {
        const response=await lookup(term,location,controller.signal,destination,addressOnly);
        if (controller.signal.aborted) return;
        setSearch(response);
        const first=choices(response.results)[0];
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
  },[term,location,open,retry,destination,propertyMode]);

  useEffect(()=>{
    const target=community ? "#community" : "#search";
    if (initialQuery && (!window.location.hash || window.location.hash===target)) input.current?.focus();
  },[initialQuery,community]);
  useEffect(()=>{
    if (community && expanded && input.current===document.activeElement) {
      // The community field is often at the bottom edge of the first screen.
      input.current?.form?.scrollIntoView({block:"nearest"});
    }
  },[community,expanded]);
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
  const guidance=!term && addressOnly ? "Choose an example address"
    : !term && brief ? "Explore a local brief"
    : !term && community ? "Browse communities"
    : !term ? (location ? "Nearby addresses" : "Explore a property")
    : results[0]?.locality && results[0].ambiguous ? "Choose a locality by state or postcode."
    : results[0]?.ambiguous ? "Several records share this address. Choose a record."
    : results[0]?.suggestion ? "No exact match. Choose a similar result."
    : null;
  return <form role="search" aria-label={brief ? "Local brief search" : community ? "Community search" : "Property search"} method="get" action={brief ? "/brief" : community ? "/#community" : !onSelect ? "/" : undefined}
    className={`${styles.search} ${hero ? styles.hero : ""}`}
    onBlur={event=>{ if (!event.currentTarget.contains(event.relatedTarget)) dismiss(); }}
    onSubmit={event=>{
      event.preventDefault();
      const submitted=input.current?.value;
      input.current?.focus();
      if (submitted!=null && submitted.trim()!==term) {
        // Text entered while the client was loading can precede React state.
        edit(submitted);
        waitingForEnter.current=!!submitted.trim();
        return;
      }
      setOpen(true);
      if (active>=0 && results[active]) choose(results[active]);
      else if (current?.failed) { setRetry(value=>value+1);setSearch(undefined); }
      else if (!term) return;
      else if (results.length && !needsChoice) choose(results[0]);
      else if (!current) waitingForEnter.current=true;
    }}>
    {addressOnly && <input type="hidden" name="open" value={propertyMode}/>}
    <div className={styles.field}>
      <Search size={hero ? 21 : 18} aria-hidden/>
      <input ref={input} name={community ? "community" : !onSelect ? "q" : undefined} type="text" autoComplete="off" spellCheck={false} enterKeyHint="search" maxLength={128}
        role="combobox" aria-label={brief ? "Find a local brief" : community ? "Find a community" : addressOnly ? "Find a property by address" : "Search for an address, suburb, council or coordinates"} aria-autocomplete="list"
        aria-expanded={expanded} aria-controls={expanded ? listId : undefined}
        aria-activedescendant={expanded && active>=0 && results[active] ? listId+"-"+active : undefined}
        value={query} placeholder={brief ? "Address, suburb or postcode" : community ? "Suburb, postcode or street" : compact ? "Find another property" : addressOnly ? "Street address and suburb" : "Address, suburb or council"} onChange={event=>edit(event.target.value)}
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
      {query && <button className={styles.clear} type="button" aria-label={community ? "Clear community search" : "Clear search"}
        onClick={()=>{edit("");input.current?.focus();}}><X size={17}/></button>}
      {hero && <button type="submit" className={styles.submit} aria-label={brief ? "Open local brief" : community ? "Find community" : "Search properties"}>
        <span>{community ? "Find" : "Search"}</span><ArrowRight size={19}/></button>}
    </div>
    {expanded && <div className={styles.popup}>
      <div role="status" className={results.length ? (guidance ? styles.group : "sr-only") : styles.state}>
        {busy ? "Searching…" : current?.failed ? <span className={styles.failure}>
          Search is unavailable.
          <button type="submit" onMouseDown={e=>e.preventDefault()}><RefreshCw size={15} aria-hidden/>Retry</button>
        </span>
          : addressOnly && !results.length ? "No registered address found. Try a street number and suburb, or use the map for places."
          : current?.invalid ? "Enter valid latitude and longitude, in that order."
          : results.length ? guidance ?? count(results.length,"result")+". Use the arrow keys to choose."
          : brief ? "No matching places. Try another suburb or postcode."
          : community ? "No matching communities. Try another suburb, postcode or street."
          : "No matches. Try a street, suburb, council or latitude and longitude."}
      </div>
      <ul role="listbox" id={listId} aria-label={community ? "Matching communities" : "Matching addresses and places"} aria-busy={busy}>
        {results.map((result,index)=><li role="presentation" key={result.type+"-"+(result.uuid ?? result.id)+"-"+(result.locality?.street??"")}>
          <Option role="option" id={listId+"-"+index} aria-selected={active===index}
            href={onSelect ? undefined : resultUrl(result,brief,propertyMode)} tabIndex={onSelect ? undefined : -1}
            onMouseDown={event=>event.preventDefault()} onClick={event=>{
              if (!onSelect && (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey))return;
              event.preventDefault();
              choose(result);
            }}>
            <Suggestion result={result} distances={!!location}/>
          </Option>
        </li>)}
      </ul>
    </div>}
  </form>;
}
