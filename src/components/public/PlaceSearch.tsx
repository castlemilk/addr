"use client";

import { useEffect,useId,useRef,useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight,LoaderCircle,RefreshCw,Search,X } from "lucide-react";
import { updatesUrl } from "@/lib/community/model";
import { briefUrl } from "@/lib/brief/model";
import { nearUrl,searchUrl } from "@/lib/suburbs/links";
import { makeRoomBelow } from "@/lib/room-below";
import { count } from "@/lib/suburbs/format";
import { locationPath,type Near,type Results,type Suburb } from "@/lib/suburbs/types";
import Print from "../suburbs/Print";
import styles from "../property/AddressSearch.module.css";

type Destination="suburb"|"brief"|"news"|"community";
type Found={term:string;places:Suburb[];failed?:boolean;close?:boolean};
const go=(s:Suburb,to:Destination)=>to==="brief" ? briefUrl(s.salCode) : to==="news" ? updatesUrl(s.salCode) : locationPath(s);

/** Finds a suburb by name, state or postcode. The public site has no address list, so it never asks for a street or a number. */
export default function PlaceSearch({destination="suburb",initialQuery="",header}:{destination?:Destination;initialQuery?:string;/** In the menu of every page. */header?:boolean;propertyMode?:"report"}) {
  const router=useRouter(),id=useId(),input=useRef<HTMLInputElement>(null);
  const [query,setQuery]=useState(initialQuery),[open,setOpen]=useState(!!initialQuery),[active,setActive]=useState(-1);
  const [found,setFound]=useState<Found>(),[again,retry]=useState(0),enter=useRef(false);
  const term=query.trim(),current=found?.term===term ? found : undefined,places=current?.places ?? [];
  const expanded=open && !!term;
  // The same name can be in two states. Someone has to pick.
  const unsure=!!current?.close || (places.length>1 && places[0].name===places[1].name);

  function choose(s:Suburb) {
    enter.current=false;setOpen(false);setActive(-1);setQuery(s.name+", "+s.state);
    input.current?.blur();
    router.push(go(s,destination));
  }
  useEffect(()=>{
    if (!open || !term) return;
    const controller=new AbortController();
    const timer=setTimeout(async ()=>{
      const {signal}=controller;
      const next:Found=await fetch(searchUrl(new URLSearchParams({q:term,limit:"8"})),{signal}).then(async r=>r.status===400 ? {term,places:[]} :
        r.ok ? {term,places:(await r.json() as Results).results} : {term,places:[],failed:true}).catch(()=>({term,places:[],failed:true}));
      // Nothing has this name, so offer the ones spelt almost like it. Someone still has to choose.
      if (!next.failed && !next.places.length) {
        const near=await fetch(nearUrl(term),{signal}).then(async r=>r.ok ? (await r.json() as Near).suburbs : []).catch(()=>[]);
        if (near.length) {next.places=near;next.close=true;enter.current=false;}
      }
      if (signal.aborted) return;
      setFound(next);
      const [first,second]=next.places;
      if (enter.current && first && first.name!==second?.name) choose(first);
      enter.current=false;
    },150);
    return ()=>{clearTimeout(timer);controller.abort();};
    // A choice belongs to the text it was made from.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  },[term,open,again]);
  useEffect(()=>{ if (expanded && !header && input.current===document.activeElement) makeRoomBelow(input.current?.form); },[expanded,header]);
  useEffect(()=>{ if (active>=0) document.getElementById(id+"-"+active)?.scrollIntoView({block:"nearest"}); },[active,id]);

  const say=!current ? "Searching…" : !places.length ? "No suburb matches. Try another name or a postcode." :
    current.close ? "Nothing has that name. Did you mean:" : unsure ? "More than one place has this name. Choose by state or postcode." : count(places.length,"suburb")+" found. Use the arrow keys to choose.";
  return <form role="search" aria-label="Suburb search" method="get" action={destination==="brief" ? "/brief" : "/suburbs"} className={styles.search+" "+(header ? styles.inHeader : styles.hero)}
    onBlur={event=>{if (!event.currentTarget.contains(event.relatedTarget)) {setOpen(false);setActive(-1);}}}
    onSubmit={event=>{
      event.preventDefault();
      // Text typed while the page was loading is in the box before React knows it.
      const typed=input.current?.value ?? query;
      if (typed!==query) {setQuery(typed);setOpen(true);enter.current=!!typed.trim();return;}
      setOpen(true);
      if (active>=0 && places[active]) choose(places[active]);
      else if (current?.failed) {setFound(undefined);retry(n=>n+1);}
      else if (places.length && !unsure) choose(places[0]);
      else if (!current && term) enter.current=true;
    }}>
    <div className={styles.field}>
      <Search size={header ? 18 : 21} aria-hidden/>
      <input ref={input} name="q" type="text" autoComplete="off" spellCheck={false} enterKeyHint="search" maxLength={128} role="combobox" aria-autocomplete="list"
        aria-label="Search for a suburb or postcode" aria-expanded={expanded} aria-controls={expanded ? id : undefined}
        aria-activedescendant={expanded && active>=0 && places[active] ? id+"-"+active : undefined}
        value={query} placeholder="Suburb or postcode" onFocus={()=>setOpen(true)} onClick={()=>setOpen(true)}
        onChange={event=>{enter.current=false;setQuery(event.target.value);setOpen(true);setActive(-1);}}
        onKeyDown={event=>{
          if (event.nativeEvent.isComposing) return;
          if (event.key==="Escape" && open) {event.preventDefault();setOpen(false);setActive(-1);}
          if (event.key!=="ArrowDown" && event.key!=="ArrowUp") return;
          event.preventDefault();
          setOpen(true);
          if (places.length) setActive(at=>event.key==="ArrowDown" ? (at+1)%places.length : at>0 ? at-1 : places.length-1);
        }}/>
      {expanded && !current && <LoaderCircle size={17} className={styles.spinner} aria-hidden/>}
      {query && <button type="button" className={styles.clear} aria-label="Clear search" onClick={()=>{setQuery("");setActive(-1);input.current?.focus();}}><X size={17}/></button>}
      {!header && <button type="submit" className={styles.submit} aria-label="Search suburbs"><span>Search</span><ArrowRight size={19}/></button>}
    </div>
    {expanded && <div className={styles.popup}>
      <div role="status" className={!places.length ? styles.state : unsure ? styles.group : "sr-only"}>
        {current?.failed ? <span className={styles.failure}>Search is unavailable.
          <button type="submit" onMouseDown={event=>event.preventDefault()}><RefreshCw size={15} aria-hidden/>Retry</button></span> : say}</div>
      <ul role="listbox" id={id} aria-label="Matching suburbs">{places.map((s,i)=><li role="presentation" key={s.salCode}>
        <a role="option" id={id+"-"+i} aria-selected={i===active} tabIndex={-1} href={go(s,destination)} onMouseDown={event=>event.preventDefault()}
          onClick={event=>{if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;event.preventDefault();choose(s);}}>
          <span className={styles.plan} aria-hidden><Print s={s}/></span>
          <span className={styles.identity}><strong>{s.name}</strong><small>{[s.state,s.postcodes[0]].filter(Boolean).join(" ")}</small></span>
          <ArrowRight size={16} aria-hidden className={styles.arrow}/></a></li>)}</ul>
    </div>}
  </form>;
}
