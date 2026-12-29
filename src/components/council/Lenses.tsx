"use client";

import Link from "next/link";
import { ArrowLeft,ArrowRight,Check,X } from "lucide-react";
import { groupOf,groups,lenses,lower,MISSING,ZONE,zones,type Measure } from "@/lib/council/lenses";
import { nothing } from "@/lib/council/credits";
import { hook } from "@/lib/council/hooks";
import { councilPath,keyOf } from "@/lib/council/links";
import { analysePath,lensPath } from "@/lib/council/paths";
import { useVisit } from "@/lib/recent-places";
import { about,counted,noun,keep,measured,SMALLEST,split,toggle,total,type Detail,type Place } from "@/lib/council/model";
import { count,number } from "@/lib/suburbs/format";
import CouncilMap,{ reading } from "./CouncilMap";
import Overlap from "./Overlap";
import { Table } from "./Sections";
import Credits from "./Credits";
import Filters from "./Filters";
import Frame from "./Frame";
import { LensRow,Measures } from "./LensTiles";
import Tabs from "./Tabs";
import { useLens,type View } from "./useLens";
import ui from "./council.module.css";

/** Every zone's part of all the land in view, which a suburb's largest zone can't show. */
function Mix({places}:{places:Place[]}) {
  const mapped=places.filter(p=>p.mix),land=mapped.reduce((sum,p)=>sum+p.areaKm2*p.share,0);
  if (!land) return null;
  const rows=zones.map(([key,label,colour])=>({key,label,colour,part:mapped.reduce((sum,p)=>sum+p.areaKm2*p.share*(p.mix?.[key] ?? 0),0)/land})).filter(row=>row.part>=.05);
  return <figure className={ui.mix}><figcaption>All the land in {places.length===1 ? "this suburb" : "these suburbs"}, zone by zone</figcaption>
    <div role="img" aria-label={rows.map(row=>row.label+" "+(row.part<1 ? "under 1" : number(row.part))+"%").join(", ")}>{rows.map(row=>
      <span key={row.key} style={{flexGrow:row.part,background:row.colour}} title={row.label+", "+number(row.part,1)+"%"} data-dark={["res_medium_high","conservation","industrial"].includes(row.key)}>{row.part>=9 && number(row.part)+"%"}</span>)}</div>
  </figure>;
}

/** The groups a measure sorts this council into. Press one to keep only those suburbs. */
function Groups({view}:{view:View}) {
  const {by,filters,places,setFilters}=view,own=filters.find(f=>f.id===by.id);
  const found=split(keep(places,filters,by.id),by),rows=groups(by).map(g=>({...g,held:found.get(g.key) ?? [],sum:total(found.get(g.key) ?? [])})).filter(g=>g.sum.places || own?.keys?.includes(g.key));
  const most=Math.max(1,...rows.map(g=>g.sum.people));
  return <div className={ui.groups}>
    <p aria-hidden><span>{by.id===ZONE ? "Largest zone" : by.label}</span><span>Suburbs</span><span>People</span></p>
    <ul>{rows.map(g=>{
      const on=!!own?.keys?.includes(g.key),people=about(g.sum.people),known=!g.held.length || g.held.some(p=>p.people!=null);
      return <li key={g.key}><button type="button" aria-pressed={on} data-off={!!own?.keys && !on} onClick={()=>setFilters(toggle(filters,by.id,g.key))}
        aria-label={g.label+": "+count(g.sum.places,"suburb")+(known ? ", about "+count(people,"person","people") : ", population not available")}>
        <i style={{background:g.colour}} data-none={g.key===MISSING} aria-hidden>{on && <Check size={15} strokeWidth={3}/>}</i><span>{g.label}</span><b>{g.sum.places}</b>
        <em><u style={{width:Math.max(people ? 1.5 : 0,g.sum.people/most*100)+"%"}} aria-hidden/>{known ? number(people) : "—"}</em></button></li>;
    })}</ul>
  </div>;
}

function Picked({place,by,council,close}:{place:Place;by:Measure;council:string;close:()=>void}) {
  return <div className={ui.picked}><button type="button" className="su-icon" aria-label="Close" onClick={close}><X size={18}/></button>
    <h3>{place.name}</h3><p><strong>{reading(by,place)}</strong> {groupOf(by,place)===MISSING ? "for "+lower(by.label) : by.id===ZONE ? "covers the most land" : lower(by.label)}</p>
    <p>{place.people==null ? "Population not available" : count(place.people,"person","people")+" in 2021"}{place.also.length>0 && ". "+Math.round(place.share*100)+"% live in "+council+", the rest in "+place.also.map(a=>a.name).join(" and ")}</p>
    <Link href={place.path} prefetch={false}>Open the suburb <ArrowRight size={16} aria-hidden/></Link></div>;
}

/** Step two: one lens over the council, with the other seven a press away. */
export default function Lenses({detail,lens:id}:{detail:Detail;lens:string}) {
  const {council:c,outline,landFits}=detail,lens=lenses.find(l=>l.id===id) ?? lenses[0],view=useLens(detail.places,lens),why=hook(lens,detail.places);
  const {by,filters,places,own,pick}=view;
  const shown=keep(places,filters),visible=new Set(shown.map(p=>p.sal));
  const all=total(places),sum=total(shown),chosen=places.find(p=>p.sal===pick),shared=detail.places.filter(p=>p.also.length).length;
  const others=view.others.filter(key=>key!==keyOf(c)),seen=shown.length ? shown : places;
  useVisit({kind:"council",id:keyOf(c),title:c.name,detail:"Council, "+c.state,path:councilPath(c)});
  return <Frame><main className={ui.page}>
    <Tabs active="analyse" keys={[keyOf(c),...others]} by={by.id}/>
    <header className={ui.head} data-step>
      <div className={ui.say}>
        <nav aria-label="Where you are"><Link href={analysePath([keyOf(c),...others])} prefetch={false}><ArrowLeft size={16} aria-hidden/> {c.name} overview</Link></nav>
        <h1>{lens.name}</h1>
      </div>
      <div className={ui.why}>{"none" in why ? <p>{why.none}</p> : <><h2>{why.ask}</h2>{why.fact && <p>{why.fact}</p>}</>}</div>
    </header>
    <LensRow current={lens} href={next=>lensPath(c,next,{where:filters,own,others})}/>
    <div className={ui.work} id="lens-map">
      <section className={ui.side} aria-label={lens.name}>
        <h2>{lens.question}</h2>
        <Measures lens={lens} by={by} pick={view.setBy}/>
        {!measured(places,by) && <p className={ui.about}><strong>No suburb here has a reading.</strong> {nothing(by.id)}</p>}
        {by.id===ZONE && <Mix places={shown}/>}
        <Groups view={view}/>
        <Filters view={view}/>
        {shared>0 && <label className={ui.own}><input type="checkbox" checked={own} onChange={event=>view.setOwn(event.target.checked)}/>
          <span>Leave out suburbs that are mostly in another council</span></label>}
      </section>
      <section className={ui.view} aria-label="Map">
        <div className={ui.result} aria-live="polite">
          <p><strong>{filters.length ? sum.places+" of "+all.places : all.places}</strong> {all.places===1 ? "suburb" : "suburbs and towns"}</p>
          <p><strong>{counted(seen,"people",sum.people)}</strong> {noun("people",sum.people)}</p><p><strong>{counted(seen,"homes",sum.homes)}</strong> {noun("homes",sum.homes)}</p>
          {landFits && <p><strong>{number(filters.length || own || c.areaKm2==null ? Math.min(about(sum.areaKm2),c.areaKm2 ?? Infinity) : c.areaKm2)}</strong> km²</p>}
          {filters.length>0 && <button type="button" onClick={()=>view.setFilters([])}><X size={16} aria-hidden/>Clear</button>}
        </div>
        <CouncilMap key={c.code} places={places} shown={visible} outline={outline} measure={by} pick={pick} onPick={view.setPick} label={c.name+" by "+lower(by.label)}/>
        {chosen && <Picked place={chosen} by={by} council={c.name} close={()=>view.setPick(undefined)}/>}
        {!shown.length && <p className={ui.empty}>No suburb matches all of these. Take a filter off to see more.</p>}
      </section>
    </div>
    <p className={ui.how}>A suburb counts in one group as a whole, so a mostly rural suburb can still hold a town. {shared>0 && "Suburbs with a dashed edge are shared with another council. Their people and homes are split by where people live, and those with less than "+SMALLEST*100+"% of their people here are left out."}</p>
    <div className={ui.how}><Credits of={[by.id,...filters.map(f=>f.id),"people","areas"]} found={[detail.found]}/></div>
    <Overlap view={view} detail={detail}/>
    <Table view={view} shown={shown} detail={detail}/>
  </main></Frame>;
}
