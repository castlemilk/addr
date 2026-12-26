"use client";

import Link from "next/link";
import { ArrowRight,ArrowUpRight,Check,X } from "lucide-react";
import { groups,lenses,MISSING,ZONE,zones,type Measure } from "@/lib/council/lenses";
import { COMPARE,COUNCILS,councilPath } from "@/lib/council/links";
import { about,keep,measured,SMALLEST,split,toggle,total,type Detail,type Place } from "@/lib/council/model";
import { count,number } from "@/lib/suburbs/format";
import Reel from "../shell/Reel";
import CouncilMap,{MiniMap,reading} from "./CouncilMap";
import { Beside,Crossed,Known,StandsOut,Table } from "./Sections";
import Filters from "./Filters";
import Frame from "./Frame";
import { useLens,type View } from "./useLens";
import ui from "./council.module.css";

function LensRow({view,detail}:{view:View;detail:Detail}) {
  const maps=lenses.map(lens=>{
    // A lens with nothing to show here says so instead of drawing a grey map.
    const best=lens.measures.find(m=>measured(detail.places,m)>0);
    return {lens,best,first:best ?? lens.measures[0]};
  });
  return <section className={ui.lenses} aria-label="Lenses">
    <Reel label="Lenses" noun="lenses" width={218} strip={maps.map(({lens,first})=><MiniMap key={lens.id} places={detail.places} outline={detail.outline} measure={first} near/>)}>
      {maps.map(({lens,best,first})=><button key={lens.id} type="button" className={ui.lens} aria-pressed={view.lens===lens} onClick={()=>view.setBy(first.id)}>
        <span>{best ? <MiniMap places={detail.places} outline={detail.outline} measure={best} near/> : <em>No readings here</em>}</span>
        <strong>{lens.name}</strong><small>{lens.question}</small></button>)}
    </Reel>
  </section>;
}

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
  const found=split(keep(places,filters,by.id),by),rows=groups(by).map(g=>({...g,sum:total(found.get(g.key) ?? [])})).filter(g=>g.sum.places || own?.keys?.includes(g.key));
  const most=Math.max(1,...rows.map(g=>g.sum.people));
  return <div className={ui.groups}>
    <p aria-hidden><span>{by.id===ZONE ? "Largest zone" : by.label}</span><span>Suburbs</span><span>People</span></p>
    <ul>{rows.map(g=>{
      const on=!!own?.keys?.includes(g.key),people=about(g.sum.people);
      return <li key={g.key}><button type="button" aria-pressed={on} data-off={!!own?.keys && !on} onClick={()=>setFilters(toggle(filters,by.id,g.key))}
        aria-label={g.label+": "+count(g.sum.places,"suburb")+", about "+count(people,"person","people")}>
        <i style={{background:g.colour}} data-none={g.key===MISSING} aria-hidden>{on && <Check size={15} strokeWidth={3}/>}</i><span>{g.label}</span><b>{g.sum.places}</b>
        <em><u style={{width:Math.max(people ? 1.5 : 0,g.sum.people/most*100)+"%"}} aria-hidden/>{number(people)}</em></button></li>;
    })}</ul>
  </div>;
}

function Picked({place,by,council,close}:{place:Place;by:Measure;council:string;close:()=>void}) {
  return <div className={ui.picked}><button type="button" className="su-icon" aria-label="Close" onClick={close}><X size={18}/></button>
    <h3>{place.name}</h3><p><strong>{reading(by,place)}</strong> {by.id===ZONE ? "covers the most land" : by.label.toLowerCase()}</p>
    <p>{place.people==null ? "Population not available" : count(place.people,"person","people")+" in 2021"}{place.also.length>0 && ". "+Math.round(place.share*100)+"% live in "+council+", the rest in "+place.also.map(a=>a.name).join(" and ")}</p>
    <Link href={place.path} prefetch={false}>Open the suburb <ArrowRight size={16} aria-hidden/></Link></div>;
}

export default function Lenses({detail}:{detail:Detail}) {
  const {council:c,outline,landFits}=detail,view=useLens(detail.places);
  const {by,lens,filters,places,own,pick}=view;
  const shown=keep(places,filters),visible=new Set(shown.map(p=>p.sal));
  const all=total(places),sum=total(shown),chosen=places.find(p=>p.sal===pick),shared=detail.places.filter(p=>p.also.length).length;
  return <Frame active={c.name} tabs={[[c.name,councilPath(c)]]}><main className={ui.page}>
    <header className={ui.head}>
      <div className={ui.say}>
        <nav aria-label="Where you are"><Link href={COUNCILS} prefetch={false}>Councils</Link><span aria-hidden>/</span><Link href={COUNCILS+"?state="+c.state} prefetch={false}>{c.state}</Link></nav>
        <h1>{c.name}</h1>
        <p>{count(all.places,"suburb and town","suburbs and towns")}{c.areaKm2!=null && " across "+number(c.areaKm2)+" km²"}. {c.website && <a href={c.website} target="_blank" rel="noreferrer">Council site <ArrowUpRight size={15} aria-hidden/></a>}</p>
        <p><Link className={ui.go} href={COMPARE+"?with="+c.state.toLowerCase()+"/"+c.slug} prefetch={false}>Compare with other councils <ArrowRight size={17} aria-hidden/></Link></p>
      </div>
      <dl>
        <div><dt>people in 2021</dt><dd>{number(about(all.people))}</dd></div>
        <div><dt>homes in 2021</dt><dd>{number(about(all.homes))}</dd></div>
        <div><dt>shared {shared===1 ? "suburb" : "suburbs"}</dt><dd>{shared}</dd></div>
      </dl>
    </header>
    <LensRow view={view} detail={detail}/>
    <div className={ui.work} id="lens-map">
      <section className={ui.side} aria-label={lens.name}>
        <h2>{lens.question}</h2>
        <div className={ui.measures} role="group" aria-label={lens.name+" measures"}>{lens.measures.map(m=>
          <button key={m.id} type="button" aria-pressed={m===by} onClick={()=>view.setBy(m.id)}>{m.label}</button>)}</div>
        {by.about && <p className={ui.about}>{by.about}</p>}
        {!measured(places,by) && <p className={ui.about}><strong>No suburb here has a reading.</strong> {lens.gap ?? "The source doesn’t publish one for places this small."}</p>}
        {by.id===ZONE && <Mix places={shown}/>}
        <Groups view={view}/>
        <Filters view={view}/>
        {shared>0 && <label className={ui.own}><input type="checkbox" checked={own} onChange={event=>view.setOwn(event.target.checked)}/>
          <span>Leave out suburbs that are mostly in another council</span></label>}
      </section>
      <section className={ui.view} aria-label="Map">
        <div className={ui.result} aria-live="polite">
          <p><strong>{filters.length ? sum.places+" of "+all.places : all.places}</strong> {all.places===1 ? "suburb" : "suburbs and towns"}</p>
          <p><strong>{number(about(sum.people))}</strong> people</p><p><strong>{number(about(sum.homes))}</strong> homes</p>
          {landFits && <p><strong>{number(filters.length || own || c.areaKm2==null ? about(sum.areaKm2) : c.areaKm2)}</strong> km²</p>}
          {filters.length>0 && <button type="button" onClick={()=>view.setFilters([])}><X size={16} aria-hidden/>Clear</button>}
        </div>
        <CouncilMap key={c.code} places={places} shown={visible} outline={outline} measure={by} pick={pick} onPick={view.setPick} label={c.name+" by "+by.label.toLowerCase()}/>
        {chosen && <Picked place={chosen} by={by} council={c.name} close={()=>view.setPick(undefined)}/>}
        {!shown.length && <p className={ui.empty}>No suburb matches all of these. Take a filter off to see more.</p>}
      </section>
    </div>
    <p className={ui.how}>A suburb counts in one group as a whole, so a mostly rural suburb can still hold a town. {shared>0 && "Suburbs with a dashed edge are shared with another council. Their people and homes are split by where people live, and those with less than "+SMALLEST*100+"% of their people here are left out."}</p>
    <Crossed view={view} shown={shown}/>
    <StandsOut view={view} detail={detail}/>
    <Table view={view} shown={shown} detail={detail}/>
    <Beside view={view} detail={detail}/>
    <Known detail={detail}/>
  </main></Frame>;
}
