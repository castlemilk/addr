"use client";

import Link from "next/link";
import { BriefcaseBusiness,House,LandPlot,ShieldAlert,ShoppingBasket,Store,Tag,Users,type LucideIcon } from "lucide-react";
import { hooks } from "@/lib/council/hooks";
import { lenses,measures,ZONE,type Lens,type Measure } from "@/lib/council/lenses";
import type { Outline,Place } from "@/lib/council/model";
import { MiniMap } from "./CouncilMap";
import ui from "./tiles.module.css";

const icons:Record<string,LucideIcon>={land:LandPlot,people:Users,homes:House,work:BriefcaseBusiness,business:Store,overlays:ShieldAlert,services:ShoppingBasket,prices:Tag};

/** Every lens at once, each with what it can answer about this council. Each opens the page that does. */
export default function LensTiles({places,outline,href}:{places:Place[];outline:Outline;href:(lens:string)=>string}) {
  return <ul className={ui.tiles} aria-label="Lenses">{hooks(places).map(({lens,hook})=>{
    const Icon=icons[lens.id],empty="none" in hook;
    return <li key={lens.id}><Link href={href(lens.id)} prefetch={false} data-empty={empty}>
      <span className={ui.map} aria-hidden>{empty ? <Icon size={34} strokeWidth={1.6}/> : <MiniMap places={places} outline={outline} measure={measures.get(hook.by)!} near/>}</span>
      <strong><Icon size={20} aria-hidden/>{lens.name}</strong>
      {"none" in hook ? <small>{hook.none}</small> : <><span className={ui.ask}>{hook.ask}</span>{hook.fact && <small>{hook.fact}</small>}</>}</Link></li>;
  })}</ul>;
}
/** The same eight as a short row, for moving from one lens to the next. */
export function LensRow({current,href,pick}:{current:Lens;href?:(lens:string)=>string;pick?:(lens:Lens)=>void}) {
  return <ul className={ui.row} aria-label="Lenses">{lenses.map(lens=>{
    const Icon=icons[lens.id],face=<><Icon size={21} aria-hidden/><span>{lens.name}</span></>,on=current===lens;
    return <li key={lens.id}>{href ? <Link href={href(lens.id)} prefetch={false} aria-current={on ? "page" : undefined}>{face}</Link> : <button type="button" aria-pressed={on} onClick={()=>pick?.(lens)}>{face}</button>}</li>;
  })}</ul>;
}
export function Measures({lens,by,pick}:{lens:Lens;by:Measure;pick:(id:string)=>void}) {
  return <><div className={ui.measures} role="group" aria-label={lens.name+" measures"}>{lens.measures.map(m=>
    <button key={m.id} type="button" aria-pressed={m===by} onClick={()=>pick(m.id)}>{m.label}</button>)}</div>
    {by.about && by.id!==ZONE && <p className={ui.about}>{by.about}</p>}</>;
}
