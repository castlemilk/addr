"use client";

import Link from "next/link";
import { ArrowRight,ArrowUpRight } from "lucide-react";
import { hooks } from "@/lib/council/hooks";
import { lensOf } from "@/lib/council/lenses";
import { councilPath,COUNCILS,keyOf,readCouncils } from "@/lib/council/links";
import { counted,findings,total,type Detail,type Finding } from "@/lib/council/model";
import { lensPath } from "@/lib/council/paths";
import { useVisit } from "@/lib/recent-places";
import { count,number } from "@/lib/suburbs/format";
import { useQuery } from "../suburbs/Common";
import Credits from "./Credits";
import Frame from "./Frame";
import LensTiles from "./LensTiles";
import { Part } from "./Sections";
import Tabs from "./Tabs";
import ui from "./council.module.css";
import parts from "./sections.module.css";

function Card({f,href}:{f:Finding;href:string}) {
  return <article className={parts.finding}><strong>{f.figure}</strong><p>{f.text}</p>
    {f.names && <p className={parts.names}>{f.names.slice(0,5).map((p,i)=><span key={p.sal}>{i>0 && ", "}<Link href={p.path} prefetch={false}>{p.name}</Link></span>)}{f.names.length>5 && " and "+(f.names.length-5)+" more"}</p>}
    <Link className={parts.go} href={href} prefetch={false}>{!f.where ? "See it on the map" : f.places===1 ? "See this suburb" : "See these suburbs"}<ArrowRight size={16} aria-hidden/></Link></article>;
}

/** Step one: who this council is, what stands out, and the eight ways in. Each opens a page of its own. */
export default function Overview({detail}:{detail:Detail}) {
  const {council:c,places,outline,found}=detail,{params}=useQuery(),others=readCouncils(params.get("with")).filter(key=>key!==keyOf(c));
  const all=total(places),shared=places.filter(p=>p.also.length).length,list=findings(places),open=(lens:string)=>lensPath(c,lens,{others});
  useVisit({kind:"council",id:keyOf(c),title:c.name,detail:"Council, "+c.state,path:councilPath(c)});
  return <Frame><main className={ui.page}>
    <Tabs active="analyse" keys={[keyOf(c),...others]}/>
    <header className={ui.head}>
      <div className={ui.say}>
        <nav aria-label="Where you are"><Link href={COUNCILS} prefetch={false}>Change council</Link><span aria-hidden>/</span><Link href={COUNCILS+"?state="+c.state} prefetch={false}>{c.state}</Link></nav>
        <h1>{c.name}</h1>
        <p>{count(all.places,"suburb","suburbs and towns")}{c.areaKm2!=null && " across "+number(c.areaKm2)+" km²"}. {c.website && <a href={c.website} target="_blank" rel="noreferrer">Council site <ArrowUpRight size={15} aria-hidden/></a>}</p>
      </div>
      <dl>
        <div><dt>people in 2021</dt><dd>{counted(places,"people",all.people)}</dd></div>
        <div><dt>homes in 2021</dt><dd>{counted(places,"homes",all.homes)}</dd></div>
        <div><dt>shared {shared===1 ? "suburb" : "suburbs"}</dt><dd>{shared}</dd></div>
      </dl>
    </header>
    {list.length>0 && <Part title={"What stands out in "+c.name} note="Counted from each suburb as a whole, so read these as places to look closer.">
      <div className={parts.findings}>{list.map(f=><Card key={f.id} f={f} href={lensPath(c,lensOf(f.by).id,{by:f.by,where:f.where && [f.where],others})}/>)}</div>
      <Credits of={[...list.map(f=>f.by),"people"]} found={[found]}/>
    </Part>}
    <Part tone title={"Explore more of "+c.name} note="Eight lenses, each with its own map, groups and filters.">
      <LensTiles places={places} outline={outline} href={open}/>
      <Credits of={[...hooks(places).map(({hook})=>hook.by),"people","areas"]} found={[found]}/>
    </Part>
  </main></Frame>;
}
