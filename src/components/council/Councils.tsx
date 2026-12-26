"use client";

import { Fragment,useState } from "react";
import Link from "next/link";
import { ArrowRight,Check,Plus } from "lucide-react";
import { COMPARE,councilPath,TOGETHER } from "@/lib/council/links";
import type { Listed,Reach } from "@/lib/council/read";
import { count,number } from "@/lib/suburbs/format";
import { stateNames,states } from "@/lib/suburbs/types";
import { SearchBox,useQuery } from "../suburbs/Common";
import Frame from "./Frame";
import { Part } from "./Sections";
import head from "./council.module.css";
import ui from "./councils.module.css";

const plain=(text:string)=>text.normalize("NFKD").replace(/[^\x00-\x7F]/g,"").toLowerCase();
const key=(c:Listed)=>c.state.toLowerCase()+"/"+c.slug;

/** Every council in the installed geography. */
export default function Councils({list,reach}:{list:Listed[];reach:Reach[]}) {
  const {params,change}=useQuery(),[picked,setPicked]=useState<Listed[]>([]);
  const state=params.get("state")?.toUpperCase() ?? "",q=params.get("q") ?? "",words=plain(q).split(/\s+/).filter(Boolean);
  const found=list.filter(c=>(!state || c.state===state) && words.every(word=>plain(c.name+" "+c.state).includes(word)));
  const letters=new Map<string,Listed[]>();
  for (const c of found) {const letter=plain(c.name)[0].toUpperCase();letters.set(letter,[...(letters.get(letter) ?? []),c]);}
  const toggle=(c:Listed)=>setPicked(old=>old.includes(c) ? old.filter(x=>x!==c) : [...old,c].slice(0,TOGETHER));
  return <Frame><main className={head.page}>
    <header className={head.head}><div className={head.say}>
      <h1>Your council, through any lens</h1>
      <p>Group and filter every suburb you look after by land, people, homes, hazards and more.</p>
      <div className={ui.search}><SearchBox label="Find a council" value={q} placeholder="Council name" onChange={text=>change({q:text})}/></div>
    </div>
      <dl><div><dt>council areas</dt><dd>{number(list.length)}</dd></div><div><dt>shared suburbs</dt><dd>{number(new Set(list.flatMap(c=>c.sharedWith)).size)}</dd></div></dl></header>
    <div className={ui.states} role="group" aria-label="State">{["",...states].map(code=>{
      const n=code ? list.filter(c=>c.state===code).length : list.length;
      return <button key={code} type="button" aria-pressed={state===code} onClick={()=>change({state:code})} aria-label={code ? stateNames[code as keyof typeof stateNames] : "All of Australia"}>{code || "All"}<small>{n}</small></button>;
    })}</div>
    <section className={ui.all} aria-label="Councils">
      <div className={ui.top}><p className={ui.count} aria-live="polite">{count(found.length,"council area")}{state && " in "+(stateNames[state as keyof typeof stateNames] ?? state)}{q && " matching “"+q+"”"}</p>
      <a href="#reach">How far each lens reaches</a></div>
      {!found.length && <p className={ui.none}>No council matches. Try part of its name, or choose All.</p>}
      <div className={ui.columns}>{[...letters].map(([letter,rows])=><Fragment key={letter}><h2>{letter}</h2>{rows.map(c=>{
        const on=picked.includes(c);
        return <div key={c.code} className={ui.row}><Link href={councilPath(c)} prefetch={false}><strong>{c.name}</strong><small>{c.state} · {count(c.suburbs,"suburb")}{c.areaKm2!=null && " · "+number(c.areaKm2)+" km²"}</small></Link>
          <button type="button" aria-pressed={on} disabled={!on && picked.length>=TOGETHER} aria-label={(on ? "Remove " : "Compare ")+c.name} onClick={()=>toggle(c)}>{on ? <Check size={18} aria-hidden/> : <Plus size={18} aria-hidden/>}</button></div>;
      })}</Fragment>)}</div>
    </section>
    {picked.length>0 && <div className={ui.tray} role="status"><span>{picked.map(c=>c.name).join(", ")}</span>
      <Link href={COMPARE+"?with="+picked.map(key).join(",")} prefetch={false}>Compare {picked.length===1 ? "with others" : picked.length+" councils"} <ArrowRight size={17} aria-hidden/></Link></div>}
    <Part tone id="reach" title="How far each lens reaches" note="The share of each state’s people whose suburb has a reading. Where it says none, that lens needs a new source there.">
      <div className={ui.scroll} tabIndex={0} role="region" aria-label="Readings by state"><table className={ui.reach}><thead><tr><th scope="col">Lens</th>{states.map(s=><th key={s} scope="col">{s}</th>)}</tr></thead>
        <tbody>{reach.map(r=><tr key={r.lens}><th scope="row">{r.lens}<small>{r.from}</small></th>{states.map(s=>{
          const [read,of]=r.states[s] ?? [0,0],part=of ? read/of*100 : 0;
          return <td key={s}><span data-none={!read} data-deep={part>50} style={{background:read ? "rgba(84,80,159,"+(.12+part/100*.88).toFixed(2)+")" : undefined}}>{!read ? "none" : part<1 ? "<1%" : part>99 && read<of ? ">99%" : number(part)+"%"}</span></td>;
        })}</tr>)}</tbody></table></div>
    </Part>
  </main></Frame>;
}
