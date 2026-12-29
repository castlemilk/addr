"use client";

import { Fragment } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { hooks } from "@/lib/council/hooks";
import { measures,ZONE,type Measure } from "@/lib/council/lenses";
import { COMPARE,COUNCILS,keyOf,TOGETHER } from "@/lib/council/links";
import { analysePath,comparePath,lensPath } from "@/lib/council/paths";
import type { Glance,Listed } from "@/lib/council/read";
import { count,number } from "@/lib/suburbs/format";
import { stateNames,states } from "@/lib/suburbs/types";
import { SearchBox,useQuery } from "../suburbs/Common";
import { MiniMap } from "./CouncilMap";
import Credits from "./Credits";
import Frame from "./Frame";
import LensTiles from "./LensTiles";
import { bands,Key,Part,Stack } from "./Sections";
import type { Half } from "./Tabs";
import head from "./council.module.css";
import comparison from "./comparison.module.css";
import ui from "./start.module.css";

const plain=(text:string)=>text.normalize("NFKD").replace(/[^\x00-\x7F]|'/g,"").toLowerCase();

/** The first screen: two things to do, then which council. The list only opens once someone asks for it. */
export default function Start({active,list,example}:{active:Half;list:Listed[];example:Glance[]}) {
  const zone=measures.get(ZONE)!,compare=active==="compare",[first]=example;
  return <Frame search={false}><main className={head.page}>
    <div className={ui.top}>
      <h1>Analyse your council, or compare it</h1>
      <nav className={ui.choices} aria-label="Analyse or compare">
        <Link href={COUNCILS} prefetch={false} aria-current={compare ? undefined : "page"}>
          {first && <span className={ui.art}><MiniMap places={first.places} outline={first.outline} measure={zone}/></span>}
          <span><strong>Analyse my council</strong><small>Its profile, and every suburb by land, people, homes or hazards.</small></span></Link>
        <Link href={COMPARE} prefetch={false} aria-current={compare ? "page" : undefined}>
          {first && <span className={ui.art}>{example.map(c=><MiniMap key={c.code} places={c.places} outline={c.outline} measure={zone}/>)}</span>}
          <span><strong>Compare my council</strong><small>The same lens over yours and up to {["none","one","two","three"][TOGETHER-1]} others.</small></span></Link>
      </nav>
    </div>
    <Find list={list} compare={compare}/>
    {first && (compare ? <Sample councils={example} zone={zone}/> : <div className={ui.looks}>
      <h2>What you can find out</h2><p>These are {first.name}’s answers. Press one to look around.</p>
      <LensTiles places={first.places} outline={first.outline} href={lens=>lensPath(first,lens)}/>
      <Credits of={[...hooks(first.places).map(({hook})=>hook.by),"people","areas"]} found={[first.found]}/></div>)}
  </main></Frame>;
}

function Find({list,compare}:{list:Listed[];compare:boolean}) {
  const {params,change}=useQuery(),state=params.get("state")?.toUpperCase() ?? "",q=params.get("q") ?? "",words=plain(q).split(/\s+/).filter(Boolean);
  const known=states.some(s=>s===state),asked=words.length>0 || known || state==="ALL";
  const found=asked ? list.filter(c=>(!known || c.state===state) && words.every(word=>plain(c.name+" "+c.state).includes(word))) : [];
  const letters=new Map<string,Listed[]>();
  for (const c of found) {const letter=plain(c.name)[0].toUpperCase();letters.set(letter,[...(letters.get(letter) ?? []),c]);}
  return <section className={ui.find} aria-label="Find your council"><div className={ui.ask}>
    <h2>Which council is yours?</h2>
    <p>{compare ? "Start with yours. You choose the others next." : "Type its name, or start from its state."}</p>
    <div className={ui.search}><SearchBox label="Find your council" value={q} placeholder="Council name" onChange={text=>change({q:text})}/></div>
    <div className={ui.states} role="group" aria-label="State">{[...states,"ALL"].map(code=>{
      const n=code==="ALL" ? list.length : list.filter(c=>c.state===code).length,on=state===code;
      return <button key={code} type="button" aria-pressed={on} onClick={()=>change({state:on ? "" : code})} aria-label={code==="ALL" ? "All of Australia" : stateNames[code as keyof typeof stateNames]}>{code==="ALL" ? "All" : code}<small>{n}</small></button>;
    })}</div></div>
    {asked && <div className={ui.all}>
      <p className={ui.count} aria-live="polite">{count(found.length,"council area")}{known && " in "+stateNames[state as keyof typeof stateNames]}{q && " matching “"+q+"”"}</p>
      {!found.length && <p className={ui.none}>No council matches. Try part of its name{known && ", or another state"}.</p>}
      <div className={ui.columns}>{[...letters].map(([letter,rows])=><Fragment key={letter}>{found.length>24 && <h3>{letter}</h3>}{rows.map(c=>
        <Link key={c.code} href={compare ? comparePath([keyOf(c)]) : analysePath([keyOf(c)])} prefetch={false}><span><strong>{c.name}</strong><small>{c.state} · {count(c.suburbs,"suburb")}{c.areaKm2!=null && " · "+number(c.areaKm2)+" km²"}</small></span><ArrowRight size={18} aria-hidden/></Link>)}</Fragment>)}</div>
    </div>}
  </section>;
}

/** A finished comparison, so the second tab shows what it leads to. */
function Sample({councils,zone}:{councils:Glance[];zone:Measure}) {
  const lists=councils.map(c=>bands(c.places,zone)),names=councils.map(c=>c.name).join(", ").replace(/, ([^,]*)$/," and $1");
  return <Part title="What a comparison looks like" note={names+", by what their land is zoned for."}
    action={<Link className={ui.open} href={comparePath(councils.map(keyOf))} prefetch={false}>Open this one<ArrowRight size={17} aria-hidden/></Link>}>
    <div className={comparison.maps} data-count={councils.length}>{councils.map((c,i)=><article key={c.code}><div className={comparison.map}><MiniMap places={c.places} outline={c.outline} measure={zone}/></div><h3>{c.name}</h3><Stack list={lists[i]}/></article>)}</div>
    <Key lists={lists}/><Credits of={[ZONE,"areas"]} found={councils.map(c=>c.found)}/></Part>;
}
