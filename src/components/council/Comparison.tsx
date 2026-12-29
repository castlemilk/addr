"use client";

import type { CSSProperties } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Plus,X } from "lucide-react";
import { lensOf,lenses,measures,say,ZONE,type Measure } from "@/lib/council/lenses";
import { nothing } from "@/lib/council/credits";
import { hook } from "@/lib/council/hooks";
import { COMPARE,keyOf,TOGETHER } from "@/lib/council/links";
import { comparePath,lensPath } from "@/lib/council/paths";
import { counted,noun,measured,opening,total,typical,type Beside as NextTo } from "@/lib/council/model";
import type { Glance } from "@/lib/council/read";
import { count,number } from "@/lib/suburbs/format";
import { useQuery } from "../suburbs/Common";
import { MiniMap } from "./CouncilMap";
import Credits from "./Credits";
import Frame from "./Frame";
import { LensRow,Measures } from "./LensTiles";
import { bands,Beside,Key,Part,Stack } from "./Sections";
import Tabs from "./Tabs";
import Wide from "./Wide";
import head from "./council.module.css";
import ui from "./comparison.module.css";

export type Choice={key:string;name:string;state:string};

/** One lens over your council and up to three others, then every figure and the councils next door. */
export default function Comparison({councils,near,choices}:{councils:Glance[];near:NextTo[];choices:Choice[]}) {
  const {params,change}=useQuery(),router=useRouter(),mine=councils[0],by=measures.get(params.get("by") ?? "") ?? opening(mine.places),lens=lensOf(by.id);
  const keys=councils.map(keyOf),others=councils.slice(1),rows=councils.map(c=>({c,list:bands(c.places,by),sum:total(c.places)}));
  // Another council's figures come from the server, so this is a visit rather than a change of view.
  const go=(next:string[])=>router.push(comparePath(next,params.get("by"),params),{scroll:false}),pick=(id:string)=>change({by:id});
  const found=councils.map(c=>c.found),bare=!councils.some(c=>measured(c.places,by));
  const beside=near.filter(c=>!keys.includes(keyOf(c)));
  return <Frame><main className={head.page}>
    <Tabs active="compare" keys={keys} by={params.get("by") ?? undefined}/>
    <header className={head.head}><div className={head.say}>
      <nav aria-label="Where you are"><Link href={COMPARE} prefetch={false}>Change council</Link><span aria-hidden>/</span><Link href={COMPARE+"?state="+mine.state} prefetch={false}>{mine.state}</Link></nav>
      <h1>{mine.name}</h1>
      <p>{others.length ? "Beside "+others.map(c=>c.name).join(", ").replace(/, ([^,]*)$/," and $1")+"." : "Add a council to put it side by side."}</p>
    </div>
      <div className={ui.add}>{councils.length<TOGETHER ? <>
        <form onSubmit={event=>{
          event.preventDefault();
          const text=String(new FormData(event.currentTarget).get("council") ?? "").trim().toLowerCase(),match=choices.find(o=>(o.name+", "+o.state).toLowerCase()===text) ?? choices.find(o=>o.name.toLowerCase()===text);
          const box=event.currentTarget.elements.namedItem("council") as HTMLInputElement;
          if (match && !keys.includes(match.key)) {event.currentTarget.reset();go([...keys,match.key]);return;}
          box.setCustomValidity(match ? match.name+" is already here." : "No council by that name. Choose one from the list.");box.reportValidity();
        }}><label htmlFor="add-council">Add a council</label><div><input id="add-council" name="council" list="councils" placeholder="Council name" autoComplete="off" required onInput={event=>event.currentTarget.setCustomValidity("")}/><datalist id="councils">{choices.filter(o=>!keys.includes(o.key)).map(o=><option key={o.key} value={o.name+", "+o.state}/>)}</datalist>
          <button>Add</button></div></form>
        {beside.length>0 && <><p>Next door</p><div className={ui.near}>{beside.map(c=><button key={c.code} type="button" aria-label={"Add "+c.name} onClick={()=>go([...keys,keyOf(c)])}><Plus size={16} aria-hidden/>{c.name}</button>)}</div></>}
      </> : <p>That’s the most at once. Take one off to add another.</p>}</div>
    </header>
    <LensRow current={lens} pick={next=>pick(hook(next,mine.places).by)}/>
    <section className={ui.lens} aria-label={lens.name}><h2>{lens.question}</h2><Measures lens={lens} by={by} pick={pick}/>{bare && <p><strong>Nothing to compare here.</strong> {nothing(by.id)}</p>}</section>
    {others.length>0 && <Part title="Side by side" note={by.id===ZONE ? "Every suburb by its largest zone, then all the land by zone." : "Every suburb in its group, then where people live. The groups are the same for every council."}>
      <div className={ui.maps} data-count={councils.length}>{rows.map(({c,list,sum},i)=><article key={c.code}>
        <div className={ui.map}><MiniMap places={c.places} outline={c.outline} measure={by}/>
          {i>0 && <button type="button" aria-label={"Remove "+c.name} onClick={()=>go(keys.filter(k=>k!==keyOf(c)))}><X size={18} aria-hidden/></button>}</div>
        <h3><Link href={lensPath(c,lens.id,{by:by.id})} prefetch={false}>{c.name}</Link></h3>
        <p>{counted(c.places,"people",sum.people)} {noun("people",sum.people)}, {count(c.places.length,"suburb")}{c.areaKm2!=null && ", "+number(c.areaKm2)+" km²"}</p>
        {list.length ? <Stack list={list}/> : <p className={ui.gap}>No readings here</p>}</article>)}</div>
      <Key lists={rows.map(r=>r.list)}/>
      <Credits of={[by.id,"people","areas"]} found={found}/>
    </Part>}
    <Beside by={by} council={mine} near={near} tone={others.length>0}/>
    {others.length>0 && <Part title="Every figure" note="People, homes and services show the suburb in the middle: half the council’s people live in suburbs at or above it, and half at or below. Land and overlays show the share of all the land.">
      <Wide label="Every figure"><table className={ui.table} style={{"--councils":councils.length} as CSSProperties}>
        <thead><tr><th scope="col">Measure</th>{councils.map(c=><th key={c.code} scope="col">{c.name}</th>)}</tr></thead>
        {lenses.map(l=><tbody key={l.id}><tr><th scope="rowgroup" colSpan={councils.length+1}>{l.name}</th></tr>{l.measures.filter(m=>m.id!==ZONE).map(m=><Row key={m.id} m={m} councils={councils} on={m===by}/>)}</tbody>)}
      </table></Wide>
      <Credits of={[...measures.keys()]} found={found}/>
    </Part>}
  </main></Frame>;
}
function Row({m,councils,on}:{m:Measure;councils:Glance[];on:boolean}) {
  const values=councils.map(c=>typical(c.places,m)),most=Math.max(...values.map(v=>Math.abs(v ?? 0)),1e-9);
  return <tr data-on={on}><th scope="row">{m.label}</th>{values.map((v,i)=><td key={councils[i].code} data-none={v==null}>{say(m,v)}{v!=null && m.unit!=="decile" && <span aria-hidden><i style={{width:Math.abs(v)/most*100+"%"}}/></span>}</td>)}</tr>;
}
