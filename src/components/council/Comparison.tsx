"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { X } from "lucide-react";
import { lenses,measures,say,ZONE,type Measure } from "@/lib/council/lenses";
import { COMPARE,councilPath,COUNCILS,TOGETHER } from "@/lib/council/links";
import { about,opening,total,typical } from "@/lib/council/model";
import type { Glance } from "@/lib/council/read";
import { number } from "@/lib/suburbs/format";
import { useQuery } from "../suburbs/Common";
import { MiniMap } from "./CouncilMap";
import Frame from "./Frame";
import { bands,Choose,Key,Part,Stack } from "./Sections";
import head from "./council.module.css";
import ui from "./comparison.module.css";

export type Choice={key:string;name:string;state:string};
const keyOf=(c:Glance)=>c.state.toLowerCase()+"/"+c.slug;

/** Councils side by side: the same lens over each, then every figure. */
export default function Comparison({councils,choices}:{councils:Glance[];choices:Choice[]}) {
  const {params,change}=useQuery(),router=useRouter(),by=measures.get(params.get("by") ?? "") ?? opening(councils.flatMap(c=>c.places));
  // Another council's figures come from the server, so this is a visit rather than a change of view.
  const go=(keys:string[])=>router.push(COMPARE+"?with="+keys.join(",")+(params.get("by") ? "&by="+by.id : ""));
  const keys=councils.map(keyOf),rows=councils.map(c=>({c,list:bands(c.places,by),sum:total(c.places)})),names=councils.map(c=>c.name);
  return <Frame active="Compare" tabs={[["Compare",COMPARE+(keys.length ? "?with="+keys.join(",") : "")]]}><main className={head.page}>
    <header className={head.head}><div className={head.say}>
      <nav aria-label="Where you are"><Link href={COUNCILS} prefetch={false}>Councils</Link></nav>
      <h1>{councils.length>1 ? "Side by side" : "Compare councils"}</h1>
      <p>{names.length ? names.join(", ").replace(/, ([^,]*)$/," and $1") : "Choose two or more to see the same lens over each."}</p>
      {councils.length<TOGETHER && <form className={ui.add} onSubmit={event=>{
        event.preventDefault();
        const text=String(new FormData(event.currentTarget).get("council") ?? "").trim().toLowerCase(),match=choices.find(o=>(o.name+", "+o.state).toLowerCase()===text) ?? choices.find(o=>o.name.toLowerCase()===text);
        if (match && !keys.includes(match.key)) go([...keys,match.key]);
      }}><input name="council" list="councils" aria-label="Add a council" placeholder="Add a council" autoComplete="off" required/><datalist id="councils">{choices.filter(o=>!keys.includes(o.key)).map(o=><option key={o.key} value={o.name+", "+o.state}/>)}</datalist>
        <button>Add</button></form>}
    </div></header>
    {councils.length>0 && <>
      <Part title={by.id===ZONE ? "What the land is zoned for" : by.label} note={by.id===ZONE ? "Every suburb by its largest zone, then all the land by zone." : "Every suburb in its group, then where people live. The groups are the same for every council."}
        action={<Choose label="Lens" value={by.id} change={id=>change({by:id===ZONE ? null : id})}/>}>
        <div className={ui.maps} data-count={councils.length}>{rows.map(({c,list,sum})=><article key={c.code}>
          <div className={ui.map}><MiniMap places={c.places} outline={c.outline} measure={by}/>
            {councils.length>1 && <button type="button" aria-label={"Remove "+c.name} onClick={()=>go(keys.filter(k=>k!==keyOf(c)))}><X size={18} aria-hidden/></button>}</div>
          <h3><Link href={councilPath(c)+"?by="+by.id} prefetch={false}>{c.name}</Link></h3>
          <p>{number(about(sum.people))} people, {number(c.places.length)} suburbs{c.areaKm2!=null && ", "+number(c.areaKm2)+" km²"}</p>
          {list.length ? <Stack list={list}/> : <p className={ui.gap}>No readings here</p>}</article>)}</div>
        <Key lists={rows.map(r=>r.list)}/>
      </Part>
      <Part tone title="Every figure" note="People, homes and services show the suburb in the middle: half the council’s people live in suburbs at or above it, and half at or below. Land and overlays show the share of all the land.">
        <div className={ui.scroll} tabIndex={0} role="region" aria-label="Every figure"><table className={ui.table} style={{minWidth:130+116*councils.length}}>
          <thead><tr><th scope="col">Measure</th>{councils.map(c=><th key={c.code} scope="col">{c.name}</th>)}</tr></thead>
          {lenses.map(lens=><tbody key={lens.id}><tr><th scope="rowgroup" colSpan={councils.length+1}>{lens.name}</th></tr>{lens.measures.filter(m=>m.id!==ZONE).map(m=><Row key={m.id} m={m} councils={councils} on={m===by}/>)}</tbody>)}
        </table></div>
      </Part></>}
  </main></Frame>;
}
function Row({m,councils,on}:{m:Measure;councils:Glance[];on:boolean}) {
  const values=councils.map(c=>typical(c.places,m)),most=Math.max(...values.map(v=>Math.abs(v ?? 0)),1e-9);
  return <tr data-on={on}><th scope="row">{m.label}</th>{values.map((v,i)=><td key={councils[i].code} data-none={v==null}>{say(m,v)}{v!=null && m.unit!=="decile" && <span aria-hidden><i style={{width:Math.abs(v)/most*100+"%"}}/></span>}</td>)}</tr>;
}
