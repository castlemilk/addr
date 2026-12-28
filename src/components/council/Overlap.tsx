"use client";

import Link from "next/link";
import { ArrowLeftRight,MapPinned } from "lucide-react";
import { lenses,measures } from "@/lib/council/lenses";
import { about,measured,opening,total,type Detail } from "@/lib/council/model";
import { asks,fact,fullest,levels,overlap,share,sideName,sides } from "@/lib/council/overlap";
import { count,number } from "@/lib/suburbs/format";
import { useQuery } from "../suburbs/Common";
import { MiniMap } from "./CouncilMap";
import Credits from "./Credits";
import { Part } from "./Sections";
import type { View } from "./useLens";
import ui from "./overlap.module.css";

const lower=(text:string)=>text[0].toLowerCase()+text.slice(1);
function Side({label,value,other,view,change}:{label:string;value:string;other:string;view:View;change:(id:string)=>void}) {
  return <label className={ui.side}><span>{label}</span><select value={value} onChange={event=>change(event.target.value)}>{lenses.map(lens=>{
    const list=lens.measures.filter(m=>sides.includes(m) && m.id!==other && measured(view.places,m));
    return list.length>0 && <optgroup key={lens.id} label={lens.name}>{list.map(m=><option key={m.id} value={m.id}>{sideName(m)}</option>)}</optgroup>;
  })}</select></label>;
}

/** Which suburbs are two things at once. A ready question sets both sides, or someone picks their own, and one sentence answers. */
export default function Overlap({view,detail}:{view:View;detail:Detail}) {
  const {params,change}=useQuery(),{places,lens}=view,ready=asks(places,lens),usual=ready[0];
  const read=(name:string)=>sides.find(m=>m.id===params.get(name) && measured(places,m));
  const down=read("down") ?? measures.get(usual?.down ?? opening(places,lens.measures.filter(m=>sides.includes(m)).map(m=>m.id)).id)!;
  const across=[read("across"),measures.get(usual?.across ?? ""),opening(places,["bushfire","age","rented"],down.id)].find(m=>m && m!==down && sides.includes(m));
  if (!across || !measured(places,down) || !measured(places,across)) return null;
  const {squares,left}=overlap(places,down,across),asked=/^([0-2])([0-2])$/.exec(params.get("at") ?? ""),same=ready.find(q=>q.down===down.id && q.across===across.id);
  const [i,j]=asked ? [Number(asked[1]),Number(asked[2])] : same?.at ?? fullest(squares),chosen=squares[i][j],all=total(detail.places).people,most=Math.max(1,...squares.flat().map(s=>s.sum.people));
  const set=(a:string,b:string,at?:string)=>change({down:a,across:b,at:at ?? null}),rows=levels(down),columns=levels(across);
  const people=about(chosen.sum.people),names=[...chosen.places].sort((a,b)=>(b.people ?? 0)*b.share-(a.people ?? 0)*a.share);
  const open=()=>{
    const pair=[rows[i].filter,columns[j].filter];
    view.setFilters([...view.filters.filter(f=>!pair.some(p=>p.id===f.id)),...pair]);
    document.getElementById("lens-map")?.scrollIntoView({block:"start",behavior:window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
  };
  return <Part tone id="overlap" title="Where two things overlap" note="Pick a question, or choose any two things, to find the suburbs where both are true.">
    {ready.length>0 && <div className={ui.asks} role="group" aria-label="Questions to start from">{ready.map(q=><button key={q.ask} type="button" aria-pressed={q.down===down.id && q.across===across.id && q.at[0]===i && q.at[1]===j}
      onClick={()=>set(q.down,q.across,q.at.join(""))}>{q.ask}</button>)}</div>}
    <div className={ui.pick}>
      <Side label="Down the side" value={down.id} other={across.id} view={view} change={id=>set(id,across.id)}/>
      <button type="button" className={ui.swap} aria-label="Swap the two sides" onClick={()=>set(across.id,down.id,""+j+i)}><ArrowLeftRight size={20} aria-hidden/></button>
      <Side label="Across the top" value={across.id} other={down.id} view={view} change={id=>set(down.id,id)}/>
    </div>
    <div className={ui.answer} aria-live="polite">
      <p><strong>{chosen.places.length ? "In "+count(chosen.places.length,"suburb")+", " : "There’s no suburb where "}{fact(down,i)} and {fact(across,j)}.</strong></p>
      {chosen.places.length>0 && <p>{people>0 ? count(people,"person","people")+" "+(people===1 ? "lives" : "live")+" there, "+share(chosen.sum.people,all)+" of the council. That counts everyone in "+(chosen.places.length===1 ? "that suburb" : "those suburbs")+", so read it as "+(chosen.places.length===1 ? "a place" : "places")+" to look at, not a count of people affected." : chosen.places.some(p=>p.people!=null) ? "Nobody was counted living there." : "Population not available."}</p>}
    </div>
    <div className={ui.body}>
      <table className={ui.grid}><caption>Press a square to see its suburbs</caption>
        <thead><tr><td/><th scope="colgroup" colSpan={3}>{sideName(across)}</th></tr>
          <tr><th scope="col">{sideName(down)}</th>{columns.map(c=><th key={c.name} scope="col"><b>{c.name}</b>{c.range}</th>)}</tr></thead>
        <tbody>{squares.map((row,a)=><tr key={rows[a].name}><th scope="row"><b>{rows[a].name}</b>{rows[a].range}</th>{row.map((s,b)=><td key={columns[b].name}>
          <button type="button" disabled={!s.places.length} aria-pressed={a===i && b===j} onClick={()=>set(down.id,across.id,""+a+b)} style={{"--deep":s.places.length ? .1+.45*Math.sqrt(s.sum.people/most) : 0} as React.CSSProperties}
            aria-label={sideName(down)+" "+rows[a].range+", "+lower(sideName(across))+" "+columns[b].range+": "+count(s.places.length,"suburb")}>
            {s.places.length ? <><strong>{s.places.length}</strong><span>{s.places.length===1 ? "suburb" : "suburbs"}</span><small>{number(about(s.sum.people))} people</small></> : <span>None</span>}</button></td>)}</tr>)}</tbody></table>
      <div className={ui.found}>
        <div className={ui.map}><MiniMap places={places} outline={detail.outline} measure={down} only={new Set(chosen.places.map(p=>p.sal))}/></div>
        {names.length>0 && <><p>{names.slice(0,8).map((p,n)=><span key={p.sal}>{n>0 && ", "}<Link href={p.path} prefetch={false}>{p.name}</Link></span>)}{names.length>8 && " and "+(names.length-8)+" more"}</p>
          <button type="button" className={ui.open} onClick={open}><MapPinned size={18} aria-hidden/>Show {names.length===1 ? "it" : "them"} on the big map</button></>}
      </div>
    </div>
    {left>0 && <p className={ui.left}>{count(left,"suburb")} {left===1 ? "has" : "have"} no reading for one of the two, so {left===1 ? "it isn’t" : "they aren’t"} in any square.</p>}
    <Credits of={[down.id,across.id,"people","areas"]} found={[detail.found]}/>
  </Part>;
}
