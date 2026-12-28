"use client";

import { Fragment } from "react";
import { X } from "lucide-react";
import { groupOf,groups,lenses,lensOf,lower,measures,MISSING,ZONE } from "@/lib/council/lenses";
import { keep,measured,toggle,type Filter,type Place } from "@/lib/council/model";
import type { View } from "./useLens";
import ui from "./council.module.css";

function Range({f,change}:{f:Filter;change:(f:Filter|null)=>void}) {
  const end=(text:FormDataEntryValue|null)=>text!=null && String(text).trim()!=="" && Number.isFinite(Number(text)) ? Number(text) : undefined;
  return <form className={ui.range} onSubmit={event=>{
    event.preventDefault();
    // The boxes are drawn again with what was set, so the button keeps the focus.
    (event.nativeEvent as SubmitEvent).submitter?.focus();
    const data=new FormData(event.currentTarget),min=end(data.get("min")),max=end(data.get("max"));
    change(min===undefined && max===undefined ? null : {id:f.id,min,max});
  }}>
    <Fragment key={f.min+"/"+f.max}><label>From<input name="min" type="number" step="any" defaultValue={f.min ?? ""} placeholder="any"/></label>
    <label>to<input name="max" type="number" step="any" defaultValue={f.max ?? ""} placeholder="any"/></label></Fragment>
    <button className="su-button su-small">Set</button>
  </form>;
}

/** The other things a suburb has to match. Each takes whole groups, or a range typed in. */
export default function Filters({view}:{view:View}) {
  const {filters,setFilters,places,by}=view;
  const replace=(id:string,next:Filter|null)=>setFilters(filters.flatMap(f=>f.id===id ? next ? [next] : [] : [f]));
  // The lens in view has its groups listed above, so only its typed range needs a card.
  const cards=filters.filter(f=>f.id!==by.id || !f.keys);
  return <div className={ui.filters}>
    <h3>{cards.length ? "And only where" : "Narrow it down"}</h3>
    {cards.map(f=>{
      const m=measures.get(f.id)!,counted=keep(places,filters,f.id),lens=lensOf(f.id);
      return <section key={f.id} aria-label={m.label+" filter"}>
        <p><strong>{m.id===ZONE ? "Largest zone" : m.label}</strong><small>{lens.name}</small>
          <button type="button" className="su-icon" aria-label={"Remove the "+lower(m.label)+" filter"} onClick={()=>replace(f.id,null)}><X size={17}/></button></p>
        <div className={ui.pills}>{groups(m).map(g=>{
          const n=counted.filter((p:Place)=>groupOf(m,p)===g.key).length,on=!!f.keys?.includes(g.key);
          return (n>0 || on) && <button key={g.key} type="button" aria-pressed={on} onClick={()=>setFilters(toggle(filters,f.id,g.key))}>
            <i style={{background:g.colour}} aria-hidden/>{g.label} <small>{n}</small></button>;
        })}</div>
        {m.id!==ZONE && <Range f={f} change={next=>replace(f.id,next)}/>}
      </section>;
    })}
    {filters.length<8 && <label className={ui.add}><span>Add a filter</span>
      <select value="" onChange={event=>{
        const m=measures.get(event.target.value);
        if (!m) return;
        // Starts with every group that has a reading, so nothing disappears until a group is taken out.
        const found=new Set(places.map(p=>groupOf(m,p)));
        setFilters([...filters.filter(f=>f.id!==m.id),{id:m.id,keys:groups(m).map(g=>g.key).filter(key=>key!==MISSING && found.has(key))}]);
      }}>
        <option value="">Choose what to match…</option>
        {lenses.map(lens=>{
          const list=lens.measures.filter(m=>m.id!==by.id && !filters.some(f=>f.id===m.id) && measured(places,m));
          return list.length>0 && <optgroup key={lens.id} label={lens.name}>{list.map(m=><option key={m.id} value={m.id}>{m.label}</option>)}</optgroup>;
        })}
      </select></label>}
  </div>;
}
