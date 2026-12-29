"use client";

import { useState,type ReactNode } from "react";
import Link from "next/link";
import { Download } from "lucide-react";
import { groups,lensOf,lower,measures,MISSING,ZONE,zones,type Measure } from "@/lib/council/lenses";
import { creditsFor,inWords } from "@/lib/council/credits";
import { lensPath } from "@/lib/council/paths";
import { counted,sheet,split,total,type Detail,type Beside as NextTo,type Place } from "@/lib/council/model";
import { count,date,number } from "@/lib/suburbs/format";
import Credits from "./Credits";
import { reading } from "./CouncilMap";
import type { View } from "./useLens";
import Wide from "./Wide";
import ui from "./sections.module.css";

export function Part({title,note,action,tone,id,children}:{title:string;note?:ReactNode;action?:ReactNode;tone?:boolean;id?:string;children:ReactNode}) {
  return <section className={ui.part} data-tone={tone} id={id}><header><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{action}</header>{children}</section>;
}

const FIRST=12;
export function Table({view,shown,detail}:{view:View;shown:Place[];detail:Detail}) {
  const {by,filters,lens}=view,[chosen,setSort]=useState("name"),[every,setEvery]=useState(false);
  const others=[...new Set([...lens.measures.filter(m=>m.id!==ZONE),...filters.flatMap(f=>measures.get(f.id) ?? [])])].filter(m=>m!==by),columns=[by,...others];
  // A column goes when its filter does, and its order with it.
  const sort=chosen==="people" || columns.some(m=>m.id===chosen) ? chosen : "name",order=measures.get(sort),rows=[...shown];
  if (sort==="people") rows.sort((a,b)=>(b.people ?? -1)-(a.people ?? -1));
  else if (order && order.id!==ZONE) rows.sort((a,b)=>(b.figures[sort] ?? -Infinity)-(a.figures[sort] ?? -Infinity));
  function save() {
    const {council:c,createdAt}=detail;
    const file=new Blob([sheet(c,rows,["addr, council view of "+c.name+" "+c.state+", suburb register of "+date(createdAt)+".",
      ...creditsFor([...measures.keys(),"areas"],[detail.found]).map(credit=>inWords(credit)+"."),"Shares of land and overlays describe a whole suburb. Check a lot with the planning authority."])],{type:"text/csv;charset=utf-8"});
    const link=document.createElement("a");
    link.href=URL.createObjectURL(file);link.download="addr-"+c.slug+"-suburbs.csv";link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }
  return <Part tone id="suburbs" title={count(shown.length,"suburb")+" in view"} note={<>{lens.name}, and anything you filtered by. Each name opens the suburb’s own page.</>}
    action={<div className={ui.tools}><label className={ui.choose}><span>Order</span><select value={sort} onChange={event=>setSort(event.target.value)}><option value="name">Name</option><option value="people">People</option>
      {columns.filter(m=>m.id!==ZONE).map(m=><option key={m.id} value={m.id}>{m.label}</option>)}</select></label>
      <button type="button" className={ui.save} disabled={!shown.length} onClick={save}><Download size={17} aria-hidden/>Spreadsheet</button></div>}>
    {rows.length ? <><Wide label="Suburbs in view"><table className={ui.list}>
      <thead><tr><th scope="col">Suburb</th><th scope="col" data-on>{by.label}</th><th scope="col">People</th><th scope="col">Homes</th>{others.map(m=><th key={m.id} scope="col">{m.label}</th>)}</tr></thead>
      <tbody>{(every ? rows : rows.slice(0,FIRST)).map(p=>{const cell=(m:Measure)=><td key={m.id} data-none={m.id!==ZONE && p.figures[m.id]==null} data-on={m===by}>{reading(m,p)}</td>;return <tr key={p.sal}><th scope="row"><Link href={p.path} prefetch={false}>{p.name}</Link>{p.also.length>0 && <small>{Math.round(p.share*100)}% here</small>}</th>
        {cell(by)}<td>{number(p.people)}</td><td>{number(p.homes)}</td>{others.map(cell)}</tr>;})}</tbody></table></Wide>
      {rows.length>FIRST && <button type="button" className={ui.more} aria-expanded={every} onClick={()=>setEvery(!every)}>{every ? "Show fewer" : "Show all "+rows.length}</button>}</> :
      <p className={ui.none}>No suburb matches the filters above.</p>}
    <Credits of={[...columns.map(m=>m.id),"people"]} found={[detail.found]}/>
  </Part>;
}

type Band={key:string;label:string;colour:string;part:number};
/** How a council's people split between a measure's groups. For zones it is how the land splits, which every suburb adds to. */
export function bands(places:Place[],m:Measure):Band[] {
  if (m.id===ZONE) {
    const mapped=places.filter(p=>p.mix),land=mapped.reduce((sum,p)=>sum+p.areaKm2*p.share,0);
    return land ? zones.map(([key,label,colour])=>({key,label,colour,part:mapped.reduce((sum,p)=>sum+p.areaKm2*p.share*(p.mix?.[key] ?? 0),0)/land})).filter(b=>b.part>=.3) : [];
  }
  const all=total(places).people,found=split(places,m);
  return all ? groups(m).map(g=>({...g,part:total(found.get(g.key) ?? []).people/all*100})).filter(b=>b.part>=.3) : [];
}
export function Stack({list}:{list:Band[]}) {
  return <div className={ui.stack} role="img" aria-label={list.map(b=>b.label+" "+number(b.part)+"%").join(", ")}>{list.map(b=>
    <span key={b.key} style={{flexGrow:b.part,background:b.colour}} title={b.label+", "+number(b.part)+"%"} data-dark={["#5a55a8","#96527f","#3f8a68","#8583cd","#54509f","#2b2868"].includes(b.colour)}>{b.part>=8 && number(b.part)+"%"}</span>)}</div>;
}
export function Key({lists}:{lists:Band[][]}) {
  const seen=new Map(lists.flat().map(b=>[b.key,b]));
  const order=[...zones.map(([key])=>key as string),"0","1","2","3","4","5",MISSING];
  return <ul className={ui.key}>{order.flatMap(key=>{const b=seen.get(key);return b ? [<li key={key}><i style={{background:b.colour}} aria-hidden/>{b.label}</li>] : [];})}</ul>;
}
export function Beside({by,council,near,tone}:{by:Measure;council:NextTo;near:NextTo[];tone?:boolean}) {
  const rows=[council,...near].map(c=>({c,list:bands(c.places,by)}));
  if (rows.length<2) return null;
  return <Part tone={tone} title={council.name+" and the councils next door"} note={by.id===ZONE ? "All the land in each council, by zone." : "Where people live in each council, by their suburb’s "+lower(by.label)+"."}>
    <div className={ui.beside}>{rows.map(({c,list},i)=><div key={c.code} data-here={i===0}><p>{i ? <Link href={lensPath(c,lensOf(by.id).id,{by:by.id})} prefetch={false}>{c.name}</Link> : <strong>{c.name}</strong>}<small>{counted(c.places,"people",total(c.places).people)} people</small></p>
      {list.some(b=>b.key!==MISSING) ? <Stack list={list}/> : <p className={ui.gap}>No readings here</p>}</div>)}</div>
    <Key lists={rows.map(r=>r.list)}/>
    <Credits of={[by.id,"people"]} found={rows.map(r=>r.c.found)}/>
  </Part>;
}
