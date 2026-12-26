"use client";

import { useState,type ReactNode } from "react";
import Link from "next/link";
import { ArrowRight,Download } from "lucide-react";
import { groups,lenses,measures,MISSING,ZONE,zones,type Group,type Measure } from "@/lib/council/lenses";
import { councilPath } from "@/lib/council/links";
import { about,findings,measured,sheet,split,total,type Detail,type Finding,type Place,type Sum } from "@/lib/council/model";
import { count,date,number } from "@/lib/suburbs/format";
import Reel from "../shell/Reel";
import { MiniMap,reading } from "./CouncilMap";
import type { View } from "./useLens";
import ui from "./sections.module.css";

export function Part({title,note,action,tone,id,children}:{title:string;note?:ReactNode;action?:ReactNode;tone?:boolean;id?:string;children:ReactNode}) {
  return <section className={ui.part} data-tone={tone} id={id}><header><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{action}</header>{children}</section>;
}
export function Choose({label,value,change,without}:{label:string;value:string;change:(id:string)=>void;without?:string}) {
  return <label className={ui.choose}><span>{label}</span><select value={value} onChange={event=>change(event.target.value)}>
    {lenses.map(lens=><optgroup key={lens.id} label={lens.name}>{lens.measures.filter(m=>m.id!==without).map(m=><option key={m.id} value={m.id}>{m.label}</option>)}</optgroup>)}</select></label>;
}
const lower=(m:Measure)=>m.id===ZONE ? "largest zone" : /^(ABS|GP)/.test(m.label) ? m.label : m.label[0].toLowerCase()+m.label.slice(1);

const units:[keyof Sum,string][]=[["people","People"],["homes","Homes"],["places","Suburbs"]];
/** Two measures at once. Each square is the suburbs in both groups, and pressing it keeps only those. */
export function Crossed({view,shown}:{view:View;shown:Place[]}) {
  const {by,and,filters}=view,[unit,setUnit]=useState<keyof Sum>("people");
  const across=split(shown,and),down=split(shown,by),columns=groups(and).filter(g=>across.has(g.key)),rows=groups(by).filter(g=>down.has(g.key));
  const cells=rows.map(row=>{const inside=split(down.get(row.key) ?? [],and);return columns.map(column=>total(inside.get(column.key) ?? []));});
  const most=Math.max(1,...cells.flat().map(c=>c[unit])),say=(n:number)=>unit==="places" ? number(n) : number(about(n));
  const choose=(row:Group,column:Group)=>view.setFilters([...filters.filter(f=>f.id!==by.id && f.id!==and.id),{id:by.id,keys:[row.key]},{id:and.id,keys:[column.key]}]);
  return <Part tone title="Two lenses at once" note={<>Each square is the suburbs that are in both groups. Press one to keep only those.</>}
    action={<div className={ui.tools}><Choose label="Set against" value={and.id} change={view.setAnd} without={by.id}/>
      <div className={ui.units} role="group" aria-label="Count">{units.map(([key,label])=><button key={key} type="button" aria-pressed={unit===key} onClick={()=>setUnit(key)}>{label}</button>)}</div></div>}>
    {shown.length ? <div className={ui.scroll} tabIndex={0} role="region" aria-label={by.label+" against "+lower(and)}><table className={ui.cross}>
      <thead><tr><th scope="col">{by.id===ZONE ? "Largest zone" : by.label}</th><th scope="colgroup" colSpan={columns.length}>{and.id===ZONE ? "Largest zone" : and.label}</th><th/></tr>
        <tr><td/>{columns.map(g=><th key={g.key} scope="col">{g.label}</th>)}<th scope="col">All</th></tr></thead>
      <tbody>{rows.map((row,i)=><tr key={row.key}><th scope="row"><i style={{background:row.colour}} aria-hidden/>{row.label}</th>
        {columns.map((column,j)=>{
          const cell=cells[i][j],value=cell[unit],depth=cell.places ? .1+.9*Math.sqrt(value/most) : 0;
          return <td key={column.key}>{cell.places>0 ? <button type="button" data-deep={depth>.55} style={{background:"rgba(84,80,159,"+depth.toFixed(2)+")"}} onClick={()=>choose(row,column)}
            aria-label={row.label+" and "+column.label+": "+say(value)+" "+unit.replace("places","suburbs")}>{say(value)}</button> : <span aria-label="None">·</span>}</td>;
        })}<td><strong>{say(total(down.get(row.key) ?? [])[unit])}</strong></td></tr>)}</tbody></table></div> :
      <p className={ui.none}>No suburb matches the filters above.</p>}
  </Part>;
}

function Card({f,view,close}:{f:Finding;view:View;close:()=>void}) {
  return <article className={ui.finding}><strong>{f.figure}</strong><p>{f.text}</p>
    {f.names && <p className={ui.names}>{f.names.slice(0,5).map((p,i)=><span key={p.sal}>{i>0 && ", "}<Link href={p.path} prefetch={false}>{p.name}</Link></span>)}{f.names.length>5 && " and "+(f.names.length-5)+" more"}</p>}
    <button type="button" onClick={()=>{view.setBy(f.by);if (f.where) view.setFilters([f.where]);close();}}>{f.where ? "Show only these" : "See it on the map"}<ArrowRight size={16} aria-hidden/></button></article>;
}
export function StandsOut({view,detail}:{view:View;detail:Detail}) {
  const list=findings(view.places);
  if (!list.length) return null;
  const back=()=>document.getElementById("lens-map")?.scrollIntoView({block:"start",behavior:window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
  return <Part title={"What stands out in "+detail.council.name} note="Counted from each suburb as a whole, so read these as places to look closer.">
    <Reel label="What stands out" noun="findings" width={318} strip={list.flatMap(f=>{const m=measures.get(f.by);return m ? [<MiniMap key={f.id} places={view.places} outline={detail.outline} measure={m} near/>] : [];})}>{list.map(f=><Card key={f.id} f={f} view={view} close={back}/>)}</Reel>
  </Part>;
}

const FIRST=12;
export function Table({view,shown,detail}:{view:View;shown:Place[];detail:Detail}) {
  const {by,and,lens}=view,[sort,setSort]=useState("name"),[every,setEvery]=useState(false);
  const columns=[...new Set([by,...lens.measures.filter(m=>m.id!==ZONE),and])];
  const order=measures.get(sort),rows=[...shown];
  if (sort==="people") rows.sort((a,b)=>(b.people ?? -1)-(a.people ?? -1));
  else if (order && order.id!==ZONE) rows.sort((a,b)=>(b.figures[sort] ?? -Infinity)-(a.figures[sort] ?? -Infinity));
  function save() {
    const {council:c,createdAt}=detail;
    const file=new Blob([sheet(c,rows,["addr, council view of "+c.name+" "+c.state+", suburb register of "+date(createdAt)+".","People and homes: Australian Bureau of Statistics, 2021 Census, CC BY 4.0.",
      ...lenses.map(l=>l.name+": "+l.from+"."),"Shares of land and overlays describe a whole suburb. Check a lot with the planning authority."])],{type:"text/csv;charset=utf-8"});
    const link=document.createElement("a");
    link.href=URL.createObjectURL(file);link.download="addr-"+c.slug+"-suburbs.csv";link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }
  return <Part tone id="suburbs" title={count(shown.length,"suburb")+" in view"} note={<>{lens.name}, {lower(and)} and the counts behind them. Each name opens the suburb’s own page.</>}
    action={<div className={ui.tools}><label className={ui.choose}><span>Order</span><select value={sort} onChange={event=>setSort(event.target.value)}><option value="name">Name</option><option value="people">People</option>
      {columns.filter(m=>m.id!==ZONE).map(m=><option key={m.id} value={m.id}>{m.label}</option>)}</select></label>
      <button type="button" className={ui.save} disabled={!shown.length} onClick={save}><Download size={17} aria-hidden/>Spreadsheet</button></div>}>
    {rows.length ? <><div className={ui.scroll} tabIndex={0} role="region" aria-label="Suburbs in view"><table className={ui.list}>
      <thead><tr><th scope="col">Suburb</th><th scope="col">People</th><th scope="col">Homes</th>{columns.map(m=><th key={m.id} scope="col" data-on={m===by}>{m.label}</th>)}</tr></thead>
      <tbody>{(every ? rows : rows.slice(0,FIRST)).map(p=><tr key={p.sal}><th scope="row"><Link href={p.path} prefetch={false}>{p.name}</Link>{p.also.length>0 && <small>{Math.round(p.share*100)}% here</small>}</th>
        <td>{number(p.people)}</td><td>{number(p.homes)}</td>{columns.map(m=><td key={m.id} data-none={m.id!==ZONE && p.figures[m.id]==null} data-on={m===by}>{reading(m,p)}</td>)}</tr>)}</tbody></table></div>
      {rows.length>FIRST && <button type="button" className={ui.more} aria-expanded={every} onClick={()=>setEvery(!every)}>{every ? "Show fewer" : "Show all "+rows.length}</button>}</> :
      <p className={ui.none}>No suburb matches the filters above.</p>}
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
export function Beside({view,detail}:{view:View;detail:Detail}) {
  const {by}=view,rows=[{...detail.council,places:detail.places},...detail.beside].map(c=>({c,list:bands(c.places,by)}));
  if (rows.length<2) return null;
  const query="?by="+by.id;
  return <Part title="Beside the councils next door" note={by.id===ZONE ? "All the land in each council, by zone." : "Where people live in each council, by their suburb’s "+lower(by)+"."}>
    <div className={ui.beside}>{rows.map(({c,list},i)=><div key={c.code} data-here={i===0}><p>{i ? <Link href={councilPath(c)+query} prefetch={false}>{c.name}</Link> : <strong>{c.name}</strong>}<small>{number(about(total(c.places).people))} people</small></p>
      {list.some(b=>b.key!==MISSING) ? <Stack list={list}/> : <p className={ui.gap}>No readings here</p>}</div>)}</div>
    <Key lists={rows.map(r=>r.list)}/>
  </Part>;
}

/** What each lens rests on in this council. */
export function Known({detail}:{detail:Detail}) {
  const {places}=detail;
  return <Part tone id="sources" title="What each lens can see here" note="Suburbs in this council with a reading. The rest stay marked as no reading.">
    <ul className={ui.known}>{lenses.map(lens=>{
      const rows=lens.measures.map(m=>measured(places,m)),low=Math.min(...rows),high=Math.max(...rows);
      return <li key={lens.id}><p><strong>{lens.name}</strong><b>{low===high ? high : low+" to "+high} of {places.length}</b></p><span aria-hidden><i style={{width:high/places.length*100+"%"}}/><i style={{width:low/places.length*100+"%"}}/></span>
        <small>{lens.from}. {lens.gap}</small></li>;
    })}</ul>
    <p className={ui.dated}>Suburb register of {date(detail.createdAt)}. Council areas are the 2024 ABS ones. <Link href="/suburbs#sources" prefetch={false}>All sources</Link></p>
  </Part>;
}
