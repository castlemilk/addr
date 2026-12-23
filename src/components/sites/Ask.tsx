import { useState } from "react";
import { ArrowRight, Flame, Flower2, Landmark, LandPlot, Mountain, Signpost, TreePine, Waves, type LucideIcon } from "lucide-react";
import { heatQuery } from "@/lib/sites/heat";
import { clearFilters, type SiteQuery, type SiteResults } from "@/lib/sites/types";
import styles from "./ask.module.css";

export type Asked={text:string;turn:number};

/** The question starts here. The filter panel reads it, and shows every value before any is applied. */
export function Ask({ask}:{ask:(text:string)=>void}) {
  const [text,setText]=useState("");
  return <form className={styles.ask} onSubmit={e=>{e.preventDefault();if (text.trim()) ask(text.trim());}}>
    <input type="text" aria-label="Describe the sites you want" maxLength={320} value={text} autoComplete="off"
      placeholder="Slope at least 10% and canopy below 15%" onChange={e=>setText(e.target.value)}/>
    <button aria-label="Read my question" title="Read my question" disabled={!text.trim()}><ArrowRight size={19} aria-hidden/></button>
  </form>;
}

type Start={title:string;icon:LucideIcon;values:Record<string,string>};
/** Ready searches this release can answer. One that needs a layer it lacks isn't offered. */
export function startsFor(data:Pick<SiteResults,"heatIndex"|"hydroIndex"|"planning">):Start[] {
  const code=(name:string)=>data.planning?.options.some(o=>o.code===name);
  return [
    {title:"Steep, with few trees",icon:Mountain,values:{minGrade:"10",canopyBelow:"10"}},
    ...(data.heatIndex ? [{title:"Warm block, little shade",icon:Flame,values:{...heatQuery,theme:"heat",detail:"heat"}}] : []),
    {title:"Over 1,000 m²",icon:LandPlot,values:{minLotM2:"1000"}},
    {title:"Might be a corner",icon:Signpost,values:{corner:"candidate"}},
    ...(data.hydroIndex ? [{title:"Within 30 m of mapped water",icon:Waves,values:{hydroLayer:"waterbodies",maxHydroDistanceM:"30"}}] : []),
    {title:"A wide nature strip",icon:Flower2,values:{minStripWidth:"6"}},
    ...(data.planning ? [{title:"Heritage listed",icon:Landmark,values:{heritage:"mapped"}}] : []),
    ...(code("BPA") ? [{title:"Bushfire prone",icon:TreePine,values:{planningCode:"BPA"}}] : []),
  ];
}
export function Starts({data,query,apply}:{data:SiteResults;query:SiteQuery;apply:(values:Record<string,string|null>,results?:boolean)=>void}) {
  const set=Object.keys(clearFilters).filter(k=>k!=="heatScope" && query[k as keyof SiteQuery]!=null);
  return <div className={styles.starts} role="group" aria-label="Ready searches">{startsFor(data).map(({title,icon:Icon,values})=>{
    const wanted=Object.keys(values).filter(k=>k in clearFilters);
    const on=set.length===wanted.length && wanted.every(k=>String(query[k as keyof SiteQuery])===values[k]);
    return <button key={title} aria-pressed={on} onClick={()=>apply(on ? clearFilters : {...clearFilters,...values},!on)}>
      <Icon size={16} aria-hidden/>{title}</button>;
  })}</div>;
}
