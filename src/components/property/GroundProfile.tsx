"use client";

import { useId } from "react";
import { ArrowDown, ArrowUp, MoveUpRight } from "lucide-react";
import { activeProfile, downhill, ELEVATION_NOTE, ELEVATION_SOURCE, profileDrop, type SiteElevation, type Transect } from "@/lib/elevation";
import styles from "./GroundProfile.module.css";

const metres=(value:number)=>value.toFixed(1)+" m";

function Trace({section,compact,at,inspect}:{
  section:Transect; compact:boolean; at:number; inspect?:(sample:number)=>void;
}) {
  const gradient=useId();
  const {length,samples}=section;
  const n=samples.length-1;
  const low=Math.min(...samples), high=Math.max(...samples);
  const delta=profileDrop(section);
  const rise=delta<0;
  const Direction=rise ? ArrowUp : ArrowDown;
  const x=(index:number)=>index/n*320;
  // Give a very gentle gradient some context rather than filling the chart with centimetres.
  const y=(index:number)=>45+(high/2+low/2-samples[index])*72/Math.max(1,high-low);
  const path="M"+samples.map((_,i)=>x(i).toFixed(2)+","+y(i).toFixed(2)).join(" L");
  const change=Math.abs(delta)<.05 ? "Under 0.1 m change" : metres(Math.abs(delta))+(rise ? " rise" : " fall");
  return <>
    <div className={styles.heading}>
      <strong>{Math.abs(delta)>=.05 && <Direction size={compact ? 17 : 23} aria-hidden/>}{change}</strong>
      <span>over {metres(length)}</span>
    </div>
    <div className={styles.ends}>
      <span><b>A</b> {metres(samples[0])}</span>
      <span>{metres(samples[n])} <b>B</b></span>
    </div>
    <div className={styles.graph}>
      <svg aria-hidden="true" viewBox="0 0 320 96" preserveAspectRatio="none">
        <defs><linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".27"/><stop offset="1" stopColor="currentColor" stopOpacity=".035"/>
        </linearGradient></defs>
        {[12,48,84].map(row=><path key={row} d={"M0 "+row+" H320"} stroke="currentColor" strokeOpacity=".22" strokeDasharray="3 4"/>)}
        <path d={path+" V96 H0 Z"} fill={"url(#"+gradient+")"}/>
        <path d={path} stroke="currentColor" strokeWidth="2.4" fill="none" vectorEffect="non-scaling-stroke"/>
        {!compact && <path d={"M"+x(at)+" 2 V96"} stroke="currentColor" strokeDasharray="3 3" vectorEffect="non-scaling-stroke"/>}
      </svg>
      {!compact && <>
        <i style={{left:100*at/n+"%",top:100*y(at)/96+"%"}}/>
        <input aria-label="Distance along ground profile" aria-valuetext={metres(at*length/n)+" from A, "+metres(samples[at])+" AHD"}
          type="range" min={0} max={n} value={at} onChange={e=>inspect?.(e.target.valueAsNumber)}/>
      </>}
    </div>
    {!compact && <div className={styles.reading}>
      <span>{metres(at*length/n)} from A</span><b>{metres(samples[at])} AHD</b>
    </div>}
  </>;
}

export default function GroundProfile({site,compact=false,selected,select,inspect,at=0}:{
  site:SiteElevation; compact?:boolean; selected?:string; select?:(key:string)=>void; inspect?:(sample:number)=>void; at?:number;
}) {
  const section=activeProfile(site,selected);
  const direction=downhill(site.bearing);
  const labels=site.profiles.map(p=>p.street ? "From street" : !direction ? "Across lot" : "Along slope");
  return <div className={styles.profile} data-compact={compact} aria-label="Elevation profile" role="group">
    {!compact && <div className={styles.summary}>
      <span>Land slope<b>{site.grade.toFixed(1)}%</b></span>
      <span>Downhill<b>{direction ? <><MoveUpRight size={16} style={{transform:"rotate("+(site.bearing!-45)+"deg)"}}/>{direction}</> : "Unclear"}</b></span>
      <span>Lot range<b>{metres(site.high-site.low)}</b></span>
    </div>}
    {!compact && labels.length>1 && select && <div className={styles.switcher}>
      {labels.map((label,i)=><button type="button" key={label} aria-pressed={section===site.profiles[i]}
        onClick={()=>select("profile-"+i)}>{label}</button>)}
    </div>}
    {section && <>
      <div className={styles.from}>{section.street
        ? "From the "+section.street.toLowerCase().replace(/\b\w/g,v=>v.toUpperCase())+" boundary"
        : "Across the lot"+(direction ? " toward "+direction : "")}</div>
      <Trace at={at} section={section} compact={compact} inspect={inspect}/>
    </>}
    <div className={styles.note}>
      {compact ? <>
        {!section && <>{metres(site.low)} to {metres(site.high)} · </>}
        {direction && <>Downhill {direction} · </>} <a href={ELEVATION_SOURCE} target="_blank" rel="noreferrer">Vicmap</a> · 1970s–80s · m AHD
      </> : <>
        Ground spans {metres(site.low)} to {metres(site.high)} above Australian Height Datum (AHD).
        {" "}{site.high-site.low<1 && "Differences under a metre may be within the mapping uncertainty. "}
        {ELEVATION_NOTE} {section && "The profile exaggerates height for readability."}
      </>}
    </div>
  </div>;
}
