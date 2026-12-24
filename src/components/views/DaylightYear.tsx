"use client";

import { useState } from "react";
import { clock,clockAhead,daylight,months,type Spot } from "@/lib/sun";
import styles from "./sky.module.css";

/** Sunrise to sunset for each month, on the local clock. Works for any place in Australia, with or without a survey. */
export default function DaylightYear({place,state,start=5}:{place:Spot;state:string;start?:number}) {
  const [at,choose]=useState(start);
  const days=months.map((_,i)=>{const ahead=clockAhead(state,i);return ahead==null ? undefined : daylight(place,ahead,i);});
  const now=days[at];
  if (!now) return null;
  return <figure className={styles.year}>
    <p aria-live="polite"><strong>{now.hours.toFixed(1)} hours</strong> of daylight in the middle of {months[at]}, from {clock(now.from)} to {clock(now.to)}.
      The sun gets {Math.round(now.high)}° high.</p>
    <div><div className={styles.months}>
      {[6,12,18].map(h=><small key={h} style={{top:h/24*100+"%"}} aria-hidden>{clock(h)}</small>)}
      <div role="group" aria-label="Daylight by month">{days.map((d,i)=>d && <button key={i} type="button" aria-pressed={i===at} aria-label={months[i]+", "+d.hours.toFixed(1)+" hours"} onClick={()=>choose(i)}
        onPointerEnter={event=>{if (event.buttons===1) choose(i);}}><i style={{top:d.from/24*100+"%",height:d.hours/24*100+"%"}}/></button>)}</div></div>
      <div className={styles.names} aria-hidden>{months.map((m,i)=><span key={m} data-on={i===at}>{m.slice(0,3)}</span>)}</div></div>
  </figure>;
}
