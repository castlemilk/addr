"use client";

import Link from "next/link";
import { useEffect, useRef, useState, useSyncExternalStore, type MouseEvent, type PointerEvent } from "react";
import { Pause, Play } from "lucide-react";
import { COUNCILS } from "@/lib/council/links";
import { FIELDWORK_URL } from "@/lib/fieldwork-url";
import { useHomeCount } from "@/lib/homes/client";
import { daylightFonts } from "@/lib/daylight-fonts";
import type { StreetPicture } from "@/lib/footer/picture";
import { AddrMark } from "./AddrMark";
import Company from "./Company";
import styles from "./SiteFooter.module.css";

const groups:[string,[string,string][]][]=[
  ["Look up",[["Find an address","/#search"],["Property reports","/?open=report#search"],
    ["How a roof is measured","/measured"],["Photo history","/?open=history#search"],["Property map","/map"],["Saved places","/reports"]]],
  ["Suburbs",[["Suburb profiles","/suburbs"],["Mooroolbark from above","/suburbs/vic/mooroolbark/above"],["Mooroolbark register","/mooroolbark"],["Local brief","/brief"],
    ["Weekly digest","/brief/weekly"],["Community","/community"]]],
  ["Plan",[["Find sites","/explore?view=sites"],["Compare properties","/explore?view=area"],
    ["Property explorer","/explore"],["For councils",COUNCILS],["Fieldwork",FIELDWORK_URL]]],
  ["Look around",[["Everything addr does","/everything"],["Data layers","/everything#layers"],["3D Studio","/everything#studio"],["Heat, wind and flooding","/everything#scenarios"]]],
];

const START=15.5;
// A drag across the full width moves the sun through this many hours.
const REACH=15.8;
const clock=(hour:number)=>{
  const h=Math.floor(hour)%24,m=Math.round(hour%1*60);
  return (h%12 || 12)+(m ? ":"+String(m).padStart(2,"0") : "")+(h<12 ? " am" : " pm");
};

const STILL="(prefers-reduced-motion: reduce)";
function watchMotion(change:()=>void) {
  const query=window.matchMedia(STILL);
  query.addEventListener("change",change);
  return ()=>query.removeEventListener("change",change);
}

/** The footer on every public page: links to each part of addr above a Mooroolbark
 * street that follows the sun. A sideways drag moves the sun. Keyboard users get
 * a pause button and an hour slider, which show once one of them has focus. */
export default function SiteFooter({ onFindAddress }:{ onFindAddress?:(event:MouseEvent<HTMLAnchorElement>)=>void }) {
  const box=useRef<HTMLElement>(null),text=useRef<HTMLDivElement>(null),canvas=useRef<HTMLCanvasElement>(null);
  const picture=useRef<StreetPicture>(undefined);
  const drag=useRef<{ x:number;y:number;hour:number;active:boolean }>(undefined);
  const homes=useHomeCount();
  const [hour,setHour]=useState(START);
  const [night,setNight]=useState(false);
  const [paused,setPaused]=useState(false);
  const still=useSyncExternalStore(watchMotion,()=>window.matchMedia(STILL).matches,()=>false);
  const moving=!paused && !still,run=useRef(moving);

  useEffect(()=>{
    run.current=moving;
    picture.current?.move(moving);
  },[moving]);

  // The drawing code and its outlines load only when the footer is close.
  useEffect(()=>{
    const element=box.current;
    if (!element) return;
    let gone=false;
    const near=new IntersectionObserver(async entries=>{
      if (!entries.some(entry=>entry.isIntersecting)) return;
      near.disconnect();
      const {StreetPicture}=await import("@/lib/footer/picture");
      const context=canvas.current?.getContext("2d");
      if (gone || !context || !text.current || !canvas.current) return;
      picture.current=new StreetPicture(element,text.current,canvas.current,context,START,run.current,(hour,night)=>{
        setHour(hour);
        setNight(night);
      });
    },{ rootMargin:"600px" });
    near.observe(element);
    return ()=>{
      gone=true;
      near.disconnect();
      picture.current?.dispose();
      picture.current=undefined;
    };
  },[]);

  function down(event:PointerEvent) {
    if (event.button || !picture.current || (event.target as Element).closest("a,button,input,label")) return;
    drag.current={ x:event.clientX,y:event.clientY,hour:picture.current.now,active:false };
  }
  function move(event:PointerEvent<HTMLElement>) {
    const {left,width}=event.currentTarget.getBoundingClientRect(),from=drag.current;
    if (event.pointerType==="mouse") picture.current?.look(((event.clientX-left)/width-.5)*2);
    if (!from) return;
    const dx=event.clientX-from.x;
    if (!from.active) {
      // Up and down still scrolls the page.
      if (Math.abs(dx)<7 || Math.abs(dx)<Math.abs(event.clientY-from.y)) return;
      from.active=true;
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    // East is on the right, so the afternoon is to the left.
    picture.current?.seek(from.hour-dx/width*REACH);
  }
  const end=()=>{ drag.current=undefined; };

  return <footer ref={box} className={styles.footer+" "+daylightFonts} data-daylight={night ? "night" : undefined}
    onPointerDown={down} onPointerMove={move} onPointerUp={end} onPointerCancel={end} onPointerLeave={()=>picture.current?.look(0)}>
    <canvas ref={canvas} aria-hidden="true"/>
    <div ref={text} className={styles.text}>
      <div className={styles.columns}>
        <div className={styles.about}>
          <Link className={styles.brand} href="/" aria-label="addr home"><AddrMark size={34}/>addr</Link>
          <p>See the light, the ground and the street before you move.</p>
        </div>
        {groups.map(([name,links])=><nav key={name} aria-label={name}>
          <strong>{name}</strong>
          {(homes && name==="Look up" ? [...links,["Homes for sale","/homes"]] : links).map(([label,href])=>href==="/#search" && onFindAddress
            ? <a key={href} href="#search" onClick={onFindAddress}>{label}</a>
            : <Link key={href} href={href} prefetch={false}>{label}</Link>)}
        </nav>)}
      </div>
      <div className={styles.end}><p>Coverage varies by location. Model measurements are estimates. The picture repeats estimated
        roof and tree outlines from two Mooroolbark blocks, with the sun of 15 January. Vicmap © State of Victoria (DTP), CC BY 4.0.</p>
        <Company/></div>
    </div>
    <div className={styles.controls}>
      <button type="button" disabled={still} onClick={()=>setPaused(!paused)} aria-label={moving ? "Pause the footer picture" : "Play the footer picture"}>
        {moving ? <Pause size={18} aria-hidden/> : <Play size={18} aria-hidden/>}
      </button>
      <output>{clock(hour)}</output>
      <input type="range" min={5} max={22} step={.25} value={Math.max(5,Math.min(22,hour))} aria-label="Hour of the day"
        aria-valuetext={clock(hour)} onChange={event=>picture.current?.seek(Number(event.target.value))}/>
    </div>
  </footer>;
}
