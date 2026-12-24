"use client";

import { useEffect,useRef,useState,type CSSProperties,type KeyboardEvent,type ReactNode } from "react";
import { useGlide } from "./useGlide";
import styles from "./track.module.css";

/** `picture` is what stands at the stop. `say` is read out, and shown underneath unless the track has its own words. */
export type Stop={label:string;name:string;say:string;picture:ReactNode;gap?:boolean};

/** A line of stops with one marker. Slide, press, or use the arrow keys. `play` walks along it. */
export default function Track({label,stops,at,choose,play,every=1,children}:{
  label:string;stops:Stop[];at:number;choose:(at:number)=>void;play?:number;every?:number;children?:ReactNode;
}) {
  const {root,drag,jump}=useGlide<HTMLDivElement>(stops.length,at,choose);
  const [playing,setPlaying]=useState(false);
  const [start]=useState(at); // where the marker stands before the first paint. After that useGlide moves it.
  const last=stops.length-1,now=stops[at] ?? stops[0];
  const step=useRef(()=>{});
  useEffect(()=>{
    step.current=()=>{ if (at>=last) setPlaying(false);else jump(at+1); };
  });
  useEffect(()=>{
    if (!playing || !play) return;
    const timer=setInterval(()=>step.current(),play);
    return ()=>clearInterval(timer);
  },[playing,play]);
  function key(event:KeyboardEvent) {
    const far=Math.max(2,Math.round(stops.length/6));
    const to={ArrowRight:at+1,ArrowUp:at+1,ArrowLeft:at-1,ArrowDown:at-1,PageUp:at+far,PageDown:at-far,Home:0,End:last}[event.key];
    if (to==null) return;
    event.preventDefault();
    setPlaying(false);
    jump(to);
  }
  return <figure className={styles.track} data-many={stops.length>12} data-tight={stops.length>5} style={{"--count":stops.length,"--at":start} as CSSProperties}>
    {play && <button type="button" className={styles.play} onClick={()=>{
      if (!playing && at>=last) jump(0);
      setPlaying(!playing);
    }}>{playing ? "Pause" : at>=last ? "Play again" : "Play"}</button>}
    <div ref={root} className={styles.run} role="slider" tabIndex={0} aria-label={label} aria-valuemin={0} aria-valuemax={last} aria-valuenow={at}
      aria-valuetext={now.name+". "+now.say} onKeyDown={key} {...drag} onPointerDown={event=>{setPlaying(false);drag.onPointerDown(event);}}>
      <div className={styles.pictures} aria-hidden>{stops.map((stop,i)=><span key={i} data-stop data-gap={stop.gap}>{stop.picture}</span>)}</div>
      <div className={styles.line} aria-hidden>{stops.map((_,i)=><i key={i} data-past={i<=at}/>)}<b/></div>
      <div className={styles.labels} aria-hidden>{stops.map((stop,i)=><small key={i} data-hidden={i%every!==0 || Math.abs(i-at)<(stops.length>8 ? 2 : 1)}>{stop.label}</small>)}<em>{now.label}</em></div>
    </div>
    <figcaption aria-live={playing ? "off" : "polite"}>{children ?? now.say}</figcaption>
  </figure>;
}
