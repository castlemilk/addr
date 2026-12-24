"use client";

import { useEffect,useLayoutEffect,useRef,type PointerEvent } from "react";

const clamp=(v:number,low:number,high:number)=>Math.max(low,Math.min(high,v));
const calm=()=>window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const useSettled=typeof window==="undefined" ? useEffect : useLayoutEffect;

/** One marker on a line of stops. It follows the hand, leans past the ends, carries a flick on and settles on a stop.
 * The position goes straight to CSS as --at, and each stop's nearness as --near, so moving never renders React. */
export function useGlide<T extends HTMLElement>(count:number,at:number,choose:(at:number)=>void) {
  const root=useRef<T>(null);
  const state=useRef({ at,to:at,speed:0,time:0,request:0,held:false,sent:at,trail:[] as [number,number][] });
  const latest=useRef(choose);
  useEffect(()=>{ latest.current=choose; });
  const last=count-1;

  function paint() {
    const {at}=state.current;
    root.current?.style.setProperty("--at",at.toFixed(4));
    root.current?.querySelectorAll<HTMLElement>("[data-stop]").forEach((stop,i)=>{
      const near=Math.max(0,1-Math.abs(i-at)/1.7);
      stop.style.setProperty("--near",(near*near*(3-2*near)).toFixed(3));
    });
  }
  function send(value:number) {
    const next=clamp(Math.round(value),0,last);
    if (next===state.current.sent) return;
    state.current.sent=next;
    latest.current(next);
  }
  function tick(now:number) {
    const s=state.current,step=s.time ? Math.min(.032,(now-s.time)/1000) : .016;
    const [pull,drag]=s.held ? [620,46] : [190,21];
    s.time=now;
    s.speed+=((s.to-s.at)*pull-s.speed*drag)*step;
    s.at=s.at+s.speed*step;
    if (s.at<-.4 || s.at>last+.4) { s.at=clamp(s.at,-.4,last+.4);s.speed=0; }
    if (!s.held && Math.abs(s.to-s.at)<.003 && Math.abs(s.speed)<.03) {
      Object.assign(s,{ at:s.to,speed:0,time:0,request:0 });
      paint();
      return;
    }
    paint();
    s.request=requestAnimationFrame(tick);
  }
  function go(to:number) {
    const s=state.current;
    s.to=to;
    if (calm()) {
      s.at=clamp(Math.round(to),0,last);
      s.speed=0;
      paint();
    } else if (!s.request) {
      s.time=0;
      s.request=requestAnimationFrame(tick);
    }
  }
  useSettled(()=>{
    const s=state.current;
    s.sent=at;
    if (!s.held && Math.round(s.to)!==at) go(at);
    else paint();
  });
  useEffect(()=>{
    const s=state.current;
    return ()=>{ cancelAnimationFrame(s.request);s.request=0; };
  },[]);

  const under=(event:PointerEvent)=>{
    const box=root.current?.getBoundingClientRect();
    return box?.width ? (event.clientX-box.left)/box.width*count-.5 : state.current.at;
  };
  function follow(event:PointerEvent) {
    const p=under(event);
    go(clamp(p<0 ? p*.3 : p>last ? last+(p-last)*.3 : p,-.35,last+.35));
    send(p);
  }
  return { root,jump(to:number) { const next=clamp(to,0,last);go(next);send(next); },drag:{
    onPointerDown(event:PointerEvent) {
      if (event.button) return;
      state.current.held=true;
      state.current.trail=[[event.timeStamp,event.clientX]];
      event.currentTarget.setPointerCapture(event.pointerId);
      follow(event);
    },
    onPointerMove(event:PointerEvent) {
      const s=state.current;
      if (!s.held) return;
      s.trail=[...s.trail.slice(-5),[event.timeStamp,event.clientX]];
      follow(event);
    },
    onPointerUp(event:PointerEvent) {
      const s=state.current;
      if (!s.held) return;
      s.held=false;
      const [start]=s.trail,end=s.trail[s.trail.length-1],width=root.current?.getBoundingClientRect().width || 1;
      const speed=end[0]>start[0] && event.timeStamp-end[0]<80 ? (end[1]-start[1])/(end[0]-start[0]) : 0;
      const stop=clamp(Math.round(under(event)+speed*170/width*count),0,last);
      go(stop);
      send(stop);
    },
    onPointerCancel() {
      state.current.held=false;
      go(clamp(Math.round(state.current.to),0,last));
    },
  } };
}
