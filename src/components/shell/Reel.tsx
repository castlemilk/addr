"use client";

import { Children, useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent, type CSSProperties, type ReactNode } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import styles from "./Reel.module.css";

const calm=()=>window.matchMedia("(prefers-reduced-motion: reduce)").matches;
type Drag={ x:number;left:number;active:boolean;trail:[number,number][] };

/** A row of cards that moves sideways by drag, swipe, wheel, button or keyboard.
 * The strip below shows every card at once, with a frame around the ones in view. */
export default function Reel({ label,noun,width=250,strip,children }:{
  label:string;noun:string;width?:number;strip?:ReactNode[];children:ReactNode;
}) {
  const id=useId();
  const root=useRef<HTMLDivElement>(null),row=useRef<HTMLUListElement>(null);
  const drag=useRef<Drag>(undefined),hold=useRef<number>(undefined),blocked=useRef(false);
  const cards=Children.toArray(children);
  const [seen,setSeen]=useState<[number,number]>([1,1]);
  const [ends,setEnds]=useState({ start:true,end:false,fits:false });

  useEffect(()=>{
    const list=row.current;
    if (!list || !root.current) return;
    const frame=root.current;
    let request=0;
    function read() {
      request=0;
      if (!list) return;
      const {scrollWidth,clientWidth,scrollLeft}=list,spare=scrollWidth-clientWidth;
      frame.style.setProperty("--at",(scrollLeft/scrollWidth*100).toFixed(2)+"%");
      frame.style.setProperty("--span",Math.min(100,clientWidth/scrollWidth*100).toFixed(2)+"%");
      const middle=scrollLeft+clientWidth/2,visible:number[]=[];
      Array.from(list.children).forEach((card,i)=>{
        const {offsetLeft,offsetWidth}=card as HTMLElement;
        const centre=offsetLeft-list.offsetLeft+offsetWidth/2;
        if (Math.abs(centre-middle)<=clientWidth/2) visible.push(i+1);
      });
      if (visible.length) setSeen(old=>old[0]===visible[0] && old[1]===visible[visible.length-1] ? old : [visible[0],visible[visible.length-1]]);
      const next={ start:scrollLeft<4,end:scrollLeft>spare-4,fits:spare<4 };
      setEnds(old=>old.start===next.start && old.end===next.end && old.fits===next.fits ? old : next);
    }
    const soon=()=>{ request||=requestAnimationFrame(read); };
    const watch=new ResizeObserver(soon);
    watch.observe(list);
    list.addEventListener("scroll",soon,{ passive:true });
    return ()=>{
      cancelAnimationFrame(request);
      watch.disconnect();
      list.removeEventListener("scroll",soon);
    };
  },[cards.length]);

  function settle(left:number) {
    const list=row.current;
    if (!list) return;
    const stops=Array.from(list.children,card=>(card as HTMLElement).offsetLeft-list.offsetLeft);
    const nearest=stops.reduce((best,stop)=>Math.abs(stop-left)<Math.abs(best-left) ? stop : best,0);
    list.scrollTo({ left:nearest,behavior:calm() ? "auto" : "smooth" });
  }
  function release() {
    // Snapping returns once the glide has finished.
    window.setTimeout(()=>{
      blocked.current=false;
      row.current?.removeAttribute("data-drag");
    },calm() ? 0 : 420);
  }
  const step=(way:number)=>{
    const list=row.current;
    if (list) settle(list.scrollLeft+way*Math.max(width,list.clientWidth*.8));
  };

  // Touch keeps the browser's own scrolling. Only a mouse needs help to drag.
  function down(event:PointerEvent<HTMLUListElement>) {
    if (event.pointerType!=="mouse" || event.button) return;
    drag.current={ x:event.clientX,left:event.currentTarget.scrollLeft,active:false,trail:[[event.timeStamp,event.clientX]] };
  }
  function move(event:PointerEvent<HTMLUListElement>) {
    const from=drag.current;
    if (!from) return;
    if (!from.active && Math.abs(event.clientX-from.x)>6) {
      from.active=blocked.current=true;
      event.currentTarget.dataset.drag="";
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    if (!from.active) return;
    from.trail=[...from.trail.slice(-5),[event.timeStamp,event.clientX]];
    event.currentTarget.scrollLeft=from.left-(event.clientX-from.x);
  }
  function up(event:PointerEvent<HTMLUListElement>) {
    const from=drag.current;
    drag.current=undefined;
    if (!from?.active) return;
    const [start]=from.trail,last=from.trail[from.trail.length-1];
    const speed=last[0]>start[0] ? (last[1]-start[1])/(last[0]-start[0]) : 0;
    settle(event.currentTarget.scrollLeft-speed*240);
    release();
  }
  function cancel() {
    if (drag.current?.active) release();
    drag.current=undefined;
  }

  function slide(event:PointerEvent<HTMLDivElement>) {
    const list=row.current,{left,width:span}=event.currentTarget.getBoundingClientRect();
    if (!list || hold.current===undefined || !span) return;
    list.dataset.drag="";
    list.scrollLeft=((event.clientX-left)/span-hold.current)*list.scrollWidth;
  }
  function grab(event:PointerEvent<HTMLDivElement>) {
    const list=row.current,{left,width:span}=event.currentTarget.getBoundingClientRect();
    if (!list || !span || event.button) return;
    const at=(event.clientX-left)/span,start=list.scrollLeft/list.scrollWidth,size=list.clientWidth/list.scrollWidth;
    hold.current=at>start && at<start+size ? at-start : size/2;
    event.currentTarget.setPointerCapture(event.pointerId);
    slide(event);
  }
  function drop() {
    if (hold.current===undefined) return;
    hold.current=undefined;
    if (row.current) settle(row.current.scrollLeft);
    release();
  }
  function key(event:KeyboardEvent) {
    const way={ ArrowRight:1,ArrowLeft:-1 }[event.key];
    if (!way) return;
    event.preventDefault();
    step(way*.4);
  }

  const range=seen[0]===seen[1] ? String(seen[0]) : seen[0]+" to "+seen[1];
  return <div ref={root} className={styles.reel} data-fits={ends.fits} style={{ "--card":width+"px" } as CSSProperties}>
    <ul id={id} ref={row} aria-label={label} tabIndex={0} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={cancel}
      onDragStart={event=>event.preventDefault()} onClickCapture={event=>{
        if (!blocked.current) return;
        event.preventDefault();
        event.stopPropagation();
      }}>
      {cards.map((card,i)=><li key={i}>{card}</li>)}
    </ul>
    <div className={styles.under}>
      <button type="button" aria-label={"Back along "+label.toLowerCase()} disabled={ends.start} onClick={()=>step(-1)}><ChevronLeft size={20} aria-hidden/></button>
      <div className={styles.strip} role="scrollbar" aria-label={"Move along "+label.toLowerCase()} aria-controls={id} aria-orientation="horizontal"
        aria-valuemin={1} aria-valuemax={cards.length} aria-valuenow={seen[0]} aria-valuetext={range+" of "+cards.length} tabIndex={0}
        onKeyDown={key} onPointerDown={grab} onPointerMove={slide} onPointerUp={drop} onPointerCancel={drop}>
        {cards.map((_,i)=><span key={i}>{strip?.[i]}</span>)}<b/>
      </div>
      <button type="button" aria-label={"Forward along "+label.toLowerCase()} disabled={ends.end} onClick={()=>step(1)}><ChevronRight size={20} aria-hidden/></button>
      <small>{range} of {cards.length} {noun}</small>
    </div>
  </div>;
}
