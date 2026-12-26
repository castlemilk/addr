"use client";

import { useEffect,useMemo,useRef,useState,type KeyboardEvent,type PointerEvent } from "react";
import { Minus,Plus } from "lucide-react";
import { groupOf,groups,say,ZONE,zones,type Measure } from "@/lib/council/lenses";
import type { Outline,Place } from "@/lib/council/model";
import { number } from "@/lib/suburbs/format";
import ui from "./council.module.css";

type Box=[x:number,y:number,w:number,h:number];
const pad=(x0:number,y0:number,x1:number,y1:number,by:number):Box=>[x0-by,y0-by,x1-x0+by*2,y1-y0+by*2];
export const zoneName=(p:Place)=>zones.find(([key])=>key===p.zone)?.[1] ?? "No reading";
export const reading=(m:Measure,p:Place)=>m.id===ZONE ? zoneName(p) : say(m,p.figures[m.id]);

/** Small enough to sit in a row: every suburb in its group's colour, and nothing else. */
export function MiniMap({places,outline,measure,near,only}:{places:Place[];outline:Outline;measure:Measure;near?:boolean;only?:Set<string>}) {
  const colours=new Map(groups(measure).map(g=>[g.key,g.colour]));
  const [x0,y0,x1,y1]=near ? outline.lived : [0,0,outline.width,outline.height];
  return <svg className={ui.mini} viewBox={pad(x0,y0,x1,y1,10).join(" ")} aria-hidden focusable="false">
    {places.map(p=><path key={p.sal} d={outline.shapes[p.sal].d} fillRule="evenodd" fill={only ? only.has(p.sal) ? "#54509f" : "#eef4fb" : colours.get(groupOf(measure,p))} stroke={only ? "#b9b6d6" : "#fff"} strokeWidth={(x1-x0)/420}/>)}</svg>;
}

/** The council, suburb by suburb. Drag to move, press to choose, and the arrow keys walk from one suburb to the next. */
export default function CouncilMap({places,shown,outline,measure,pick,onPick,label}:{
  places:Place[];shown:Set<string>;outline:Outline;measure:Measure;pick?:string;onPick:(sal?:string)=>void;label:string;
}) {
  const whole=useMemo(()=>{const [x,y,w,h]=pad(0,0,outline.width,outline.height,outline.width*.02);return [x,y,w,h*1.14] as Box;},[outline]);
  // Room is left below for the switch.
  const town=useMemo(()=>{const [x,y,w,h]=pad(...outline.lived,(outline.lived[2]-outline.lived[0])*.04);return [x,y,w,h*1.14] as Box;},[outline]);
  const small=town[2]*town[3]<whole[2]*whole[3]*.6;
  const [box,setBox]=useState<Box>(small ? town : whole);
  const [over,setOver]=useState<string>();
  const drag=useRef<{x:number;y:number;box:Box;moved:boolean}>(undefined);
  const colours=useMemo(()=>new Map(groups(measure).map(g=>[g.key,g.colour])),[measure]);
  const chosen=places.find(p=>p.sal===(over ?? pick));
  // One screen pixel, in the drawing's own units, so that names and lines keep their size at every zoom.
  const plot=useRef<SVGSVGElement>(null),[size,setSize]=useState([860,620]),px=Math.max(box[2]/size[0],box[3]/size[1]);
  useEffect(()=>{
    if (!plot.current) return;
    const watch=new ResizeObserver(([{contentRect:{width,height}}])=>{if (width && height) setSize([width,height]);});
    watch.observe(plot.current);
    return ()=>watch.disconnect();
  },[]);

  const names=useMemo(()=>{
    const taken:number[][]=[];
    return [...places].filter(p=>shown.has(p.sal)).sort((a,b)=>(b.people ?? 0)*b.share-(a.people ?? 0)*a.share).filter(p=>{
      const s=outline.shapes[p.sal],w=p.name.length*7.4*px,h=17*px;
      if (Math.abs(s.x-box[0]-box[2]/2)+w/2>size[0]*px/2 || Math.abs(s.y-box[1]-box[3]/2)+h>size[1]*px/2) return false;
      if ((s.box[2]-s.box[0])<w*.72 || taken.some(([x,y,v])=>Math.abs(s.y-y)<h*1.1 && Math.abs(s.x-x)<(w+v)/2+5*px)) return false;
      taken.push([s.x,s.y,w]);
      return true;
    });
  },[places,shown,outline,box,px,size]);

  const zoom=(by:number)=>setBox(([x,y,w,h])=>{
    const wide=Math.min(whole[2]*1.2,Math.max(whole[2]/24,w*by)),tall=h*wide/w;
    return [x+(w-wide)/2,y+(h-tall)/2,wide,tall];
  });
  function down(event:PointerEvent<SVGSVGElement>) {
    if (event.pointerType==="mouse" && !event.button) drag.current={x:event.clientX,y:event.clientY,box,moved:false};
  }
  function move(event:PointerEvent<SVGSVGElement>) {
    const from=drag.current,{width,height}=event.currentTarget.getBoundingClientRect();
    if (!from || !width) return;
    if (!from.moved && Math.hypot(event.clientX-from.x,event.clientY-from.y)<5) return;
    if (!from.moved) event.currentTarget.setPointerCapture(event.pointerId);
    from.moved=true;
    const scale=Math.max(from.box[2]/width,from.box[3]/height);
    setBox([from.box[0]-(event.clientX-from.x)*scale,from.box[1]-(event.clientY-from.y)*scale,from.box[2],from.box[3]]);
  }
  // The click that ends a drag isn't a choice, so the drag is forgotten after it.
  const up=()=>setTimeout(()=>{drag.current=undefined;});
  function key(event:KeyboardEvent) {
    const way={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
    if (event.key==="Escape") onPick(undefined);
    if (!way) return;
    event.preventDefault();
    const list=places.filter(p=>shown.has(p.sal)),from=pick && outline.shapes[pick];
    if (!from) {onPick(names[0]?.sal ?? list[0]?.sal);return;}
    let best:string|undefined,least=Infinity;
    for (const p of list) {
      const s=outline.shapes[p.sal],dx=s.x-from.x,dy=s.y-from.y,along=dx*way[0]+dy*way[1],off=Math.abs(dx*way[1])+Math.abs(dy*way[0]);
      if (p.sal!==pick && along>0 && along+off*2<least) {least=along+off*2;best=p.sal;}
    }
    if (best) onPick(best);
  }
  // A round distance up to 130 pixels long.
  const unit=outline.kmWide/outline.width,km=unit*px*130,tens=10**Math.floor(Math.log10(km)),bar=(km/tens>=5 ? 5 : km/tens>=2 ? 2 : 1)*tens;
  return <div className={ui.map}>
    <svg ref={plot} viewBox={box.join(" ")} role="application" tabIndex={0} aria-label={label+". "+(chosen ? chosen.name+", "+reading(measure,chosen) : "Use the arrow keys to move between suburbs.")}
      onKeyDown={key} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onPointerLeave={()=>setOver(undefined)}>
      {outline.around.map(a=><path key={a.name+a.d.length} d={a.d} fillRule="evenodd" fill="#fff" fillOpacity={.42} stroke="#fff" strokeWidth={px*1.1}/>)}
      {places.map(p=>{
        const on=shown.has(p.sal);
        return <path key={p.sal} d={outline.shapes[p.sal].d} fillRule="evenodd" fill={on ? colours.get(groupOf(measure,p)) : "#fff"} fillOpacity={on ? 1 : .75} stroke="#fff" strokeWidth={px*1.4}
          className={ui.land} onPointerEnter={event=>{if (event.pointerType==="mouse") setOver(p.sal);}} onClick={()=>{if (!drag.current?.moved) onPick(p.sal===pick ? undefined : p.sal);}}><title>{p.name+": "+reading(measure,p)}</title></path>;
      })}
      {places.filter(p=>p.also.length).map(p=><path key={p.sal} d={outline.shapes[p.sal].d} fill="none" stroke="#1c1a45" strokeOpacity={shown.has(p.sal) ? .7 : .25} strokeWidth={px*1.5} strokeDasharray={px*4+" "+px*4} pointerEvents="none"/>)}
      {chosen && <path d={outline.shapes[chosen.sal].d} fill="none" stroke="#1c1a45" strokeWidth={px*3.4} strokeLinejoin="round" pointerEvents="none"/>}
      {names.map(p=>{
        const s=outline.shapes[p.sal],at={x:s.x,y:s.y+4.5*px,textAnchor:"middle" as const,fontSize:13.5*px,fontWeight:600};
        return <g key={p.sal} pointerEvents="none" aria-hidden><text {...at} fill="#fff" stroke="#fff" strokeWidth={3.6*px} strokeLinejoin="round">{p.name}</text><text {...at} fill="#1c1a45">{p.name}</text></g>;
      })}
    </svg>
    <div className={ui.zoom}>
      <button type="button" aria-label="Closer" onClick={()=>zoom(.6)}><Plus size={20} aria-hidden/></button>
      <button type="button" aria-label="Further out" onClick={()=>zoom(1/.6)}><Minus size={20} aria-hidden/></button>
    </div>
    <div className={ui.views} role="group" aria-label="Part of the council">
      {small && <button type="button" aria-pressed={box===town} onClick={()=>setBox(town)}>Where most people live</button>}
      <button type="button" aria-pressed={box===whole} onClick={()=>setBox(whole)}>Whole council</button>
    </div>
    <p className={ui.scale}><i style={{width:bar/unit/px}} aria-hidden/><span>{number(bar,1)} km</span></p>
  </div>;
}
