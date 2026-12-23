"use client";

import { useMemo,type KeyboardEvent } from "react";
import { sunOn } from "@/lib/sun";
import { beside } from "./SquareMap";
import styles from "./views.module.css";

export type Tower={x:number;y:number;name:string;value:number};
type Point=[number,number];

const RISE=4.6,SIDE=.72,GAP=.14;
// Half past three on 15 January in Mooroolbark, the light the mark is drawn in.
const sun=sunOn({lat:-37.79,lon:145.31},11,15,15.5),rad=Math.PI/180;
const reach=.42*Math.min(3.2,.9/Math.tan(sun.altitude*rad)),across=-Math.sin(sun.azimuth*rad)*reach,down=Math.cos(sun.azimuth*rad)*reach;
const at=(x:number,y:number,z=0):Point=>[(x-y)*9,(x+y)*4.6-z*10];
const path=(points:Point[])=>"M"+points.map(p=>p.map(v=>v.toFixed(1)).join(" ")).join("L")+"Z";
const corners=(x:number,y:number,side:number):Point[]=>[[x,y],[x+side,y],[x+side,y+side],[x,y+side]];

/** The outline around a set of points. */
function around(points:Point[]) {
  const sorted=[...points].sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
  const half=(list:Point[])=>list.reduce<Point[]>((line,p)=>{
    while (line.length>1 && (line.at(-1)![0]-line.at(-2)![0])*(p[1]-line.at(-2)![1])<=(line.at(-1)![1]-line.at(-2)![1])*(p[0]-line.at(-2)![0])) line.pop();
    return [...line,p];
  },[]).slice(0,-1);
  return [...half(sorted),...half(sorted.reverse())];
}

/** A suburb as tiles with a tower on each. The tallest is the biggest reading, and each casts its shadow. */
export default function Towers({squares,kind,at:chosen,choose,label}:{
  squares:Tower[];kind:"trees"|"roofs";at?:number;choose:(at:number)=>void;label:string;
}) {
  const drawn=useMemo(()=>{
    const most=Math.max(1,...squares.map(s=>s.value));
    const towers=squares.map((s,i)=>({i,x:s.x+GAP,y:s.y+GAP,far:s.x+s.y,high:s.value/most*RISE})).filter(t=>t.high>.1);
    return {
      ground:squares.map(s=>path(corners(s.x,s.y,1).map(p=>at(...p)))).join(""),
      shade:towers.map(t=>{
        const base=corners(t.x,t.y,SIDE);
        return path(around([...base,...base.map(([x,y]):Point=>[x+across*t.high,y+down*t.high])]).map(p=>at(...p)));
      }).join(""),
      // The far ones first, so a near tower stands in front.
      towers:towers.sort((a,b)=>a.far-b.far).map(({i,x,y,high})=>{
        const [a,b,c,d]=corners(x,y,SIDE);
        return {i,left:path([at(...d),at(...c),at(...c,high),at(...d,high)]),right:path([at(...b),at(...c),at(...c,high),at(...b,high)]),
          top:path([a,b,c,d].map(p=>at(...p,high)))};
      }),
    };
  },[squares]);
  const here=chosen==null ? undefined : squares[chosen];
  function key(event:KeyboardEvent) {
    const next=beside(squares,chosen ?? 0,event.key);
    if (next==null) return;
    event.preventDefault();
    if (next>=0) choose(next);
  }
  return <svg className={styles.towers} viewBox="-172 -36 352 240" data-kind={kind} role="application" tabIndex={0} onKeyDown={key}
    aria-label={label+". "+(here ? here.name+" is chosen" : "Nothing chosen")+". Arrow keys move between squares."}>
    <path className={styles.ground} d={drawn.ground}/><path className={styles.shade} d={drawn.shade}/>
    {drawn.towers.map(t=><g key={t.i} data-on={t.i===chosen} onPointerDown={()=>choose(t.i)}><path d={t.left}/><path d={t.right}/><path d={t.top}/></g>)}
  </svg>;
}
