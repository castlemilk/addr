"use client";

import { useRef,type KeyboardEvent,type PointerEvent } from "react";
import styles from "./views.module.css";

export type MapSquare={x:number;y:number;name:string;value:number|null};
const ways:Record<string,[number,number]>={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};

/** The next square in an arrow key's direction, over a gap of up to five. -1 when there is none, undefined for another key. */
export function beside(squares:{x:number;y:number}[],at:number,key:string) {
  const way=ways[key],from=squares[at];
  if (!way || !from) return undefined;
  for (let step=1;step<6;step++) {
    const next=squares.findIndex(s=>s.x===from.x+way[0]*step && s.y===from.y+way[1]*step);
    if (next>=0) return next;
  }
  return -1;
}

/** A suburb as equal squares. Size and colour carry the same reading, from 0 to 1. A null reading is a small dot. */
export default function SquareMap({squares,at,choose,pin,lit,label}:{
  squares:MapSquare[];at?:number;choose:(at:number)=>void;pin?:{x:number;y:number};lit?:(at:number)=>boolean;label:string;
}) {
  const held=useRef(false);
  const xs=squares.map(s=>s.x),ys=squares.map(s=>s.y);
  const left=Math.min(...xs)-.2,top=Math.min(...ys)-.2,width=Math.max(...xs)-left+1.2,height=Math.max(...ys)-top+1.2;
  const find=(x:number,y:number)=>squares.findIndex(s=>s.x===x && s.y===y);
  const current=at==null ? undefined : squares[at];
  function pick(event:PointerEvent<SVGSVGElement>) {
    const box=event.currentTarget.getBoundingClientRect();
    if (!box.width || !box.height) return;
    // The drawing keeps its shape, so a wide or tall box has spare room at its sides.
    const scale=Math.min(box.width/width,box.height/height);
    const next=find(Math.floor((event.clientX-box.left-(box.width-width*scale)/2)/scale+left),
      Math.floor((event.clientY-box.top-(box.height-height*scale)/2)/scale+top));
    if (next>=0 && next!==at) choose(next);
  }
  function key(event:KeyboardEvent) {
    const next=beside(squares,at ?? 0,event.key);
    if (next==null) return;
    event.preventDefault();
    if (next>=0) choose(next);
  }
  const drop=()=>{held.current=false;};
  return <svg className={styles.squares} viewBox={[left,top,width,height].join(" ")} role="application" tabIndex={0}
    aria-label={label+". "+(current ? current.name+" is chosen" : "Nothing chosen")+". Arrow keys move between squares."} onKeyDown={key}
    onPointerDown={event=>{held.current=true;pick(event);}} onPointerMove={event=>{if (held.current) pick(event);}}
    onPointerUp={drop} onPointerCancel={drop} onPointerLeave={drop}>
    {squares.map((s,i)=>{
      const v=s.value==null ? null : Math.max(0,Math.min(1,s.value)),size=v==null ? .2 : .42+.52*Math.sqrt(v);
      return <rect key={i} data-level={v==null ? "none" : Math.min(3,Math.floor(v*4))} x={(s.x+.5-size/2).toFixed(3)} y={(s.y+.5-size/2).toFixed(3)}
        width={size.toFixed(3)} height={size.toFixed(3)} rx={.09} opacity={v==null ? .45 : lit && !lit(i) ? .18 : 1}/>;
    })}
    {current && <rect className={styles.chosen} x={current.x+.01} y={current.y+.01} width={.98} height={.98} rx={.12}/>}
    {pin && <circle className={styles.home} cx={pin.x+.5} cy={pin.y+.5} r={.3}/>}
  </svg>;
}
