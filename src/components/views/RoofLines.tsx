"use client";

import type { KeyboardEvent } from "react";
import styles from "./roof-lines.module.css";

export type Spot=number[];
export type FoldKind="ridge"|"hip"|"valley"|"eave"|"edge";
export type Fold={kind:FoldKind;a:Spot;b:Spot;length:number;seen?:number|null};
export const foldNames:Record<FoldKind,string>={ridge:"Ridge",hip:"Hip",valley:"Valley",eave:"Gutter edge",edge:"Gable edge"};

/** The balance point of a face, so its number sits in the body and not near a cluster of corners. */
function middle(points:Spot[]):[number,number] {
  let twice=0,x=0,y=0;
  points.forEach(([ax,ay],i)=>{
    const [bx,by]=points[(i+1)%points.length],cross=ax*by-bx*ay;
    twice+=cross;
    x+=(ax+bx)*cross;
    y+=(ay+by)*cross;
  });
  return twice ? [x/(3*twice),y/(3*twice)] : [points[0][0],points[0][1]];
}

/** One roof from above, in metres with north up. Pass only what should be drawn.
 * A ridge is thick, a hip thin and a valley dashed, as in the workbench. */
export default function RoofLines({faces=[],folds=[],seen=[],ring,rough,marks=[],face,pickFace,fold,pickFold,lit,faint,label}:{
  faces?:Spot[][];folds?:Fold[];seen?:{a:Spot;b:Spot}[];ring?:Spot[];rough?:Spot[];marks?:{kind:"before"|"person";a:Spot;b:Spot}[];
  face?:number;pickFace?:(face:number)=>void;fold?:number;pickFold?:(fold:number)=>void;lit?:(face:number)=>boolean;faint?:(fold:number)=>boolean;label:string;
}) {
  const all=[...faces.flat(),...(ring ?? []),...(rough ?? []),...folds.flatMap(f=>[f.a,f.b])];
  if (!all.length) return null;
  const xs=all.map(p=>p[0]),ys=all.map(p=>-p[1]);
  const left=Math.min(...xs),top=Math.min(...ys),width=Math.max(...xs)-left,height=Math.max(...ys)-top;
  const unit=Math.max(width,height)/100,pad=unit*7;
  const line=(a:Spot,b:Spot)=>"M"+a[0].toFixed(2)+" "+(-a[1]).toFixed(2)+"L"+b[0].toFixed(2)+" "+(-b[1]).toFixed(2);
  const loop=(points:Spot[])=>"M"+points.map(p=>p[0].toFixed(2)+" "+(-p[1]).toFixed(2)).join("L")+"Z";
  const press=(name:string,on:boolean,act?:()=>void)=>act && {role:"button",tabIndex:0,"aria-label":name,"aria-pressed":on,onClick:act,
    onKeyDown:(event:KeyboardEvent)=>{ if (event.key==="Enter" || event.key===" ") { event.preventDefault();act(); } }};
  return <svg className={styles.roof} viewBox={[left-pad,top-pad,width+2*pad,height+2*pad].map(n=>n.toFixed(2)).join(" ")}
    role={pickFace || pickFold ? "group" : "img"} aria-label={label} style={{"--unit":unit} as React.CSSProperties}>
    {ring && <path className={styles.ring} d={loop(ring)}/>}
    {faces.map((points,i)=><path key={i} className={styles.face} data-on={face===i} data-lit={lit?.(i)} d={loop(points)}
      {...press("Face "+(i+1),face===i,pickFace && (()=>pickFace(i)))}/>)}
    {rough && <path className={styles.rough} d={loop(rough)}/>}
    {folds.map((f,i)=><g key={i} className={styles.fold} data-kind={f.kind} data-on={fold===i} data-faint={faint?.(i)}
      {...press(foldNames[f.kind]+", "+f.length+" metres",fold===i,pickFold && (()=>pickFold(i)))}>
      <path d={line(f.a,f.b)}/>{pickFold && <path className={styles.reach} d={line(f.a,f.b)}/>}</g>)}
    {seen.map((s,i)=><path key={i} className={styles.seen} d={line(s.a,s.b)}/>)}
    {marks.map(m=><g key={m.kind} className={styles.mark} data-kind={m.kind}><path d={line(m.a,m.b)}/>
      {[m.a,m.b].map((p,i)=><circle key={i} cx={p[0]} cy={-p[1]} r={unit*1.5}/>)}</g>)}
    {pickFace && faces.map(middle).map(([x,y],i)=><text key={i} x={x.toFixed(2)} y={(-y).toFixed(2)}
      fontSize={unit*4.6} textAnchor="middle" dominantBaseline="central" aria-hidden>{i+1}</text>)}
  </svg>;
}
