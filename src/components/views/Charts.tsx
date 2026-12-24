"use client";

import { useRef,type KeyboardEvent,type PointerEvent,type ReactNode } from "react";
import { number } from "@/lib/suburbs/format";
import styles from "./views.module.css";

type Axis={label:string;ticks:number[];max:number};
export type Dot={name:string;x:number;y:number;faint?:boolean};
const [W,H,LEFT,BOTTOM,TOP,RIGHT]=[640,360,54,62,14,16];

/** Every place as a dot, on two measures. Press, slide or use the arrow keys to choose one. */
export function Scatter({points,x,y,at,choose,guide,label}:{
  points:Dot[];x:Axis;y:Axis;at?:number;choose:(at:number)=>void;guide?:[number,number][];label:string;
}) {
  const held=useRef(false);
  const across=(v:number)=>LEFT+v/x.max*(W-LEFT-RIGHT),up=(v:number)=>H-BOTTOM-v/y.max*(H-TOP-BOTTOM);
  const current=at==null ? undefined : points[at];
  function nearest(event:PointerEvent<SVGSVGElement>) {
    const box=event.currentTarget.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const px=(event.clientX-box.left)/box.width*W,py=(event.clientY-box.top)/box.height*H;
    let best=0,gap=Infinity;
    points.forEach((p,i)=>{
      const d=(across(p.x)-px)**2+(up(p.y)-py)**2;
      if (d<gap) { gap=d;best=i; }
    });
    choose(best);
  }
  function key(event:KeyboardEvent) {
    const way={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1}[event.key];
    if (!way) return;
    event.preventDefault();
    const order=points.map((_,i)=>i).sort((a,b)=>points[a].x-points[b].x || points[a].y-points[b].y);
    choose(order[Math.max(0,Math.min(order.length-1,order.indexOf(at ?? -1)+way))]);
  }
  const drop=()=>{held.current=false;};
  return <figure className={styles.scatter}>
    <figcaption><strong>{y.label}</strong> up the side</figcaption>
    <svg viewBox={"0 0 "+W+" "+H} role="slider" tabIndex={0} aria-label={label} aria-valuemin={0} aria-valuemax={points.length-1} aria-valuenow={at ?? 0}
      aria-valuetext={current ? current.name+". "+x.label+" "+current.x+", "+y.label.toLowerCase()+" "+current.y : "Nothing chosen"} onKeyDown={key}
      onPointerDown={event=>{held.current=true;nearest(event);}} onPointerMove={event=>{if (held.current) nearest(event);}}
      onPointerUp={drop} onPointerCancel={drop} onPointerLeave={drop}>
      {y.ticks.map(v=><g key={v}><path className={styles.grid} d={"M"+LEFT+" "+up(v)+"H"+(W-RIGHT)}/><text x={LEFT-9} y={up(v)+5} textAnchor="end">{v}</text></g>)}
      {x.ticks.map(v=><text key={v} x={across(v)} y={H-BOTTOM+24} textAnchor="middle">{v}</text>)}
      <text className={styles.axis} x={W-RIGHT} y={H-6} textAnchor="end">{x.label}</text>
      {points.map((p,i)=><circle key={i} data-faint={p.faint} cx={across(p.x).toFixed(1)} cy={up(p.y).toFixed(1)} r={4.6}/>)}
      {guide && <path className={styles.guide} d={"M"+guide.map(([a,b])=>across(a).toFixed(1)+" "+up(b).toFixed(1)).join("L")}/>}
      {current && <circle className={styles.picked} cx={across(current.x)} cy={up(current.y)} r={9}/>}
    </svg>
  </figure>;
}

/** Where one place sits among all the others. */
export function Spread({values,value,label,format=number,unit="",noun}:{
  values:number[];value:number|null|undefined;label:string;format?:(v:number)=>string;unit?:string;noun:string;
}) {
  if (value==null || !values.length) return <figure className={styles.spread} data-missing><figcaption><span>{label}</span><strong>Not available</strong></figcaption>
    <p>{values.length ? "No reading here to place among the others." : "Nothing measured to compare it with."}</p></figure>;
  // One extreme lot would flatten the rest, so the last bar holds the top few.
  const sorted=[...values].sort((a,b)=>a-b),top=Math.max(sorted[Math.floor((sorted.length-1)*.98)],value,1e-9);
  const bars=Array<number>(24).fill(0),bar=(v:number)=>Math.min(23,Math.max(0,Math.floor(v/top*24)));
  for (const v of values) bars[bar(v)]++;
  const tall=Math.max(...bars),below=Math.round(values.filter(v=>v<value).length/values.length*100);
  const text="Higher than "+below+"% of "+number(values.length)+" "+noun;
  return <figure className={styles.spread}><figcaption><span>{label}</span><strong>{format(value)}{unit}</strong></figcaption>
    <div role="img" aria-label={label+": "+format(value)+unit+". "+text}>{bars.map((n,i)=><i key={i} data-on={i===bar(value)} style={{height:n ? Math.max(6,n/tall*100)+"%" : 0}}/>)}</div>
    <p>{text}</p></figure>;
}

type Piece={value:number;tone?:"good"|"part"|"weak"|"none"};
export type Step={label:string;value:number|null;parts?:Piece[];tone?:Piece["tone"];note?:string};

/** A count that gets smaller, and why. A step with no reading keeps its place. */
export function Flow({steps,at,choose,label}:{steps:Step[];at?:number;choose?:(at:number)=>void;label:string}) {
  const most=Math.max(1,...steps.map(s=>s.value ?? 0));
  return <ol className={styles.flow} aria-label={label}>{steps.map((step,i)=>{
    const text=<><span><strong>{step.value==null ? "—" : number(step.value)}</strong> {step.label}{step.value==null && ", not available"}</span>
      <i aria-hidden>{(step.parts ?? (step.value==null ? [] : [{value:step.value,tone:step.tone}])).map((p,j)=><b key={j} data-tone={p.tone} style={{width:p.value ? Math.max(.4,p.value/most*100)+"%" : 0}}/>)}</i></>;
    return <li key={step.label}>{choose ? <button type="button" aria-pressed={i===at} onClick={()=>choose(i)}>{text}</button> : <div>{text}</div>}
      {step.note && (!choose || i===at) && <p>{step.note}</p>}</li>;
  })}</ol>;
}

/** Counts side by side on one scale. */
export function Counts({rows,max}:{rows:[label:string,value:number|null|undefined,text?:string][];max?:number}) {
  const most=max ?? Math.max(1,...rows.map(([,v])=>v ?? 0));
  return <dl className={styles.counts}>{rows.map(([label,value,text])=><div key={label}><dt>{label}</dt>
    <dd><span aria-hidden>{value!=null && value>0 && <i style={{width:Math.max(.6,value/most*100)+"%"}}/>}</span>{value==null ? "—" : text ?? number(value)}</dd></div>)}</dl>;
}

/** Bars in order, one of them chosen. */
export function Columns({values,at,choose,label,ends}:{
  values:{name:string;value:number;text:string}[];at:number;choose:(at:number)=>void;label:string;ends?:[string,string];
}) {
  const most=Math.max(1,...values.map(v=>v.value)),current=values[at];
  return <figure className={styles.columns}><p aria-live="polite"><strong>{current.text}</strong> {current.name}</p>
    <div role="group" aria-label={label}>{values.map((v,i)=><button key={v.name} type="button" aria-pressed={i===at} aria-label={v.name+", "+v.text}
      onClick={()=>choose(i)} onPointerEnter={event=>{if (event.buttons===1) choose(i);}}><i style={{height:Math.max(2,v.value/most*100)+"%"}}/></button>)}</div>
    {ends && <figcaption><span>{ends[0]}</span><span>{ends[1]}</span></figcaption>}</figure>;
}

/** One pattern worth noticing, what it rests on and how far to trust it. */
export function Finding({title,basis,caution,chart,flip,action,children}:{
  title:string;basis:string;caution:string;chart:ReactNode;flip?:boolean;action?:ReactNode;children:ReactNode;
}) {
  return <article className={styles.finding} data-flip={flip}><div><h2>{title}</h2><div>{children}</div>
    <dl><div><dt>Rests on</dt><dd>{basis}</dd></div><div><dt>Keep in mind</dt><dd>{caution}</dd></div></dl>{action}</div>
    <div>{chart}</div></article>;
}
