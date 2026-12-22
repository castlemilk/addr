import { useEffect, useId, useRef, useState, type PointerEvent } from "react";
import { MoveHorizontal } from "lucide-react";
import { nice } from "@/lib/explorer/display";
import type { Profile, SectionReport } from "@/lib/ground/types";
import { markName } from "@/lib/ground/view";
import type { GroundControl } from "./useGround";

const metres=(m?:number)=>m==null ? "Gap" : m.toFixed(1)+" m";
const number=(n:number)=>n.toLocaleString("en-AU",{maximumFractionDigits:1});
export const changeLabel=(delta?:number)=>delta==null ? "Unknown" : Math.abs(delta)<.05 ?
  "Under 0.1 m change" : metres(Math.abs(delta))+(delta>0 ? " fall" : " rise");

export function sectionSummary(s:Profile) {
  if(s.fallToBuildingM!=null)return changeLabel(s.fallToBuildingM)+" to the building";
  if(s.fallOnLotM!=null)return changeLabel(s.fallOnLotM)+" across the lot";
  return "Partial ground profile";
}

export function sectionStart(s:Profile) {
  return s.start==="road" ? "road centreline" : s.start==="strip" ? "estimated strip edge" : "front boundary";
}

function inspectLabel(s:Profile,i:number) {
  const p=s.samples[i];
  const marks=s.marks.filter(m=>m.sample===i || m.endSample===i);
  const name=marks.map(m=>markName(m.kind)+(m.endSample===i ? " end" : "")).join(" · ") ||
    s.marks.filter(m=>m.sample<i && m.endSample!=null && m.endSample>i).map(m=>markName(m.kind)).join(" · ");
  return {label:name || "Ground",distance:metres(p.distanceM),height:p.groundAhd==null ? "No height" : metres(p.groundAhd)+" AHD"};
}

export function usePlotWidth(initial:number) {
  const ref=useRef<HTMLDivElement>(null);
  const [width,setWidth]=useState(initial);
  useEffect(()=>{
    if(!ref.current)return;
    const observer=new ResizeObserver(([entry])=>{
      if(entry.contentRect.width>0)setWidth(Math.round(entry.contentRect.width));
    });
    observer.observe(ref.current);
    return ()=>observer.disconnect();
  },[]);
  return {ref,width};
}

function Chart({section:s,sample,pick,compact}:{section:Profile;sample:number;pick:(i:number)=>void;compact:boolean}) {
  const {ref,width}=usePlotWidth(compact ? 300 : 460);
  const id=useId();
  const {samples,marks}=s;
  const levels=samples.map(p=>p.groundAhd).filter(v=>v!=null);
  if(!levels.length)return <p role="status">No ground heights on this line.</p>;
  const min=Math.min(...levels),max=Math.max(...levels);
  const step=[.25,.5,1,2,5,10,20,50,100].find(v=>(max-min)/v<=4) ?? 200;
  const low=Math.floor(min/step)*step, high=Math.max(Math.ceil(max/step)*step,low+step);
  const last=samples.length-1,length=samples[last].distanceM;
  const left=step<1 ? 47 : 37,right=width-14,top=16,bottom=compact ? 111 : 147;
  const x=(d:number)=>left+d/length*(right-left);
  const at=(i:number)=>x(samples[i].distanceM);
  const y=(z:number)=>top+(high-z)/(high-low)*(bottom-top);
  const p=samples[sample],label=inspectLabel(s,sample);
  const pointer=(e:PointerEvent<SVGSVGElement>)=>{
    const box=e.currentTarget.getBoundingClientRect();
    const px=(e.clientX-box.left)*width/box.width;
    const index=samples.reduce((closest,_,i)=>Math.abs(px-at(i))<Math.abs(px-at(closest)) ? i : closest,0);
    if(sample!==index)pick(index);
  };
  const dStep=[1,2,5,10,20,25,50,100].find(v=>v*(right-left)/length>=43) ?? 200;
  const exaggeration=(bottom-top)/(high-low)*length/(right-left);
  return <div ref={ref} className="gs-chart">
    <div className="gs-readout" aria-live="polite">
      <strong>{label.label}</strong><span>{label.distance}</span><b>{label.height}</b>
    </div>
    <svg width="100%" height={bottom+29} viewBox={`0 0 ${width} ${bottom+29}`} tabIndex={0} role="slider"
      aria-label="Inspect ground along the section" aria-valuemin={0} aria-valuemax={last} aria-valuenow={sample}
      aria-valuetext={label.label+", "+label.distance+" from "+sectionStart(s)+", "+label.height}
      onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);pointer(e);}}
      onPointerMove={e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))pointer(e);}}
      onKeyDown={e=>{
        const offset:Record<string,number>={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1,PageUp:5,PageDown:-5,Home:-last,End:last};
        if(Object.hasOwn(offset,e.key)) {
          e.preventDefault();
          pick(Math.min(last,Math.max(0,sample+offset[e.key])));
        }
      }}>
      <defs><linearGradient id={id} x2="0" y2="1">
        <stop stopColor="var(--gs-green)" stopOpacity=".22"/><stop offset="1" stopColor="var(--gs-green)" stopOpacity=".02"/>
      </linearGradient></defs>
      {marks.map((m,i)=>m.endSample!=null && <rect key={i} x={at(m.sample)} y={top}
        width={at(m.endSample)-at(m.sample)} height={bottom-top}
        fill={m.kind==="building" ? "var(--gs-building)" : m.kind==="strip" ? "var(--gs-strip)" : "var(--gs-path)"} opacity=".52"/>)}
      {Array.from({length:Math.round((high-low)/step)+1},(_,i)=>{
        const z=low+step*i;
        return <g key={i}><path d={`M${left} ${y(z)}H${right}`} stroke="var(--gs-line)"/>
          <text x={left-7} y={y(z)+4} textAnchor="end">{Number(z.toFixed(2))}</text></g>;
      })}
      {Array.from({length:Math.floor(length/dStep)+1},(_,i)=>
        <text key={i} x={x(i*dStep)} y={bottom+18} textAnchor="middle">{i*dStep}</text>)}
      {samples.map(({groundAhd:z},i)=>{
        const prev=samples[i-1]?.groundAhd;
        if(z==null || prev==null)return null;
        return <path key={i} d={`M${at(i-1)} ${y(prev)}L${at(i)} ${y(z)}V${bottom}H${at(i-1)}Z`} fill={`url(#${id})`}/>;
      })}
      <path fill="none" stroke="var(--gs-green)" strokeWidth={2.6} strokeLinejoin="round" strokeLinecap="round"
        d={samples.map(({groundAhd:z},i)=>z==null ? "" : `${samples[i-1]?.groundAhd==null ? "M" : "L"}${at(i)} ${y(z)}`).join(" ")}/>
      {marks.map(({sample:i,kind},n)=>{
        const z=samples[i].groundAhd;
        return <g key={n}>
          {kind==="front" && <path d={`M${at(i)} ${top}V${bottom}`} stroke="var(--gs-ink)" strokeDasharray="3 3"/>}
          {z!=null && <circle cx={at(i)} cy={y(z)} r="3.5" fill="var(--gs-ink)" stroke="var(--gs-bg)" strokeWidth="1.5"/>}
        </g>;
      })}
      <path d={`M${at(sample)} ${top-5}V${bottom}`} stroke="var(--gs-orange)" strokeWidth="1.8" strokeDasharray="3 3"/>
      {p.groundAhd!=null && <circle cx={at(sample)} cy={y(p.groundAhd)} r={5.5} fill="var(--gs-orange)" stroke="var(--gs-bg)" strokeWidth="2"/>}
    </svg>
    <div className="gs-caption"><span>Metres from {sectionStart(s)}</span><span>{number(exaggeration)}× vertical scale</span></div>
  </div>;
}

function Along({data,set,percent}:{data:SectionReport;set:GroundControl["set"];percent?:number}) {
  const [draft,preview]=useState<number>();
  const current=percent ?? data.alongPercent;
  const position=draft ?? current;
  const side=data.frontages.find(f=>f.number===data.frontage);
  if(!side)return null;
  function commit(next:number) {
    preview(undefined);
    if(next!==current)set({alongPercent:next});
  }
  return <div className="gs-controls">
    <div className="gs-street">
      {data.frontages.length>1 ? <select aria-label="Street frontage" value={side.number} onChange={e=>set({frontage:Number(e.target.value)})}>
        {data.frontages.map(f=><option key={f.number} value={f.number}>{nice(f.name)} · {metres(f.lengthM)}</option>)}
      </select> : <strong>{nice(side.name)}</strong>}
      <span>{number(position)}% along frontage</span>
    </div>
    <div className="gs-along"><MoveHorizontal size={16} aria-hidden/>
      <input type="range" min={0} max={100} step={1} aria-label="Position along frontage"
        value={position} aria-valuetext={number(position)+" percent along "+nice(side.name)} onChange={e=>preview(+e.target.value)}
        onPointerUp={e=>commit(+e.currentTarget.value)} onPointerCancel={()=>preview(undefined)}
        onKeyUp={e=>commit(+e.currentTarget.value)} onBlur={e=>commit(+e.currentTarget.value)}/>
      <button type="button" onClick={()=>commit(50)} disabled={position===50}>Centre</button>
    </div>
  </div>;
}

export function SectionProfile({control,compact=false}:{control:GroundControl;compact?:boolean}) {
  const {data,sample,set}=control;
  if(!data)return null;
  const s=data.section;
  const pick=(i:number)=>set({groundSample:i});
  const building=s?.marks.find(m=>m.kind==="building");
  return <section className="gs-profile" aria-label="Street section">
    <Along data={data} set={set} percent={control.options.alongPercent}/>
    {!s ? <p className="gs-message" role="status">{data.sectionUnavailable}</p> : <>
      <h3>{sectionSummary(s)}</h3>
      <p className="gs-note">{building && s.fallToBuildingM!=null ?
        metres(s.samples[building.sample].distanceM)+" from "+sectionStart(s) : data.hasFootprint && !building ?
        "This line misses the mapped building." : !data.hasFootprint ? "No verified building footprint." : "Heights are missing on part of this line."}
        {s.fallToFrontM!=null && " · "+changeLabel(s.fallToFrontM).toLowerCase()+" to the front boundary"}</p>
      {s.roadUnavailable && <p className="gs-note">{s.roadUnavailable} Starts at the {sectionStart(s)}.</p>}
      <Chart section={s} sample={sample} pick={pick} compact={compact}/>
      {compact ? <select aria-label="Inspect a section point" value={sample} onChange={e=>pick(+e.target.value)}>
        {s.samples.map((p,i)=><option key={i} value={i}>{metres(p.distanceM)} · {inspectLabel(s,i).label} · {metres(p.groundAhd)}</option>)}
      </select> : <div className="gs-stops" aria-label="Points along the section">
        <div><span>Along the line</span><span>Distance</span><span>Ground AHD</span></div>
        {s.marks.map(({kind,sample:i,endSample},k)=>{
          const p=s.samples[i];
          return <button type="button" key={k} onClick={()=>pick(i)} aria-pressed={sample===i}>
            <span><i data-kind={kind}/>{markName(kind)}{endSample!=null && <small>{metres(s.samples[endSample].distanceM-p.distanceM)} across</small>}</span>
            <span>{metres(p.distanceM)}</span><b>{metres(p.groundAhd)}</b>
          </button>;
        })}
      </div>}
      <p className="gs-note">Ground heights use Australian Height Datum (AHD). Floor and kerb levels are unknown.</p>
    </>}
  </section>;
}
