import { useRef, type PointerEvent, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, CloudRain, Waves } from "lucide-react";
import { changeQuery, format } from "@/lib/explorer/display";
import { clock, flowReason, height, mm, rate } from "@/lib/design/gauge-display";
import { selectedGauge, type Rainfall } from "@/lib/design/rainfall";
import styles from "./storm.module.css";

type Props={data:Rainfall; through:number; change:(hour:number)=>void; action?:ReactNode; flow:boolean};

// Keep each point in the column of its measurement hour. A gap breaks
// the line, even if there were readings on both sides of a short outage.
function Graph({data,through,metric,point}:{
  data:Rainfall;through:number;metric:"rain"|"level"|"flow";point:(e:PointerEvent)=>void;
}) {
  const level=metric==="level";
  const values=data.hours.map(row=>level ? row.highM : metric==="flow" ? row.flow?.meanM3s : row.rainMm);
  const known=values.filter((v):v is number=>v!=null);
  const digits=metric==="rain" ? 2 : 3;
  const low=Math.min(0,...known);
  const high=Math.max(0,...known);
  const step=10**Math.floor(Math.log10(high-low||1));
  const cap=Math.max(step,Math.ceil(high/step)*step);
  const floor=Math.floor(low/step)*step;
  const y=(v:number)=>100*(cap-v)/(cap-floor);
  const x=(i:number)=>i*40+20;
  const curve=values.map((v,i)=>v==null?"":(values[i-1]==null?"M":"L")+x(i)+","+y(v)).join("");
  return <div className={styles.plot} data-plot={metric} aria-hidden onPointerDown={point} onPointerMove={e=>{ if (e.buttons===1) point(e); }}>
    {!!known.length && [cap,(cap+floor)/2,floor].map(v=><div key={v} className={styles.tick} style={{top:y(v)+"%"}}>
      <span>{format(v,"",digits)}</span></div>)}
    <div className={styles.mark} style={{left:(through-1)*100/24+"%"}}/>
    {known.length ? <>
      <svg viewBox="0 0 960 100" preserveAspectRatio="none">
        {level && <path d={curve} fill="none" stroke="currentColor" vectorEffect="non-scaling-stroke" strokeWidth={2}/>}
        {!level && values.map((v,i)=>v!=null && v>0 && <rect key={i} x={x(i)-15} width="30" rx="2"
          y={Math.min(98,y(v))} height={Math.max(2,100-y(v))} data-selected={i+1===through}/>)}
      </svg>
      {values.map((v,i)=>v==null ? <span key={i} className={styles.absent} style={{left:i*100/24+"%"}}/> :
        level && <span key={i} className={styles.dot} data-active={i+1===through}
          style={{left:(i+.5)*100/24+"%",top:y(v)+"%"}}/>)}
    </> : <span className={styles.noSamples}>{level ? "No checked level samples" : metric==="flow" ? "No checked flow this day" : "Hourly rain unavailable"}</span>}
  </div>;
}

export function GaugeCharts({data,through,change,action,flow}:Props) {
  const slider=useRef<HTMLInputElement>(null);
  const selected=data.hours[through-1];
  const day=selectedGauge(data).day!;
  const wettest=data.hours.reduce((a,b)=>(b.rainMm??0)>(a.rainMm??0) ? b : a);
  const highest=data.hours.find(h=>h.highM!=null && h.highM===day.highM);
  const mean=selected.flow;
  const daily=data.flow;
  const showingFlow=flow && daily!=null && mean!=null;
  const fastest=daily?.status==="checked" ? data.hours.reduce((a,b)=>
    (b.flow?.meanM3s??-1)>(a.flow?.meanM3s??-1) ? b : a) : undefined;
  const start=data.hours[through-2]?.end??data.start;
  const summary=clock(start)+"–"+selected.end.slice(11,16)+" AEST";
  const creek=showingFlow ? (mean.meanM3s==null ? flowReason(mean) : "mean flow "+rate(mean.meanM3s))
    : "creek high "+height(selected.highM);
  function point(event:PointerEvent) {
    if (!event.isPrimary || event.button>0) return;
    if (event.type==="pointerdown") {
      event.currentTarget.setPointerCapture(event.pointerId);
      slider.current?.focus({preventScroll:true});
    }
    const rect=event.currentTarget.getBoundingClientRect();
    const hour=Math.floor((event.clientX-rect.x)/rect.width*24)+1;
    change(Math.min(24,Math.max(1,hour)));
  }
  return <section className={styles.timeline} aria-label="Hourly gauge readings">
    <div className={styles.scrub}>
      <div className={styles.times}>
      <button aria-label="Previous hour" disabled={through===1} onClick={()=>change(through-1)}><ChevronLeft size={17}/></button>
      <strong aria-live="polite">{summary}</strong>
      <button aria-label="Next hour" disabled={through===24} onClick={()=>change(through+1)}><ChevronRight size={17}/></button>
      <button data-end="" disabled={through===24} onClick={()=>change(24)}>Full day</button>
      </div>
      {action}
    </div>
    <div className={styles.metric}><span><CloudRain size={16} aria-hidden/>Hourly rain</span>
      <b>{mm(selected.rainMm)}</b>
      {wettest.rainMm!=null && wettest.rainMm>0 &&
        <button onClick={()=>change(wettest.hour)}>Wettest hour · {mm(wettest.rainMm)}</button>}
    </div>
    {data.hours.some(h=>h.rainMm!=null) && <Graph data={data} through={through} metric="rain" point={point}/>}
    <div className={styles.metric} data-level="" data-flow={!!showingFlow}>
      {daily ? <div className={styles.creek} role="group" aria-label="Creek measure">
        <button aria-pressed={!showingFlow} onClick={()=>changeQuery({creek:null},true)}>Creek high</button>
        <button aria-pressed={!!showingFlow} onClick={()=>changeQuery({creek:"flow"},true)}>Mean flow</button>
      </div> : <span><Waves size={16} aria-hidden/>Creek high</span>}
      {showingFlow ? <>
        <b>{mean.meanM3s==null ? (mean.status==="missing" ? "Missing" : "Held") : rate(mean.meanM3s)}</b>
        {fastest && <button onClick={()=>change(fastest.hour)}>Peak hour · {rate(fastest.flow?.meanM3s)}</button>}
      </> : <>
        <b>{height(selected.highM)}</b>
        {highest && <button onClick={()=>change(highest.hour)}>Day high · {height(day.highM)} at {highest.highAt?.slice(11,16)}</button>}
      </>}
    </div>
    <Graph data={data} through={through} metric={showingFlow ? "flow" : "level"} point={point}/>
    <div className={styles.axis}>
      <div aria-hidden>{["09","13","17","21","01","05","09"].map((hour,i)=><span key={i}>{hour}</span>)}</div>
      <input ref={slider} type="range" min={1} max={24} step={1} value={through}
        aria-label="Select gauge hour" aria-valuetext={summary+", "+mm(selected.rainMm)+" rain, "+creek}
        onChange={e=>change(Number(e.target.value))}/>
    </div>
    {showingFlow ? <p data-flow-caption="" aria-live="polite">
      {mean.meanM3s==null && <strong>{flowReason(mean)} </strong>}
      {daily.checkedHours} of 24 hours checked.{" "}
      {daily.meanM3s!=null ? "Day mean "+rate(daily.meanM3s)+". " : "Day mean unavailable. "}
      {daily.checkedHours<24 && "Gaps may hide higher flows. "}
      {selected.highM!=null && "Creek high this hour "+height(selected.highM)+". "}
      Flow is the hourly average at this gauge.
    </p> : <p>{selected.levelSamples && selected.highAt ? selected.levelSamples+" level "+(selected.levelSamples===1?"sample":"samples")+
      " this hour. Highest at "+selected.highAt.slice(11,16)+". " : "No checked level samples this hour. "}
      {data.hours.some(h=>!h.levelSamples) && "Hatching marks gaps. "}Levels use the gauge’s own reference point.</p>}
  </section>;
}
