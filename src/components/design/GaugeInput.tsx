import { ArrowUpRight, CloudRain } from "lucide-react";
import { clock, distance, mm } from "@/lib/design/gauge-display";
import { selectedGauge, type Rainfall } from "@/lib/design/rainfall";
import styles from "./design.module.css";

type Props={
  data?:Rainfall; hours?:number; drawing:boolean; browse:()=>void;
  change:(ref?:string)=>void;
};

export function GaugeInput({data,hours,drawing,browse,change}:Props) {
  const reading=data && hours ? data.hours[hours-1] : undefined;
  const station=data && selectedGauge(data);
  return <div className={styles.gauge} data-active={!!reading}>
    <div>
      <button onClick={browse} disabled={drawing}>
        <CloudRain size={16} aria-hidden/>Recorded rain <ArrowUpRight size={14} aria-hidden/>
      </button>
      {reading && <button disabled={drawing} onClick={()=>change()}>Manual rain</button>}
    </div>
    {reading && station && data && <>
      <small>{station.name} · {distance(station.distanceM)}</small>
      <div aria-live="polite"><b>{mm(reading.throughMm)}</b> <span>{clock(reading.end,true)} AEST</span></div>
      <input type="range" aria-label="Recorded rain through hour" min={1} max={24} step={1} value={reading.hour}
        aria-valuetext={clock(reading.end,true)+" AEST, "+mm(reading.throughMm)+" accumulated"}
        disabled={drawing} onChange={e=>{ const ref=data.hours[Number(e.target.value)-1].rainRecord; if (ref) change(ref); }}/>
      <small>Rain since {clock(data.start)} AEST. Applied evenly across the lot.</small>
    </>}
  </div>;
}
