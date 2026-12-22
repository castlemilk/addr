import { ArrowUpRight, ChevronLeft, ChevronRight, Download } from "lucide-react";
import Link from "next/link";
import { clock, distance } from "@/lib/design/gauge-display";
import { downhill } from "@/lib/elevation";
import { download, format } from "@/lib/explorer/display";
import type { WindMoment, WindReading, WindReport } from "@/lib/scenarios/station-wind";
import { stationUrl, windDayCsv } from "@/lib/scenarios/wind-view";
import styles from "./weather-hour.module.css";

type PickDirection = {
  link?:(id:string,bearing:number)=>string;
  choose?:(id:string,bearing:number)=>void;
  active?:{id:string;bearing:number};
  unavailable?:string;
};

const local=(when:string)=>clock(when)+(when.endsWith("+11:00") ? " AEDT" : " AEST");

function Reading({report,station,point,action}:{
  report:WindReading;station:string;point:WindMoment;action:PickDirection;
}) {
  const {fromDegrees:angle,speedKmh,airC,status,stationId}=report;
  const hasAngle=status==="directional" && angle!=null;
  const selected=hasAngle && action.active?.id===stationId && action.active.bearing===angle;
  const title="Test "+angle+"° from "+station+" at "+local(point.localTime);
  const test=<>Test {angle}° <ArrowUpRight size={14} aria-hidden/></>;
  return <div className={styles.reading} data-weather-status={status} data-weather-step={point.step} data-active={selected}>
    <p className={styles.mobileTime}>{local(point.localTime)}</p>
    <div className={styles.value}>
      {hasAngle ? <svg viewBox="-18 -18 36 36" width="36" height="36" aria-hidden="true">
        <circle r="17" fill="#e1f1ec"/>
        <path d="M0 -10V10M-5 4L0 10L5 4" transform={"rotate("+angle+")"} fill="none" stroke="#086558"
          strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"/>
      </svg> : <span className={styles.gap} aria-hidden>{status==="calm" ? "○" : "—"}</span>}
      <div>
        <strong>{hasAngle ? "From "+downhill(angle)+" · "+angle+"°" :
          status==="calm" ? "Calm" : status==="missing" ? "No report" : "Wind unusable"}</strong>
        {(speedKmh!=null || airC!=null) && <small>{speedKmh!=null && format(speedKmh,"km/h",2)}
          {speedKmh!=null && " · "}{airC!=null ? format(airC,"°C") : "Air unavailable"}</small>}
      </div>
    </div>
    {hasAngle && (action.link ? <Link prefetch={false} href={action.link(stationId,angle)} aria-label={title}>{test}</Link>
      : action.choose && <button type="button" onClick={()=>action.choose?.(stationId,angle)} aria-label={title} aria-pressed={selected}>
        {selected ? "On map" : test}
      </button>)}
  </div>;
}

export default function WeatherHour({data,through,action,setHour,rainMm}:{
  data:WindReport;through:number;action:PickDirection;setHour:(step:number)=>void;rainMm?:number|null;
}) {
  const start=data.timeline[through-1],end=data.timeline[through];
  const points=[start,end];
  const reports=data.timeline.slice(1).filter(t=>t.readings.some(r=>r.speedKmh!=null || r.airC!=null));
  const locations=data.stations.filter(s=>s.location.note);
  const changeDate=start.gaugeTime.slice(0,10)!==end.gaugeTime.slice(0,10);
  return <section className={styles.weather} aria-label="Station weather during the gauge hour" data-weather-hour={through}>
    <div className={styles.title}>
      <h2>Wind and air at nearby stations</h2>
      <button type="button" onClick={()=>download(windDayCsv(data),
        "addr-weather-"+data.addressPfi+"-"+data.rainDate+".csv","text/csv")}>
        <Download size={15}/>Weather CSV
      </button>
    </div>
    <div className={styles.controls}>
      <div className={styles.navigate}>
        <button type="button" disabled={through===1} onClick={()=>setHour(through-1)} aria-label="Previous weather hour"><ChevronLeft size={17}/></button>
        <span aria-live="polite">{clock(start.gaugeTime,true)}–{changeDate ? clock(end.gaugeTime) : end.gaugeTime.slice(11,16)} AEST</span>
        <button type="button" disabled={through===24} onClick={()=>setHour(through+1)} aria-label="Next weather hour"><ChevronRight size={17}/></button>
      </div>
      <p>Gauge hour {through} of 24{rainMm!=null && " · "+format(rainMm,"mm",2)+" of rain"}</p>
    </div>
    {reports.length<24 && <div className={styles.reports}>
      <p>Stations reported at {reports.length} of the 24 hourly checks.</p>
      {reports.length>0 && <select aria-label="Jump to a station reading" value="" onChange={e=>setHour(Number(e.target.value))}>
        <option disabled value="">Jump to a reading</option>
        {reports.map(t=><option key={t.step} value={t.step}>{clock(t.gaugeTime)} AEST · Hour {t.step}</option>)}
      </select>}
    </div>}
    <div className={styles.head}>
      <span>Station</span><span>Start · {local(start.localTime)}</span><span>End · {local(end.localTime)}</span>
    </div>
    {data.stations.map(station=><div className={styles.row} key={station.id} data-weather-station={station.id}>
      <div className={styles.station}>
        <strong>{station.name}</strong>
        {station.location.inferred && <span className={styles.inferred}>Inferred site</span>}
        <small>{distance(station.distanceM)} from site · {format(station.elevationM,"m")} elevation</small>
      </div>
      {points.map(point=><Reading key={point.step} action={action} station={station.name} point={point}
        report={point.readings.find(r=>r.stationId===station.id)!}/>)}
    </div>)}
    {locations.length>0 && <details className={styles.locations}>
      <summary>Historical station locations</summary>
      {locations.map(s=><p key={s.id}><a href={s.location.url} target="_blank" rel="noreferrer">
        {s.name} · {s.location.bureauId} <ArrowUpRight size={13}/></a> {s.location.note}</p>)}
    </details>}
    <div className={styles.foot}>
      <p>Arrows point downwind. The readings describe conditions at the station at each instant.
        {action.link || action.choose ? " Test a bearing to see which paths are open at the property." : " No site wind test. "+(action.unavailable??"The surrounding model is unavailable.")}
        {" "}Rain gauges use AEST year-round. Station times follow Melbourne clocks.</p>
      <a href={data.source} target="_blank" rel="noreferrer">NOAA Global Hourly <ArrowUpRight size={13}/></a>
      <a href={stationUrl(data.uuid,{rainDate:data.rainDate??undefined,version:data.version})} target="_blank"
        rel="noreferrer">Weather JSON <ArrowUpRight size={13}/></a>
    </div>
  </section>;
}
