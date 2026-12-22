import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowUpRight, ChevronLeft, ChevronRight, Download, RotateCcw, TriangleAlert } from "lucide-react";
import locator from "@/gen/gauge-map.json";
import { addressParts, changeQuery, download, format } from "@/lib/explorer/display";
import { isDistrictAddress, sitesLink } from "@/lib/explorer/street";
import type { Model } from "@/lib/design/scene";
import { selectedAddress, useEvidence } from "@/lib/sites/client";
import { clock, dayName, distance, gaugeCsv, gaugePoints, gaugeURL, intenseHour, litres, mm, rate, reason, status } from "@/lib/design/gauge-display";
import { compareGauges, observation, recordedSteps, selectedGauge, type Rainfall } from "@/lib/design/rainfall";
import type { GroundChange } from "@/lib/design/runoff";
import type { Frame } from "@/lib/design/geometry";
import type { DesignDetail, DesignQuery, EventInput, Proposal } from "@/lib/design/types";
import { scenarioLink } from "@/lib/scenarios/types";
import type { WindReport } from "@/lib/scenarios/station-wind";
import { forGauge, stationUrl, windEventUrl } from "@/lib/scenarios/wind-view";
import WeatherHour from "../explorer/WeatherHour";
import DataAccess from "../explorer/DataAccess";
import { GaugeCharts } from "./GaugeCharts";
import { GaugeComparison } from "./GaugeComparison";
import { GaugeLocator } from "./GaugeLocator";
import { GaugePeaks } from "./GaugePeaks";
import base from "./design.module.css";
import styles from "./storm.module.css";

type Props={
  data:DesignDetail; frame:Frame; event:EventInput; roof?:Model; proposal?:Proposal; patch?:GroundChange; waiting:boolean;
  queryFor:(ref:string)=>Omit<DesignQuery,"key">; close:()=>void; apply:(ref?:string)=>void;
};

const examples:readonly {date:string;month:string;title:string;hour?:number;flow?:boolean}[]=[
  {date:intenseHour.rainDate,month:"Oct 2022",title:"Intense hour",hour:Number(intenseHour.through)},
  {date:"2024-01-08",month:"Jan 2024",title:"Summer rain"},
  {date:"2024-04-02",month:"Apr 2024",title:"Autumn rain"},
  {date:"2011-02-05",month:"Feb 2011",title:"Gauge review"},
  {date:"2022-08-23",month:"Aug 2022",title:"Winter flow",hour:15,flow:true},
];

function offset(date:string,days:number) {
  return new Date(Date.parse(date)+days*86_400_000).toISOString().slice(0,10);
}

function Calendar({data,change}:{data:Rainfall;change:(date:string)=>void}) {
  const {date,periods,month}=data;
  const peak=Math.max(1,...month.map(d=>d.totalMm??0));
  const range=periods.find(p=>p.first<=date && date<=p.last)!;
  return <div className={styles.calendar}>
    <div className={styles.date}>
      <button aria-label="Previous gauge day" disabled={date===range.first} onClick={()=>change(offset(date,-1))}><ChevronLeft size={17}/></button>
      <input type="date" aria-label="Gauge day ending" value={date} min={periods[0].first} max={periods.at(-1)!.last}
        onChange={e=>{ if (e.target.validity.valid && e.target.value) change(e.target.value); }}/>
      <button aria-label="Next gauge day" disabled={date===range.last} onClick={()=>change(offset(date,1))}><ChevronRight size={17}/></button>
    </div>
    <div className={styles.days} role="group" aria-label="Daily totals this month">
      {month.map(d=>{
        const label=dayName(d.date,true)+" · "+mm(d.totalMm)+" · "+status(d);
        return <button key={d.date} title={label} aria-label={label} aria-pressed={date===d.date}
          data-status={d.status} onClick={()=>change(d.date)}>
          <span style={{height:Math.max(3,(d.totalMm??0)*100/peak)+"%"}}/>
        </button>;
      })}
    </div>
    <p>Day ends at 09:00 AEST</p>
    <p>Daily totals · Blue passes checks · Grey held · Gap missing</p>
  </div>;
}

function Notes({rain}:{rain:Rainfall}) {
  const station=selectedGauge(rain);
  const d=station.day!;
  return <details className={base.sources}>
    <summary>Sources, checks and coverage</summary>
    <div className={styles.sources}>
      <div>
        <h3>{station.sourceName} · {station.id}</h3>
        <p>Daily total {mm(d.totalMm)} · Code {d.quality??"unknown"} · Interval sum {mm(d.sumMm)}.
          {" "}{d.readingCount} rain readings, {d.rejected} excluded.
          {" "}{d.levelSamples} level samples kept, {d.omitted} excluded.</p>
        <p>Gauge days ending {rain.periods.map(({first,last})=>dayName(first,true)+" to "+dayName(last,true)).join(" and ")}.</p>
        <p><a href={rain.source}>{rain.credit}</a> · <a href={rain.licence}>CC BY 4.0</a>.
          Intervals grouped by hour. Archive {rain.version}.</p>
        <div className={base.row}>{rain.sources.map(s=>
          <a key={s.series} href={s.url} target="_blank" rel="noreferrer">{s.series} XML <ArrowUpRight size={13}/></a>)}</div>
        {rain.flow && <>
          <h3>Creek flow</h3>
          <p>{rain.flow.checkedHours} of 24 hourly means checked. Daily mean {rain.flow.meanM3s!=null
            ? rate(rain.flow.meanM3s) : "unavailable"} · Code {rain.flow.quality??"unknown"}.
            {" "}Archive {rain.flow.version}.</p>
          <div className={base.row}>{rain.flow.sources.map(s=>
            <a key={s.series} href={s.url} target="_blank" rel="noreferrer">{s.series} XML <ArrowUpRight size={13}/></a>)}</div>
        </>}
        <p>Locator adapted from {locator.credit} · <a href={locator.licence}>CC BY 4.0</a>.
          {" "}Simplified roads, waterways and 50 m contours. Retrieved {locator.dates.join(", ")}.</p>
        <div className={base.row}>{Object.entries(locator.sources).map(([k,url])=>
          <a key={k} href={url} target="_blank" rel="noreferrer">{k}<ArrowUpRight size={13}/></a>)}</div>
      </div>
      <div><h3>Reading the charts</h3>
        {rain.notes.map(note=><p key={note}>{note}</p>)}
        <p>Rain and level intervals include the end time and exclude the start. The flow series labels each hour
          by its start. Daily flow requires 24 checked hours consistent with the published mean.</p>
        <p>Hourly site balances apply cumulative rain to
          the current draft. Storage fills once, with no drawdown. The 3D view routes the selected total as one event.</p>
      </div>
    </div>
  </details>;
}

function Study({data,frame,event,roof,proposal,patch,waiting,queryFor,apply,rain,through,close}:Props&{rain:Rainfall;through:number}) {
  const showFlow=useSearchParams().get("creek")==="flow";
  const station=selectedGauge(rain);
  const day=station.day!;
  const selected=observation(rain,through);
  const steps=useMemo(()=>!waiting && observation(rain,24) ?
    recordedSteps({data:rain,hours:24},frame,event,proposal,patch) : undefined,[rain,frame,event,proposal,patch,waiting]);
  const step=steps?.[through-1];
  const comparisons=step ? compareGauges({data:rain,hours:through},frame,event,proposal,patch) : [];
  const query=selected && !waiting ? queryFor(selected.rainRecord) : undefined;
  const at=rain.hours[through-1];
  const {record,chosen}=selectedAddress(data.assessment);
  const latest=rain.weatherPeriods?.at(-1)?.last;
  const inRange=!latest || rain.weatherPeriods.some(({first,last})=>first<=rain.date && rain.date<=last);
  const weather=useEvidence<WindReport>(inRange ? stationUrl(rain.uuid,{rainDate:rain.date}) : undefined);
  const wind=forGauge(weather.data,rain);
  const interval={date:rain.date,through,gauge:rain.gauge,rainVersion:rain.version,
    flow:showFlow,registry:isDistrictAddress(rain.uuid)};
  // The same surrounding terrain, roof heights and crown scan support both studies.
  const canTest=data.shade?.uuid===chosen.uuid && !data.shade.unavailable;
  useEffect(()=>{
    if (!weather.pending && window.location.hash==="#hour-weather") {
      document.getElementById("hour-weather")?.scrollIntoView({block:"start"});
    }
  },[weather.pending]);
  const {street,place}=addressParts(record.name);
  const file=`addr-${rain.addressPfi}-${rain.gauge}-${rain.date}`;
  function choose(date=rain.date,gauge=rain.gauge,hour=through,flow=showFlow) {
    changeQuery({rainDate:date,gauge,through:String(hour),rainVersion:rain.version,creek:flow ? "flow" : null},true);
  }
  const setHour=(h:number)=>changeQuery({through:String(h)},true);
  return <section className={base.design} data-storm={rain.date}>
    <header className={base.heading}>
      <div>
        <button className={styles.back} onClick={close}><ArrowLeft size={15} aria-hidden/>Site design</button>
        <h1>Recorded rain</h1>
        <p>{street} · {place} <span className={styles.area}>· {format(data.lotM2,"m²",0)}</span></p>
      </div>
      <div className={base.row}>
        <button disabled={waiting} onClick={()=>download(gaugeCsv(rain,data,event,steps),file+".csv","text/csv;charset=utf-8")}>
          <Download size={15} aria-hidden/>Hourly CSV</button>
        <button disabled={waiting} onClick={()=>download(JSON.stringify(gaugePoints(rain,data,event,comparisons,query,through)),file+".geojson","application/geo+json")}>
          <Download size={15} aria-hidden/>Gauge GeoJSON</button>
      </div>
    </header>
    <div className={styles.examples} role="group" aria-label="Brushy Creek examples" data-flow={!!rain.flow}>
      <span>Brushy Creek</span>
      {examples.map(({date,month,title,hour=24,flow=false})=>{
        if (flow && !rain.flow) return null;
        const active=rain.date===date && rain.gauge===intenseHour.gauge && through===hour && flow===showFlow;
        return <button key={date} aria-label={title+" · "+month} aria-pressed={active}
          onClick={()=>choose(date,intenseHour.gauge,hour,flow)}>{title}<span>{month}</span></button>;
      })}
    </div>
    <div className={styles.sheet}>
      <div className={styles.main}>
        <Calendar data={rain} change={date=>choose(date)}/>
        <div className={styles.title}>
          <div><h2>{station.name}</h2><p>{distance(station.distanceM)} from site · {clock(rain.start)} to {clock(rain.end)} AEST</p></div>
          <div><strong>{mm(day.totalMm)}</strong><p>24 h total</p></div>
        </div>
        <GaugePeaks rain={rain} through={through} select={(date,hour,flow)=>choose(date,rain.gauge,hour,flow)}/>
        {!selected && <div role="status" className={styles.held}>
          <TriangleAlert size={18} aria-hidden/><div><b>{status(day)} · Rain held from model</b><p>{reason(day)}</p></div>
        </div>}
        {showFlow && !rain.flow && <p role="status">No matching flow archive. Showing creek levels.</p>}
        <GaugeCharts data={rain} through={through} flow={showFlow} change={setHour}
          action={selected && <div className={styles.use}>
            <strong>{mm(selected.rainMm)} so far</strong>
            <button disabled={waiting} onClick={()=>apply(selected.rainRecord)}>Test on site <ArrowUpRight size={15} aria-hidden/></button>
          </div>}/>
        {wind && <a className={styles.weatherLink} href="#hour-weather">Wind and air at this hour ↓</a>}
        {selected && <div className={styles.preview}>
          <h3>At {street} <span>· {mm(selected.rainMm)} by {clock(at.end)} AEST</span></h3>
          {step ? <dl>
            <div><dt>Rain on lot</dt><dd>{litres(step.grossL)}</dd></div>
            <div><dt>Existing runoff</dt><dd>{litres(step.existingRunoffL)}</dd></div>
            {(proposal || patch) && <div><dt>Proposed runoff</dt><dd>{litres(step.proposedRunoffL)}</dd></div>}
            {proposal && <div><dt>Tank capture</dt><dd>{litres(step.capturedL)}</dd></div>}
            {proposal && <div><dt>New roof overflow</dt><dd>{litres(step.overflowL)}</dd></div>}
          </dl> : <p role="status">Checking the drawn surface…</p>}
          <p>Assumes even rain and {mm(event.lossMm)} open ground retention.
            {step && step.existingRunoffL==null && " No building footprint for runoff."}
            {proposal && " The tank starts with "+litres(event.storageL)+" free."}
            {patch && " Drawn surface retention is "+mm(patch.retentionMm)+"."}</p>
          {step && <GaugeComparison rows={comparisons} current={station.id} total={rain.gauges.length}
            switchTo={id=>choose(rain.date,id)}/>}
        </div>}
      </div>
      <div className={styles.side}>
        <GaugeLocator data={rain} change={gauge=>choose(rain.date,gauge)}/>
        {selected && roof && chosen.uuid===rain.roofUuid && <div className={styles.roof}>
          <h3>{roof.sharedRoof?"Shared roof":"Roof"} · {litres(roof.measurements.planM2*selected.rainMm)}</h3>
          <p>{roof.source} · Gross rain on the {format(roof.measurements.planM2,"m²",2)} roof plan.
            The site balance uses {frame.site.footprintM2==null ? "no building estimate" :
              format(frame.site.footprintM2,"m²",2)+" of mapped buildings"} separately.</p>
          <Link href={sitesLink(rain.roofUuid,"roof")+"&"+new URLSearchParams({rainRecord:selected.rainRecord})}>
            View rain by facet <ArrowUpRight size={14} aria-hidden/>
          </Link>
        </div>}
      </div>
    </div>
    <div className={base.summary}>
      <span>Creek heights are local to each station. They cannot establish water depth or flooding at {street}.</span>
      <span>Melbourne Water via <a href={rain.source}>Water Data Online</a> · <a href={rain.licence}>CC BY 4.0</a></span>
    </div>
    <div id="hour-weather" className={styles.weather} aria-busy={weather.pending}>
      {wind ? <WeatherHour data={wind} through={through} setHour={setHour} rainMm={selected ? at.rainMm : undefined}
        action={canTest ? {link:(id,bearing)=>windEventUrl(scenarioLink(chosen,"wind"),wind,interval,id,bearing)}
          : {unavailable:data.shade?.unavailable}}/> :
        <div className={base.row} role="status">
          {!inRange && latest ? <>
            <span>Station weather is unavailable for this day. Gauge dates with weather coverage span{" "}
              {rain.weatherPeriods.map(p=>dayName(p.first,true)+" to "+dayName(p.last,true)).join(" and ")}.</span>
            <button type="button" onClick={()=>choose(latest)}>Open {dayName(latest,true)}</button>
          </>
            : weather.pending ? <span>Checking nearby weather stations…</span>
            : <><span>{weather.error ? "Could not load nearby weather. Rain records remain available." :
              "Station records do not match this gauge day and site release."}</span>
              <button type="button" onClick={weather.retry}><RotateCcw size={15}/>Retry weather</button></>}
        </div>}
    </div>
    <Notes rain={rain}/>
    <DataAccess uuid={data.uuid} roofUuid={rain.roofUuid} rainfall={{gauge:rain.gauge,date:rain.date,version:rain.version,includeMonth:true,includePeaks:true}}
      design={query} wind={wind && {rainDate:rain.date,version:wind.version}}/>
  </section>;
}

export default function StormView(props:Props) {
  const params=useSearchParams();
  const hour=params.get("through")??"24";
  const through=Number(hour);
  const valid=Number.isInteger(through) && through>=1 && through<=24 && String(through)===hour;
  const fields={date:params.get("rainDate")??undefined,gauge:params.get("gauge")??undefined,version:params.get("rainVersion")??undefined};
  const result=useEvidence<Rainfall>(valid ? gaugeURL(props.data.uuid,fields,true) : undefined);
  // Keep the page height and date controls in place while browsing days.
  // Block the previous preview and exports until the new series is ready.
  const [last,setLast]=useState<Rainfall>();
  const current=result.data?.snapshot===props.data.snapshot ? result.data : undefined;
  if (current && last!==current) setLast(current);
  const shown=current ?? (result.pending && last?.uuid===props.data.uuid && last.snapshot===props.data.snapshot ? last : undefined);
  if (shown) return <div className={styles.study} aria-busy={result.pending}>
    <div inert={result.pending}><Study {...props} rain={shown} through={through}/></div>
    {result.pending && <div role="status">Reading local gauge records…</div>}
  </div>;
  if (result.pending) return <div className="ex-busy" role="status">Reading local gauge records…<section/></div>;
  const canReset=!valid || fields.version!=null || (fields.date!=null && fields.date!==intenseHour.rainDate) ||
    (fields.gauge!=null && fields.gauge!==intenseHour.gauge);
  return <section className="ex-message" role="alert"><h2>Recorded rain unavailable</h2>
    <p>{!valid ? "Choose an hour from 1 to 24." : result.error || "The site release changed. Reload the address to continue."}</p>
    <div className={base.row}>
      <button onClick={()=>props.apply()}><ArrowLeft size={15} aria-hidden/>Use manual rain</button>
      {result.error && <button onClick={result.retry}><RotateCcw size={15} aria-hidden/>Retry</button>}
      {canReset && <button onClick={()=>changeQuery({...intenseHour,through:"24",rainVersion:null,creek:null},true)}>
        Open October 2022</button>}
    </div>
  </section>;
}
