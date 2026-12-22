import { useEffect } from "react";
import Link from "next/link";
import { ArrowDown, ArrowUp, ArrowUpRight, Download, RotateCcw } from "lucide-react";
import { downhill } from "@/lib/elevation";
import { changeQuery, download, format } from "@/lib/explorer/display";
import type { ScenarioSeries } from "@/lib/scenarios/types";
import { frequency, sectorIndex, type Station, type WindReport } from "@/lib/scenarios/station-wind";
import { gaugeEventUrl, matchesGaugeDay, seasons, stationUrl, windControls, windCsv, windSelection, years, type WindSettings } from "@/lib/scenarios/wind-view";
import { useEvidence } from "@/lib/sites/client";
import WeatherHour from "./WeatherHour";
import WindRose, { windLabel } from "./WindRose";
import styles from "./station-wind.module.css";

const clock=(hour:number)=>(hour%12||12)+(hour<12 ? " am" : " pm");
const periods:Record<string,string>={all:"All seasons",summer:"Summer · Dec–Feb",autumn:"Autumn · Mar–May",
  winter:"Winter · Jun–Aug",spring:"Spring · Sep–Nov"};
const reset=()=>changeQuery(Object.fromEntries(windControls.map(key=>[key,null])));

export function useStationWind(uuid:string|undefined,params:Pick<URLSearchParams,"getAll">) {
  const {query,station:id,invalid,event}=windSelection(params);
  const result=useEvidence<WindReport>(uuid && !invalid ? stationUrl(uuid,query) : undefined);
  const {data}=result;
  const station=id ? data?.stations.find(s=>s.id===id) : data?.stations[0];
  const mismatch=data && (!station || data.uuid!==uuid || (event && !matchesGaugeDay(data,event.date)));
  const pinned=data && !mismatch ? {...query,version:data.version} : undefined;
  return {...result,query,pinned,event,station:mismatch ? undefined : station,invalid:invalid || !!mismatch,enabled:!!uuid};
}

type Observations=ReturnType<typeof useStationWind>;

function Filters({query}:{query:Observations["query"]}) {
  const temperatures=[20,25,30,35,40];
  if (query.minAirC!=null && !temperatures.includes(query.minAirC)) temperatures.push(query.minAirC);
  return <div className={styles.filters}>
    <label>Melbourne time
      <select value={query.hour??"all"} onChange={e=>changeQuery({windHour:e.target.value})}>
        <option value="all">All hours</option>
        {Array.from({length:24},(_,hour)=><option key={hour} value={hour}>{clock(hour)}</option>)}
      </select>
    </label>
    <label>Season
      <select value={query.season} onChange={e=>changeQuery({windSeason:e.target.value})}>
        {seasons.map(key=><option key={key} value={key}>{periods[key]}</option>)}
      </select>
    </label>
    <label>Year
      <select value={query.year??"all"} onChange={e=>changeQuery({windYear:e.target.value})}>
        <option value="all">{years[0]}–{years.at(-1)}</option>
        {years.map(year=><option key={year} value={year}>{year}</option>)}
      </select>
    </label>
    <label>Station air
      <select value={query.minAirC??"all"} onChange={e=>changeQuery({windMinC:e.target.value})}>
        <option value="all">Any temperature</option>
        {temperatures.sort((a,b)=>a-b).map(t=><option key={t} value={t}>{t}°C or warmer</option>)}
      </select>
    </label>
  </div>;
}

export function StationLink({wind,bearing}:{wind:Observations;bearing:number}) {
  if(!wind.enabled)return null;
  // Keep this link in the layout while readings load so the map, tree
  // controls and direction comparison stay where the user left them.
  const {station,event,pending,invalid,error,query}=wind;
  const {hour,season,year,minAirC}=query;
  const context=event ? "Gauge day "+event.date+" · Hour "+event.through+" of 24" :
    [hour!=null ? clock(hour) : "All hours",season!=="all" && season,year || "2020–24",
      minAirC!=null && format(minAirC,"°C")+" or warmer"].filter(Boolean).join(" · ");
  let title="No matching wind readings";
  if(pending)title="Loading station readings…";
  else if(invalid || error)title="Station readings unavailable";
  else if(event && station)title="Weather during recorded rain";
  else if(station?.count) {
    const sector=station.sectors[sectorIndex(bearing)];
    title=downhill(sector.bearing)+" sector at "+station.name+" · "+format(frequency(sector.count,station.count),"%");
  }
  return <a className={styles.link} href="#station-wind">
    <span>{title}<small>{invalid ? "Check station settings" : context}</small></span><ArrowDown size={15}/>
  </a>;
}

function Stations({report,selected}:{report:WindReport;selected:Station}) {
  const {count,calm,air}=selected;
  return <div className={styles.stations}>
    <div role="group" aria-label="Weather station" className={styles.picker}>
      {report.stations.map(s=><button key={s.id} type="button" aria-pressed={s.id===selected.id}
        data-station={s.id} onClick={()=>changeQuery({windStation:s.id})}>
        <span>{s.name}</span>
        <small>{format(s.distanceM/1000,"km")} · {format(s.elevationM,"m")} elevation</small>
      </button>)}
    </div>
    <div className={styles.sample} role="status">
      <b>{format(count)} of {format(report.scheduled)} hours</b>
      <p>{format(calm)} calm · {format(count-calm)} with direction</p>
      {air && <p>Mean air {format(air.meanC,"°C")} from {format(air.count)} readings</p>}
      {count>0 && report.minAirC!=null && <p>Each station uses its own temperature.</p>}
    </div>
  </div>;
}

function DirectionTable({station,series,input,choose}:{
  station:Station;series?:ScenarioSeries;input:WindSettings;choose?:(from:number)=>void;
}) {
  const {sectors,count}=station;
  const label=input.trees ? input.planting ? "with proposed trees" : "with trees" : "without trees";
  return <div className={styles.comparison}>
    <div className={styles.headings}><span>From</span><span>At {station.name}</span><span>Open paths</span></div>
    <div role="group" aria-label="Compare wind and open paths">
      {sectors.map((s,i)=>{
        const paths=series?.points[i]?.percent;
        const active=!!choose && input.bearing===s.bearing;
        const share=frequency(s.count,count);
        return <button className={styles.row} key={s.bearing} data-wind-from={s.bearing}
          type="button" disabled={!choose} aria-pressed={active} onClick={()=>choose?.(s.bearing)}
          aria-label={windLabel(s,count)+(paths!=null ? " · "+format(paths,"%")+" open paths "+label : "")}>
          <b>{downhill(s.bearing)}</b><span><i><i style={{width:(share??0)+"%"}}/></i>{format(share,"%")}</span>
          <span><i><i style={{width:(paths??0)+"%"}}/></i>{format(paths,"%")}</span>
        </button>;
      })}
    </div>
    {choose ? <div className={styles.hint}><span>{input.bearing%45 ? "Map at "+input.bearing+"°. Choose a row to test its centre." : "Test a direction "+label+"."}</span>
      <a href="#scenario-map">See map <ArrowUp size={14}/></a>
    </div> : <p>Open paths are unavailable for this site.</p>}
  </div>;
}

function StationDetails({report,station,url}:{report:WindReport;station:Station;url:string}) {
  const {location,sources}=station;
  return <details className={styles.details}>
    <summary>Compare stations and check the readings</summary>
    <div className={styles.notes}>
      <div>
        <h3>How often did directions match?</h3>
        <p>Only hours with a direction at both stations count. Each wind falls into the nearest of eight compass directions.</p>
        {report.pairs.filter(p=>p.stationA===station.id || p.stationB===station.id).map(pair=>{
          const id=pair.stationA===station.id ? pair.stationB : pair.stationA;
          const other=report.stations.find(s=>s.id===id)!;
          const {sameSector:same,bothDirectional:both,oppositeSector}=pair;
          return <div key={id} className={styles.pair}>
            <strong>{station.name} &amp; {other.name}</strong>
            {both ? <><b>{format(frequency(same,both),"%")} matched</b>
              <p>{format(same)} of {format(both)} hours in the same direction · {format(oppositeSector)} opposite</p>
            </> : <p>No simultaneous directions in this sample.</p>}
          </div>;
        })}
      </div>
      <div>
        <h3>{station.name} · {location.bureauId}</h3>
        <p>{format(station.missing)} missing hours · {format(station.rejected)} unusable winds.
          {report.minAirC!=null && " "+format(station.belowMinimum)+" below the minimum · "+format(station.missingAir)+" without checked air temperature."}
          {" "}Wind percentages include calm hours. Speeds on a boundary count towards the higher band.</p>
        <p>Positions differ between sources. Distances use the <a href={location.url} target="_blank" rel="noreferrer">Bureau GPS record</a> ({location.compiled}).</p>
        <dl className={styles.coordinates}>
          <dt>GPS</dt><dd>{station.lat}°, {station.lon}° · {format(station.elevationM,"m")}</dd>
          <dt>NOAA</dt><dd>{location.csvLat.toFixed(4)}°, {location.csvLon.toFixed(4)}° · {format(location.csvElevationM,"m")}</dd>
        </dl>
        <p><a href={report.source} target="_blank" rel="noreferrer">NOAA Global Hourly</a> · <a href={report.formatUrl} target="_blank" rel="noreferrer">Quality codes</a> · <a href={url} target="_blank" rel="noreferrer">Results as JSON <ArrowUpRight size={13}/></a></p>
        <p className={styles.files}>Source CSVs {sources.map(s=><a key={s.year} href={s.url} title={"SHA-256 "+s.sha256}>{s.year}</a>)}</p>
        <p>The first local day starts in the 2019 UTC file. Only quality 1 readings and explicit calm winds with checked speed are used.</p>
      </div>
    </div>
  </details>;
}

export default function StationWind({wind,input,series,choose,design}:{
  wind:Observations;input:WindSettings;series?:ScenarioSeries;choose?:(from:number,station?:string)=>void;design:string;
}) {
  const {data,station,error,pending,invalid,pinned,retry,event}=wind;
  const enabled=wind.enabled;
  useEffect(()=>{
    // On a fresh address lookup the target mounts after the browser processes the fragment.
    if (enabled && window.location.hash==="#station-wind") {
      document.getElementById("station-wind")?.scrollIntoView({block:"start"});
    }
  },[enabled]);
  if (!enabled) return null;
  if (event) return <div className={styles.event} id="station-wind" aria-busy={pending}>
    {data && station && !invalid ? <WeatherHour data={data} through={event.through}
      action={{active:choose && {id:station.id,bearing:input.bearing},choose:choose && ((id,bearing)=>{
        choose(bearing,id);
        document.getElementById("scenario-map")?.scrollIntoView({block:"center"});
      })}}
      setHour={h=>changeQuery({windThrough:String(h)},true)}/> :
      <div className={styles.panel} role="status">
        {pending ? "Reading station observations…" : invalid ? "These station or gauge settings are unavailable." : error}
      </div>}
    <nav className={styles.links} aria-label="Explore other weather data">
      {!invalid && !pending && <Link href={gaugeEventUrl(design,event)}>Back to recorded rain</Link>}
      {error && <button type="button" onClick={retry}><RotateCcw size={15}/>Retry observations</button>}
      <button type="button" onClick={reset}>Five-year wind rose <ArrowUpRight size={15}/></button>
    </nav>
  </div>;
  const url=data && pinned && stationUrl(data.uuid,pinned);
  return <section className={styles.panel} id="station-wind" aria-labelledby="station-title" aria-busy={pending}>
    <div className={styles.heading}>
      <div>
        <h2 id="station-title">Wind at nearby stations</h2>
        <p>Compare recorded wind directions with modelled open paths at this property.</p>
      </div>
      {data && station && <button type="button" onClick={()=>download(windCsv(data,input,series),
        "addr-station-wind-"+data.uuid+".csv","text/csv")}><Download size={16}/>Station CSV</button>}
    </div>
    {!invalid && <Filters query={wind.query}/>}
    {pending && <p className={styles.loading} role="status">Reading station observations…</p>}
    {(invalid || error) && <div className={styles.notice} role="status">
      <p>{invalid ? "These station settings are unavailable. Reset the filters to explore the nearby stations." : error}</p>
      <button type="button" onClick={invalid ? reset : retry}><RotateCcw size={15}/>{invalid ? "Reset station filters" : "Retry observations"}</button>
    </div>}
    {data && station && url && <>
      <div className={styles.body}>
        <Stations report={data} selected={station}/>
        {station.count ? <>
          <WindRose station={station} bearing={input.bearing} choose={choose}/>
          <DirectionTable station={station} series={series} input={input} choose={choose}/>
        </> : <div className={styles.empty} role="status">
          <h3>No qualifying winds at {station.name}</h3>
          <p>Try a different station or widen the time and temperature filters.</p>
          <button type="button" className="ex-btn" onClick={reset}>Reset station filters</button>
        </div>}
      </div>
      <p className={styles.caption}>NOAA Global Hourly · {data.first.slice(0,4)}–{data.last.slice(0,4)}. Local terrain and shelter can change the wind at the property.</p>
      <StationDetails report={data} station={station} url={url}/>
    </>}
  </section>;
}
