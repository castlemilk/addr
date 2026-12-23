import { useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowUpRight, Box, Check, Copy, Download, Map as MapIcon, RotateCcw, Trees } from "lucide-react";
import { downhill } from "@/lib/elevation";
import { addressParts, changeQuery, csv, download, format, mapLink } from "@/lib/explorer/display";
import { designLink, districtIdentity, sitesLink, explorerLink, LICENCE } from "@/lib/explorer/street";
import type { PropertyData } from "@/lib/explorer/types";
import { propertyPath } from "@/lib/property-links";
import { windControls } from "@/lib/scenarios/wind-view";
import { controls, readInput } from "@/lib/scenarios/links";
import { comparison, evaluate, maxRise, unpack, type Packet } from "@/lib/scenarios/packet";
import { SCENARIOS, scenarioQuery, type Settings, type ScenarioReport, type StudyResult } from "@/lib/scenarios/types";
import type { Daylight, DaylightLayer } from "@/lib/scenarios/cartography";
import { HeatLink } from "../sites/NeighbourhoodHeat";
import { siteAddress, useAssessment } from "@/lib/sites/client";
import { daylightGeoJson } from "@/lib/sites/export";
import FloodMeasures, { metres } from "../sites/FloodMeasures";
import ScenarioMap, { type FloodShapes, type MapVisibility } from "./ScenarioMap";
import Series from "./ScenarioSeries";
import StationWind, { StationLink, useStationWind } from "./StationWind";
import TreeTrial, { clearTrial, useTreeTrial } from "./TreeTrial";
import DataAccess from "./DataAccess";
import ScenarioExamples, { modes } from "./ScenarioExamples";
import styles from "./scenarios.module.css";

const reset=Object.fromEntries([...controls,...windControls,"water","planning","study","footprint","daylight","treeView"].map(k=>[k,null]));
const methods={
  flood:"Where could water reach?",
  heat:"How much ground is shaded?",
  wind:"How open is the site upwind?",
};
const disclaimers={
  flood:"A level water surface over bare ground. This does not predict a flood or account for drainage.",
  heat:"Direct sun and shade are clues to heat exposure. The shade model cannot estimate air or surface temperature.",
  wind:"Open sightlines show gaps between obstacles. Actual wind speed and turbulence are unknown.",
};
const clock=(h:number)=>{
  const minutes=Math.round(h*60);
  return (Math.floor(minutes/60)%12 || 12)+":"+String(minutes%60).padStart(2,"0")+(h>=12 ? " pm" : " am");
};

function Slider({label,value,unit,min,max,step,start,end,change}:{
  label:string;value:number;unit:string;min:number;max:number;step:number;start:string;end:string;change:(v:number)=>void;
}) {
  return <label className={styles.slider}>
    <span>{label}<b>{unit}</b></span>
    <input type="range" aria-label={label} aria-valuetext={unit} value={value} min={min} max={max} step={step}
      onChange={e=>change(e.currentTarget.valueAsNumber)}/>
    <span>{start}{max===359 && <><span>E</span><span>S</span><span>W</span></>}<span>{end}</span></span>
  </label>;
}

function Controls({report,visibility,shapes,hours,update,relief}:{
  report:ScenarioReport;visibility:MapVisibility;shapes?:FloodShapes;hours?:DaylightLayer;relief:number;update:(v:Settings)=>void;
}) {
  const {input,result,planning}=report;
  const proposal=!!report.canopy?.planted.length;
  if (input.scenario==="flood") {
    // Keep a custom shared water level visible even when it exceeds the natural range.
    const max=Math.max(maxRise(relief),Math.ceil(input.rise*2)/2);
    const toggle=(key:keyof MapVisibility,title:string)=><label><input type="checkbox" checked={visibility[key]}
      onChange={()=>changeQuery({[key]:visibility[key] ? "false" : null},true)}/>{title}</label>;
    const names=planning && [...new Set(planning.controls.map(c=>c.name+" ("+c.code+")"))];
    return <>
      {result && <Slider label="Above low ground" value={input.rise} unit={input.rise.toFixed(2)+" m"}
        min={0} max={max} step={max>2 ? .05 : .01} start="0 m" end={max+" m"} change={rise=>update({...input,rise})}/>}
      {(!!planning?.controls.length || shapes?.study || shapes?.footprint) && <div className={styles.checks}>
        {result && toggle("water","Water depth")}
        {!!planning?.controls.length && toggle("planning","Planning control")}
        {shapes?.study && toggle("study","1% AEP study")}
        {shapes?.footprint && toggle("footprint","Building")}
      </div>}
      {!!planning?.controls.length && <>
        <p className={styles.control}><b>{format(planning.percent,"%",2)} planning overlap</b>
          {names?.join(", ")} {names?.length===1 ? "covers" : "cover"} {format(planning.areaM2,"m²",2)} of the lot. {result && "The mapped boundary stays fixed as the water moves."}</p>
      </>}
      {planning && !planning.controls.length && <p className={styles.control}><b>No planning overlap</b>The planning layers checked here cannot rule out flooding.</p>}
      {shapes?.study && <p className={styles.control}><b>{metres(shapes.studyM2)} inside the 1% AEP study</b>
        The study maps a flood with a 1% annual chance of being equalled or exceeded.</p>}
      {!planning && <p className={styles.control}>Planning coverage is unavailable for this lot.</p>}
    </>;
  }
  if (!result) return null;
  return <>
    {input.scenario==="heat" ? <>
      <div className={"ex-switch "+styles.daylight} data-proposal={proposal||undefined} role="group" aria-label="Sunlight map">
        {(proposal ? [["","At time"],["newShade","New shade hours"],["addedShade","All tree shade hours"],["directSun","Sun hours"]]
          : [["","At time"],["addedShade","Tree shade hours"],["directSun","Sun hours"]]).map(([id,title])=>
          <button key={id} type="button" aria-pressed={(hours?.kind??"")===id}
            onClick={()=>changeQuery({daylight:id||null},true)}>{title}</button>)}
      </div>
      <div className="ex-switch" role="group" aria-label="Season">
        {(["summer","winter"] as const).map(season=><button key={season} type="button" aria-pressed={input.season===season}
          onClick={()=>update({...input,season})}>{season==="summer" ? "15 Jan · Summer" : "15 Jul · Winter"}</button>)}
      </div>
      {!hours && <Slider label="Melbourne time" value={input.hour} unit={clock(input.hour)} min={8} max={17} step={.25}
        start="8 am" end="5 pm" change={hour=>update({...input,hour})}/>}
    </> : <div className={styles.direction}>
      <svg viewBox="-48 -48 96 96" aria-hidden>
        <circle r="44" fill="#f2f1fb"/><circle r="31" fill="none" stroke="#8f8bc9" strokeWidth="4" strokeDasharray="1 5.08"/>
        <text y="-34" textAnchor="middle" fontSize="10" fontWeight="700" fill="#1c1a45">N</text>
        <g transform={"rotate("+input.bearing+")"}><path d="M0 -26V22M-7 13L0 22L7 13" stroke="#1c1a45" strokeWidth="3.5" fill="none" strokeLinecap="round"/>
          <circle cy="-26" r="4.5" fill="#1c1a45"/></g>
      </svg>
      <Slider label="Wind from" value={input.bearing} unit={downhill(input.bearing)+" · "+input.bearing+"°"} min={0} max={359}
        step={1} start="N" end="N" change={bearing=>update({...input,bearing})}/>
    </div>}
    {(!hours || hours.kind==="directSun") && <label className={styles.trees}><Trees size={19} aria-hidden/>Include tree crowns
      <input type="checkbox" checked={input.trees} onChange={()=>update({...input,trees:!input.trees})}/></label>}
    {hours ? <>
      <p className={styles.control}>{hours.kind==="newShade" ? <>
        <b>{format(hours.duration.oneHourNewM2,"m²",0)} of {format(result.sampleAreaM2,"m²",0)} gain at least 1 h</b>
        Counts only new shade beyond existing trees, roofs and terrain.
      </> : hours.kind==="addedShade" ? <>
        <b>{format(hours.duration.threeHourM2,"m²",0)} of {format(result.sampleAreaM2,"m²",0)} gain at least 3 h</b>
        We compare the same ground with and without {proposal ? "all existing and proposed crowns" : "the modelled crowns"}.
      </> : <b>Direct sun on {format(result.sampleAreaM2,"m²",0)} of open ground</b>}
        {" "}Hourly estimates from 8 am to 5 pm in Melbourne. Each end counts for half an hour.</p>
      <button type="button" className={styles.export} onClick={()=>download(JSON.stringify(daylightGeoJson(report,hours)),
        "addr-"+hours.kind+"-"+report.uuid+".geojson","application/geo+json")}><Download size={15}/>Download hours as GeoJSON</button>
    </> : <p className={styles.control}>{result.scenario==="heat" ? <>
      <b>{format(result.treeShadeM2,"m²",0)} of extra shade with trees</b>
      Sun {format(result.sun.altitude,"°",0)} above the horizon, towards {downhill(result.sun.azimuth)}.
    </> : result.scenario==="wind" && <>
      <b>Trees screen {format(result.treeScreenPoints,"%")} of all sightlines</b>
      Arrows point downwind. The test looks upwind from 1.5 m above the ground.
    </>}</p>}
  </>;
}

function Reading({result}:{result:StudyResult}) {
  const value=result.scenario==="flood" ? result.wetPercent : result.scenario==="heat" ? result.shadePercent : result.openPercent;
  return <div className={styles.reading} data-result={result.scenario} aria-live="polite" aria-atomic>
    <strong>{format(value,"%")}</strong>
    <div>{result.scenario==="flood" ? <>
      <b>of the lot reached</b>{format(result.wetM2,"m²",0)} at {format(result.levelAhd,"m AHD",2)}
    </> : result.scenario==="heat" ? <>
      <b>of open ground in shade</b>{format(result.shadeM2,"m²",0)} of {format(result.sampleAreaM2,"m²",0)}
    </> : <>
      <b>of upwind paths open</b>Across {format(result.sampleAreaM2,"m²",0)} of open ground
    </>}</div>
  </div>;
}

function Method({report}:{report:ScenarioReport}) {
  const {input,uuid,evidence,result,planning,canopy}=report;
  return <details className={styles.method}>
    <summary>How this works and where the data comes from</summary>
    <div>
      <div>
        {result && <p>The map samples {format(result.sampleAreaM2,"m²",0)} at {format(result.grid.step,"m")} spacing. It uses at least {evidence.radius} m of surrounding ground.</p>}
        {result?.assumptions.map(p=><p key={p}>{p}</p>)}
        {result && result.scenario!=="flood" && <p>The surrounding model includes {evidence.roofs} roofs and {evidence.crowns} tree crowns. Their heights and profiles can be approximate.</p>}
        {input.scenario!=="flood" && evidence.warnings.map(w=><p key={w}>{w}</p>)}
      </div>
      <div>
        {evidence.terrain && <p><a href={evidence.terrainSource}>Vicmap Elevation</a>. {evidence.terrainNote}</p>}
        {canopy && <p><a href={canopy.source}>Vicmap Tree Urban</a>. {canopy.note}</p>}
        {!!canopy?.matches.length && <button type="button" className={styles.export} onClick={()=>download(csv([
          ["address_uuid","survey_ufi","estimated_height_m","historical_height_m","source","note"],
          ...canopy.matches.map(match=>[uuid,match.ufi,match.estimatedM,match.historicalM,canopy.source,canopy.note]),
        ]),"addr-tree-heights-"+uuid+".csv","text/csv")}><Download size={15}/>Height matches CSV</button>}
        {planning && <p>{planning.sources.map(s=><span key={s.layer}><a href={s.url}>Vicmap Planning {s.layer==="plan_zone" ? "zones" : "overlays"}</a> · {s.retrieved.slice(0,10)}<br/></span>)}
          Check <a href="https://www.melbournewater.com.au/building-and-works/flooding-information-and-advice/flood-planning-controls-explained">Melbourne Water</a> for current advice.</p>}
        {(planning || evidence.terrain) && <p>Vicmap © State of Victoria, Department of Transport and Planning, <a href={LICENCE}>CC BY 4.0</a>.</p>}
        <p><a href={propertyPath(input.scenario,uuid)+"?"+scenarioQuery(input)} target="_blank" rel="noreferrer">Open these values as JSON <ArrowUpRight size={14}/></a></p>
      </div>
    </div>
  </details>;
}

export default function ScenarioView({data,packet,pending}:{data:PropertyData;packet?:Packet;pending:boolean}) {
  const {address}=data;
  const {street,place}=addressParts(address.full_address);
  const params=useSearchParams();
  const mode=SCENARIOS.find(s=>params.get("scenario")===s) ?? "flood";
  const {input,invalid}=useMemo(()=>readInput(params,mode),[params,mode]);
  const base=useMemo(()=>packet && unpack(packet),[packet]);
  const layer=params.get("daylight");
  const kind:Daylight|undefined=mode==="heat" && (layer==="addedShade" || layer==="directSun" || layer==="newShade") ? layer : undefined;
  const trial=useTreeTrial(base,input,!!kind,params.get("treeView"));
  const prepared=trial.model;
  const report=useMemo(()=>prepared && evaluate(prepared,input),[prepared,input]);
  const {data:assessment,error,pending:checking,retry}=useAssessment(mode==="wind" ? undefined : siteAddress(data));
  const wind=useStationWind(mode==="wind" ? siteAddress(data) : undefined,params);
  const shapes=mode==="flood" && assessment ? {
    studyM2:assessment.site.studyM2,
    study:assessment.site.layers.find(l=>l.kind==="study")?.geometry,
    footprint:assessment.site.layers.find(l=>l.kind==="footprint")?.geometry,
  } : undefined;
  const visibility={
    planning:params.get("planning")!=="false",study:params.get("study")!=="false",footprint:params.get("footprint")!=="false",
    water:params.get("water")!=="false" || !(report?.planning?.controls.length || shapes?.study || shapes?.footprint),
  };
  const [compare,toggle]=useState(false);
  const season=input.scenario==="heat" ? input.season : undefined;
  const trees=input.scenario!=="flood" && input.trees;
  const needed=!!report?.result && (compare || !!kind || (!!wind.station && !wind.event));
  const paired=useMemo(()=>needed && prepared ? comparison(prepared,mode,season,trees) : undefined,[prepared,mode,season,trees,needed]);
  const hours=useMemo(()=>kind && paired?.duration?.[kind] ? {kind,duration:paired.duration} : undefined,[kind,paired]);
  const [copied,setCopied]=useState("");
  const copy=async()=>{
    try { await navigator.clipboard.writeText(window.location.href);setCopied("Copied"); }
    catch { setCopied("Use address bar"); }
    setTimeout(()=>setCopied(""),2000);
  };
  const update=(value:Settings,instant=false,stationId?:string)=>changeQuery({...(stationId && {windStation:stationId}),...(instant ? {daylight:null} : {}),...Object.fromEntries(controls.map(k=>[k,null])),
    ...Object.fromEntries(scenarioQuery(value))},true);
  const hasRoof=data.items.some(i=>i.kind==="primary");
  const detail=explorerLink(address,mode==="heat" ? "trees" : "elevation");
  return <div className={styles.view}>
    <div className="ex-title">
      <div><h1>{street}</h1><p>{place} · Property scenarios</p></div>
      <div className="ex-actions">
        <Link href={detail} className="ex-btn"><ArrowLeft size={15}/>Property</Link>
        <button type="button" className="ex-btn" onClick={copy}>{copied ? <Check size={16}/> : <Copy size={15}/>}{copied || "Copy link"}</button>
        <Link href={mapLink(data,hasRoof,false,!!data.elevation)} className="ex-btn ex-primary">{hasRoof ? <><Box size={16}/>3D Studio</> : <><MapIcon size={16}/>View map</>}</Link>
      </div>
    </div>
    <div className={styles.nav}>
      <nav aria-label="Scenarios">
        {SCENARIOS.map(s=>{
          const {Icon,name}=modes[s];
          return <button key={s} type="button" aria-pressed={s===mode} onClick={()=>{
            if (s===mode) return;
            trial.close();
            const keep=s!=="flood" && input.scenario!=="flood" && (input.historicalHeights || input.planting);
            changeQuery({...reset,scenario:s,...(keep && {
              historicalHeights:input.historicalHeights ? "true" : null,planting:input.planting??null,trees:String(input.trees),
              treeView:input.planting && trial.view!=="planted" ? trial.view : null,
            })});
          }}>
            <Icon size={18}/>{name}</button>;
        })}
      </nav>
      <div>{mode==="flood" && data.elevation && <Link href={explorerLink(address,"elevation")+"&runoff=1"}>Surrounding runoff <ArrowUpRight size={14}/></Link>}
        {data.elevation && <Link href={explorerLink(address,"elevation")}>{format(data.elevation.grade,"%")} slope <ArrowUpRight size={14}/></Link>}
        {data.metrics.canopy!=null && <Link href={explorerLink(address,"trees")}>{format(data.metrics.canopy,"%")} canopy <ArrowUpRight size={14}/></Link>}
      </div>
    </div>
    {invalid && <p role="alert">Some link settings were invalid. Showing the default scenario.</p>}
    {trial.problem && <div className={styles.warning} role="alert">
      <p>{trial.problem}</p><button type="button" className="ex-btn" onClick={clearTrial}>Clear tree settings</button>
    </div>}
    {report ? <>
      <div className={styles.board} data-study={mode}>
        {data.items.some(i=>i.kind==="lot") ?
          <ScenarioMap trial={trial} caption={input.scenario==="heat" ?
            clock(input.hour)+(input.season==="summer" ? " · 15 Jan" : " · 15 July") :
            input.scenario==="wind" ? "From "+downhill(input.bearing)+" "+input.bearing+"°" : ""} key={mode} data={data} report={report} visibility={visibility} shapes={shapes} hours={hours}/>
          : <div className="ex-blank">No single property outline</div>}
        <section className={styles.panel} key={"controls-"+mode} aria-label="Scenario controls">
          <div className={styles.kicker}><span>{mode==="flood" ? report.result ? "Water level" : "Flood maps" : mode==="heat" ? "Sun & shade" : "Wind exposure"}</span>{(report.result || invalid || shapes) && <button type="button" onClick={()=>{trial.close();changeQuery(reset,true);}}><RotateCcw size={14}/>Reset</button>}</div>
          <h2>{mode==="flood" && assessment && !report.result ? "Which areas are mapped?" : hours?.kind==="newShade" ? "Where does planting add shade?" : hours?.kind==="addedShade" ? "Where do trees add shade?" : hours ? "How much sun reaches the ground?" : methods[mode]}</h2>
          {hours ? <div className={styles.reading} data-result="heat" data-hours={hours.kind} aria-live="polite">
            <strong>{format(hours.kind==="newShade" ? hours.duration.meanNewHours : hours.kind==="addedShade" ? hours.duration.meanAddedHours : hours.duration.meanSunHours,"h",2)}</strong>
            <div><b>{hours.kind==="newShade" ? "of new shade from planting" : hours.kind==="addedShade" ? "of extra shade from trees" : "of direct sunlight"}</b>Average across open ground</div>
          </div> : report.result && <Reading result={report.result}/>}
          {kind && report.result && !hours && <p role="status">A full day is unavailable. Showing the selected time.</p>}
          {report.unavailable && <div className={styles.warning} role="status">
            <b>Scenario unavailable</b><p>{report.unavailable}</p><a href="#scenario-examples">Try a mapped example ↓</a>
          </div>}
          {!trial.open && <Controls report={report} relief={data.metrics.relief ?? 5} visibility={visibility} shapes={shapes} hours={hours} update={update}/>}
          {report.result && input.scenario==="wind" && !trial.open && <StationLink wind={wind} bearing={input.bearing}/>}
          {report.result && <TreeTrial trial={trial} report={report}/>}
          {report.result && <p className={styles.note}>{disclaimers[mode]}</p>}
        </section>
      </div>
      {checking && <p className={styles.control} role="status">{mode==="heat" ? "Checking neighbourhood heat coverage…" : "Checking lot and building intersections…"}</p>}
      {error && <p className={styles.control} role="status">Site comparison unavailable. {error} <button onClick={retry}>Retry</button></p>}
      {assessment && mode==="heat" && <HeatLink assessment={assessment}/>}
      {assessment && mode==="flood" && <section aria-label="Mapped flood evidence" className={styles.evidence}>
        <div>
          <h2>Mapped flood areas</h2>
          <p>{report.result ? "These boundaries are fixed. The water slider only changes the hypothetical water surface."
            : "The lot and building can be checked against fixed boundaries even when the water scenario is unavailable."}</p>
          <Link href={designLink(address)+"&tool=storms"}>Recorded rain and creek levels <ArrowUpRight size={14}/></Link>
          <Link href={designLink(address)}>Test a footprint and rain <ArrowUpRight size={14}/></Link>
          <Link href={sitesLink(address.uuid)+"&clips=1"}>Compare nearby sites <ArrowUpRight size={14}/></Link>
          {data.elevation && <Link href={sitesLink(address.uuid,"terrain")}>Explore lot terrain <ArrowUpRight size={14}/></Link>}
        </div>
        <FloodMeasures assessment={assessment}/>
      </section>}
      {report.result && prepared && <Series uuid={address.uuid} series={paired?.series} input={input} canopy={report.canopy} update={s=>update(s,true)}
        showingHours={!!hours} toggle={toggle}/>}
      {input.scenario==="wind" && <StationWind wind={wind} input={input} series={paired?.series}
        design={designLink(wind.event?.registry && wind.data ? districtIdentity(wind.data.addressPfi) : address)}
        choose={report.result ? (bearing,id)=>update({...input,bearing},false,id) : undefined}/>}
      <Method report={report}/>
      <DataAccess uuid={address.uuid} input={input} grids={!!hours} wind={wind.pinned}/>
    </> : pending ? <div role="status" className={styles.wait}><span className="ex-status">Preparing terrain and nearby objects…</span></div> : null}
    <ScenarioExamples/>
  </div>;
}
