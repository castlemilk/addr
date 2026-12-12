import { useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowUpRight, Box, Check, Copy, Map as MapIcon, RotateCcw, Trees } from "lucide-react";
import { downhill } from "@/lib/elevation";
import { addressParts, changeQuery, format, mapLink } from "@/lib/explorer/display";
import { explorerLink, LICENCE } from "@/lib/explorer/street";
import type { PropertyData } from "@/lib/explorer/types";
import { parseOptions, root, settings } from "@/lib/property-api/contract";
import { compareSettings, evaluate, maxRise, unpack, type Packet, type Prepared } from "@/lib/scenarios/packet";
import { defaults, SCENARIOS, scenarioQuery, type Scenario, type Settings, type ScenarioReport, type StudyResult } from "@/lib/scenarios/types";
import ScenarioMap from "./ScenarioMap";
import DataAccess from "./DataAccess";
import ScenarioExamples, { modes } from "./ScenarioExamples";
import styles from "./scenarios.module.css";

type Query=ReturnType<typeof useSearchParams>;
const controls=["rise","season","hour","trees","bearing"];
const reset=Object.fromEntries([...controls,"water","planning"].map(k=>[k,null]));
const methods={
  flood:"Where could water reach?",
  heat:"How much ground is shaded?",
  wind:"How open is the site upwind?",
};
const disclaimers={
  flood:"A level water surface over bare ground. This does not predict a flood or account for drainage.",
  heat:"Direct sun and shade are clues to heat exposure. Air and surface temperatures are unknown.",
  wind:"Open sightlines show gaps between obstacles. Actual wind speed and turbulence are unknown.",
};
const clock=(h:number)=>{
  const minutes=Math.round(h*60);
  return (Math.floor(minutes/60)%12 || 12)+":"+String(minutes%60).padStart(2,"0")+(h>=12 ? " pm" : " am");
};

function readInput(params:Query,mode:Scenario) {
  const options=new URLSearchParams();
  for (const key of controls) for (const value of params.getAll(key)) options.append(key,value);
  try { return {input:settings(mode,parseOptions(mode,options))}; }
  catch { return {input:defaults[mode],invalid:true}; }
}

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

function Controls({report,showPlanning,showWater,update,relief}:{
  report:ScenarioReport;showPlanning:boolean;showWater:boolean;relief:number;update:(v:Settings)=>void;
}) {
  const {input,result,planning}=report;
  if (input.scenario==="flood") {
    // Keep a custom shared water level visible even when it exceeds the natural range.
    const max=Math.max(maxRise(relief),Math.ceil(input.rise*2)/2);
    const names=planning && [...new Set(planning.controls.map(c=>c.name+" ("+c.code+")"))];
    return <>
      {result && <Slider label="Above low ground" value={input.rise} unit={input.rise.toFixed(2)+" m"}
        min={0} max={max} step={max>2 ? .05 : .01} start="0 m" end={max+" m"} change={rise=>update({...input,rise})}/>}
      {!!planning?.controls.length && <>
        <div className={styles.checks}>
          {result && <label><input type="checkbox" checked={showWater} onChange={()=>changeQuery({water:showWater ? "false" : null},true)}/>Water depth</label>}
          <label><input type="checkbox" checked={showPlanning} onChange={()=>changeQuery({planning:showPlanning ? "false" : null},true)}/>Planning control</label>
        </div>
        <p className={styles.control}><b>{format(planning.percent,"%",2)} mapped overlap</b>
          {names?.join(", ")} {names?.length===1 ? "covers" : "cover"} {format(planning.areaM2,"m²",2)} of the lot. This boundary stays fixed as the water moves.</p>
      </>}
      {planning && !planning.controls.length && <p className={styles.control}><b>No mapped overlap</b>The planning layers checked here cannot rule out flooding.</p>}
      {!planning && <p className={styles.control}>Planning coverage is unavailable for this lot.</p>}
    </>;
  }
  if (!result) return null;
  return <>
    {input.scenario==="heat" ? <>
      <div className="ex-switch" role="group" aria-label="Season">
        {(["summer","winter"] as const).map(season=><button key={season} type="button" aria-pressed={input.season===season}
          onClick={()=>update({...input,season})}>{season==="summer" ? "15 Jan · Summer" : "15 Jul · Winter"}</button>)}
      </div>
      <Slider label="Melbourne time" value={input.hour} unit={clock(input.hour)} min={8} max={17} step={.25}
        start="8 am" end="5 pm" change={hour=>update({...input,hour})}/>
    </> : <div className={styles.direction}>
      <svg viewBox="-48 -48 96 96" aria-hidden>
        <circle r="44" fill="#eaf4f3"/><circle r="31" fill="none" stroke="#93b9b4" strokeWidth="4" strokeDasharray="1 5.08"/>
        <text y="-34" textAnchor="middle" fontSize="10" fontWeight="700" fill="#214c50">N</text>
        <g transform={"rotate("+input.bearing+")"}><path d="M0 -26V22M-7 13L0 22L7 13" stroke="#126465" strokeWidth="3.5" fill="none" strokeLinecap="round"/>
          <circle cy="-26" r="4.5" fill="#036b61"/></g>
      </svg>
      <Slider label="Wind from" value={input.bearing} unit={downhill(input.bearing)+" · "+input.bearing+"°"} min={0} max={359}
        step={1} start="N" end="N" change={bearing=>update({...input,bearing})}/>
    </div>}
    <label className={styles.trees}><Trees size={19} aria-hidden/>Include tree crowns
      <input type="checkbox" checked={input.trees} onChange={()=>update({...input,trees:!input.trees})}/></label>
    <p className={styles.control}>{result.scenario==="heat" ? <>
      <b>{format(result.treeShadeM2,"m²",0)} of extra shade with trees</b>
      Sun {format(result.sun.altitude,"°",0)} above the horizon, towards {downhill(result.sun.azimuth)}.
    </> : result.scenario==="wind" && <>
      <b>Trees screen {format(result.treeScreenPoints,"%")} of all sightlines</b>
      Arrows point downwind. The test looks upwind from 1.5 m above the ground.
    </>}</p>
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

const comparisons={
  heat:["Shade through the day","Open ground in shade each hour, in Melbourne time"],
  wind:["Compare wind directions","Open sightlines by the direction the wind comes from"],
  flood:["Compare water levels","Ground reached at each rise above the lot’s low point"],
};

function Series({source,input,update}:{source:Prepared;input:Settings;update:(s:Settings)=>void}) {
  const [open,setOpen]=useState(false);
  const mode=input.scenario;
  const season=mode==="heat" ? input.season : undefined;
  const trees=mode!=="flood" && input.trees;
  const series=useMemo(()=>open ? compareSettings(source,mode,season,trees) : null,[source,mode,season,trees,open]);
  const active=mode==="heat" ? input.hour : mode==="wind" ? input.bearing : input.rise;
  const [title,description]=comparisons[mode];
  return <details className={styles.series} data-series={mode} onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>{title}</summary>
    {series && <>
      <p>{description}. Select a column to update the map.</p>
      <div role="group" aria-label={title} className={styles.columns}>
        {series.points.map(({at,percent})=>{
          const name=mode==="heat" ? clock(at).replace(":00 ","") : mode==="wind" ? downhill(at) : at+" m";
          const set=()=>update(input.scenario==="heat" ? {...input,hour:at} :
            input.scenario==="wind" ? {...input,bearing:at} : {...input,rise:at});
          return <button key={at} type="button" onClick={set} aria-pressed={at===active} disabled={percent==null}
            aria-label={name+", "+format(percent,"%")} data-setting={at}>
            <b>{format(percent,"%",0)}</b><span><i style={{height:(percent ?? 0)+"%"}}/></span>{name}
          </button>;
        })}
      </div>
    </>}
  </details>;
}

function Method({report}:{report:ScenarioReport}) {
  const {input,uuid,evidence,result,planning}=report;
  const base=root+"/properties/"+encodeURIComponent(uuid);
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
        {planning && <p>{planning.sources.map(s=><span key={s.layer}><a href={s.url}>Vicmap Planning {s.layer==="plan_zone" ? "zones" : "overlays"}</a> · {s.retrieved.slice(0,10)}<br/></span>)}
          Check <a href="https://www.melbournewater.com.au/building-and-works/flooding-information-and-advice/flood-planning-controls-explained">Melbourne Water</a> for current advice.</p>}
        {(planning || evidence.terrain) && <p>Vicmap © State of Victoria, Department of Transport and Planning, <a href={LICENCE}>CC BY 4.0</a>.</p>}
        <p><a href={base+"/scenarios/"+input.scenario+"?"+scenarioQuery(input)} target="_blank" rel="noreferrer">Open these values as JSON <ArrowUpRight size={14}/></a></p>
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
  const prepared=useMemo(()=>packet && unpack(packet),[packet]);
  const report=useMemo(()=>prepared && evaluate(prepared,input),[prepared,input]);
  const showPlanning=params.get("planning")!=="false";
  const showWater=params.get("water")!=="false" || !report?.planning?.controls.length;
  const [copied,setCopied]=useState("");
  const copy=async()=>{
    try { await navigator.clipboard.writeText(window.location.href);setCopied("Copied"); }
    catch { setCopied("Use address bar"); }
    setTimeout(()=>setCopied(""),2000);
  };
  const update=(value:Settings)=>changeQuery({...Object.fromEntries(controls.map(k=>[k,null])),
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
          return <button key={s} type="button" aria-pressed={s===mode} onClick={()=>{if (s!==mode) changeQuery({...reset,scenario:s});}}>
            <Icon size={18}/>{name}</button>;
        })}
      </nav>
      <div>{data.elevation && <Link href={explorerLink(address,"elevation")}>{format(data.elevation.grade,"%")} slope <ArrowUpRight size={14}/></Link>}
        {data.metrics.canopy!=null && <Link href={explorerLink(address,"trees")}>{format(data.metrics.canopy,"%")} canopy <ArrowUpRight size={14}/></Link>}
      </div>
    </div>
    {invalid && <p role="alert">Some link settings were invalid. Showing the default scenario.</p>}
    {report ? <>
      <div className={styles.board} data-study={mode}>
        {data.items.some(i=>i.kind==="lot") ?
          <ScenarioMap key={mode} data={data} report={report} showPlanning={showPlanning} showWater={showWater}/>
          : <div className="ex-blank">No single property outline</div>}
        <section className={styles.panel} key={mode} aria-label="Scenario controls">
          <div className={styles.kicker}><span>{mode==="flood" ? "Water level" : mode==="heat" ? "Sun & shade" : "Wind exposure"}</span>{(report.result || invalid) && <button type="button" onClick={()=>changeQuery(reset,true)}><RotateCcw size={14}/>Reset</button>}</div>
          <h2>{methods[mode]}</h2>
          {report.result && <Reading result={report.result}/>}
          {report.unavailable && <div className={styles.warning} role="status">
            <b>Scenario unavailable</b><p>{report.unavailable}</p><a href="#scenario-examples">Try a mapped example ↓</a>
          </div>}
          <Controls report={report} relief={data.metrics.relief ?? 5} showPlanning={showPlanning} showWater={showWater} update={update}/>
          <p className={styles.note}>{disclaimers[mode]}</p>
        </section>
      </div>
      {report.result && prepared && <Series source={prepared} input={input} update={update}/>}
      <Method report={report}/>
      <DataAccess uuid={address.uuid} input={input}/>
    </> : pending ? <div role="status" className={styles.wait}><span className="ex-status">Preparing terrain and nearby objects…</span></div> : null}
    <ScenarioExamples/>
  </div>;
}
