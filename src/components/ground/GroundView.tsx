import Link from "next/link";
import { ArrowUpRight, Box, Download, RotateCcw } from "lucide-react";
import type { PropertyData } from "@/lib/explorer/types";
import { csv, download, mapLink } from "@/lib/explorer/display";
import { explorerLink } from "@/lib/explorer/street";
import { groundLink, markName } from "@/lib/ground/view";
import type { GroundControl } from "./useGround";
import GroundPlan from "./GroundPlan";
import { SectionProfile } from "./SectionProfile";
import { Runoff } from "./Runoff";
import "./ground.css";

function Switches({control}:{control:GroundControl}) {
  const {options,set}=control;
  return <div className="gs-switches" role="group" aria-label="Ground layers">
    <label><input type="checkbox" checked={options.section} onChange={e=>set({section:e.target.checked})}/>Street section</label>
    <label><input type="checkbox" checked={options.runoff} onChange={e=>set({runoff:e.target.checked})}/>Runoff</label>
  </div>;
}

function Reading({control,compact=false}:{control:GroundControl;compact?:boolean}) {
  const {pending,error,retry,reset,options,data}=control;
  if(!control.active)return <p className="gs-status">Select Street section or Runoff to explore this lot.</p>;
  if(error)return <div className="gs-status" role="alert">
    <strong>Ground data unavailable</strong><p>{error}</p>
    <button type="button" onClick={retry}>Try again</button>
    <button type="button" onClick={reset}>Reset selection</button>
  </div>;
  if(!data)return <div className="gs-status" role="status">Reading the lot and surrounding ground…</div>;
  return <div className="gs-details" aria-busy={pending}>
    {pending && <span className="gs-updating" role="status">Updating…</span>}
    {options.section && <SectionProfile control={control} compact={compact}/>}
    {options.runoff && <Runoff control={control} compact={compact}/>}
  </div>;
}

function Exports({control}:{control:GroundControl}) {
  const {data,features,options,query}=control;
  if(!data || !features)return null;
  const name="addr-"+data.uuid;
  const {section,runoff}=data;
  const profile=()=>section && download(csv([
    ["uuid","version","frontage","along_percent","sample","distance_m","ground_m_ahd","lon","lat","location","source","caution"],
    ...section.samples.map((p,i)=>[data.uuid,data.version,data.frontage,data.alongPercent,i,p.distanceM,p.groundAhd,p.lon,p.lat,
      section.marks.filter(m=>m.sample===i || m.endSample===i).map(m=>markName(m.kind)+(m.endSample===i ? " end" : "")).join(" / "),
      data.attribution,data.notes[0]]),
  ]),name+"-section.csv","text/csv");
  const geo=()=>download(JSON.stringify({...features,uuid:data.uuid,version:data.version,query,section:options.section,runoff:options.runoff,
    elevationVersion:data.elevationVersion,vicmapVersion:data.vicmapVersion,sources:data.sources,attribution:data.attribution,notes:data.notes,
    ...(options.runoff && runoff && {stepM:runoff.stepM,excessMm:runoff.excessMm,shifts:runoff.shifts})}),name+"-ground.geojson","application/geo+json");
  return <div className="gs-export">
    {options.section && section && <button type="button" onClick={profile}><Download size={14}/>Profile CSV</button>}
    <button type="button" onClick={geo}><Download size={14}/>Visible layers · GeoJSON</button>
    <button type="button" onClick={()=>download(JSON.stringify(data),name+"-ground.json","application/json")}><Download size={14}/>Full data · JSON</button>
  </div>;
}

export function GroundPanel({control,property}:{control:GroundControl;property:PropertyData}) {
  const {data,selection,reset}=control;
  const link=groundLink(mapLink(property),selection);
  return <section className="gs gs-panel" id="property-detail" aria-label="Street and runoff">
    <header>
      <Switches control={control}/>
      <div>
        <button type="button" onClick={()=>control.active ? reset() : control.set(property.street.length ? {section:true} : {runoff:true})}><RotateCcw size={14}/>Reset</button>
        <Link prefetch={false} href={link}><Box size={16}/>View in 3D</Link>
      </div>
    </header>
    <div className="gs-body">
      {data && <GroundPlan control={control} elevation={property.elevation}/>}
      <Reading control={control}/>
    </div>
    {data && <footer>
      <p>{data.notes[0]}</p>
      {!control.pending && <Exports control={control}/>}
      <details className="gs-method">
        <summary>Sources and limits</summary>
        {data.notes.slice(1).map(note=><p key={note}>{note}</p>)}
        <p>{data.attribution}</p>
        <p>Elevation {data.elevationVersion}{data.vicmapVersion && " · Vicmap "+data.vicmapVersion}{data.section?.roadUfi && " · Road UFI "+data.section.roadUfi} · Section {data.version}</p>
        <ul>{data.sources.map(source=><li key={source}><a href={source} target="_blank" rel="noreferrer">{source}</a></li>)}</ul>
      </details>
    </footer>}
  </section>;
}

export function GroundMapControls({control,address}:{control:GroundControl;address:{id:number;uuid:string}}) {
  const {active,data,selection}=control;
  return <section className="gs gs-compact" aria-label="Street and runoff">
    <Switches control={control}/>
    {active && <>
      <Reading control={control} compact/>
      {data && <p className="gs-note">{data.notes[0]}</p>}
      <Link prefetch={false} href={groundLink(explorerLink(address,"elevation"),selection)}>
        Plan, sources and exports <ArrowUpRight size={14}/>
      </Link>
    </>}
  </section>;
}
