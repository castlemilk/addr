import { useState } from "react";
import { ArrowUpRight, Check, ChevronDown, Download, Eye, Map, X } from "lucide-react";
import type { Map as MapLibreMap } from "maplibre-gl";
import type { AreaSummary } from "@/lib/service-areas";
import { areaColour, areaRoles, rolesAt, type AreaRole } from "@/lib/service-area-view";
import { download } from "@/lib/explorer/display";
import type { AreaControl } from "./useServiceAreas";
import styles from "./ServiceAreas.module.css";

function AreaSources({data}:{data:AreaSummary}) {
  return <details className={styles.sources}>
    <summary>Sources and coverage</summary>
    <p>{data.note}</p>
    {data.sources.map(s=><p key={s.layer}>
      <a href={s.url} target="_blank" rel="noopener noreferrer">{s.layer==="water_corp" ? "Water Corporations" : "Electricity Distributor"}</a>
      {", retrieved "}{s.retrieved.slice(0,10)}. {s.licence ?
      <a href={s.licence} target="_blank" rel="noopener noreferrer">CC BY 4.0</a> : "Reuse terms unverified"}
    </p>)}
    <p>{data.attribution}</p>
  </details>;
}

function RoleName({data,role}:{data:AreaSummary;role:AreaRole}) {
  const {atPin,status}=rolesAt(data,role);
  return <span>
    <small>{areaRoles[role].name}</small>
    {atPin.length>0 && <strong>{atPin.map(r=>r.name).join(" and ")}</strong>}
    {status && <span className={styles.notice}>{status}</span>}
  </span>;
}

const order=Object.keys(areaRoles) as AreaRole[];

export function ServiceAreas({data,mapUrl}:{data:AreaSummary;mapUrl:string}) {
  return <section className={styles.explore} data-service-areas="" aria-label="Service areas">
    <h2>Service areas</h2>
    <p>Approximate areas at this address pin. Select a role to see nearby boundaries on the map.</p>
    <div className={styles.links}>
      {order.map(role=>role==="electricity" || rolesAt(data,role).inFrame.length>0 ?
        <a key={role} href={mapUrl+"&serviceArea="+role} data-provider-link={role}>
          <RoleName data={data} role={role}/><ArrowUpRight size={16} aria-hidden/>
        </a> : null)}
    </div>
    <AreaSources data={data}/>
  </section>;
}

export function MapServiceAreas({control,id}:{control:AreaControl;id:number}) {
  const {mode,data,current,stale,pending,error,choose,retry}=control;
  const [expanded,setExpanded]=useState(!!mode);
  if(!mode && !data)return null;
  const role=mode ?? "electricity";
  const selected=data && rolesAt(data,role);
  const preview=selected?.status || selected?.atPin[0]?.name || "Unavailable";
  return <section className={styles.panel} data-service-areas="" aria-label="Service areas">
    <button type="button" className={styles.heading} aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
      <Map size={15} aria-hidden/>Service areas
      <span>{mode && <Eye size={13} aria-hidden/>}{preview}</span>
      <ChevronDown size={15} aria-hidden/>
    </button>
    {expanded && <>
      {data ? <>
        <p>Choose a role to show its area. These boundaries cannot confirm a connection.</p>
        <div className={styles.choices} role="group" aria-label="Map a service area">
          {order.map(key=>{
            const row=rolesAt(data,key);
            if(key!=="electricity" && key!==role && !row.inFrame.length)return null;
            return <button type="button" key={key} data-provider={key} aria-pressed={mode===key}
              onClick={()=>choose(mode===key ? undefined : key)}>
              <RoleName data={data} role={key}/>
              {mode===key ? <Check size={17} aria-hidden/> : <Eye size={16} aria-hidden/>}
            </button>;
          })}
        </div>
      </> : <p role="status">No verified service areas for this pin.</p>}
      {mode && <>
        {pending && <p role="status">Loading area map…</p>}
        {error && <p role="status">Area map unavailable. <button type="button" onClick={retry}>Retry</button></p>}
        {stale && <p role="status">The area map has changed. <button type="button" onClick={()=>window.location.reload()}>Reload property</button></p>}
        {current && selected && <div className={styles.legend} aria-label="Area legend">
          {selected.inFrame.map(row=><div key={row.id}>
            <i style={{backgroundColor:areaColour(row)}}/><span>{row.name}</span>
            <small>{row.relation==="inside" ? "At pin" : row.relation==="boundary" ? "On edge" : "Nearby"}</small>
          </div>)}
          {!selected.inFrame.length && <p>No mapped area for this role in the current window.</p>}
          <p>{control.shapes?.features.some(f=>f.geometry.type==="MultiLineString")
            ? "Dashed lines show mapped boundaries." : "No mapped boundary crosses this window."} Shading stops at the edge of the local window.</p>
        </div>}
        <div className={styles.tools}>
          <button type="button" onClick={()=>choose()}><X size={15}/>Hide area</button>
          {current && <button type="button" onClick={()=>download(JSON.stringify(current),
            `addr-${id}-service-areas.geojson`,"application/geo+json")}><Download size={14}/>All areas as GeoJSON</button>}
        </div>
      </>}
      {data && <AreaSources data={data}/>}
    </>}
  </section>;
}

// Keep the result and extent accessible when the phone's property drawer is closed.
export function ServiceAreaKey({map,control,pin,pinZoom,setPerspective}:{
  map:MapLibreMap;
  control:AreaControl;
  pin:{lat:number;lon:number};
  pinZoom:number;
  setPerspective:(enabled:boolean)=>void;
}) {
  const {mode,current,data,error,pending,stale,choose,retry}=control;
  const [previous,setPrevious]=useState<{pitch:number;bearing:number}>();
  if(!mode)return null;
  const selected=data && rolesAt(data,mode);
  const neighbours=current && selected && (selected.inFrame.length>1 || !selected.atPin.length)
    ? selected.inFrame : [];
  const caption=!selected ? "No area data" : pending ? "Loading area…" :
    stale ? "Map changed" : error ? "Map unavailable" : selected.status || selected.atPin[0]?.name;
  function changeScale(){
    if(previous) {
      setPerspective(previous.pitch>0);
      map.easeTo({...previous,center:[pin.lon,pin.lat],zoom:pinZoom,duration:420});
      setPrevious(undefined);
    } else if(current) {
      const [w,s,e,n]=current.serviceAreas.bounds;
      const {clientWidth:width,clientHeight:height}=map.getContainer();
      const padding={
        top:Math.min(132,height*.25), bottom:Math.min(width<840?182:95,height*.27),
        left:Math.min(40,width*.1),right:Math.min(65,width*.21),
      };
      const camera=map.cameraForBounds([[w,s],[e,n]],{padding,bearing:0});
      if(!camera)return;
      setPrevious({pitch:map.getPitch(),bearing:map.getBearing()});
      setPerspective(false);
      map.easeTo({...camera,pitch:0,duration:420});
    }
  }
  return <div className={styles.key} data-service-key={mode} data-window={previous ? "" : undefined}
    role="group" aria-label="Service area map">
    <div role="status">
      <small>{areaRoles[mode].name}</small>
      <strong>
        {current && !neighbours.length && selected?.atPin.map(a=><i key={a.id} style={{backgroundColor:areaColour(a)}}/>)}
        {caption}
      </strong>
    </div>
    {current && <button type="button" onClick={changeScale}>{previous ? "Back to pin" : "View area"}</button>}
    {error && <button type="button" onClick={retry}>Retry</button>}
    {stale && <button type="button" onClick={()=>window.location.reload()}>Reload</button>}
    <button type="button" aria-label="Hide service area" onClick={()=>choose()}><X size={16}/></button>
    {neighbours.length>0 && <ul aria-label="Area colours">
      {neighbours.map(a=><li key={a.id}>
        <i style={{backgroundColor:areaColour(a)}}/>{a.name}
      </li>)}
    </ul>}
  </div>;
}
