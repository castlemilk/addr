import { useState } from "react";
import { ArrowUpRight, ChevronDown, ChevronLeft, ChevronRight, Download, Focus, Waves } from "lucide-react";
import { download } from "@/lib/explorer/display";
import type { CityDrains, DrainRecord } from "@/lib/stormwater";
import { drainColours, drainExport, drainKind, gapLabel, labelOf, recordOf } from "@/lib/stormwater-view";
import type { DrainControl } from "./useStormwater";
import base from "./ServiceAreas.module.css";
import styles from "./Stormwater.module.css";

const types=["pits","pipes"] as const;
const names={pits:"Pits",pipes:"Pipes"};
const nearest=(data:CityDrains,type:"pits"|"pipes")=>type==="pits" ? data.nearestPitM : data.nearestPipeM;

function Summary({data,type}:{data:CityDrains;type:"pits"|"pipes"}) {
  const metres=nearest(data,type);
  return <span><strong>{names[type]} ({data[type]})</strong>
    <small>{metres!=null ? <>Nearest <span className={styles.distance}>{gapLabel(metres)}</span></> : "None in range"}</small></span>;
}

function Sources({data}:{data:CityDrains}) {
  return <details className={base.sources}>
    <summary>Sources and limits</summary>
    <p>{data.note}</p>
    {data.sources.map(s=><p key={s.layer}>
      <a href={s.url} target="_blank" rel="noopener noreferrer">{s.title}</a>
      {", processed "+s.processed.slice(0,10)}
    </p>)}
    <p>Dates refer to council data processing. Individual survey dates are unknown.</p>
    <p>City of Melbourne, <a href={data.sources[0].licence} target="_blank" rel="noopener noreferrer">CC BY 4.0</a>
      {". Retrieved "+data.sources[0].retrieved.slice(0,10)}. addr selects and measures records near the pin.</p>
  </details>;
}

export function StormwaterOverview({data,mapUrl,primary}:{data:CityDrains;mapUrl:string;primary?:boolean}) {
  return <section className={primary ? base.explore+" "+styles.primary : base.explore} data-stormwater="" aria-label="Nearby stormwater">
    <h2>Nearby stormwater</h2>
    <p>City of Melbourne records within {data.radiusM} m of the address pin. A nearby drain does not confirm a property connection.</p>
    {data.pits+data.pipes ? <>
      <div className={base.links}>
        {types.map(type=>data[type]>0 && <a key={type} data-drain-link={type} href={mapUrl+"&stormwater="+type}>
          <i className={styles.swatch} style={{backgroundColor:drainColours[type]}} aria-hidden/>
          <Summary type={type} data={data}/><ArrowUpRight size={16} aria-hidden/>
        </a>)}
      </div>
      {data.pits>0 && data.pipes>0 && <a className={styles.action} href={mapUrl+"&stormwater=both"} data-drain-link="both">
        Map pits and pipes <ArrowUpRight size={15} aria-hidden/>
      </a>}
    </> : <p><strong>No recorded pits or pipes within {data.radiusM} m.</strong> Other drains may exist.</p>}
    <Sources data={data}/>
  </section>;
}

function References({a,control}:{a:DrainRecord;control:DrainControl}) {
  return <div className={styles.refs}>
    <strong>Pit references on this pipe</strong>
    {(["upstream","downstream"] as const).map(direction=>{
      const ref=a[direction];
      const id="pit-"+ref?.number;
      const found=ref && control.current?.features.some(f=>recordOf(f).key===id);
      return <div key={direction}>
        <span>{direction==="upstream" ? "Upstream" : "Downstream"}</span>
        <div>
          {found ? <button type="button" onClick={()=>control.choose({mode:"both",key:id,view:"record"})}>Pit {ref.number}</button> :
            ref ? "Pit "+ref.number : "No number"}
          {ref && <small>{ref.endpointGapM==null ? "Number missing from pit file" :
            gapLabel(ref.endpointGapM)+" to nearer end"}</small>}
          {ref?.endpointGapM!=null && !found && <small>Outside {control.summary?.radiusM} m of the pin</small>}
        </div>
      </div>;
    })}
    <p>The gap compares the named pit with the nearer pipe end. It cannot confirm a connection.</p>
  </div>;
}

function Picker({control}:{control:DrainControl}) {
  const {visible,selected,select}=control;
  if(!visible?.length)return null;
  const rows=visible.map(recordOf);
  const i=selected ? rows.indexOf(selected) : -1;
  return <>
    <label className={styles.label} htmlFor="stormwater-record">Inspect a record, nearest first</label>
    <div className={styles.picker}>
      <select id="stormwater-record" value={selected?.key ?? ""} onChange={e=>select(e.target.value || undefined)}>
        <option value="">Choose from {rows.length} records</option>
        {rows.map(a=><option value={a.key} key={a.key}>{labelOf(a)} ({gapLabel(a.distanceM)})</option>)}
      </select>
      <button type="button" aria-label="Previous stormwater record" disabled={i<=0} onClick={()=>select(rows[i-1].key)}><ChevronLeft size={17}/></button>
      <button type="button" aria-label="Next stormwater record" disabled={i>=rows.length-1} onClick={()=>select(rows[i+1].key)}><ChevronRight size={17}/></button>
    </div>
    {selected && <div key={selected.key} className={styles.record} data-drain-record={selected.key}>
      <div className={styles.line}>
        <strong>{labelOf(selected)}</strong>
        <button type="button" onClick={()=>select(selected.key)}>Locate</button>
      </div>
      <p>{selected.name}{selected.material ? ", "+selected.material : ""}</p>
      <p>{gapLabel(selected.distanceM)} from the address pin. The dashed orange line shows the shortest gap.</p>
      {!selected.reference && <p>The source has no usable pipe number. The row identifies this export only.</p>}
      {drainKind(selected)==="pipes" && <References a={selected} control={control}/>}
      <details className={styles.raw}>
        <summary>Source fields, row {selected.sourceRow}</summary>
        <p>Values as recorded. Some units and level references are unknown.</p>
        <dl>{Object.entries(selected.attributes).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      </details>
    </div>}
  </>;
}

export function MapStormwater({control,id}:{control:DrainControl;id:number}) {
  const {mode,summary:data,pending,error,retry,stale,missing,current,visible,fit,toggle,choose}=control;
  const [expanded,setExpanded]=useState(!!mode);
  if(!mode && !data)return null;
  const any=data && data.pits+data.pipes>0;
  return <section className={base.panel} aria-label="Nearby stormwater" data-stormwater="">
    <button type="button" className={base.heading} aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
      <Waves size={16} aria-hidden/>Stormwater
      <span>{data ? data.pits+" pits, "+data.pipes+" pipes" : "Unavailable"}</span>
      <ChevronDown size={15} aria-hidden/>
    </button>
    {expanded && <>
      {data ? <>
        <p>City of Melbourne records within {data.radiusM} m of the address pin. Connections are unknown.</p>
        {any ? <>
          <div className={styles.checks}>
            {types.map(type=><label key={type}>
              <input type="checkbox" data-drains={type} checked={mode==="both" || mode===type}
                onChange={()=>toggle(type)}/>
              <i style={{backgroundColor:drainColours[type],borderColor:drainColours.rim}} aria-hidden/>
              <Summary type={type} data={data}/>
            </label>)}
          </div>
          {!mode && <button type="button" className={styles.action} onClick={()=>choose({mode:"both",view:"fit"})}>Show both layers</button>}
        </> : <p role="status">No pits or pipes recorded within {data.radiusM} m. Other drains may exist.</p>}
      </> : <p role="status">No checked City of Melbourne stormwater data for this pin.</p>}
      {mode && <>
        {pending && <p role="status">Loading stormwater records…</p>}
        {error && <p role="status">Stormwater map unavailable. <button type="button" onClick={retry}>Retry</button></p>}
        {stale && <p role="status">Stormwater data changed. <button type="button" onClick={()=>window.location.reload()}>Reload property</button></p>}
        {missing && <p role="status">The linked record is unavailable in this view.</p>}
        {current && <Picker control={control}/>}
        {any && current && !visible?.length && <p role="status">No records on this layer within {data.radiusM} m.</p>}
        <div className={base.tools}>
          {current && <button type="button" onClick={fit}><Focus size={14}/>Fit {current.stormwater.radiusM} m</button>}
          {current && <button type="button" onClick={()=>download(JSON.stringify(drainExport(current,mode)),
            `addr-${id}-stormwater-${mode}.geojson`,"application/geo+json")}>
            <Download size={14}/>GeoJSON ({visible?.length})
          </button>}
          <button type="button" onClick={()=>choose()}>Hide drains</button>
        </div>
      </>}
      {data && <Sources data={data}/>}
    </>}
  </section>;
}
