import { useRef, useState } from "react";
import { ArrowUpRight, ChevronDown, ChevronRight, Download, Focus, Map as MapIcon } from "lucide-react";
import { download, mapLink } from "@/lib/explorer/display";
import { explorerLink } from "@/lib/explorer/street";
import type { ContextSummary } from "@/lib/surroundings";
import { contextItem, contextKey, contextParams, contextStyle, gapFor, groups, labelFor, nearestRoadRecords, recordDistance, type VicmapFeature } from "@/lib/surroundings-view";
import type { SurroundingsControl } from "./useSurroundings";
import base from "./ServiceAreas.module.css";
import styles from "./Surroundings.module.css";

function AtPin({data}:{data:ContextSummary}) {
  const parcels=data.atPin.filter(a=>a.layer==="parcel_view");
  return <div className={styles.atPin} data-vicmap-pin="">
    {!parcels.length && <strong>No approved ground parcel at the pin in this extract</strong>}
    {data.atPin.map(item=><strong key={contextKey(item)}>
      {labelFor(item)} {item.relation==="inside" ? "contains the pin" : "meets the pin"}
    </strong>)}
    <p>{data.atPin.length ? "A pin match cannot confirm the property boundary or access." :
      "The nearby features are for context. Check the site plan for any address match."}</p>
  </div>;
}

function Details({data}:{data:ContextSummary}) {
  return <details className={base.sources}>
    <summary>Vicmap sources and limits</summary>
    <p>{data.note}</p>
    {groups.map(g=>{
      const first=data.sources.find(s=>s.layer===contextStyle[g].layer)!;
      return <p key={g}><a href={first.url} target="_blank" rel="noopener noreferrer">{contextStyle[g].name}</a>
        {", retrieved "+first.retrieved.slice(0,10)}</p>;
    })}
    <p>{data.attribution}. <a href={data.licence} target="_blank" rel="noopener noreferrer">Licence</a></p>
  </details>;
}

type Controls={control:SurroundingsControl;id:number};

const pinName={localOnly:"Local",vicmapOnly:"Vicmap"};

function PinFilters({control:c}:{control:SurroundingsControl}) {
  if(c.scopeUnavailable)return <p role="status" className={styles.changed} data-vicmap-changed="">
    This pin comparison is unavailable or has changed.{" "}
    <button type="button" onClick={()=>c.setScope()}>Show all records at this pin</button>
  </p>;
  if(!c.parts)return null;
  const {shared,unique,side}=c.parts;
  return <div className={styles.filters} role="group" aria-label="Compare the selected layers across both searches">
    <button type="button" data-vicmap-scope="all" aria-pressed={!c.scope} onClick={()=>c.setScope()}>
      All <strong>{shared.length+unique.length}</strong>
    </button>
    <button type="button" data-vicmap-scope="shared" aria-pressed={c.scope==="shared"} onClick={()=>c.setScope("shared")}>
      Shared <strong>{shared.length}</strong>
    </button>
    <button type="button" data-vicmap-scope={side} aria-pressed={c.scope===side} onClick={()=>c.setScope(side)}>
      {pinName[side]} only <strong>{unique.length}</strong>
    </button>
  </div>;
}

function option(f:VicmapFeature) {
  const a=contextItem(f);
  return <option key={contextKey(a)} value={contextKey(a)}>
    {labelFor(a)}, {gapFor(a)}{a.layer==="tr_road" && ", UFI "+a.ufi}
  </option>;
}

export function ContextControls({control:c,id,planUrl}:Controls & {planUrl?:string}) {
  const picker=useRef<HTMLSelectElement>(null);
  const {summary:data,enabled,visible,selected,collection}=c;
  if(!data)return <p role="status">No verified Vicmap parcel and road context for this pin.{" "}
    <button type="button" onClick={c.clear}>Hide layer</button></p>;
  const nearest=collection && !selected && !c.missing ? nearestRoadRecords(collection.surroundings.nearestTransport) : [];
  const inspect=(key?:string)=>{
    c.select(key,!!key && !planUrl);
    // The shortcut is replaced by the chosen record. Stay on the picker
    // so keyboard users can continue browsing from that choice.
    picker.current?.focus({preventScroll:true});
  };
  const {address:other,shared:both,unique:here,side,peerSide,peerKeys}=c.parts ?? {};
  const peerCount=peerKeys?.length ?? 0;
  const origin=other && (planUrl ? explorerLink(other)+"&nearby=1&siteOutline=1" : mapLink({address:other}));
  const link=origin && selected && both?.some(f=>contextItem(f)===selected) ?
    origin+"&"+new URLSearchParams(contextParams(enabled,selected,data.version)) : undefined;
  const peerLink=origin && peerSide && collection && origin+"&"+new URLSearchParams(contextParams(enabled,peerCount===1 ? peerKeys?.[0] : undefined,data.version,
    {scope:peerSide,peer:collection.uuid,version:data.version}));
  const hereLabel=side==="vicmapOnly" ? "Vicmap" : "local";
  const peerLabel=peerSide==="vicmapOnly" ? "Vicmap" : "local";
  return <>
    <AtPin data={data}/>
    <fieldset className={styles.choices}>
      <legend>Within {data.radiusM} m of the pin</legend>
      {groups.map(g=><label key={g}>
        <input type="checkbox" data-vicmap-group={g} checked={enabled.includes(g)} onChange={()=>c.toggle(g)}/>
        <i style={{borderColor:contextStyle[g].colour}} aria-hidden/>
        {contextStyle[g].name} <span>{data[g]}</span>
      </label>)}
    </fieldset>
    <PinFilters control={c}/>
    {peerLink && peerCount>0 && <a href={peerLink} className={styles.peer} data-vicmap-peer="">
      View {peerCount} {peerCount===1 ? "record" : "records"} unique to the {peerLabel} search <ArrowUpRight size={14} aria-hidden/>
    </a>}
    {c.pending && <p role="status">Loading parcels and roads…</p>}
    {c.error && <p role="status">Parcel and road data unavailable. <button type="button" onClick={c.retry}>Retry</button></p>}
    {c.stale && <p role="status">Vicmap data changed. <button type="button" onClick={()=>window.location.reload()}>Reload property</button></p>}
    {c.missing && <p role="status">The linked Vicmap record is unavailable in this view.</p>}
    {visible && visible.length>0 && <>
      <select ref={picker} aria-label="Inspect a parcel or road" className={styles.picker} data-vicmap-picker=""
        value={selected ? contextKey(selected) : ""} onChange={e=>c.select(e.target.value || undefined,!planUrl)}>
        <option value="">Inspect {visible.length} Vicmap {visible.length===1 ? "record" : "records"}</option>
        {!c.scope && both && here ? <>
          {both.length>0 && <optgroup label={"Both searches ("+both.length+")"}>{both.map(option)}</optgroup>}
          {here.length>0 && <optgroup label={(side ? pinName[side] : "")+" search only ("+here.length+")"}>{here.map(option)}</optgroup>}
        </> : visible.map(option)}
      </select>
      {nearest.length>0 && <div className={styles.nearest} role="group" aria-label="Nearest visible records to the address pin">
        <span>Closest to pin by type</span>
        {nearest.map(item=><button type="button" key={contextKey(item)} data-nearby-record={contextKey(item)}
          onClick={()=>inspect(contextKey(item))}>
          <span>{item.layer==="road_casement_polygon" ? "Road casement" : labelFor(item)}</span>
          <strong>{recordDistance(item)}</strong>
          <ChevronRight size={15} aria-hidden/>
        </button>)}
      </div>}
      {selected && <div aria-live="polite" className={styles.record} data-vicmap-record={contextKey(selected)}>
        <strong>{labelFor(selected)}</strong>
        <span>{selected.featureType?.replaceAll("_"," ")}{selected.featureType && ", "}{gapFor(selected)}</span>
        <span>UFI {selected.ufi}, PFI {selected.pfi}</span>
        {link ? <a href={link} data-pin-record-link="">View this record from the {peerLabel} pin</a> :
          c.parts && <span>Only in the {hereLabel} pin search</span>}
        <div className={styles.recordActions}>
          {planUrl && <a href={planUrl} data-vicmap-map="">Open map <ArrowUpRight size={14} aria-hidden/></a>}
          <button type="button" onClick={()=>inspect()}>Clear selection</button>
        </div>
      </div>}
    </>}
    {visible && !visible.length && <p role="status">{c.scope==="shared" ? "No shared records in these layers." :
      c.scope ? "No records unique to the "+hereLabel+" search in these layers." :
      "No features in these layers within "+data.radiusM+" m."}</p>}
    <div className={base.tools+" "+styles.tools}>
      {enabled.length===0 ? <button type="button" onClick={c.showAll}>Show all</button> : <>
        {!planUrl && visible && <button type="button" onClick={()=>c.select(undefined,true)}><Focus size={14}/>Fit {data.radiusM} m</button>}
        {collection && <button type="button" onClick={()=>download(JSON.stringify(collection),
          "addr-"+id+"-surroundings"+(c.scope ? "-"+c.scope : "")+".geojson","application/geo+json")}>
          <Download size={14}/>GeoJSON ({collection.features.length})
        </button>}
        <button type="button" onClick={c.clear}>Hide all</button>
      </>}
    </div>
    <Details data={data}/>
  </>;
}

export function MapSurroundings({control,id}:Controls) {
  const [expanded,setExpanded]=useState(!!control.enabled.length);
  const data=control.summary;
  if(!data && !control.enabled.length)return null;
  const total=data ? data.parcels+data.lines+data.casements : null;
  const caption=control.caption || (total!=null ? total+" records" : "Unavailable");
  return <section className={base.panel} aria-label="Nearby parcels and roads" data-surroundings="">
    <button type="button" className={base.heading} aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
      <MapIcon size={16} aria-hidden/>Parcels and roads
      <span>{!expanded && control.selected ? labelFor(control.selected) : caption}</span>
      <ChevronDown size={15} aria-hidden/>
    </button>
    {expanded && <ContextControls control={control} id={id}/>}
  </section>;
}
