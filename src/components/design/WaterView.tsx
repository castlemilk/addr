import { useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowUpRight, ChevronDown, Download, LocateFixed, MapPin, RotateCcw, Waves } from "lucide-react";
import { addressParts, changeQuery, download, format, waterName as title } from "@/lib/explorer/display";
import { designLink, districtIdentity, sitesLink } from "@/lib/explorer/street";
import { selectionFilters } from "@/lib/sites/types";
import { selectedAddress, useEvidence } from "@/lib/sites/client";
import { propertyPath } from "@/lib/property-links";
import type { Frame } from "@/lib/design/geometry";
import type { Catchment, Design, DesignDetail, WaterAsset, WaterContext } from "@/lib/design/types";
import { hydroGroups, hydroParams, waterLabel as assetName, waterDistance } from "@/lib/design/hydro-view";
import { drainageFile, hydroOverlapFile } from "@/lib/design/water-export";
import DataAccess from "../explorer/DataAccess";
import DrainageMap, { colours, siteLayers } from "./DrainageMap";
import base from "./design.module.css";
import styles from "./water.module.css";

const examples = [
  [425155761,"6–10 Kipling Avenue · Four catchments"],
  [423893630,"372 Hull Road · Same site, different pin"],
  [50999467,"27 Cambridge Road · Hillside"],
  [51341830,"66–94 Manchester Road · Five catchments"],
  [50998763,"22 Shakespeare Avenue · Small edge overlap"],
  [51238843,"140 Maroondah Highway · Basin"],
  [51341104,"255 Cambridge Road · Waterway"],
  [51696510,"121–123 Taylor Road · Wetland"],
] as const;

const hydroExamples=[
  [50999467,"27 Cambridge Road · Hydrants"],
  [51696510,"121–123 Taylor Road · 40% mapped water"],
  [51340690,"267 Cambridge Road · Wetland edge"],
  [51341122,"204–206 Cardigan Road · Water area"],
  [51341099,"305–311 Cambridge Road · Dam point"],
  [51236926,"1/25 Esther Crescent · Stream and wetland"],
  [425155761,"6–10 Kipling Avenue · Shared site"],
] as const;

const distance=(m:number)=>m===0 ? "0 m" : m<.1 ? "<0.1 m" : format(m,"m");
const area=(m:number)=>m<.1 ? "<0.1 m²" : format(m,"m²",m<100 ? 1 : 0);
type Item=WaterAsset|Catchment;
type Props={data:DesignDetail;frame:Frame};

function Study({data,frame,water,layer,code,limit,hydroVersion}:{
  water:WaterContext;layer:string|null;code:string|null;limit:string|null;hydroVersion?:string;
}&Props) {
  const params=useSearchParams();
  const requested=Number(limit??water.radiusM);
  const canExpand=!hydroVersion && !!layer && requested>=0 && requested<water.radiusM;
  const [expanded,setExpanded]=useState(false);
  const maxDistance=hydroVersion || (canExpand && !expanded) ? requested : water.radiusM;
  // Retain the source clipping window. Only record membership changes.
  const display=useMemo(()=>maxDistance===water.radiusM ? water :
    {...water,nearby:water.nearby.filter(a=>a.distanceM<=maxDistance)},[water,maxDistance]);
  const [near,setNear]=useState(!!layer || !!hydroVersion);
  const [localSelection,select]=useState<Item|undefined>(()=>hydroVersion ? undefined : layer
    ? display.nearby.find(a=>layer==="any" || a.layer===layer)
    : water.catchments.find(c=>c.code===code));
  const [localHidden,setHidden]=useState(()=>["planning","study",...(
    !hydroVersion && layer && layer!=="any" ?
      water.sources.filter(s=>s.radiusM>0 && s.layer!==layer).map(s=>s.layer) : []
  )]);
  const [reset,recentre]=useState(0);
  const start=useRef<HTMLDivElement>(null);
  const {site}=data.assessment;
  const {catchments,nearby,sources,radiusM}=display;
  const assets=sources.filter(s=>s.radiusM>0);
  // The district filter and the visible map layers serve different purposes.
  // Toggling a layer must not change the return trip to the search results.
  const groups=assets.map(a=>a.layer);
  const enabled=hydroVersion ? hydroGroups(groups,params.get("hydroLayers")??layer) : groups;
  const hidden=[...localHidden,...groups.filter(key=>!enabled?.includes(key))];
  const show=(key:string)=>!hidden.includes(key);
  const visible=nearby.filter(a=>show(a.layer));
  const ufi=hydroVersion ? params.get("hydroUfi") : null;
  const selected=!hydroVersion ? localSelection : ufi===null ? visible.find(a=>a.layer===layer) :
    visible.find(a=>String(a.vicmap?.ufi)===ufi);
  const fromSearch=hydroVersion && layer && selectionFilters(params);
  if (fromSearch) fromSearch.set("panel","results");
  const file=drainageFile(hydroVersion ? {...data,hydroVersion} : data,display,near,hidden,maxDistance);
  const overlap=hydroVersion && show("waterbodies") ? hydroOverlapFile(data,water,hydroVersion) : undefined;
  const exportLabel=near ? "Export checked water layers as GeoJSON" : "Export catchments as GeoJSON";
  const missing=assets.some(s=>!s.available);
  const pin=catchments.find(c=>c.atPin);
  const part=!near && (selected && !("layer" in selected) ? selected : pin);
  const count=catchments.length;
  const measure:Record<string,number|null|undefined>={footprint:site.footprintM2,study:site.studyM2,planning:site.planningM2};
  const missingLayer=layer!=null && (layer==="any" && !hydroVersion ? missing : !assets.some(s=>s.available && s.layer===layer));
  const invalidLimit=limit!=null && ((!layer && !hydroVersion) || !limit.trim() || !(requested>=0 && requested<=radiusM));
  const missingRecord=ufi!==null && ufi!=="none" && !selected;
  if (missingLayer || !enabled || invalidLimit || missingRecord || (code && !catchments.some(c=>c.code===code))) {
    return <div className="ex-message" role="alert">
      <h2>{hydroVersion ? "Vicmap Hydro" : "Drainage"} search unavailable</h2>
      <p>{missingRecord ? "This Vicmap record is outside the selected layers or distance, or is no longer available." :
        missingLayer || !enabled ? "A requested water layer is missing or unavailable." : invalidLimit ?
        "Choose a distance between 0 and "+radiusM+" m." :
        "The selected catchment does not overlap this site."}</p>
      <Link href={designLink(selectedAddress(data.assessment).chosen)+"&tool="+(hydroVersion?"hydro":"water")}>
        Open the site without filters <ArrowUpRight size={14}/>
      </Link>
    </div>;
  }
  const mapParams=hydroVersion && hydroParams({water,layers:enabled,distance:maxDistance,version:hydroVersion,
    selected:selected && "layer" in selected ? selected : undefined});
  const {chosen}=selectedAddress(data.assessment);
  function focus(item?:Item) {
    if (hydroVersion) {
      changeQuery({hydroVersion,hydroUfi:item && "layer" in item && item.vicmap ? String(item.vicmap.ufi) : "none"},true);
    } else {
      select(item);
      if (item) setNear("layer" in item);
    }
    recentre(n=>n+1);
    if (item && start.current && start.current.getBoundingClientRect().top<0)
      start.current.scrollIntoView({block:"start"});
  }
  function toggle(key:string) {
    const clear=selected && ("layer" in selected ? selected.layer : "catchments")===key;
    if (hydroVersion && groups.includes(key)) {
      const layers=groups.filter(k=>k===key ? !show(k) : show(k));
      changeQuery({hydroVersion,hydroLayers:layers.join(",")||"none",...(clear && {hydroUfi:"none"})},true);
      if (clear) recentre(n=>n+1);
      return;
    }
    if (clear) focus();
    setHidden(prev=>prev.includes(key) ? prev.filter(k=>k!==key) : [...prev,key]);
  }
  function swatch(key:string,label:string,info:string,disabled=false) {
    return <label key={key} data-muted={disabled}>
      <input type="checkbox" checked={!disabled && show(key)} disabled={disabled}
        aria-label={label} onChange={()=>toggle(key)}/>
      {colours[key] && <i style={{background:colours[key]}}/>}
      <span>{label}</span><small>{info}</small>
    </label>;
  }
  return <>
    <div className={styles.study} data-drainage={hydroVersion ? "hydro" : ""} ref={start}>
      <div className={styles.mapColumn}>
        <div className={styles.switcher} role="group" aria-label="Drainage view">
          {!hydroVersion && <button aria-pressed={!near} onClick={()=>{setNear(false);focus();}}>Whole site</button>}
          {hydroVersion ? <label className={styles.radius}>
            <select aria-label="Vicmap search distance" value={maxDistance} onChange={e=>{
              recentre(n=>n+1);
              changeQuery({maxHydroDistanceM:e.target.value,hydroVersion,hydroUfi:"none"},true);
            }}>
              {Array.from(new Set([0,30,50,100,radiusM,maxDistance])).sort((a,b)=>a-b).map(n=>
                <option key={n} value={n}>{n ? "Within "+n+" m" : "At site"}</option>)}
            </select>
            <b>{visible.length}</b>
          </label> :
            <button aria-pressed={near} onClick={()=>{setNear(true);focus();}}>{maxDistance===0 ? "At site" : String(maxDistance).length>6 ? "Within range" : "Within "+maxDistance+" m"} <b>{visible.length}</b></button>}
          <button className={styles.save} aria-label={exportLabel} title={exportLabel} disabled={!file}
            onClick={()=>file && download(JSON.stringify(file),"addr-"+water.addressId+(hydroVersion ? "-hydro" : near ? "-nearby" : "-catchments")+".geojson","application/geo+json")}>
            <Download size={15} aria-hidden/><span>GeoJSON</span>
          </button>
        </div>
        <DrainageMap reset={reset} frame={frame} data={data} water={display} near={near} selected={selected} hidden={hidden} focus={focus}/>
        <div className={styles.caption} aria-live="polite">
          {selected ? <>
            <span><b>{"layer" in selected ? assetName(selected) : title(selected.name)}</b>
              {" · "}{("layer" in selected ? hydroVersion ? format(selected.distanceM,"m",2) : distance(selected.distanceM) : area(selected.areaM2))}
              {" · ID "}{selected.sourceId}</span>
            <button onClick={()=>focus()}><LocateFixed size={15} aria-hidden/>Reset</button>
          </> : <><span className={styles.pin}><i/>Address pin</span><span>Drag to move · Select a shape for details</span></>}
        </div>
        {overlap && water.hydroArea && <div className={styles.overlap} data-hydro-area>
          <label><input type="checkbox" checked={show("waterOverlap")} onChange={()=>toggle("waterOverlap")}/>
            Mapped water on site</label>
          <strong>{format(water.hydroArea.areaM2,"m²",2)} · {format(water.hydroArea.percent,"%",2)}</strong>
          <button aria-label="Export mapped water inside the site" onClick={()=>
            download(JSON.stringify(overlap),"addr-"+water.addressId+"-water-on-site.geojson","application/geo+json")}>
            <Download size={14} aria-hidden/>Overlap GeoJSON
          </button>
          <p>Overlapping areas count once. The hatching shows mapped water inside the lot. Flooding and depth are unknown.</p>
        </div>}
        <div role="group" aria-label="Site overlays" className={styles.overlays}>
          {!hydroVersion && swatch("catchments","Catchments","")}
          {siteLayers.map(([key,label])=>{
            const m=measure[key];
            return swatch(key,label,m==null ? "Unknown" : m===0 ? "None mapped" : area(m),!m);
          })}
        </div>
      </div>
      <aside className={styles.side} aria-label={near ? "Nearby water features" : "Catchment shares"}>
        {near ? <>
          <h2>{hydroVersion ? "Vicmap Hydro" : "Nearby water features"}</h2>
          <p>At 0 m, the feature touches or overlaps the lot. The ruler shows the shortest horizontal gap. It cannot establish a physical connection.</p>
          {canExpand && <label className={styles.expand}>
            <input type="checkbox" checked={expanded} onChange={e=>{
              setExpanded(e.target.checked);
              if (selected && "layer" in selected && selected.distanceM>requested) focus();
            }}/>
            Show features beyond {requested} m, up to {radiusM} m
          </label>}
          <div role="group" aria-label="Water layers" className={styles.groups} data-hydro={!!hydroVersion}>
            {assets.map(s=>swatch(s.layer,s.label,s.available ? String(nearby.filter(a=>a.layer===s.layer).length) : "Unavailable",!s.available))}
          </div>
          {hydroVersion && <div className={styles.hydroInfo} data-selection={!!selected}>
            {selected && "layer" in selected && selected.vicmap ? <>
              <strong>{assetName(selected)} · {waterDistance(selected.distanceM)}</strong>
              {selected.sitePart && <p>{format(selected.sitePart.areaM2,"m²",2)} on site in this record</p>}
              <p>UFI {selected.vicmap.ufi} · PFI {selected.vicmap.pfi}</p>
              <p>{selected.vicmap.code} · Quality ID {selected.vicmap.qualityId}</p>
              <p>Record created {selected.vicmap.created.slice(0,10)} · Condition unknown</p>
              <Link prefetch={false} href={"/explore?view=sites&panel=results&hydroLayer="+selected.layer+"&maxHydroDistanceM="+maxDistance}>
                Find sites near {assets.find(s=>s.layer===selected.layer)?.label.toLowerCase()} <ArrowUpRight size={14}/>
              </Link>
            </> : <p>Choose a feature for its source ID and record date. Dashed connectors only link parts of the map. A dam point gives no storage volume.</p>}
          </div>}
          {(water.partial || missing) && <p className={styles.caution} role="status">
            {water.partial && "This search extends beyond the local map. "}{missing && "Some source layers are missing. "}Coverage is incomplete.
          </p>}
          <div className={styles.features}>
            {visible.map(a=><button key={a.layer+"/"+a.sourceId} aria-pressed={a===selected}
              data-water-asset={a.layer} onClick={()=>focus(a)}>
              <i style={{background:colours[a.layer]}}/>
              <span><strong>{assetName(a)}</strong>
                <small>{a.vicmap ? (a.name===a.kind ? "" : a.kind+" · ")+"UFI "+a.vicmap.ufi :
                  (a.layer==="mw_waterway_structures" ? title(a.kind) : assets.find(s=>s.layer===a.layer)?.label)+" · "+a.sourceId}</small></span>
              <b>{a.vicmap ? waterDistance(a.distanceM) : distance(a.distanceM)}</b>
            </button>)}
          </div>
          {!visible.length && <p className={styles.empty} role="status">{nearby.length
            ? "All matching features are hidden. Turn on a layer to see its records."
            : "No features found within "+maxDistance+" m in the available layers. Local pipes and pits can still be present."}</p>}
        </> : <>
          <h2>{count===1 ? "One catchment" : count+" catchments"}</h2>
          <p>{count===1 ? "One mapped drainage catchment covers this site." : "Share of the whole site in each mapped drainage catchment."}</p>
          <div className={styles.bar} aria-hidden>{catchments.map((c,i)=>
            <span key={c.sourceId} style={{width:c.percent+"%",background:colours[i]}}/>)}</div>
          <div className={styles.features}>
            {catchments.map((c,i)=><button key={c.sourceId} aria-pressed={c===selected}
              data-water-part={c.sourceId} onClick={()=>{
                if (!show("catchments")) toggle("catchments");
                focus(c);
              }}>
              <span className={styles.index} style={{background:colours[i]}}>{i+1}</span>
              <span><strong>{title(c.name)}</strong>
                <small>{area(c.areaM2)}{c.atPin && <em><MapPin size={12} aria-hidden/>At pin</em>}</small>
              </span>
              <b>{format(count===1 ? 100 : c.percent,"%",2)}</b>
            </button>)}
          </div>
          {catchments.some(c=>c.percent<1) && <p className={styles.caution}>A share below 1% can reflect a small difference between mapped edges.</p>}
          {part && <div className={styles.detail} aria-live="polite">
            <p>{part.atPin ? "At the address pin" : "Selected area"}</p>
            <h3>{title(part.name)}</h3>
            <p>{title(part.major)} catchment · {title(part.basin)} basin</p>
            <small>Subcatchment {part.code} · Source ID {part.sourceId}</small>
            <Link prefetch={false} href={"/explore?view=sites&theme=drainage&panel=results&catchmentCode="+encodeURIComponent(part.code)}>
              Find sites in this catchment <ArrowUpRight size={14} aria-hidden/>
            </Link>
          </div>}
          <button className={styles.browse} onClick={()=>{setNear(true);focus();}}>
            <Waves size={17} aria-hidden/>{visible.length ? "Explore "+visible.length+" nearby "+(visible.length===1?"feature":"features") : "Check nearby layers"}
            <ArrowUpRight size={14} aria-hidden/>
          </button>
        </>}
      </aside>
    </div>
    <div className={base.summary}>
      {fromSearch && <Link prefetch={false} href={"/explore?view=sites&"+fromSearch}><ArrowLeft size={14}/>Matching sites</Link>}
      {mapParams && <Link prefetch={false} href={"/map?address="+chosen.id+"&addressUuid="+encodeURIComponent(chosen.uuid??data.uuid)+"&"+mapParams}>
        Show on map <ArrowUpRight size={14}/></Link>}
      <span>{water.note}</span>
      <Link href={sitesLink(data.uuid,"flood")}>Mapped flood layers <ArrowUpRight size={14}/></Link>
    </div>
    <details className={styles.sources}>
      <summary>Sources and measurement method</summary>
      {hydroVersion ? <p>{sources[0].credit} Version {hydroVersion}. Dates below are downloads. UFI identifies this version of a feature,
        PFI identifies the feature across updates. Its record date does not confirm installation or inspection.
        Hydrants can also appear in provider records. The two inventories may describe the same asset.</p> :
        <p>Melbourne Water · Retrieved {sources[0].retrieved} · Local review only. Source dates below are last edits.</p>}
      <p>Site outlines and street context © State of Victoria. {data.notes[0]}</p>
      <p>The {radiusM} m search measures horizontal distance between the nearest points on the lot and the full
        feature using the GRS80 ellipsoid. Areas use the register scale. The map clips features after measurement.</p>
      <ul>{sources.map(s=><li key={s.layer}>
        <a target="_blank" rel="noreferrer" href={s.url}>{s.label} <ArrowUpRight size={13}/></a>
        <span>{hydroVersion ? s.retrieved : s.sourceDate}{!s.available && " · Unavailable"}</span>
      </li>)}</ul>
      <p>{sources[0].reuse}</p>
    </details>
    <DataAccess uuid={data.uuid} design={{snapshot:data.snapshot,...(hydroVersion ? {waterContext:"hydro",hydroVersion} : {waterContext:"map"})}}/>
  </>;
}

export default function WaterView({data,frame,close,browseRain}:Props&{close:()=>void;browseRain:()=>void}) {
  const router=useRouter();
  const params=useSearchParams();
  const hydro=params.get("tool")==="hydro";
  const layer=params.get(hydro?"hydroLayer":"waterLayer"),code=hydro?null:params.get("catchmentCode");
  const limit=params.get(hydro?"maxHydroDistanceM":"maxWaterDistanceM");
  const version=params.get("hydroVersion")??data.hydroVersion;
  const {record}=selectedAddress(data.assessment);
  const {street,place}=addressParts(record.name);
  const request=new URLSearchParams({waterContext:hydro?"hydro":"map",snapshot:data.snapshot});
  if (hydro && version!=null) request.set("hydroVersion",version);
  const query=useEvidence<Design>(hydro || (!data.water && data.utilities.available) ?
    propertyPath("design",data.uuid)+"?"+request : undefined);
  const water=hydro ? query.data?.water : data.water??query.data?.water;
  const heading=hydro ? "Vicmap Hydro" : "Drainage map";
  const tool=hydro ? "hydro" : "water";
  return <section className={base.design}>
    <header className={base.heading}>
      <div>
        <button className={styles.back} onClick={close}><ArrowLeft size={15} aria-hidden/>Site design</button>
        <h1>{street}</h1>
        <p>{heading} · {place} · {area(data.lotM2)}</p>
      </div>
      <div className={base.row}>
      {!hydro && data.hydroVersion && <button onClick={()=>changeQuery({tool:"hydro"})}>Vicmap Hydro <ArrowUpRight size={14}/></button>}
      {hydro && data.utilities.available && <button onClick={()=>changeQuery({tool:"water"})}>Drainage map <ArrowUpRight size={14}/></button>}
      <button onClick={browseRain}>Recorded rain <ArrowUpRight size={14} aria-hidden/></button>
      {(hydro || data.utilities.available) && <label className={base.examples}>
        <select value="" aria-label={hydro ? "Vicmap Hydro examples" : "Drainage examples"} onChange={e=>router.push(designLink(districtIdentity(Number(e.target.value)))+"&tool="+tool)}>
          <option value="" disabled>Examples</option>
          {(hydro ? hydroExamples : examples).map(([id,label])=><option key={id} value={id}>{label}</option>)}
        </select><ChevronDown size={14}/>
      </label>}
      </div>
    </header>
    {query.pending ? <div className="ex-busy" role="status">{hydro ? "Reading Vicmap Hydro…" : "Reading drainage catchments…"}<section/></div> :
      query.error ? <div className="ex-message" role="alert">
        <h2>{heading} unavailable</h2><p>{query.error}</p>
        <div className={base.row}>
          {hydro && params.has("hydroVersion") && <button onClick={()=>changeQuery({hydroVersion:null,hydroUfi:null,hydroLayers:null},true)}>Use installed version</button>}
          <button onClick={query.retry}><RotateCcw size={14}/>Retry</button>
        </div>
      </div> :
      water?.available && water.addressId===record.id && (hydro ? query.data?.hydroVersion : water.catchments.some(c=>c.atPin)) ?
        <Study key={JSON.stringify([tool,layer,code,hydro?null:limit,version])} data={data} frame={frame} water={water}
          hydroVersion={hydro ? query.data?.hydroVersion??undefined : undefined}
          layer={layer} code={code} limit={limit}/> :
        <div className="ex-message" role="status"><h2>{heading} unavailable</h2>
          <p>{hydro ? "No matching water map for this address." : "Verified local catchment coverage is missing for this address. Drainage is unknown."}</p>
          <Link href={sitesLink(record.uuid,"flood")}>Open mapped flood layers <ArrowUpRight size={14}/></Link>
        </div>}
  </section>;
}
