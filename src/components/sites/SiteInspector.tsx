import Link from "next/link";
import { ArrowUpRight, ChevronRight, Download } from "lucide-react";
import { addressParts, download, format, nice } from "@/lib/explorer/display";
import { designLink, explorerLink } from "@/lib/explorer/street";
import { scenarioLink } from "@/lib/scenarios/types";
import { propertyPath } from "@/lib/property-links";
import type { Transect } from "@/lib/elevation";
import { crossingSummary, sewerLocations, type DrainageMatch, type HydroMatch, type LineMatch, type SewerMatch, type Assessment, type SiteQuery, type SiteRecordJson } from "@/lib/sites/types";
import { drainageLink, hydroLink, photoLink, serviceLink, useEvidence, assessmentUrl, selectedAddress, type RoofPlan, type SiteLayers } from "@/lib/sites/client";
import { drainageSummary } from "./DrainageFilters";
import { assessmentGeoJson } from "@/lib/sites/export";
import { StreetMeasures, GroundDownload } from "./EvidenceDetails";
import GroundProfile from "../property/GroundProfile";
import SiteSketch from "./SiteSketch";
import FloodMeasures, { metres } from "./FloodMeasures";
import { HeatInspector } from "./NeighbourhoodHeat";
import { RoofRain } from "./RoofRain";
import { DevelopmentResult } from "./Development";
import styles from "./sites.module.css";

type PropertyReading = {elevation?:{
  lowAhd:number;highAhd:number;meanAhd:number;gradePercent:number;downhillBearing:number|null;version:string;profiles:Transect[];
}};
export const tabs={flood:"Flood maps",terrain:"Terrain",street:"Trees & street",heat:"Heat",roof:"Roof"};
export type Tab=keyof typeof tabs;
const examples=[
  ["50998375","50 Kipling Avenue","flood"],["51235671","13 Morelle Court","flood"],
  ["50999134","7 Hyde Park Walk","flood"],["50999467","27 Cambridge Road","terrain"],
  ["51343261","16 Cambridge Road","street"],["50998229","28 Central Avenue","street"],
  ["172866768","89 Brice Avenue","flood"],["201930573","29 Cambridge Road","flood"],
] as const;

function TerrainView({site,uuid,layers}:{site:SiteRecordJson;uuid:string;layers:SiteLayers}) {
  const grid=layers.terrain;
  const detail=useEvidence<PropertyReading>(site.gradePercent!=null ? propertyPath("property",uuid) : undefined);
  const e=detail.data?.elevation;
  const terrain=grid.data;
  return <>
    <SiteSketch site={site} layers={layers} profile={e?.profiles[0]}/>
    <div className={styles.values}>
      <span>Land slope<b>{format(site.gradePercent,"%",2)}</b></span>
      <span>Lot relief<b>{format(site.reliefM,"m",2)}</b></span>
      <span>Mean AHD<b>{format(site.elevationAhd,"m",2)}</b></span>
    </div>
    {grid.pending && <p role="status">Loading the ground grid…</p>}
    {grid.error && <p role="status">{grid.error} <button onClick={grid.retry}>Retry</button></p>}
    {terrain && <GroundDownload terrain={terrain}/>}
    {e && <GroundProfile compact site={{version:e.version,grade:e.gradePercent,low:e.lowAhd,high:e.highAhd,mean:e.meanAhd,
      bearing:e.downhillBearing,profiles:e.profiles,contours:[]}}/>}
    {detail.error && <p>Profile unavailable. <button onClick={detail.retry}>Retry</button></p>}
  </>;
}

type Props={filterBlock:(code:string)=>void;assessment:Assessment;roof:RoofPlan;layers:SiteLayers;tab:Tab;setTab:(tab:Tab)=>void;pick:(key:string,tab?:Tab)=>void;outside:boolean;code?:string;percent?:number;photoPercent?:number;query:SiteQuery;review?:string;sewer?:SewerMatch;drainage?:DrainageMatch;crossing?:LineMatch;lineLabel?:string;drainageAvailable:boolean;hydro?:HydroMatch;hydroAvailable:boolean};
export default function SiteInspector({assessment,filterBlock,roof,layers,tab,setTab,pick,outside,code,percent,photoPercent,query,review,sewer,drainage,crossing,lineLabel,drainageAvailable,hydro,hydroAvailable}:Props) {
  const {site,release}=assessment;
  const {record,chosen}=selectedAddress(assessment);
  const {street}=addressParts(record.name);
  const scenario=tab==="street" || tab==="heat" ? "heat" : "flood";
  const property=explorerLink(chosen,tab==="roof" ? "roofs" : tab==="terrain" ? "elevation" : tab==="street" ? "street" : tab==="heat" ? "trees" : "overview")+
    (tab==="roof" ? roof.link : "");
  return <div className={styles.inspector} data-site={record.id}>
    <div className={styles.intro}>
      <div><h2>{street}</h2><p>Mooroolbark VIC 3138 · {metres(site.lotM2)}</p></div>
      <select aria-label="Example property" value="" onChange={e=>{
        const selected=examples.find(x=>x[0]===e.target.value);
        if (selected) pick("vicmap-addr-"+selected[0],selected[2]);
      }}>
        <option value="" disabled>Examples</option>
        {examples.map(([id,name])=><option key={id} value={id}>{name}</option>)}
      </select>
    </div>
    {hydro && <Link prefetch={false} className={styles.inspectPhoto} href={hydroLink(chosen,query)}>
      <span>Vicmap Hydro · {drainageSummary(hydro,query)}</span><ArrowUpRight size={16}/>
    </Link>}
    {drainage && <Link prefetch={false} className={styles.inspectPhoto} href={drainageLink(record,query)}>
      <span>Drainage map · {drainageSummary(drainage,query)}</span><ArrowUpRight size={16}/>
    </Link>}
    {crossing && query.utilityLayer && <Link prefetch={false} className={styles.inspectPhoto}
      href={serviceLink(record,query,query.utilityLayer,crossing.firstSourceId)}>
      <span>{lineLabel} · {crossingSummary(crossing)}</span><ArrowUpRight size={16}/>
    </Link>}
    {sewer && <Link prefetch={false} className={styles.inspectPhoto}
      href={serviceLink(record,query,sewer.firstLayer,sewer.firstSourceId)}>
      <span>{query.sewerReview==="incomplete" ? "Incomplete sewer checks" : "Sewer flags"} · {sewerLocations(sewer)}</span>
      <ArrowUpRight size={16}/>
    </Link>}
    {photoPercent!=null && <Link prefetch={false} className={styles.inspectPhoto} href={review??photoLink(chosen,query)}>
      <span>{review ? "Review differences" : "Compare photos"} · {format(photoPercent,"%",2)} overlap</span><ArrowUpRight size={16}/>
    </Link>}
    {code && percent!=null && <Link prefetch={false} className={styles.inspectCode}
      href={designLink(chosen)+"&tool=planning&code="+encodeURIComponent(code)}>
      <span>Inspect {code} · {format(percent,"%",2)} of this site</span><ArrowUpRight size={16}/>
    </Link>}
    {outside && <p className={styles.notice}>This address is outside your current selection.</p>}
    {site.addresses.length>1 && <label className={styles.shared}>{site.addresses.length} linked addresses
      <select aria-label="Linked address" value={record.id} onChange={e=>pick("vicmap-addr-"+e.target.value,tab)}>
        {site.addresses.map(a=><option key={a.id} value={a.id}>{addressParts(a.name).street}</option>)}
      </select></label>}
    <div className={styles.tabs} role="group" aria-label="Site evidence">
      {(Object.keys(tabs) as Tab[]).filter(t=>t!=="heat" || assessment.heatIndex).map(t=><button key={t} aria-pressed={t===tab} onClick={()=>setTab(t)}>{tabs[t]}</button>)}
    </div>
    <div className={styles.content} key={chosen.uuid+"-"+tab}>
      <DevelopmentResult site={site} pick={pick}/>
      {tab==="heat" ? <HeatInspector assessment={assessment} filterBlock={filterBlock}/> :
        tab==="terrain" ? <TerrainView site={site} uuid={chosen.uuid} layers={layers}/> :
        tab==="roof" ? <RoofRain result={roof} design={designLink(chosen)} onMap/> : <>
          <SiteSketch key={tab} site={site} layers={layers}/>
          {tab==="street" ? <StreetMeasures site={site}/> : <FloodMeasures assessment={assessment}/>}
        </>}
      {tab==="roof" && record.streetName && <div className={styles.inlineLinks}>
        <Link href={"/explore?"+new URLSearchParams({view:"sites",streetName:record.streetName,panel:"results",
          detail:"roof",theme:"footprint"})+roof.link}>All sites on {nice(record.streetName)}<ArrowUpRight size={14}/></Link>
      </div>}
      {site.overlappingIds.length>0 && <details className={styles.details}>
        <summary>{site.overlappingIds.length} overlapping site {site.overlappingIds.length===1 ? "outline" : "outlines"}</summary>
        <p>Totals merge these areas. Select another outline to inspect it.</p>
        <div className={styles.inlineLinks}>{site.overlappingIds.map(id=>
          <button key={id} onClick={()=>pick("vicmap-addr-"+id)}>PFI {id}<ChevronRight size={13}/></button>)}</div>
      </details>}
      <div className={styles.inlineLinks}>
        {hydroAvailable && !hydro && tab==="flood" && <Link href={designLink(chosen)+"&tool=hydro"}>Vicmap Hydro<ArrowUpRight size={14}/></Link>}
        {drainageAvailable && !drainage && tab==="flood" && <Link href={designLink(chosen)+"&tool=water"}>Drainage map<ArrowUpRight size={14}/></Link>}
        {tab==="flood" && <Link prefetch={false} href={"/reports/"+chosen.uuid+"/street#flood"}>Beside its street<ArrowUpRight size={14}/></Link>}
        {tab==="flood" && <Link href={designLink(chosen)+"&tool=storms"}>Recorded rain<ArrowUpRight size={14}/></Link>}
        <Link href={designLink(chosen)+(tab==="roof" && roof.record ? "&tool=rain&"+new URLSearchParams({rainRecord:roof.record}) : "")}>Site design<ArrowUpRight size={14}/></Link>
        {tab!=="heat" && <Link href={scenarioLink(chosen,scenario)}>{scenario==="heat" ? "Sun & shade" : "Water scenario"}<ArrowUpRight size={14}/></Link>}
        <Link href={scenarioLink(chosen,"wind")}>Wind exposure<ArrowUpRight size={14}/></Link>
        <Link href={"/map?"+new URLSearchParams({address:String(chosen.id),addressUuid:chosen.uuid,lat:String(record.lat),lon:String(record.lon),
          ...(tab==="flood" ? {flood:"1"} : tab==="terrain" ? {elevation:"1"} : tab==="street" || tab==="heat" ? {street:"1"} : {})})}>Map<ArrowUpRight size={14}/></Link>
      </div>
    </div>
    <div className={styles.foot}>
      <Link className="ex-btn ex-primary" href={property}>Open property <ArrowUpRight size={16}/></Link>
      <a className="ex-btn" href={assessmentUrl(record.uuid,release.version,tab==="heat" ? assessment.heatIndex?.version : undefined)}>API</a>
      <button className="ex-btn" aria-label="Download site GeoJSON" title="Download site GeoJSON"
        onClick={()=>download(JSON.stringify(assessmentGeoJson(assessment)),"addr-site-"+record.id+".geojson","application/geo+json")}>
        <Download size={17}/></button>
    </div>
  </div>;
}
