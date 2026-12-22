import { useId, useState } from "react";
import Link from "next/link";
import { clock, distance } from "@/lib/design/gauge-display";
import { recordParts } from "@/lib/design/rainfall";
import { CloudRain, Download, Sun } from "lucide-react";
import RoofLight from "./RoofLight";
import { RoofPreview } from "./RoofPreview";
import light from "./roof-light.module.css";
import { propertyPath } from "@/lib/property-links";
import type { RoofPlan } from "@/lib/sites/client";
import { downhill } from "@/lib/elevation";
import { changeQuery, csv, download, format } from "@/lib/explorer/display";
import styles from "./sites.module.css";

export function RoofRain({result,onMap=false,design}:{result:RoofPlan;onMap?:boolean;design?:string}) {
  const [manual,setRain]=useState(10);
  const {active,pick}=result;
  const label=useId();
  const {sun}=result.study;
  const mode=<div className={light.mode} role="group" aria-label="Roof study">
    <button aria-pressed={!sun} onClick={()=>changeQuery({roofStudy:null},true)}><CloudRain size={16}/>Rainfall</button>
    <button aria-pressed={sun} onClick={()=>changeQuery({roofStudy:"sun"},true)}><Sun size={16}/>Sunlight</button>
  </div>;
  if (result.pending) return <>{mode}<p role="status">{sun ? "Checking direct sun across the roof, nearby buildings and trees…" : "Checking the selected roof mesh…"}</p></>;
  const clear=result.record!=null && <button onClick={()=>changeQuery({rainRecord:null},true)}>Manual rain</button>;
  const recorded=result.data?.catchment?.recorded;
  const stale=result.record!=null && result.record!==recorded?.rainRecord;
  if (!result.data?.catchment || stale) return <>{mode}
    <p role="status">{result.error || (stale ? "This gauge reading could not be verified." : "No closed roof mesh available.")}</p>
    <div className={styles.inlineLinks}>{result.error && <button onClick={result.retry}>Retry</button>}{clear}</div></>;
  const {uuid,measurements,source,profile,sharedRoof,catchment:{facets,grossLitres,rainMm}}=result.data;
  const mm=recorded ? rainMm : manual;
  const litres=(n:number)=>recorded ? n : mm*n;
  const parts=recorded && recordParts(recorded.rainRecord);
  const browse=design && design+"&tool=storms"+(parts ? "&"+new URLSearchParams({rainDate:parts.date,
    gauge:parts.gauge,through:String(parts.hours),rainVersion:parts.version}) : "");
  const sourceColumns=recorded ? ["rain_record","gauge","distance_m","start","end","credit","licence","source_url"] : [];
  const values=recorded ? [recorded.rainRecord,recorded.gauge,recorded.distanceM,recorded.start,recorded.end,
    recorded.credit,recorded.licence,recorded.source] : [];
  const mapToggle=onMap && <label className={styles.facetToggle}>
    <input type="checkbox" checked={result.visible} onChange={e=>result.show(e.target.checked)}/>Show roof facets on the map
  </label>;
  if (sun) return <div className={styles.rain}>{mode}<RoofLight result={result} mapToggle={mapToggle}/></div>;
  const face=facets[active]??facets[0];
  return <div className={styles.rain}>
    {mode}
    <div className={styles.rainPlan}>
      <RoofPreview result={result}/>
      <div><small>Gross rainfall</small><strong>{format(litres(grossLitres),"L",0)}</strong>
        <p>{format(measurements.planM2,"m²",2)} roof plan</p><p>{format(measurements.surfaceM2,"m²",2)} sloped surface</p>
      </div>
    </div>
    {sharedRoof && <p><b>Shared roof.</b> These volumes cover the entire mapped roof, including other addresses.</p>}
    {recorded ? <p><b>{format(mm,"mm",2)} recorded</b> · {recorded.name} · {distance(recorded.distanceM)} away.
      {" "}{clock(recorded.start,true)} to {clock(recorded.end,true)} AEST.
      {" "}<a href={recorded.source}>{recorded.credit}</a> · <a href={recorded.licence}>CC BY 4.0</a>.</p> : <>
      <label htmlFor={label}>Rainfall <b>{mm} mm</b></label>
      <input id={label} type="range" min="0" max="150" step="1" value={mm} onChange={e=>setRain(Number(e.target.value))}/>
    </>}
    {(browse || clear) && <div className={styles.inlineLinks}>
      {browse && <Link href={browse}><CloudRain size={14}/>Recorded rain</Link>}{clear}
    </div>}
    {face && <>
      <select aria-label="Roof facet" value={active} onChange={e=>pick(Number(e.target.value))}>
        {facets.map((f,i)=><option key={i} value={i}>Facet {i+1} · {format(f.planM2,"m²",2)} · {format(litres(f.grossLitres),"L")}</option>)}
      </select>
      <p>{format(face.pitchDegrees,"°")} pitch · {face.bearing==null ? "Flat" : downhill(face.bearing)+" aspect"} · {facets.length} facets</p>
    </>}
    {mapToggle}
    <p>{source}{profile==="illustrative" && " · Illustrative profile"}. Uses horizontal plan area before losses. Drainage connections and storage are unknown.</p>
    <div className={styles.inlineLinks}>
      <button onClick={()=>download(csv([["address_uuid","source","profile","facet","plan_m2","surface_m2","pitch_deg","bearing_deg","rain_mm","gross_litres",...sourceColumns],
        ...facets.map((f,i)=>[uuid,source,profile,i+1,f.planM2,f.surfaceM2,f.pitchDegrees,f.bearing,mm,litres(f.grossLitres),...values])]),
        "addr-roof-"+uuid+".csv","text/csv;charset=utf-8")}><Download size={14}/>Facets CSV</button>
      <a href={recorded ? result.path : propertyPath("model",uuid)+"?rainMm="+mm}>Model API</a>
    </div>
  </div>;
}
