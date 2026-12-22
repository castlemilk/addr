import { useState } from "react";
import { format, waterName } from "@/lib/explorer/display";
import type { DrainageIndex, WaterMatch, SiteQuery } from "@/lib/sites/types";
import styles from "./sites.module.css";

const splits:Record<string,string>={multiple:"Multiple catchments",aboveOne:"Two or more shares above 1%"};
export function regionName(index:DrainageIndex|undefined|null,code:string) {
  const name=index?.catchments.find(c=>c.code===code)?.name;
  return name ? waterName(name) : "Catchment "+code;
}
export const splitLabel=(key:string)=>splits[key]??key;
export const layerLabel=(index:DrainageIndex|undefined|null,key:string)=>key==="any" ? "Any water feature" :
  index?.sources.find(s=>s.layer===key)?.label??key;

export function drainageSummary(match:WaterMatch,query:SiteQuery) {
  if ("hydroArea" in match && match.hydroArea?.features) {
    const {areaM2,percent}=match.hydroArea;
    return format(areaM2,"m²",2)+" · "+format(percent,"%",2)+" of site";
  }
  const nearby="distanceM" in match ? match : match.nearby;
  if (nearby) {
    const d=nearby.distanceM;
    const distance=d===0 ? "Touches or overlaps" : d<.1 ? "<0.1 m away" : format(d,"m")+" away";
    return nearby.count+(nearby.count===1 ? " feature" : " features")+" · "+distance;
  }
  const catchments="catchments" in match ? match.catchments : [];
  const part=query.catchmentCode ? catchments.find(c=>c.code===query.catchmentCode) : catchments[0];
  const pct=part && format(catchments.length===1 ? 100 : part.percent,"%",2);
  return catchments.length+(catchments.length===1 ? " catchment" : " catchments")+
    (part ? " · "+(query.catchmentCode ? pct+" in "+part.code : "Largest "+pct) : "");
}

type Props={index:DrainageIndex;hydro?:boolean;query:SiteQuery;choose?:(key:keyof SiteQuery,value:string|null)=>void};
export default function DrainageFilters({index,query,choose,hydro=false}:Props) {
  const field=hydro ? "hydroLayer" : "waterLayer";
  const distance=hydro ? "maxHydroDistanceM" : "maxWaterDistanceM";
  const [draftLayer,setLayer]=useState(query[field]??"");
  const layer=choose ? query[field] : draftLayer;
  const sources=index.sources.filter(s=>s.layer!=="mw_drain_catchments");
  const complete=sources.every(s=>s.available);
  const radius=query[distance]??index.radiusM;
  const ranges=Array.from(new Set([0,30,50,100,index.radiusM,radius])).sort((a,b)=>a-b);

  // Keep focus when a result refreshes. The separate edit form only
  // applies the fields on submit, including a custom distance.
  function choice(name:"catchmentCode"|"catchmentSplit"|typeof field|typeof distance) {
    const value=name===distance ? radius : query[name]??"";
    return {name,...(choose ? {value} : {defaultValue:value}),onChange:(e:React.ChangeEvent<HTMLSelectElement>)=>{
      if (choose) choose(name,e.target.value||null);
      else if (name===field) setLayer(e.target.value);
    }};
  }

  const controls=<>
    {!hydro && <><label>Drainage catchment
      <select {...choice("catchmentCode")}>
        <option value="">Any catchment</option>
        {index.catchments.map(c=><option key={c.code} value={c.code}>{waterName(c.name)} · {c.code}</option>)}
      </select>
    </label>
    <label>Site coverage
      <select {...choice("catchmentSplit")}>
        <option value="">One or more catchments</option>
        {Object.entries(splits).map(([value,label])=><option key={value} value={value}>{label}</option>)}
      </select>
    </label></>}
    <div className={styles.waterRange} data-distance={!!layer}>
      <label>{hydro ? "Vicmap Hydro" : "Nearby water"}
        <select {...choice(field)}>
          <option value="">No requirement</option>
          {!hydro && <option value="any" disabled={!complete}>Any water feature{!complete && " · Incomplete"}</option>}
          {sources.map(s=><option key={s.layer} value={s.layer} disabled={!s.available}>
            {s.label}{!s.available && " · Unavailable"}</option>)}
        </select>
      </label>
      {layer && <label>{hydro ? "Vicmap distance" : "Max. distance"}{choose ?
        <select {...choice(distance)}>
          {ranges.map(v=><option key={v} value={v}>{v} m</option>)}
        </select> :
        <input name={distance} type="number" min={0} max={index.radiusM} step="any"
          placeholder={index.radiusM+" m"} defaultValue={query[distance]}/>}
      </label>}
    </div>
  </>;
  if (!choose) return <div className={styles.controlFilter}>{controls}
    <small>Whole-site overlap. Distances in metres from the nearest edge, up to {index.radiusM} m. Zero includes touches.</small>
  </div>;
  return <section aria-label={hydro ? "Vicmap Hydro filters" : "Drainage filters"} className={styles.selectionSummary}>
    <div className={styles.drainageControls}>{controls}</div>
    <small>{index.provider} · {layer ? "Measured from the whole site. Proximity cannot confirm a connection." :
      "Shares cover the whole site. Small overlaps may reflect mapped edge differences."}</small>
  </section>;
}
