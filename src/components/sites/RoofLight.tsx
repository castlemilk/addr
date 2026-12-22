import { useId, useState, type ReactNode } from "react";
import { ArrowDown, ArrowUp, Download } from "lucide-react";
import { downhill } from "@/lib/elevation";
import { changeQuery, credit, csv, download, format } from "@/lib/explorer/display";
import type { RoofPlan } from "@/lib/sites/client";
import { sunStops } from "@/lib/sites/roof";
import { RoofPreview } from "./RoofPreview";
import styles from "./sites.module.css";
import ui from "./roof-light.module.css";

type Plane=NonNullable<RoofPlan["sunlight"]>["planes"][number];
const columns={index:"Facet",bearing:"Aspect",pitchDegrees:"Pitch",hours:"Mean",area:"Area"};
type Sort=keyof typeof columns;
const field=(row:Plane,key:Sort)=>key==="bearing" || key==="pitchDegrees" ? row.facet[key] : row[key];

function Ranking({rows,active,pick,min}:{rows:Plane[];active:number;pick:(index:number)=>void;min:number}) {
  const [{key,descending},sort]=useState<{key:Sort;descending:boolean}>({key:"area",descending:true});
  const ranked=rows.toSorted((a,b)=>{
    const x=field(a,key),y=field(b,key);
    if (x==null || y==null) return Number(x==null)-Number(y==null);
    return (descending ? y-x : x-y) || b.hours-a.hours || a.index-b.index;
  });
  const Arrow=descending ? ArrowDown : ArrowUp;
  return <table className={ui.table}>
    <caption>Sloped area with at least {min} h of direct sun</caption>
    <thead><tr>{(Object.keys(columns) as Sort[]).map(k=>
      <th key={k} scope="col" aria-sort={key===k ? (descending ? "descending" : "ascending") : undefined}>
        <button title={"Sort by "+columns[k]} onClick={()=>sort({key:k,descending:k===key ? !descending : k==="hours" || k==="area"})}>
          {columns[k]}{key===k && <Arrow size={12} aria-hidden/>}
        </button>
      </th>)}</tr></thead>
    <tbody>{ranked.map(({index,facet,colour,area,hours})=>
      <tr key={index} aria-current={active===index} onClick={()=>pick(index)}>
        <th scope="row"><button aria-label={"Inspect facet "+(index+1)} aria-pressed={active===index}>
          <i style={{background:colour}}/>{index+1}
        </button></th>
        <td>{downhill(facet.bearing??null)??"Flat"}</td><td>{format(facet.pitchDegrees,"°",0)}</td>
        <td>{format(hours,"h")}</td><td>{format(area,"m²")}</td>
      </tr>)}</tbody>
  </table>;
}

export function SunSettings({study,children}:{study:RoofPlan["study"];children?:ReactNode}) {
  const id=useId();
  const {season,trees,min}=study;
  return <>
    <div className={ui.controls}>
      <div className={ui.dates} role="group" aria-label="Sun date">
        <button aria-pressed={season==="summer"} onClick={()=>changeQuery({roofSeason:"summer"},true)}>15 Jan</button>
        <button aria-pressed={season==="winter"} onClick={()=>changeQuery({roofSeason:null},true)}>15 July</button>
      </div>
      <label className={styles.facetToggle}>
        <input type="checkbox" checked={trees} onChange={e=>changeQuery({roofTrees:e.target.checked ? null : "off"},true)}/>Include tree crowns
      </label>
    </div>
    {children}
    <div className={styles.ramp}>Mean sun <span>0 h</span>
      <i style={{background:"linear-gradient(90deg,"+sunStops.join(",")+")"}}/>9 h
    </div>
    <label htmlFor={id}>Minimum direct sun <b>{min} h</b></label>
    <input id={id} type="range" min="1" max="9" value={min} aria-valuetext={min+" hours"}
      onChange={e=>changeQuery({sunHours:e.target.value==="4" ? null : e.target.value},true)}/>
  </>;
}

export default function RoofLight({result,mapToggle}:{result:RoofPlan;mapToggle:ReactNode}) {
  const {sunlight,study:{season,trees,min},data,active,pick}=result;
  if (!sunlight || !data) return <div role="status" className={styles.notice}>
    <b>Sunlight unavailable</b>
    <p>{data?.sunlight?.unavailable || "There is no complete sunlight estimate for this roof."} You can still check rainfall.</p>
  </div>;
  const {planes,light,total,loss,gain,drop}=sunlight;
  const {facet,index,area,summer,winter}=planes[active];
  const exportLight=()=>download(csv([
    ["address_uuid","roof_source","profile","terrain","facet","surface_m2","pitch_deg","downhill_deg","samples",
      "jan15_mean_h","jan15_no_trees_mean_h","jul15_mean_h","jul15_no_trees_mean_h","selected_date","crowns",
      "minimum_h","area_at_minimum_m2","area_lost_to_trees_m2","radius_m","buildings","crowns_used","crowns_skipped",
      "triangles_zero_based","method","limitations","shared_roof_recorded","attribution",
      "extra_m2_if_30_min_less","lost_m2_if_30_min_more","sample_minutes"],
    ...planes.map(row=>[data.uuid,data.source,data.profile,data.terrain,row.index+1,row.facet.surfaceM2,
      row.facet.pitchDegrees,row.facet.bearing,row.facet.samples,row.summer.on,row.summer.off,row.winter.on,row.winter.off,
      season==="summer" ? "15 January" : "15 July",trees ? "included" : "excluded",min,row.area,row.treeLoss,
      light.radiusM,light.roofs,light.crowns,light.missingCrowns,row.facet.triangles.join(" "),light.note,light.warnings.join(" "),String(data.sharedRoof),credit,row.gain,row.drop,light.sampleMinutes]),
  ]),"addr-roof-sun-"+data.uuid+".csv","text/csv;charset=utf-8");

  return <div className={ui.study} data-roof-light={season} data-trees={trees}>
    <div className={ui.comparison}>
      <div>
        {data.sharedRoof && <p className={styles.notice}>Shared roof. These areas refer to the full model across addresses.</p>}
        <SunSettings study={result.study}>
          <div className={styles.rainPlan}>
            <RoofPreview result={result}/>
            <div aria-live="polite">
              <small>At least {min} h of sun</small>
              <strong data-sun-total>{format(total,"m²")}</strong>
              <p>of {format(data.measurements.surfaceM2,"m²")} sloped roof</p>
              <p>{loss<.05 ? "Under 0.1 m² change with trees" : format(loss,"m²")+(trees ? " more without trees" : " less with trees")}</p>
            </div>
          </div>
        </SunSettings>
        <div className={ui.threshold} data-sun-band="" aria-label="Area at nearby thresholds">
          <span>{min-.5} h <b>{format(total+gain,"m²")}</b></span>
          <span aria-current="true">{min} h <b>{format(total,"m²")}</b></span>
          {drop!=null && <span>{min+.5} h <b>{format(Math.max(0,total-drop),"m²")}</b></span>}
        </div>
        <div className={ui.focus} aria-live="polite">
          <h3>Facet {index+1} <span>{format(facet.pitchDegrees,"°")} pitch · {facet.bearing==null ? "Flat" : downhill(facet.bearing)+" "+format(facet.bearing,"°")}</span></h3>
          <p>{format(area,"m²")} of {format(facet.surfaceM2,"m²")} reaches {min} h</p>
          {([["15 Jan",summer],["15 July",winter]] as const).map(([label,reading])=>
            <div key={label} className={ui.bar}>
              {label}
              <span>
                <i style={{width:reading.off*100/9+"%"}}/>
                <i style={{width:reading.hours*100/9+"%"}}/>
              </span>
              <b>{format(reading.hours,"h")}</b>
            </div>)}
          <small>Mean direct sun, 8 am to 5 pm. {trees ? "Pale bars show the extra hours without trees." : "Tree crowns excluded on both dates."}</small>
        </div>
        {mapToggle}
      </div>
      <div>
        <Ranking rows={planes} active={active} pick={pick} min={min}/>
        <p>Estimates include roof pitch and nearby shade. Check fixtures, clearances and panel fit separately.</p>
        <details className={styles.details}>
          <summary>Model and coverage · {light.roofs} roofs, {light.crowns} crowns</summary>
          <p>{data.source}{data.profile==="illustrative" && " · Illustrative profile"}. The study checks terrain, buildings and opaque crowns for {light.radiusM} m along each sun direction.</p>
          {light.warnings.map(w=><p key={w}>{w}</p>)}
          <p>{light.note}</p>
        </details>
        <div className={styles.inlineLinks}>
          <button onClick={exportLight}><Download size={14}/>Sunlight CSV</button>
          <a href={result.path}>Model API</a>
        </div>
      </div>
    </div>
  </div>;
}
