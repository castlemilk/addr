"use client";

import type { PlainMessage } from "@bufbuild/protobuf";
import { useState } from "react";
import Link from "next/link";
import type { GetPropertyResponse,Roof } from "@/gen/property/v1/evidence_pb";
import type { Fact } from "@/lib/explorer/types";
import type { Json } from "@/lib/sites/types";
import type { Design } from "@/lib/design/types";
import { type RoofModel,sunAssessment } from "@/lib/sites/roof";
import { useEvidence } from "@/lib/sites/client";
import { date,money,number,percent,period,unit } from "@/lib/suburbs/format";
import type { Profile,Properties,Valuation } from "@/lib/suburbs/types";
import { Facts,Failure,Loading,Section } from "./Common";
import { HouseMedians } from "./Market";
import ui from "./report.module.css";

// A protobuf Value in a property fact is a number or string on the JSON
// binding. Reuse Explorer's fact type instead of the SDK's oneof wrapper.
export type Property=Json<Omit<PlainMessage<GetPropertyResponse>,"roof"|"saved"> & {
  roof?:Omit<PlainMessage<Roof>,"facts"> & {facts:Fact[]}; saved:Fact[];
}>;
export function ValueEvidence({value,profile}:{value:Valuation;profile?:Profile}) {
  const {suburb:s,method,reasons,results}=value.evidence;
  const trend=profile && profile.suburb.salCode===s.salCode && profile.market.length>1;
  return <Section title="Value evidence" id="value">
    <div className="su-split">
      <div className="su-block">
        <h3>{value.available ? money(value.lowAud)+" – "+money(value.highAud) : "Valuation unavailable"}</h3>
        {value.available && <p>{value.confidence} range · {number(results.length)} comparable sales</p>}
        {reasons.map(reason=><p key={reason}>{reason}</p>)}
        {value.validation && <Facts rows={[
          ["Evidence date",date(value.validation.asOf)],["Held-out sales tested",number(value.validation.tested)+" of "+number(value.validation.heldOut)],
          ["Test coverage",percent(value.validation.coverage)],["Median absolute percentage error",percent(value.validation.medianError)],
          ["Sales inside interval",percent(value.validation.intervalCoverage)],
        ]}/>}
        <p className="su-meta">{value.note}</p>
        <div className={ui.method}><h4>How sales are compared</h4><p>{method}</p></div>
      </div>
      <div className="su-block"><h3>{s.name} house medians</h3>
        {trend && <div className="su-screen"><HouseMedians data={profile}/></div>}
        <div className={trend ? ui.staticPrice : undefined}>
          <Facts rows={[["House median · "+period(s),money(s.price)],["Annual change",percent(s.growth)]]}/>
        </div>
        <Facts rows={[["Weekly rent · 2021",money(s.medianRent)]]}/>
        <Link prefetch={false} className="su-text" href={"/suburbs/"+s.state.toLowerCase()+"/"+s.slug+"#market"}>Official price history</Link>
      </div>
    </div>
    {results.length>0 && <div className="su-table-wrap"><table>
      <thead><tr>{["Comparable","Sale","Price","Type","Distance","Land","Building","Adjustment","Source"].map(k=><th key={k}>{k}</th>)}</tr></thead>
      <tbody>{results.map(c=><tr key={c.id}><td>{c.label}</td><td>{date(c.soldOn)}</td><td>{money(c.price)}</td>
        <td>{c.dwellingType}</td><td>{unit(c.distanceM," m")}</td><td>{unit(c.landM2," m²")}</td><td>{unit(c.buildingM2," m²")}</td>
        <td>{percent(c.adjustmentPercent)}</td><td>{c.source} · {c.attribution} · {c.licence} · {date(c.asOf)}</td></tr>)}</tbody>
    </table></div>}
  </Section>;
}

export function Benchmarks({property:p,profile,nearby}:{property:Property;profile:Profile;nearby?:Properties["nearby"]}) {
  const rows=[
    ["Lot area","area",p.metrics?.lot," m²"],["Building coverage","built",p.metrics?.built,"%"],
    ["Slope","grade",p.metrics?.grade,"%"],["Canopy","canopy",p.metrics?.canopy,"%"],["Frontage","frontage",p.metrics?.frontage," m"],
  ] as const;
  const headings=["This address","Within 500 m",profile.suburb.name];
  return <Section title="Property comparisons" id="benchmarks">
    <p>Compare this address with the median for nearby sites and for {profile.suburb.name}.
      <span className="su-screen"> Each measure has its own scale, starting at zero.</span></p>
    <div className={"su-table-wrap "+ui.comparisons}><table className="su-benchmarks">
      <thead><tr>{["Measure",...headings].map(text=><th scope="col" key={text}>{text}</th>)}</tr></thead>
      <tbody>{rows.map(([label,key,value,suffix])=>{
        const cells=[{median:value,count:0},nearby?.metrics?.[key],profile.benchmarks?.[key]];
        const max=Math.max(0,...cells.map(m=>m?.median??0));
        return <tr key={key}><th scope="row">{label}</th>
          {cells.map((metric,i)=><td key={headings[i]}>
            <span aria-hidden className={ui.caption+" su-screen"}>{headings[i]}</span>
            {unit(metric?.median,suffix,2)}
            {metric?.median!=null && <span className={ui.bar+" su-screen"} aria-hidden>
              <span style={{width:(max>0 ? 100*metric.median/max : 0)+"%"}}/>
            </span>}
            {!!metric?.count && <small>{number(metric.count)} {metric.count===1 ? "site" : "sites"}</small>}
          </td>)}
        </tr>;
      })}</tbody></table></div>
    <p className="su-meta">Medians use measured values from distinct installed lot outlines. Nearby sites have an address pin within 500 m and exclude this lot.
      Measurements can be missing and site types vary. These are physical comparisons only.</p>
  </Section>;
}

export function useReportRoof(p:Property) {
  return useEvidence<RoofModel>(p.links?.model ? p.links.model+"?includeSun=true&rainMm=30" : undefined);
}

export function RoofEvidence({property:p,model}:{property:Property;model:ReturnType<typeof useReportRoof>}) {
  const [season,change]=useState<"summer"|"winter">("winter");
  const [min,setMin]=useState(4);
  // An illustrative extrusion supports a footprint only. Never report its
  // synthetic height, pitch or shade as measurements.
  const estimated=model.data?.profile==="estimated" ? model.data : undefined;
  const result=sunAssessment(estimated,{sun:true,season,trees:true,min});
  const light=result?.planes;
  const fact=(name:string)=>p.roof?.facts.find(f=>f.name===name)?.value;
  const measured=(name:string)=>{
    const value=fact(name);
    return typeof value==="number" ? value : undefined;
  };
  const attributes:[string,string][]=[];
  for (const [key,label] of [["Form","Roof form"],["Material","Roof material"],["Levels","Recorded levels"]]) {
    const value=fact(key);
    if (value!=null && value!=="") attributes.push([label,String(value)]);
  }
  return <Section id="roof" title="Roof, trees and sunlight">
    <div className="su-twins">
      <div className="su-block">
        <h3>Physical measurements</h3>
        <Facts rows={[
          ["Roof plan area",unit(model.data?.measurements.planM2??p.roof?.areaM2," m²")],
          ["Sloping roof area",unit(estimated?.measurements.surfaceM2??measured("Roof surface")," m²")],
          ["Roof peak height",unit(estimated?.measurements.peakM??p.roof?.heightM," m")],
          ["Eave height",unit(estimated?.eaveHeightM??measured("Eaves")," m")],
          ["Mean pitch",unit(estimated?.measurements.pitchDegrees??measured("Mean pitch"),"°")],
          ...attributes,
          ["Detected solar features",number(p.metrics?.solar)],
          ["Tree canopy",percent(p.metrics?.canopy)],["Detected crowns",number(p.metrics?.crowns)],
          ["Surveyed trees",number(p.metrics?.survey)],
        ]}/>
        {p.roof && <p className="su-meta">{p.roof.source} · {p.roof.notes}</p>}
      </div>
      <div className="su-block">
        <h3>Potential direct sun</h3>
        {model.pending ? <Loading text="Testing roof facets…"/> : model.error ? <Failure message={model.error} retry={model.retry}/> : result ? <>
          <div className="su-actions su-light">
            <label className="su-control"><span>Day</span><select value={season} onChange={e=>change(e.target.value==="winter"?"winter":"summer")}>
              <option value="winter">15 July</option><option value="summer">15 January</option></select></label>
            <label className="su-control"><span>Minimum</span><select value={min} onChange={e=>setMin(+e.target.value)}>
              {[1,2,3,4,5,6,7,8,9].map(n=><option value={n} key={n}>{n} h</option>)}</select></label>
          </div>
          <Facts rows={[["Area with at least "+min+" h of sun",unit(result.total," m²")],["Additional area without tree shade",unit(result.loss," m²")],
            ["Modelled roof facets",number(light?.length)]]}/>
          <p className="su-meta">Modelled on {season==="winter" ? "15 July" : "15 January"} from 8 am to 5 pm in Melbourne. Cloud, panel fit and electricity production are outside this estimate.</p>
          {model.data?.sharedRoof && <p className="su-note">This roof is shared by more than one address.</p>}
        </> : <p>{model.data?.sunlight?.unavailable || "No supported roof sunlight model for this address."}</p>}
      </div>
    </div>
  </Section>;
}

export function SiteEvidence({property:p,profile,design}:{property:Property;profile?:Profile;design?:Design}) {
  const s=profile?.suburb;
  return <Section id="services" title="Planning, hazards and services">
    <div className="su-twins">
      <div className={"su-block "+ui.shares}>
        <h3>Mapped controls</h3>
        {design?.planning.available && <Facts rows={design.planning.controls.map(c=>[c.code+" · "+c.name,percent(c.percent)])}/>}
        {!design?.planning.available && <p>{p.district?.zoneCodes.length ? p.district.zoneCodes.join(", ") : "No site zoning evidence available."}</p>}
        <Facts rows={[
          ["Lot in flood planning controls",percent(p.planning?.percent)],
          ["Locality in flood planning controls",percent(s?.floodPercent)],["Locality mapped as bushfire prone",percent(s?.bushfirePercent)],
        ]}/>
        <p className="su-meta">{p.planning?.note??"Lot-level hazard evidence is incomplete."} Locality shares cannot establish individual property exposure.</p>
      </div>
      <div className="su-block">
        <h3>Services and drainage</h3>
        {!!p.serviceAreas?.areas.length && <Facts rows={p.serviceAreas.areas.map(area=>[area.role,area.name])}/>}
        {!p.serviceAreas?.areas.length && <p>No provider areas verified at this address.</p>}
        {p.stormwater && <p>{number(p.stormwater.pipes)} nearby pipe records · {number(p.stormwater.pits)} pits.</p>}
        {design && <p className="su-meta">{design.utilities.available ? number(design.utilities.records.length)+" local utility records in the search area." :
          "Detailed utility records are unavailable."}</p>}
        {design?.rain.existing && <p className="su-meta">A {unit(design.rain.rainMm," mm")} rain scenario produces {unit(design.rain.existing.runoffL," L")} of estimated runoff with {unit(design.rain.lossMm," mm")} ground loss and {unit(design.rain.storageL," L")} storage.</p>}
        <p className="su-meta">Provider boundaries and nearby assets cannot confirm a connection, easement, depth or capacity.</p>
      </div>
    </div>
  </Section>;
}
