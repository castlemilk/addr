"use client";

import type { PlainMessage } from "@bufbuild/protobuf";
import { useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import type { GetPropertyResponse,Roof } from "@/gen/property/v1/evidence_pb";
import type { Fact } from "@/lib/explorer/types";
import type { Json } from "@/lib/sites/types";
import type { Design } from "@/lib/design/types";
import { ramp,studyLink,type RoofModel,sunAssessment } from "@/lib/sites/roof";
import { useEvidence } from "@/lib/sites/client";
import { downhill } from "@/lib/elevation";
import { addressParts } from "@/lib/explorer/display";
import { count,date,money,number,percent,period,streetLabel,unit } from "@/lib/suburbs/format";
import type { Profile,Properties,Valuation } from "@/lib/suburbs/types";
import { Facts,Failure,Loading,Section } from "./Common";
import { Bars,Figure } from "./Figures";
import { HouseMedians } from "./Market";
import RoofDrawing from "./RoofDrawing";
import RoofShape from "./RoofShape";
import shared from "./figures.module.css";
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
    <div className={shared.pair}>
      <div>
        <h3 className={ui.answer}>{value.available ? money(value.lowAud)+" – "+money(value.highAud) : "Valuation unavailable"}</h3>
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
      <div><h3>{s.name} house medians</h3>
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
  return <Section title="Property comparisons" id="benchmarks" tone="tint" action={p.address &&
    <Link className="su-text su-screen" href={"/reports/"+p.address.uuid+"/street"} prefetch={false}>Beside its street <ArrowRight size={16} aria-hidden/></Link>}>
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

/** Night blue for a face in shade all day, sun yellow for one lit from 8 am to 5 pm. */
const sunStops=["#2b2868","#575196","#9a7fae","#e0a184","#ffd21f"];
const rainStops=["#d9efff","#1f6fb2"];
const sorts={hours:"Most sun",area:"Largest",pitch:"Steepest"};

export function RoofEvidence({property:p,model,href,span=[]}:{
  property:Property;model:ReturnType<typeof useReportRoof>;href?:string;span?:[string,string][];
}) {
  const [season,change]=useState<"summer"|"winter">("winter");
  const [min,setMin]=useState(4);
  const [face,pick]=useState(0);
  const [sort,sortBy]=useState<keyof typeof sorts>("hours");
  // An illustrative extrusion supports a footprint only. Never report its
  // synthetic height, pitch or shade as measurements.
  const estimated=model.data?.profile==="estimated" ? model.data : undefined;
  const study={sun:true,season,trees:true,min};
  const result=sunAssessment(estimated,study);
  const light=result?.planes;
  const chosen=light?.[face]??light?.[0];
  const faces=light?.slice().sort((a,b)=>sort==="hours" ? b.hours-a.hours : sort==="area" ? b.facet.surfaceM2-a.facet.surfaceM2 : b.facet.pitchDegrees-a.facet.pitchDegrees);
  const facing=(bearing?:number|null)=>downhill(bearing??null)??"Flat";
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
  return <Section id="roof" title="Roof and sunlight" action={result && href && <Link className="su-text su-screen" prefetch={false} href={href+studyLink(study)}>Open on the map</Link>}>
    {model.pending ? <Loading text="Testing roof facets…"/> : model.error ? <Failure message={model.error} retry={model.retry}/> :
      result && estimated && chosen ? <>
        <div className={shared.pair+" "+ui.plan}>
          <figure className="su-screen">
            <RoofDrawing model={estimated} active={chosen.index} pick={pick} paint={i=>ramp(sunStops,light![i].hours/9)}
              label={"Roof from above, north up. "+light!.map(row=>"Face "+(row.index+1)+", "+unit(row.hours," hours")).join(". ")}/>
            <figcaption className={ui.scale}><span>No direct sun</span><i style={{background:"linear-gradient(90deg,"+sunStops.join()+")"}} aria-hidden/><span>9 hours</span></figcaption>
          </figure>
          <div><h3 className={ui.answer}>{unit(result.total," m²")} gets {min} {min===1 ? "hour" : "hours"} of sun or more on {season==="winter" ? "15 July" : "15 January"}</h3>
            <div className="su-actions su-light">
              <label className="su-control"><span>Day</span><select value={season} onChange={e=>change(e.target.value==="winter"?"winter":"summer")}>
                <option value="winter">15 July</option><option value="summer">15 January</option></select></label>
              <label className="su-control"><span>Minimum</span><select value={min} onChange={e=>setMin(+e.target.value)}>
                {[1,2,3,4,5,6,7,8,9].map(n=><option value={n} key={n}>{n} h</option>)}</select></label>
              <label className="su-control"><span>Face</span><select value={chosen.index} onChange={e=>pick(+e.target.value)}>
                {light!.map(row=><option value={row.index} key={row.index}>{row.index+1}</option>)}</select></label>
            </div>
            <p className={ui.face+" su-screen"} aria-live="polite"><strong>Face {chosen.index+1}</strong> {unit(chosen.hours," h")} of sun, {unit(chosen.facet.surfaceM2," m²")}, {unit(chosen.facet.pitchDegrees,"°")} pitch, {
              chosen.facet.bearing==null ? "flat" : "facing "+facing(chosen.facet.bearing)}</p>
            <Facts rows={[["Area with at least "+min+" h of sun",unit(result.total," m²")],["Additional area without tree shade",unit(result.loss," m²")],
              ["Modelled roof facets",number(light?.length)]]}/>
            <p className="su-meta">Modelled on {season==="winter" ? "15 July" : "15 January"} from 8 am to 5 pm in Melbourne. Cloud, panel fit and electricity production are outside this estimate.</p>
            {model.data?.sharedRoof && <p className="su-note">This roof is shared by more than one address.</p>}
          </div>
        </div>
        <div className={ui.faces}><div className="su-section-title"><h3>Face by face</h3>
          <label className="su-control su-screen"><span>Order</span><select value={sort} onChange={e=>sortBy(e.target.value as keyof typeof sorts)}>
            {Object.entries(sorts).map(([key,name])=><option key={key} value={key}>{name}</option>)}</select></label></div>
          <div className="su-table-wrap"><table><thead><tr>{["Face","Direct sun","Size","Pitch","Faces"].map(k=><th scope="col" key={k}>{k}</th>)}</tr></thead>
            <tbody>{faces!.map(row=><tr key={row.index} data-on={row===chosen}><th scope="row">{row.index+1}</th>
              <td><i className="su-screen" style={{width:Math.max(1,row.hours/9*48)+"%"}} aria-hidden/>{unit(row.hours," h")}</td><td>{unit(row.facet.surfaceM2," m²")}</td>
              <td>{unit(row.facet.pitchDegrees,"°")}</td><td>{facing(row.facet.bearing)}</td></tr>)}</tbody></table></div></div>
        <RoofShape model={estimated} name={addressParts(p.address?.name ?? "").street || "this address"}/>
      </> : <p className="su-note">{model.data?.sunlight?.unavailable || "No supported roof sunlight model for this address."}</p>}
    <div className={shared.pair}>
      <div><h3>Size and shape</h3><Facts rows={[
        ["Roof plan area",unit(model.data?.measurements.planM2??p.roof?.areaM2," m²")],
        ["Sloping roof area",unit(estimated?.measurements.surfaceM2??measured("Roof surface")," m²")],
        ...span,...attributes,
      ]}/></div>
      <div><h3>Height and pitch</h3><Facts rows={[
        ["Roof peak height",unit(estimated?.measurements.peakM??p.roof?.heightM," m")],
        ["Eave height",unit(estimated?.eaveHeightM??measured("Eaves")," m")],
        ["Mean pitch",unit(estimated?.measurements.pitchDegrees??measured("Mean pitch"),"°")],
        ["Solar marks in photos",p.metrics?.solar==null ? "—" : number(p.metrics.solar)+", mostly unchecked"],
      ]}/></div>
    </div>
    {p.roof && <p className="su-meta">{p.roof.source} · {p.roof.notes}</p>}
  </Section>;
}

export function RainEvidence({model,design,storms}:{model:ReturnType<typeof useReportRoof>;design?:Design;storms?:string}) {
  const [mm,setMm]=useState(10);
  const [face,pick]=useState(0);
  const roof=model.data;
  const {data,pending}=model;
  const facets=roof?.catchment?.facets??[];
  const area=roof?.measurements.planM2;
  const litres=(planM2:number)=>number(planM2*mm)+" L";
  // Only an estimated roof has real faces. An outline still catches the rain that falls on it.
  const faces=data?.profile==="estimated" && facets.length>0;
  const chosen=facets[face]??facets[0];
  const most=Math.max(...facets.map(f=>f.planM2),1);
  return <Section id="rain" tone="tint" title="Rain on the roof" action={storms && <Link className="su-text su-screen" prefetch={false} href={storms}>Replay a recorded storm</Link>}>
    {area==null ? <p className="su-note">{pending ? "Measuring the roof…" : "No roof model at this address, so there’s no rain figure for it."}</p> :
      <div className={shared.pair+" "+ui.plan} data-single={!faces}>
        <div><h3 className={ui.answer}>{litres(area)} from {mm} mm of rain</h3>
          <label className={ui.slide+" su-screen"}><span>Rain</span><input type="range" className="su-years" min={0} max={100} step={1} value={mm}
            aria-valuetext={mm+" millimetres, "+litres(area)} onChange={e=>setMm(Number(e.target.value))}/><strong>{mm} mm</strong></label>
          {faces && chosen && <p className={ui.face+" su-screen"} aria-live="polite"><strong>Face {facets.indexOf(chosen)+1}</strong> catches {litres(chosen.planM2)}</p>}
          <Facts rows={[["Roof seen from above",unit(area," m²")],["Rain on it",number(mm)+" mm"],["Lands on the roof",litres(area)]]}/>
          <p className="su-meta">Before splash, gutters and tanks. Where the downpipes drain isn’t known.</p>
          {roof?.sharedRoof && <p className="su-note">This is the whole roof, which more than one address shares.</p>}
          {design?.rain.existing && <p className="su-meta">Over the whole site, {unit(design.rain.rainMm," mm")} of rain produces {unit(design.rain.existing.runoffL," L")} of estimated runoff with {unit(design.rain.lossMm," mm")} ground loss and {unit(design.rain.storageL," L")} storage.</p>}
        </div>
        {faces && data && <figure className="su-screen"><RoofDrawing model={data} active={facets.indexOf(chosen)} pick={pick} paint={i=>ramp(rainStops,facets[i].planM2/most)}
          label={"Roof from above, north up. "+facets.map((f,i)=>"Face "+(i+1)+", "+litres(f.planM2)).join(". ")}/>
          <figcaption className={ui.scale}><span>Catches less</span><i style={{background:"linear-gradient(90deg,"+rainStops.join()+")"}} aria-hidden/><span>Catches more</span></figcaption></figure>}
      </div>}
  </Section>;
}

export function GreenEvidence({property:p}:{property:Property}) {
  const {metrics:m,canopy:c}=p;
  return <Section id="trees" title="Trees and street edge">
    <div className={shared.figures}>
      <Figure value={percent(m?.canopy)} label="Tree canopy" note="Of the lot, from an aerial tree scan"/>
      <Figure value={c ? number(c.crowns) : "—"} label={c?.crowns===1 ? "crown reaches over the lot" : "crowns reach over the lot"} note={c ? number(c.centres)+" of them "+(c.centres===1 ? "has its centre" : "have their centres")+" inside" : "No complete tree scan here"}/>
      <Figure value={unit(m?.width," m")} label="Nature strip width" note="From the lot to the visible road edge, estimated"/>
    </div>
    <div className={shared.pair}>
      <div><h3>Trees</h3><Facts rows={[
        ["Detected crowns",number(m?.crowns)],["Surveyed trees",number(m?.survey)],["Street tree points",number(m?.streetTrees)],
      ]}/><p className="su-meta">A crown over the lot can belong to a tree next door. Kinds of tree, trunks and health aren’t recorded.
        {c && c.fullScans>1 && c.minCrowns!=null && c.maxCrowns!=null && " Counts range from "+number(c.minCrowns)+" to "+number(c.maxCrowns)+" across "+count(c.fullScans,"complete photo")+"."}</p></div>
      <div>{p.frontages.length ? p.frontages.map(f=><div key={f.roadId+f.name} className={ui.street}><h3>{streetLabel(f.name)}</h3>
        <Facts rows={[["Length along the street",unit(f.lengthM," m")],
          ...(f.strip ? [["Nature strip width",unit(f.strip.widthM," m")],["Nature strip area",unit(f.strip.areaM2," m²")],["Visible green",unit(f.strip.visibleGreenM2," m²")],
            ["Possible path",unit(f.strip.pathM2," m²")],["Possible crossings",unit(f.strip.crossingM2," m²")]] as [string,string][] : [["Nature strip","No reliable width"]] as [string,string][])]}/></div>) :
        <><h3>Street edge</h3><p className="su-note">No measured street edge at this address.</p></>}
        <p className="su-meta">Measured from an aerial photo and the road reserve. Kerbs, driveways and street furniture aren’t confirmed.</p></div>
    </div>
  </Section>;
}

export function SiteEvidence({property:p,profile,design}:{property:Property;profile?:Profile;design?:Design}) {
  const s=profile?.suburb;
  return <Section id="services" tone="tint" title="Planning, hazards and services">
    <div className={shared.pair}>
      <div>
        <h3>Mapped controls on the lot</h3>
        {design?.planning.available && <Bars values={design.planning.controls.map(c=>[c.code+" · "+c.name,c.percent])}/>}
        {!design?.planning.available && <p>{p.district?.zoneCodes.length ? p.district.zoneCodes.join(", ") : "No site zoning evidence available."}</p>}
        <h3 className={ui.next}>Flood and bushfire planning maps</h3>
        <Bars values={[
          ["Lot in flood planning controls",p.planning?.percent],
          ["Locality in flood planning controls",s?.floodPercent],["Locality mapped as bushfire prone",s?.bushfirePercent],
        ]}/>
        <p className="su-meta">{p.planning?.note??"Lot-level hazard evidence is incomplete."} Locality shares cannot establish individual property exposure.</p>
      </div>
      <div>
        <h3>Services and drainage</h3>
        {!!p.serviceAreas?.areas.length && <Facts rows={p.serviceAreas.areas.map(area=>[area.role,area.name+(area.relation==="nearby" ? " (nearby, not at this address)" : area.relation==="boundary" ? " (on the edge of its area)" : "")])}/>}
        {!p.serviceAreas?.areas.length && <p>No provider areas verified at this address.</p>}
        {p.stormwater && <p>{count(p.stormwater.pipes,"nearby pipe record")} · {count(p.stormwater.pits,"pit")}.</p>}
        {design && <p className="su-meta">{design.utilities.available ? number(design.utilities.records.length)+" local utility records in the search area." :
          "Detailed utility records are unavailable."}</p>}
        <p className="su-meta">Provider boundaries and nearby assets cannot confirm a connection, easement, depth or capacity.</p>
        <p className="su-note">Before you dig, ask Before You Dig Australia and check the title for easements.</p>
      </div>
    </div>
  </Section>;
}
