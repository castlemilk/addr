"use client";

import { useState } from "react";
import Link from "next/link";
import { downhill } from "@/lib/elevation";
import { number,percent,streetLabel,unit } from "@/lib/suburbs/format";
import { Facts,Section } from "./Common";
import { Figure } from "./Figures";
import shared from "./figures.module.css";
import type { Property } from "./ReportEvidence";
import ui from "./report.module.css";

type Elevation=NonNullable<Property["elevation"]>;

/** Height along one straight line over the lot. Heights are stretched, and the caption gives the real ones. */
function GroundLine({lines}:{lines:Elevation["profiles"]}) {
  const [chosen,choose]=useState(0);
  const [share,setShare]=useState(.5);
  const {samples,length,street}=lines[chosen];
  const low=Math.min(...samples),high=Math.max(...samples);
  const last=samples.length-1;
  const at=Math.round(share*last);
  const x=(i:number)=>i/last*720;
  const y=(z:number)=>high>low ? 34+(high-z)/(high-low)*106 : 87;
  const path="M"+samples.map((z,i)=>x(i).toFixed(1)+" "+y(z).toFixed(1)).join("L");
  const away=number(at/last*length,1)+" m along";
  const fall=samples[0]-samples[last];
  return <figure className={ui.ground}>
    <h3>{Math.abs(fall)<.05 ? "The two ends are level" : (fall>0 ? "Down " : "Up ")+unit(Math.abs(fall)," m")+" from one end to the other"}</h3>
    {lines.length>1 && <label className="su-control su-screen"><span>Line</span><select value={chosen} onChange={e=>choose(Number(e.target.value))}>
      {lines.map((line,i)=><option key={i} value={i}>{line.street ? "From "+streetLabel(line.street) : "Line "+(i+1)} · {unit(line.length," m")}</option>)}</select></label>}
    <svg viewBox="0 0 720 196" preserveAspectRatio="none" role="img" aria-label={"Ground from "+number(samples[0],1)+" to "+number(samples[last],1)+" metres above sea level over "+number(length,1)+" metres"}>
      <path d={path+"L720 196L0 196Z"} fill="#8fc79f"/>
      <path d={path} fill="none" stroke="#1c1a45" strokeWidth="3" vectorEffect="non-scaling-stroke"/>
      <path d={"M"+x(at)+" 0V196"} stroke="#1c1a45" strokeWidth="2" strokeDasharray="5 5" vectorEffect="non-scaling-stroke"/>
    </svg>
    <input type="range" className="su-years su-screen" min={0} max={last} step={1} value={at} aria-label="Move along the ground"
      aria-valuetext={away+", "+number(samples[at],1)+" metres above sea level"} onChange={e=>setShare(Number(e.target.value)/last)}/>
    <figcaption><strong>{unit(samples[at]," m")}</strong> above sea level, {away} the {unit(length," m")} line{street ? " from "+streetLabel(street) : ""}.
      Heights are stretched so the fall shows.</figcaption>
  </figure>;
}

function Marks({marks}:{marks:NonNullable<Property["surveyMarks"]>}) {
  if (!marks.marks.length) return null;
  return <div className={ui.marks}><h3>Survey marks nearby</h3>
    <div className="su-table-wrap"><table><thead><tr>{["Mark","Distance","Published height","addr’s ground there","Mark above the ground"].map(k=><th scope="col" key={k}>{k}</th>)}</tr></thead>
      <tbody>{marks.marks.slice(0,4).map(m=><tr key={m.ufi}><th scope="row">{m.name}</th><td>{unit(m.distanceM," m")}</td><td>{unit(m.heightAhdM," m AHD",2)}</td>
        <td>{unit(m.terrainAhdM," m AHD",2)}</td><td>{m.groundToMarkM==null ? "Not recorded" : unit(m.groundToMarkM," m",2)}</td></tr>)}</tbody></table></div>
    <p className="su-meta">{marks.note} {marks.credit}</p></div>;
}

export default function GroundEvidence({property:p,href}:{property:Property;href:string}) {
  const e=p.elevation;
  const way=downhill(e?.downhillBearing??null);
  const lines=e?.profiles.filter(line=>line.samples.length>1 && line.length>0)??[];
  return <Section id="ground" tone="tint" title="Ground" action={e && <Link className="su-text su-screen" prefetch={false} href={href}>Inspect slope</Link>}>
    <div className={shared.figures}>
      <Figure value={percent(e?.gradePercent)} label="Slope" note={way ? "Downhill to the "+way : e ? "No single downhill direction" : "No ground model at this address"}/>
      <Figure value={unit(p.metrics?.relief," m")} label="Ground relief" note="Between the lowest and highest ground on the lot"/>
      <Figure value={unit(e?.meanAhd," m")} label="Mean elevation" note="Above sea level, Australian Height Datum"/>
    </div>
    {e && <div className={shared.pair}>
      {lines.length ? <GroundLine lines={lines}/> : <p className="su-note">No ground line crosses this lot.</p>}
      <div><h3>What it rests on</h3>
        <Facts rows={[["Lowest ground",unit(e.lowAhd," m AHD")],["Highest ground",unit(e.highAhd," m AHD")]]}/>
        <p className="su-meta">{e.note} {e.credit}</p>
        <p className="su-note">Floor levels, retaining walls, steps and recent earthworks aren’t in this data. Get a survey before you build.</p></div>
    </div>}
    {p.surveyMarks && <Marks marks={p.surveyMarks}/>}
  </Section>;
}
