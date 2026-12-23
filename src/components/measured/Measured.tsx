"use client";

import { useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { changeQuery } from "@/lib/explorer/display";
import { downhill } from "@/lib/elevation";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { ladder } from "@/lib/scan/ladder";
import { along,edgeOf,fix,isFold,outline,ring24,roofs,seenLines } from "@/lib/scan/roofs";
import { number,unit } from "@/lib/suburbs/format";
import { Facts,Shell } from "../suburbs/Common";
import { Counts } from "../views/Charts";
import Pick from "../views/Pick";
import RoofLines from "../views/RoofLines";
import Rungs,{type Rung} from "../views/Rungs";
import Track from "../views/Track";
import views from "../views/views.module.css";
import { StepPicture,square,steps,type Home,type StepId } from "./steps";
import ui from "./measured.module.css";

const report=(part:string)=>"/reports/"+SAMPLE_ADDRESS.uuid+"#"+part;
const rungs:Rung[]=[...ladder,["/measured","Its roof",roofs["27"].faces.length+" faces"]];
const found:Record<Home,[string,number][]>={
  "27":[["Trees",18],["Buildings",12],["Roads",7],["Driveways",7],["Paths",5],["Low plants",5],["Solar marks",3],["Cars",1],["Pools",1],["Water",1]],
  "24":[["Low plants",22],["Trees",19],["Buildings",14],["Roads",12],["Driveways",9],["Solar marks",8],["Paths",2],["Cars",2],["Pools",1],["Water",1]],
};

function Stage({id,home}:{id:StepId;home:Home}) {
  const [shape,setShape]=useState<"rough"|"tidy"|"both">("both");
  const roof=roofs[home],faces=roof.faces.map(f=>f.ring),folds=roof.folds.filter(isFold);
  if (id==="photo") return <RoofLines ring={square(home==="27" ? 33.5 : 32.5)} faces={faces} label={"A photo "+(home==="27" ? 67 : 65)+" metres across, with the roof in place"}/>;
  if (id==="found") return <Counts rows={found[home]}/>;
  if (id==="outline") return home==="27" ? <><h3>Overlap with two outlines saved earlier</h3>
      <Counts max={1} rows={[["First, before",.592,"59%"],["First, after",.85,"85%"],["Second, before",.597,"60%"],["Second, after",.963,"96%"]]}/><p className={views.note}>100% is the same shape.</p></> :
    <><Pick label="Outline" value={shape} choose={setShape} options={[["rough","As found"],["tidy","Tidied"],["both","Both"]]}/>
      <RoofLines label="Another Mooroolbark roof, before and after tidying" faces={shape==="rough" ? [] : [outline.tidy]} rough={shape==="tidy" ? undefined : outline.raw}/>
      <p className={views.note}>A different Mooroolbark roof, because the raw outline of number 24 isn’t saved. {outline.raw.length} corners became {outline.tidy.length}.</p></>;
  if (id==="lines") return home==="27" ? <p className="su-note">The lines seen in this photo weren’t saved. Number 24 has its own.</p> :
    <RoofLines label="Lines seen in the photo of 24 Cambridge Road" ring={ring24} seen={seenLines}/>;
  if (id==="faces") return <RoofLines label="Roof faces and the folds between them" faces={faces} folds={folds}/>;
  if (id==="checks") return home==="27" ? <Facts rows={[["Gutter height","2.7 m, estimated"],["Peak","4.8 m, estimated"],["Shape and material","Gabled, terracotta. Recorded by a reviewer"]]}/> :
    <><RoofLines label="Folds with a line in the photo are strong. The rest are faint" faces={faces} lit={()=>false} folds={folds} faint={i=>folds[i].seen==null} seen={seenLines}/>
      <p className={views.note}>Green is a line in the photo. A faint fold has none beside it.</p></>;
  if (id==="address") return <><h3>All 10,339 roofs in the scan</h3><Counts rows={[["Sit on one property",8162],["Shared by several",187],["Could be more than one",1985],["Match nothing",5]]}/>
    <p className={views.note}>Counted in the September 2026 scan. Later work has settled some of them.</p></>;
  return home==="27" ? <Counts rows={[["Waiting",56],["Agreed",2],["Needs a fix",2],["Turned down",0]]}/> :
    <RoofLines label="The valley at 24 Cambridge Road, before and after a person’s correction" faces={faces} lit={()=>false} folds={folds} faint={()=>true}
      marks={[{kind:"before",a:fix.before[0],b:fix.before[1]},{kind:"person",a:fix.person[0],b:fix.person[1]}]}/>;
}

/** Each figure in the report, and the part of the shape it was read from. */
function Figures() {
  const {faces,folds}=roofs["27"],[at,choose]=useState(1);
  const plan=faces.reduce((sum,f)=>sum+f.area*Math.cos(f.pitch*Math.PI/180),0);
  const north=(i:number)=>faces[i].faces<70 || faces[i].faces>290;
  const top=Math.max(...folds.flatMap(f=>[f.a[2],f.b[2]]));
  const rows=[
    {name:"Roof from above",value:unit(plan," m²"),text:"The outline alone.",part:"roof",ring:true},
    {name:"Roof surface",value:unit(faces.reduce((sum,f)=>sum+f.area,0)," m²"),text:"Every face, measured along the slope.",part:"roof",lit:()=>true},
    {name:"Leaning north",value:unit(faces.reduce((sum,f,i)=>sum+(north(i) ? f.area : 0),0)," m²",0),text:"Faces that look between north-west and north-east.",part:"roof",lit:north},
    {name:"Ridges",value:unit(along(folds,"ridge")," m"),text:"The level lines along the top.",part:"roof",kind:"ridge"},
    {name:"Valleys",value:unit(along(folds,"valley")," m"),text:"Where two slopes meet and leaves collect.",part:"roof",kind:"valley"},
    {name:"Gutter edges",value:unit(along(folds,"eave")," m"),text:"Every level edge at the bottom of a slope.",part:"roof",kind:"eave"},
    {name:"10 mm of rain",value:number(plan*10)+" L",text:"Lands on the outline, not along the slope.",part:"rain",ring:true},
    {name:"Peak",value:unit(top," m"),text:"The highest ridge above the ground, estimated.",part:"roof",kind:"peak"},
  ];
  const row=rows[at];
  return <section className={views.band} data-tint aria-labelledby="figures-title">
    <h2 id="figures-title">The shape behind each figure</h2>
    <p>Pick a figure to see what it was read from.</p>
    <div className={views.even+" "+ui.gap}>
      <ul className={ui.figures}>{rows.map((r,i)=><li key={r.name}><button type="button" aria-pressed={i===at} onClick={()=>choose(i)}><span>{r.name}</span><strong>{r.value}</strong></button></li>)}</ul>
      <div><RoofLines label={row.name+" at 27 Cambridge Road"} faces={faces.map(f=>f.ring)} lit={i=>row.lit?.(i) ?? false} ring={row.ring ? edgeOf(roofs["27"]) : undefined}
          folds={folds.filter(f=>row.lit ? isFold(f) : row.kind==="peak" ? f.kind==="ridge" && Math.max(f.a[2],f.b[2])>top-.05 : f.kind===row.kind)}/>
        <p aria-live="polite"><strong>{row.name}, {row.value}.</strong> {row.text}</p>
        <Link className="su-text" href={report(row.part)} prefetch={false}>See it in the report</Link></div>
    </div>
  </section>;
}

function Faces({home}:{home:Home}) {
  const {faces,folds}=roofs[home],[at,choose]=useState(0);
  return <section className={views.band} aria-labelledby="faces-title">
    <h2 id="faces-title">The {faces.length} faces of number {home}</h2><p>Pick a face on the plan or in the table.</p>
    <div className={views.even+" "+ui.gap}>
      <RoofLines label={"Roof faces of "+home+" Cambridge Road"} faces={faces.map(f=>f.ring)} folds={folds.filter(isFold)} face={at} pickFace={choose}/>
      <div className="su-table-wrap"><table><thead><tr>{["Face","Size","Pitch","Looks"].map(k=><th scope="col" key={k}>{k}</th>)}</tr></thead>
        <tbody>{faces.map((f,i)=><tr key={i} className={ui.face} data-on={i===at} onClick={()=>choose(i)}>
          <th scope="row"><button type="button" aria-pressed={i===at}>{i+1}</button></th><td>{unit(f.area," m²")}</td><td>{unit(f.pitch,"°")}</td><td>{downhill(f.faces)}</td></tr>)}</tbody></table></div>
    </div>
  </section>;
}

const states=[["Measuring","The photo is saved and the model is still looking. You can leave the page."],
  ["Photo missing","Part of the picture wouldn’t load, so addr stopped rather than guess."],
  ["Cut off","The roof runs off the edge of the photo. Another photo may show the rest."],
  ["Needs a person","Lines disagree, or a tree hides the edge. A reviewer decides."],
  ["Checked","A person agreed with this outline in this photo. Heights stay estimates."]];

export default function Measured() {
  const home:Home=useSearchParams().get("home")==="24" ? "24" : "27";
  const [at,choose]=useState(4);
  const list=steps[home],step=list[at];
  return <Shell active="Property"><main className="su-width">
    <header className={views.title}>
      <h1>How addr measured {home} Cambridge Road</h1>
      <p>Every figure on a home’s page starts as shapes in a photo. Move along the line to watch one roof get measured, and see where addr is guessing.</p>
    </header>
    <Rungs steps={rungs} at={rungs.length-1}/>
    <section className={views.band} aria-label="Eight steps">
      <Pick label="Home" value={home} choose={next=>changeQuery({home:next==="24" ? "24" : null})} options={[["27","27 Cambridge Road"],["24","24 Cambridge Road"]]}/>
      <div className={ui.track}><Track key={home} label="Step" at={at} choose={choose} play={2200}
        stops={list.map(s=>({label:s.label,name:s.title,say:s.text,picture:<i><StepPicture id={s.id} home={home}/></i>}))}>Step {at+1} of {list.length}</Track></div>
      <div className={views.even}>
        <div aria-live="polite"><h2>{step.title}</h2><p className={views.lead}>{step.text}</p><p className={views.source}>{step.source}</p></div>
        <div className={ui.stage}><Stage key={home+step.id} id={step.id} home={home}/></div>
      </div>
    </section>
    {home==="27" && <Figures/>}
    <Faces key={home} home={home}/>
    <section className={views.band} data-tint aria-labelledby="states-title">
      <h2 id="states-title">When it doesn’t go smoothly</h2><p>Each state says what happened and what comes next.</p>
      <dl className={ui.states}>{states.map(([name,text])=><div key={name}><dt>{name}</dt><dd>{text}</dd></div>)}</dl>
    </section>
    <p className={views.source}>Scan inventory and saved reviews from September to November 2026. Property boundaries: Vicmap © State of Victoria (DTP), CC BY 4.0.</p>
  </main></Shell>;
}
