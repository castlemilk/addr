"use client";

import { useState,type ReactNode } from "react";
import Link from "next/link";
import { ArrowRight,CloudRain,House,Images,Mountain,ScanSearch,Scale,Sun,TreePine,type LucideIcon } from "lucide-react";
import { downhill,profileDrop } from "@/lib/elevation";
import { historyLink } from "@/lib/history/links";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import closeups from "@/lib/scan/closeups.json";
import { isFold,roofs } from "@/lib/scan/roofs";
import { number,unit } from "@/lib/suburbs/format";
import { Columns } from "../views/Charts";
import RoofLines from "../views/RoofLines";
import type { SampleSlope } from "./StudioShowcase";
import styles from "./front.module.css";

const part=(id:string)=>"/reports/"+SAMPLE_ADDRESS.uuid+"#"+id;
const {faces,folds}=roofs["27"];
const sloped=faces.reduce((sum,f)=>sum+f.area,0),plan=faces.reduce((sum,f)=>sum+f.area*Math.cos(f.pitch*Math.PI/180),0);
const north=(i:number)=>faces[i].faces<70 || faces[i].faces>290;
const leaning=faces.reduce((sum,f,i)=>sum+(north(i) ? f.area : 0),0);

function Rain() {
  const [at,choose]=useState(1);
  return <Columns label="Millimetres of rain" at={at} choose={choose} ends={["A shower","A storm"]}
    values={[5,10,20,30,40,50].map(mm=>({name:"on the roof from "+mm+" mm of rain",value:mm,text:number(plan*mm)+" litres"}))}/>;
}
function Trees() {
  const [at,choose]=useState(()=>closeups.findIndex(c=>c.number==="27"));
  return <Columns label="Homes on Cambridge Road" at={at} choose={choose} ends={["Number "+closeups[0].number,"Number "+closeups[closeups.length-1].number]}
    values={closeups.map(c=>({name:"in a photo around number "+c.number,value:c.trees,text:c.trees+" trees"}))}/>;
}
function Line({street}:{street:NonNullable<SampleSlope["street"]>}) {
  const {samples,length}=street,low=Math.min(...samples),high=Math.max(...samples),last=samples.length-1;
  const path="M"+samples.map((z,i)=>(i/last*720).toFixed(1)+" "+(high>low ? 40+(high-z)/(high-low)*130 : 100).toFixed(1)).join("L");
  return <figure className={styles.line}><svg viewBox="0 0 720 240" preserveAspectRatio="none" role="img" aria-label={"The ground over "+number(length,1)+" metres from the street"}>
    <path d={path+"L720 240L0 240Z"} fill="#8fc79f"/><path d={path} fill="none" stroke="var(--addr-ink)" strokeWidth="4" vectorEffect="non-scaling-stroke"/></svg>
    <figcaption><span>The street</span><span>{unit(length," m")} in</span></figcaption></figure>;
}

type Question={id:string;icon:LucideIcon;ask:string;answer:string;text:string;href:string;from:string;show?:ReactNode};
// A figure here is one the repo records for this home. The rest say what the report will answer.
function questions(slope?:SampleSlope):Question[] {
  const drop=slope?.street ? profileDrop(slope.street) : undefined;
  return [
    {id:"sun",icon:Sun,ask:"Does the roof get enough sun?",answer:Math.round(leaning/sloped*100)+"% of it leans north",href:part("roof"),from:"addr’s roof model",
      text:number(leaning)+" of "+number(sloped)+" m² looks toward the midday sun. The report counts the hours on every face, in winter and summer.",
      show:<RoofLines label="The roof of 27 Cambridge Road, with the faces that lean north lit" faces={faces.map(f=>f.ring)} folds={folds.filter(isFold)} lit={north}/>},
    {id:"rain",icon:CloudRain,ask:"How much rain lands on it?",answer:"10 mm fills "+number(plan*10/200)+" bathtubs",href:part("rain"),from:"Roof outline times rain. A bathtub is 200 litres here",
      text:"Pick a bar to change the rain. The report shares it out between the faces, and replays real storms.",show:<Rain/>},
    {id:"slope",icon:Mountain,ask:"How steep is the block?",href:part("ground"),from:slope ? "Vicmap contours from the 1970s and 80s" : "Vicmap contours, in the report",
      answer:slope ? unit(slope.grade,"%")+", down to the "+downhill(slope.bearing) : "The ground as one line across the lot",
      text:slope && drop!=null ? "It "+(drop>0 ? "falls" : "rises")+" "+unit(Math.abs(drop)," m")+" from the street. Heights are stretched so the fall shows." : "Slide along it to read the height at any point.",
      show:slope?.street && <Line street={slope.street}/>},
    {id:"trees",icon:TreePine,ask:"How much shade is there?",answer:closeups.find(c=>c.number==="27")!.trees+" trees in a photo 67 m across",href:part("trees"),from:"addr’s close-up scans, mostly unchecked",
      text:"Each bar is one home on the road. Photos take in the neighbours, so one tree can show up twice.",show:<Trees/>},
    {id:"rules",icon:Scale,ask:"What rules apply here?",answer:"Zones, planning controls and who runs the services",href:part("services"),from:"State planning maps",
      text:"The report lists every control that touches the lot and how much of it each one covers. It says where a permit may be needed, never what will be allowed."},
    {id:"price",icon:House,ask:"What’s it worth?",answer:"A range, when there are sales to stand on",href:part("value"),from:"Sales that addr is allowed to use",
      text:"When there aren’t any nearby, addr says so and doesn’t guess. The suburb’s middle price is shown beside it."},
    {id:"street",icon:ScanSearch,ask:"Is it bigger than its neighbours?",answer:"See it beside every lot on the street",href:"/reports/"+SAMPLE_ADDRESS.uuid+"/street",from:"The installed address list",
      text:"Walk along Cambridge Road by land, slope, trees and frontage, and see what’s ordinary about this home and what isn’t."},
    {id:"changed",icon:Images,ask:"What has changed?",answer:"Two dated photos of the same lot",href:historyLink(SAMPLE_ADDRESS),from:"Dated aerial photos",
      text:"Slide one over the other to find a new roof, a lost tree or a pool that wasn’t there."},
  ];
}

export default function Questions({slope}:{slope?:SampleSlope}) {
  const list=questions(slope),[id,choose]=useState("sun");
  return <section id="questions" className={styles.questions} aria-labelledby="questions-title">
    <h2 id="questions-title">Ask one address anything</h2>
    <p>This is 27 Cambridge Road, a real house in Mooroolbark. Search for your own to get the same answers, wherever addr has the records.</p>
    <div className={styles.ask}>
      <ul>{list.map(({id:key,icon:Icon,ask})=><li key={key}><button type="button" aria-pressed={key===id} aria-controls={"answer-"+key} onClick={()=>choose(key)}><Icon size={21} aria-hidden/>{ask}</button></li>)}</ul>
      <div aria-live="polite">{list.map(({id:key,icon:Icon,answer,text,show,from,href})=>
        <div key={key} id={"answer-"+key} className={styles.answer} hidden={key!==id}>
          <div><h3>{answer}</h3><p>{text}</p></div>
          {show ? <div className={styles.drawing}>{show}</div> : <Icon className={styles.mark} aria-hidden/>}
          <div className={styles.from}><small>{from}</small><Link href={href} prefetch={false}>See the working <ArrowRight size={17} aria-hidden/></Link></div>
        </div>)}</div>
    </div>
  </section>;
}
