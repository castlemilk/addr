"use client";

import { useMemo,useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { standing,sunShare,view } from "@/lib/landing-block";
import { examples,scenarioLink } from "@/lib/scenarios/types";
import { clock,lightAt,sunOn } from "@/lib/sun";
import HourSky from "../views/HourSky";
import Pick from "../views/Pick";
import Track from "../views/Track";
import styles from "./sun.module.css";

const block=examples.find(e=>e.scenario==="heat")!,place={lat:-37.7896,lon:145.3128};
const seasons={summer:{day:15,ahead:11,date:"15 January"},winter:{day:196,ahead:10,date:"15 July"}};
type Season=keyof typeof seasons;
const [FROM,TO]=[5,21];
const hours=Array.from({length:TO-FROM+1},(_,i)=>FROM+i);
const sunAt=(season:Season,hour:number)=>{const {day,ahead}=seasons[season];return sunOn(place,ahead,day,hour);};

/** A real block and its neighbours standing under the sun of one hour, with the shade each roof and tree throws. */
export default function SunHours({href}:{href:string}) {
  const [season,setSeason]=useState<Season>("summer");
  const [at,choose]=useState(15-FROM);
  const hour=hours[at],sun=sunAt(season,hour),light=lightAt(sun.altitude,hour<12),up=sun.altitude>1.5;
  const model=useMemo(()=>standing(sunAt(season,hour),light),[season,hour,light]);
  const share=useMemo(()=>sunShare(sunAt(season,hour)),[season,hour]);
  return <section id="sun" className={styles.sun} data-light={light} aria-labelledby="sun-title">
    <div className={styles.width}>
      <div className={styles.top}>
        <div className={styles.words}>
          <h2 id="sun-title">Move the sun and see who gets it</h2>
          <p aria-live="polite">{up ? <>At {clock(hour)} on {seasons[season].date}, the sun reaches <strong>{share}% of the open ground</strong> at {block.label}.</> :
            <>At {clock(hour)} on {seasons[season].date}, the sun is down.</>} The mapped roofs and trees around it stand up as a model.</p>
          <Pick label="Time of year" value={season} choose={setSeason} options={[["summer","Summer"],["winter","Winter"]]}/>
          <Link className={styles.main} href={href} prefetch={false}>Follow the sun on the map <ArrowRight size={18} aria-hidden/></Link>
          <Link href={scenarioLink(block,"heat")} prefetch={false}>See the shade on this block <ArrowRight size={17} aria-hidden/></Link>
          <Link href={"/reports/"+SAMPLE_ADDRESS.uuid+"#roof"} prefetch={false}>Hours of sun on one roof, face by face <ArrowRight size={17} aria-hidden/></Link>
        </div>
        <svg viewBox={view} role="img" aria-label={"Standing model of "+block.label+" and the homes around it at "+clock(hour)}>
          {model.layers.map((layer,i)=><path key={i} d={layer.d} fill={layer.fill}/>)}
          <clipPath id="sun-ground"><path d={model.ground}/></clipPath>
          <path d={model.ground} fill={model.colours.ground}/><path d={model.lot} fill={model.colours.lot}/>
          <path d={model.shade} fill={model.colours.cast} clipPath="url(#sun-ground)"/>
          <path d={model.lot} fill="none" stroke="#fff" strokeWidth={.7} strokeLinejoin="round"/>
          {model.faces.map((face,i)=><path key={i} d={face.d} fill={face.fill}/>)}
        </svg>
      </div>
      <Track label="Hour of the day" at={at} choose={choose} play={720} every={3}
        stops={hours.map(h=>{const {altitude:high}=sunAt(season,h);return {label:clock(h),name:clock(h),
          say:high<0 ? "The sun is down" : "The sun is "+Math.round(high)+" degrees high",picture:<HourSky light={lightAt(high,h<12)} altitude={high}/>};})}>
        <small>The sun is worked out for Mooroolbark. Outlines are addr estimates from aerial photos, and their heights are assumed. Hills and clouds are left out. Lots: Vicmap © State of Victoria (DTP), CC BY 4.0.</small>
      </Track>
    </div>
  </section>;
}
