"use client";

import { useId,useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { drawModel } from "@/lib/landing-model";
import { clock,lightAt,sunOn } from "@/lib/sun";
import { number } from "@/lib/suburbs/format";
import HourSky from "../views/HourSky";
import Pick from "../views/Pick";
import Track from "../views/Track";
import example from "./cambridge.json";
import { roofs } from "@/lib/scan/roofs";
import styles from "./sun.module.css";

const place={lat:-37.7903,lon:145.3126};
const seasons={summer:{day:15,ahead:11,date:"15 January"},winter:{day:196,ahead:10,date:"15 July"}};
type Season=keyof typeof seasons;
const [FROM,TO]=[5,21];
const hours=Array.from({length:TO-FROM+1},(_,i)=>FROM+i);
const areas=roofs["27"].faces.map(f=>f.area),whole=areas.reduce((a,b)=>a+b,0);
const sunAt=(season:Season,hour:number)=>{const {day,ahead}=seasons[season];return sunOn(place,ahead,day,hour);};

/** The measured roof of 27 Cambridge Road under the real sun of one hour. */
export default function SunHours({href}:{href:string}) {
  const [season,setSeason]=useState<Season>("winter");
  const [at,choose]=useState(10-FROM);
  const key=useId(),hour=hours[at],{azimuth,altitude}=sunAt(season,hour),light=lightAt(altitude,hour<12),up=altitude>1;
  const model=drawModel(-24,34,{azimuth,height:Math.max(4,altitude)});
  const facing=up ? example.faces.reduce((sum,face,i)=>sum+(model.lit(face)>0 ? areas[i] : 0),0) : 0;
  const share=Math.round(facing/whole*100);
  return <section id="sun" className={styles.sun} data-light={light} aria-labelledby="sun-title">
    <div className={styles.width}>
      <div className={styles.top}>
        <div className={styles.words}>
          <h2 id="sun-title">Move the sun and see who gets it</h2>
          <p aria-live="polite">{up ? <>At {clock(hour)} on {seasons[season].date}, <strong>{share}% of this roof</strong> faces the sun, which stands {Math.round(altitude)}° high.</> :
            <>At {clock(hour)} on {seasons[season].date}, the sun is down.</>}</p>
          <Pick label="Time of year" value={season} choose={setSeason} options={[["summer","Summer"],["winter","Winter"]]}/>
          <Link href={"/reports/"+SAMPLE_ADDRESS.uuid+"#roof"} prefetch={false}>Hours of sun, face by face <ArrowRight size={17} aria-hidden/></Link>
          <Link href={href} prefetch={false}>Follow the sun on the map <ArrowRight size={17} aria-hidden/></Link>
        </div>
        <svg viewBox="60 40 640 350" role="img" aria-label={"The roof of 27 Cambridge Road at "+clock(hour)}>
          <defs><radialGradient id={key+"-fade"}><stop offset=".6" stopColor="#fff"/><stop offset="1" stopColor="#fff" stopOpacity={0}/></radialGradient>
            <mask id={key+"-mask"}><ellipse cx="380" cy="232" rx="330" ry="150" fill={`url(#${key}-fade)`}/></mask></defs>
          <g mask={`url(#${key}-mask)`}><rect x="0" y="0" width="760" height="426" className={styles.ground}/>
            {up && <g className={styles.shade}>{[...example.walls,...example.faces].map((face,i)=><polygon key={i} points={model.polygon(face,model.shadow)}/>)}</g>}</g>
          <g className={styles.walls}>{model.backToFront.map((wall,i)=><polygon key={i} points={model.polygon(wall)}/>)}</g>
          <g className={styles.roof}>{example.faces.map((face,i)=><polygon key={i} points={model.polygon(face)} style={up ? {fill:`hsl(11 ${(50+22*model.lit(face)).toFixed(0)}% ${(34+34*model.lit(face)).toFixed(1)}%)`} : undefined}/>)}</g>
          <g className={styles.ridge}>{example.ridges.map((line,i)=><polyline key={i} points={model.polygon(line)}/>)}</g>
        </svg>
      </div>
      <Track label="Hour of the day" at={at} choose={choose} play={720} every={3}
        stops={hours.map(h=>{const {altitude:high}=sunAt(season,h);return {label:clock(h),name:clock(h),
          say:high<0 ? "The sun is down" : "The sun is "+Math.round(high)+" degrees high",picture:<HourSky light={lightAt(high,h<12)} altitude={high}/>};})}>
        <small>The sun is worked out for Mooroolbark. The roof is {number(whole)} m² in {areas.length} faces, with estimated heights. Trees and neighbours are left out here, and counted in the report.</small>
      </Track>
    </div>
  </section>;
}
