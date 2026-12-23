"use client";

import { useMemo,useState } from "react";
import { clock,clockAhead,lightAt,middles,months,sunOn } from "@/lib/sun";
import { facetLoops,type RoofModel } from "@/lib/sites/roof";
import { unit } from "@/lib/suburbs/format";
import DaylightYear from "../views/DaylightYear";
import HourSky from "../views/HourSky";
import Pick from "../views/Pick";
import RoofLines from "../views/RoofLines";
import Track from "../views/Track";
import { Section } from "./Common";
import type { Property } from "./ReportEvidence";
import shared from "./figures.module.css";
import ui from "./report.module.css";

type Home=NonNullable<Property["address"]>;
const hours=Array.from({length:17},(_,i)=>i+5);
const seasons={summer:0,winter:6};
const rad=Math.PI/180;
// These towns set their clocks to a neighbouring state, so a state's own time would be wrong there.
const ownClock=new Set(["2880","2898"]);

/** Which faces look at the sun, hour by hour. Shade is left out, because the section above already counts it. */
function RoofHours({model,home,state}:{model:RoofModel;home:Home;state:string}) {
  const [season,setSeason]=useState<keyof typeof seasons>("winter");
  const [at,choose]=useState(4);
  const rings=useMemo(()=>facetLoops(model).map(loops=>[...loops].sort((a,b)=>b.length-a.length)[0].map(i=>model.points[i])),[model]);
  const month=seasons[season],ahead=clockAhead(state,month)!;
  const sun=(hour:number)=>sunOn(home,ahead,middles[month],hour);
  const faces=model.catchment.facets,whole=faces.reduce((sum,f)=>sum+f.surfaceM2,0);
  const looks=(hour:number)=>{
    const {azimuth,altitude}=sun(hour);
    return faces.map(({pitchDegrees:p,bearing})=>altitude>0 &&
      Math.sin(altitude*rad)*Math.cos(p*rad)+Math.cos(altitude*rad)*Math.sin(p*rad)*Math.cos((azimuth-(bearing ?? 0))*rad)>0);
  };
  const hour=hours[at],lit=looks(hour),{altitude}=sun(hour),area=faces.reduce((sum,f,i)=>sum+(lit[i] ? f.surfaceM2 : 0),0);
  const share=(h:number)=>{const on=looks(h);return whole ? Math.round(faces.reduce((sum,f,i)=>sum+(on[i] ? f.surfaceM2 : 0),0)/whole*100) : 0;};
  return <div className={ui.hours+" su-screen"}>
    <div className={shared.pair}>
      <div><h3>{altitude>0 ? unit(area," m²",0)+" of roof looks at the sun at "+clock(hour) : "The sun is down at "+clock(hour)}</h3>
        <p>{altitude>0 ? share(hour)+"% of the roof, with the sun "+Math.round(altitude)+"° high on 15 "+months[month]+"." : "Move along the day to bring it up."}</p>
        <Pick label="Time of year" value={season} choose={setSeason} options={[["summer","Summer"],["winter","Winter"]]}/>
        <p className="su-meta">Directions only. Shade from trees and other roofs is counted under Roof and sunlight.</p></div>
      <RoofLines label={"Roof faces that look at the sun at "+clock(hour)} faces={rings} lit={i=>lit[i]}/>
    </div>
    <Track label="Hour of the day" at={at} choose={choose} play={720} every={3} stops={hours.map(h=>{const high=sun(h).altitude;
      return {label:clock(h),name:clock(h),say:high<0 ? "The sun is down" : share(h)+"% of the roof looks at the sun",picture:<HourSky light={lightAt(high,h<12)} altitude={high}/>};})}/>
  </div>;
}

/** Daylight at this address through the year. It needs only the pin, so every home in Australia has it. */
export default function Daylight({property:p,model}:{property:Property;model?:RoofModel}) {
  const home=p.address;
  if (!home || clockAhead(home.state,0)==null || ownClock.has(home.postcode)) return null;
  return <Section id="light" title="Daylight through the year">
    <DaylightYear place={home} state={home.state} start={5}/>
    <p className="su-meta">The middle of each month on local time, daylight saving included. Worked out from the map pin over a flat horizon, so hills and trees can shorten it.</p>
    {!!model?.catchment?.facets.length && <RoofHours model={model} home={home} state={home.state}/>}
  </Section>;
}
