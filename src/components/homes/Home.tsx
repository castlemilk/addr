"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight,ArrowUpRight } from "lucide-react";
import { homePath,near,useHome } from "@/lib/homes/client";
import { useVisit } from "@/lib/recent-places";
import { verdicts } from "@/lib/homes/claims";
import { sunHours,type HomeDetail,type Season } from "@/lib/homes/types";
import { clock } from "@/lib/sun";
import { number,percent,unit } from "@/lib/suburbs/format";
import Discuss from "../community/Discuss";
import { Facts,Failure,Loading,Section,Shell } from "../suburbs/Common";
import { SaveButton } from "../suburbs/Saved";
import shared from "../suburbs/figures.module.css";
import Pick from "../views/Pick";
import { Credit,ForSale,HourBars,hourOf,openText,Rooms,Shot } from "./Parts";
import styles from "./homes.module.css";

const days={summer:"15 January",winter:"15 July"};

function Day({detail:{home,sun,sunIssue}}:{detail:HomeDetail}) {
  const [season,setSeason]=useState<Season>("winter");
  const open=home.opens[0],openAt=open ? Math.round(hourOf(open.from)) : undefined;
  const [hour,setHour]=useState(openAt!=null && sunHours.includes(openAt) ? openAt : 12);
  if (!sun) return <Section id="day" title="The day at this home"><p className="su-note">{sunIssue}</p></Section>;
  const values=sun[season],best=values.indexOf(Math.max(...values)),now=values[sunHours.indexOf(hour)];
  return <Section id="day" title="The day at this home" action={<Pick label="Time of year" value={season} choose={setSeason} options={[["summer","Summer"],["winter","Winter"]]}/>}>
    <p aria-live="polite"><strong>{now}% of the open ground is in sun</strong> at {clock(hour)} on {days[season]}. Its sunniest hour is {clock(sunHours[best])}, with {values[best]}%.</p>
    <HourBars tall label="Share of the open ground in sun, by hour" values={values} hour={hour} choose={setHour}/>
    {open && openAt!=null && sunHours.includes(openAt) && <div className={"su-actions "+styles.after}><button type="button" className="su-button" onClick={()=>setHour(openAt)}>Go to the open time, {openText(open)}</button></div>}
    <p className="su-meta">addr’s sun model: hills, roofs and trees within 40 m, on a clear day. Heights are estimates.</p>
  </Section>;
}

export function Body({detail}:{detail:HomeDetail}) {
  const {home,canopy,checks,source}=detail,{reading:r,property,place}=home;
  const report=property && "/reports/"+property;
  return <>
    <header className={styles.head}><div>
      <nav className="su-crumb" aria-label="Where you are"><Link href="/homes" prefetch={false}>Homes for sale</Link>{place && <Link href={place.path} prefetch={false}>{place.name}</Link>}</nav>
      <h1>{home.street}</h1><p>{home.suburb} {home.state} {home.postcode}. {home.kind}.</p></div>
      <div className={styles.offer}><strong>{home.price}</strong><Rooms home={home}/>
        <p>{home.status==="under-offer" ? "Under offer" : home.opens.length ? "Open "+openText(home.opens[0]) : "No open time given"}</p>
        {home.agent.link ? <a className="su-button su-primary su-long" href={home.agent.link} target="_blank" rel="noopener noreferrer nofollow">Ask {home.agent.name} <ArrowUpRight size={16} aria-hidden/></a> : <p>Sold by {home.agent.name}</p>}
        {property && <SaveButton item={{kind:"address",id:property,label:home.street+", "+home.suburb}}/>}</div></header>
    {home.photos.length>0 && <div className={styles.gallery} data-count={Math.min(3,home.photos.length)}>{home.photos.slice(0,3).map(photo=><figure key={photo.file}><Shot photo={photo} sizes="(max-width:760px) 92vw, 60vw"/></figure>)}</div>}
    <Day key={home.id} detail={detail}/>
    <Section id="ground" title={r?.lotM2!=null ? unit(r.lotM2," m²",0)+" of ground"+(r.sharedBy ? ", shared by "+number(r.sharedBy)+" addresses" : "") : "The ground"} action={report && <Link className="su-text" href={report} prefetch={false}>Full property report <ArrowRight size={16} aria-hidden/></Link>}>
      <div className={shared.pair}><Facts rows={[[r?.sharedBy ? "Mapped land, all addresses" : "Mapped land",unit(r?.lotM2," m²",0)],["Slope across it",percent(r?.slope)],["Under trees",percent(canopy)],["Under a flood planning control",percent(r?.floodPercent)]]}/>
        <div><p className="su-note">A dash means addr has no reading. {r?.floodPercent===0 ? "No flood control is mapped here, which can’t show the home won’t flood." : "Check anything that matters with the council and on the title."}</p>
          {report && <p><Link className="su-text" href={report+"/street"} prefetch={false}>See it beside its street <ArrowRight size={16} aria-hidden/></Link></p>}</div></div>
    </Section>
    {checks.length>0 && <Section id="claims" title="What the ad says, checked"><p>Each line from the ad that addr can measure, beside what addr has.</p>
      <div className={styles.claims}>{checks.map(c=><article key={c.claim} data-verdict={c.verdict}><blockquote>“{c.claim}”</blockquote><strong>{verdicts[c.verdict]}</strong><p>{c.finding}</p><small>{c.from}</small></article>)}</div></Section>}
    {(home.text || home.photos.length>3) && <Section id="ad" title={home.text ? "In the seller’s words" : "More photos"}>{home.text && <p className={styles.words}>{home.text}</p>}
      {home.photos.length>3 && <div className={styles.more}>{home.photos.slice(3).map(photo=><figure key={photo.file}><Shot photo={photo} sizes="(max-width:760px) 46vw, 300px"/></figure>)}</div>}</Section>}
    {home.opens.length>1 && <Section id="open" title="When you can look"><ul>{home.opens.map(o=><li key={o.date+o.from}>{openText(o)}</li>)}</ul></Section>}
    {(property || place) && <Section id="people" title="Ask the people who live there"><p>Neighbours know what a map can’t show, like noise, parking and which side stays cool.</p>
      <div className={"su-actions "+styles.after}>{property && <Discuss place={property} label="Discuss this home"/>}{place && <Discuss variant="su-button su-long" place={place.sal} label={"Discuss "+place.name}/>}</div></Section>}
    <ForSale title="For sale nearby" limit={3} choose={homes=>homes.filter(h=>h.id!==home.id && near(home.at,h.at)<=2000).sort((a,b)=>near(home.at,a.at)-near(home.at,b.at))}><p className="su-meta">Within {number(2)} km, nearest first.</p></ForSale>
    <Credit source={source}/></>;
}

export default function Home({id}:{id:string}) {
  const {data,error,pending,retry}=useHome(id);
  const home=data?.home;
  useVisit(home && {kind:"home",id,title:home.street,detail:"For sale, "+home.suburb+" "+home.state,path:homePath(id)});
  return <Shell active="Homes" briefPlace={data?.home.property??data?.home.place?.sal}><main className="su-width">
    {pending && <Loading text="Opening the home…"/>}
    {error && <><Failure message={error} retry={retry}/><p><Link className="su-text" href="/homes" prefetch={false}>All homes for sale</Link></p></>}
    {data && <Body detail={data}/>}</main></Shell>;
}
