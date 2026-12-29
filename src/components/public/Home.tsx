"use client";

import { useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { ArrowRight,ArrowUpRight,CalendarDays,Newspaper } from "lucide-react";
import { landscapeSrc } from "@/lib/community/landscapes";
import { daylightFonts } from "@/lib/daylight-fonts";
import { morePlaces,places,placePage } from "@/lib/landing-places";
import type { Facts,Front } from "@/lib/public/front";
import { money,number,period,portion,unit } from "@/lib/suburbs/format";
import { stateNames } from "@/lib/suburbs/types";
import { categories,creditLine,eventDay } from "@/lib/updates/model";
import WeeklyAlert from "../brief/WeeklyAlert";
import When from "../brief/When";
import PlaceTrack from "../landing/PlaceTrack";
import Reel from "../shell/Reel";
import SiteHeader from "../shell/SiteHeader";
import { Share } from "../suburbs/Figures";
import Footer from "./Footer";
import PlaceSearch from "./PlaceSearch";
import front from "../landing/front.module.css";
import platform from "../landing/platform.module.css";
import styles from "./home.module.css";

const all=[...morePlaces,...places];
const print=(sal:string,sizes:string)=><span><Image alt="" src={landscapeSrc(sal)} fill sizes={sizes} draggable={false}/></span>;

/** The chosen suburb in four figures and one bar, all from the installed release. */
function Read({name,facts}:{name:string;facts:Facts}) {
  const {population,medianAge,price,medianRent,elevationM,houses,mortgage,outright,rented,path}=facts;
  const figures:[string,string][]=[
    ...(population==null ? [] : [["people",number(population)]] as [string,string][]),
    ...(medianAge==null ? [] : [["is the median age",number(medianAge)]] as [string,string][]),
    ...(price==null ? [] : [["is the median house price, "+period(facts),money(price)]] as [string,string][]),
    ...(medianRent==null ? [] : [["a week is the median rent",money(medianRent)]] as [string,string][]),
    ...(elevationM==null ? [] : [["above the sea, at the middle height",unit(elevationM," m",0)]] as [string,string][]),
  ];
  return <section id="read" className={front.read} aria-labelledby="read-title"><div>
    <div><h2 id="read-title">Read {name} before you fall for a house</h2>
      {houses!=null && mortgage!=null && <p>{portion(houses)} homes here are separate houses, and {portion(mortgage).toLowerCase()} are still being paid off.</p>}
      <Share label={"How homes are held in "+name} rest="other or not stated" parts={[["with a mortgage",mortgage],["owned outright",outright],["rented",rented]]}/>
      <p className={front.go}><Link href={path} prefetch={false}>Read {name}</Link><Link href="/suburbs" prefetch={false}>Find another <ArrowRight size={17} aria-hidden/></Link></p>
      <small>People, homes and rent: Australian Bureau of Statistics, 2021 Census. The suburb’s page names every source.</small></div>
    <dl className={front.reach+" "+styles.figures}>{figures.map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
  </div></section>;
}

function News({news}:{news:Front["news"]}) {
  return <section id="news" className={styles.band+" "+styles.news} aria-labelledby="news-title">
    <div><h2 id="news-title">What governments are changing</h2>
      <p>Notices, rules and figures from the people who publish them, each with its date and a link to the original.</p>
      <Link className={styles.button} href="/news" prefetch={false}><Newspaper size={18} aria-hidden/>All news</Link></div>
    {news.length>0 && <ul>{news.map(item=><li key={item.id}>
      <When day={eventDay(item) ?? item.reviewedOn ?? item.firstSeen} label={eventDay(item) ? "" : item.reviewedOn ? "Reviewed" : "First seen"}/>
      <div><small>{item.publisher ?? item.from?.name} · {categories[item.category]}</small>
        <h3><a href={item.url} target="_blank" rel="noreferrer">{item.title} <ArrowUpRight size={18} aria-label="Open original"/></a></h3>
        {item.from?.credit && <small>{creditLine(item.from.credit,eventDay(item)?.slice(0,4),item.from.success)}</small>}</div></li>)}</ul>}
  </section>;
}

export default function Home({front:{suburbs,priced,facts,news},initialQuery}:{front:Front;initialQuery?:string}) {
  const [spot,visit]=useState(0),place=places[spot],read=facts[place.sal];
  return <div className={platform.platform+" "+daylightFonts}>
    <SiteHeader search={false}/>
    <main>
      <section id="search" className={front.hero}>
        <div className={front.view}>
          <Image key={place.sal} src={landscapeSrc(place.sal)} alt={"Illustration of "+place.name+", "+stateNames[place.state]} fill sizes="100vw" preload={spot===0}/>
          <p>Illustration, not a photo of {place.name}. <Link href={read?.path ?? placePage(place.sal)} prefetch={false}>See the suburb</Link></p>
        </div>
        <div className={front.say}>
          <WeeklyAlert/>
          <h1>What’s it like in {place.name}?</h1>
          <p>Look up any suburb in Australia. See its people, homes, prices and land, and what governments are changing there.</p>
          <PlaceSearch key={initialQuery} initialQuery={initialQuery}/>
        </div>
        <PlaceTrack at={spot} choose={visit}/>
      </section>
      {read && <Read name={place.name} facts={read}/>}
      <section id="suburbs" className={front.suburbs} aria-labelledby="suburbs-title">
        <div className={front.heading}><div><h2 id="suburbs-title">{suburbs ? "A page for each of "+number(suburbs)+" suburbs" : "A page for every suburb"}</h2>
          <p>{priced ? number(priced)+" have official house prices, in Victoria and South Australia. " : ""}Where there’s no record, the page says so.</p></div>
          <Link href="/suburbs" prefetch={false}>Browse Australia <ArrowRight size={18} aria-hidden/></Link></div>
        <Reel label="Suburbs" noun="suburbs here" width={290} strip={all.map(p=><span key={p.sal} className={front.mini}>{print(p.sal,"80px")}</span>)}>
          {all.map(({sal,name,state})=><Link key={sal} className={front.suburb} href={facts[sal]?.path ?? placePage(sal)} prefetch={false}>
            {print(sal,"300px")}<strong>{name}</strong><small>{stateNames[state]}</small></Link>)}
        </Reel>
      </section>
      <News news={news}/>
      <section id="follow" className={styles.band+" "+styles.follow} aria-labelledby="follow-title">
        <div><h2 id="follow-title">Keep an eye on a few places</h2>
          <p>Save the suburbs you’re weighing up. addr shows what’s new in each one when you come back. Your list stays in this browser.</p></div>
        <div className={styles.pair}>
          <Link href="/brief" prefetch={false}><Newspaper size={26} aria-hidden/><strong>Local brief</strong><span>One suburb’s notices and housing figures on a page.</span></Link>
          <Link href="/brief/weekly" prefetch={false}><CalendarDays size={26} aria-hidden/><strong>Weekly digest</strong><span>The past seven days across every place you saved.</span></Link>
        </div>
      </section>
    </main>
    <Footer/>
  </div>;
}
