"use client";

import { useState } from "react";
import Link from "next/link";
import { features as listed,forSale } from "@/lib/features";
import { useHomeCount } from "@/lib/homes/client";
import { count,number } from "@/lib/suburbs/format";
import { daylightFonts } from "@/lib/daylight-fonts";
import WeeklyAlert from "../brief/WeeklyAlert";
import { Reach,type Coverage } from "../landing/Suburbs";
import Tour,{ type Shown } from "../landing/Tour";
import platform from "../landing/platform.module.css";
import SiteFooter from "../shell/SiteFooter";
import SiteHeader from "../shell/SiteHeader";
import views from "../views/views.module.css";
import ui from "./everything.module.css";

/** The whole list, each with a link, and then the parts that work right here. */
export default function Everything({coverage,shown}:{coverage?:Coverage;shown:Shown}) {
  const [term,find]=useState("");
  const homes=useHomeCount(),features=homes ? [...listed,forSale] : listed,all=features.reduce((sum,g)=>sum+g.features.length,0);
  const words=term.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const groups=features.map(g=>({...g,features:g.features.filter(([name])=>words.every(w=>(g.name+" "+name).toLowerCase().includes(w)))})).filter(g=>g.features.length);
  const found=groups.reduce((sum,g)=>sum+g.features.length,0);
  return <div className={platform.platform+" "+daylightFonts}>
    <div className={"su "+ui.top}><SiteHeader active=""/><WeeklyAlert/></div>
    <main><div className={"su "+ui.list}><div className="su-width">
    <header className={views.title}>
      <h1>Everything addr does</h1>
      <p>{number(all)} things to try. Each link opens on a real place, mostly 27 Cambridge Road in Mooroolbark, where addr has measured the most. Another address shows what addr has for it, and says what’s missing. <a href="#tour">Try some of them on this page</a>.</p>
      <label className={ui.find}>Find a feature<input type="search" value={term} maxLength={60} autoComplete="off" placeholder="Rain" onChange={event=>find(event.target.value)}/></label>
      <p role="status" className={views.note}>{words.length ? found ? count(found,"feature") : "Nothing by that name. Try a plainer word, like roof, shade or school." : ""}</p>
    </header>
    <div className={ui.groups}>{groups.map(g=><section key={g.name} aria-label={g.name}><h2>{g.name}</h2>
      <ul>{g.features.map(([name,href])=><li key={name}>{href.startsWith("/") ? <Link href={href} prefetch={false}>{name}</Link> : <a href={href}>{name}</a>}</li>)}</ul></section>)}</div>
    {coverage && <Reach coverage={coverage}/>}
    </div></div>
    <Tour {...shown}/></main>
    <SiteFooter/></div>;
}
