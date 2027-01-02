"use client";

import Image from "next/image";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter,useSearchParams } from "next/navigation";
import { historyExamples, historyLink } from "@/lib/history/links";
import WeeklyAlert from "../brief/WeeklyAlert";
import { useEffect,useState } from "react";
import { ArrowRight,ArrowUpRight } from "lucide-react";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { Loading } from "../suburbs/MapNotice";
import SiteHeader from "../shell/SiteHeader";
import AddressSearch, { type PropertyMode } from "../property/AddressSearch";
import PropertyModes from "./PropertyModes";
import type { Match } from "@/lib/address-matches";
import type { SampleSlope } from "./StudioShowcase";
import { daylightFonts } from "@/lib/daylight-fonts";
import SiteFooter from "../shell/SiteFooter";
import PlaceTrack from "./PlaceTrack";
import Councils from "./Councils";
import Questions from "./Questions";
import Suburbs,{ type Coverage } from "./Suburbs";
import { landscapeSrc } from "@/lib/community/landscapes";
import { places,placePage } from "@/lib/landing-places";
import { movedTo } from "@/lib/landing-tour";
import { stateNames } from "@/lib/suburbs/types";
import front from "./front.module.css";
import styles from "./platform.module.css";

const sample = "/map?address="+SAMPLE_ADDRESS.id+"&addressUuid="+SAMPLE_ADDRESS.uuid;
const HistoryShowcase=dynamic(()=>import("./HistoryShowcase"),{
  loading:()=> <div className={styles.waiting}><Loading text="Opening the photo archive…"/></div>,
});
export default function Platform({ slope, coverage, initialQuery, initialMatches, communityQuery, communities }: {
  coverage?:Coverage;
  communityQuery?:string; communities?:Match[];
  slope?:SampleSlope; initialQuery?:string; initialMatches?:Match[];
}) {
  const open=useSearchParams().get("open");
  // An address opens on its report, and its map and photos are tabs there. Someone who wants those first can still say so.
  const mode=open==="map" || open==="history" ? open : "report";
  const [index,select]=useState(0);
  const [spot,visit]=useState(0);
  const place=places[spot];
  const site=historyExamples[index];
  const example=mode==="history" ? {url:historyLink(site),label:"Compare photos of "+site.name}
    : mode==="map" ? {url:sample,label:"See 27 Cambridge Road on the map"}
    : {url:"/reports/"+SAMPLE_ADDRESS.uuid,label:"Try 27 Cambridge Road, Mooroolbark"};
  const changeMode=(next:PropertyMode)=>{
    const url=new URL(window.location.href);
    if (next==="report") url.searchParams.delete("open");
    else url.searchParams.set("open",next);
    window.history.replaceState(null,"",url);
  };
  const router=useRouter();
  useEffect(()=>{
    // Parts that used to be further down this page still open from their old links.
    const follow=()=>{const to=movedTo(window.location.hash,window.location.search);if (to) router.replace(to);};
    follow();
    window.addEventListener("hashchange",follow);
    return ()=>window.removeEventListener("hashchange",follow);
  },[router]);

  return (
    <div className={`${styles.platform} ${daylightFonts}`}>
      <SiteHeader search={false}/>
      <main>
        <section id="search" className={front.hero} data-mode={mode}>
          {mode!=="history" && <div className={front.view}>
            <Image key={place.sal} src={landscapeSrc(place.sal)} alt={"Illustration of "+place.name+", "+stateNames[place.state]} fill sizes="100vw" preload={spot===0}/>
            <p>Illustration, not a photo of {place.name}. <Link href={placePage(place.sal)} prefetch={false}>See the suburb</Link></p>
          </div>}
          <div className={front.say}>
            <WeeklyAlert/>
            <h1>{mode==="history" ? "See what changed on one block" : mode==="map" ? "See any address on the map" : "What’s it like in "+place.name+"?"}</h1>
            <p>{mode==="history" ? "Compare dated aerial photos of the same lot. Coverage varies by address." :
              mode==="map" ? "Open its lot, roof, trees and slope on the map, with the neighbours around it." :
              "Look up any address, street or suburb in Australia. See its light, its land and its neighbours before you go."}</p>
            <PropertyModes mode={mode} choose={changeMode}/>
            <AddressSearch key={initialQuery} places={mode!=="history"} propertyMode={mode} initialQuery={initialQuery} initialMatches={initialMatches} />
            <Link className={styles.example} href={example.url} prefetch={false}>
              <span>{example.label}</span><ArrowUpRight size={15} aria-hidden />
            </Link>
          </div>
          {mode==="history" ? <div className={front.archive}><HistoryShowcase index={index} select={select}/></div> : <PlaceTrack at={spot} choose={visit}/>}
        </section>
        <Questions slope={slope}/>
        <Suburbs coverage={coverage}/>
        <Councils/>
        <section id="community" className={styles.community} aria-labelledby="community-title">
          <Image src="/addr/community/neighbourhood.webp" alt="" width={2173} height={724}
            className={styles.street} sizes="(max-width: 760px) 100vw, 62vw" />
          <div className={styles.bounds}>
            <h2 id="community-title">What people are talking about</h2>
            <p>Find your community. Ask neighbours a question, share local news and follow council updates.</p>
            <AddressSearch destination="community" key={communityQuery} initialQuery={communityQuery} initialMatches={communities} />
          </div>
        </section>
        <section className={front.rest} aria-label="Everything else">
          <Link href="/everything" prefetch={false}>Everything addr does <ArrowRight size={20} aria-hidden/></Link>
          <p>Move the sun over a block, open the 3D Studio, test a flood level and more, all on one page.</p>
        </section>
      </main>
      <SiteFooter onFindAddress={event => {
        const input = document.querySelector<HTMLInputElement>('#search [role="combobox"]');
        if (!input || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        window.history.replaceState(window.history.state, "", "#search");
        window.scrollTo({ top: 0 });
        input.focus({ preventScroll: true });
      }} />
    </div>
  );
}
