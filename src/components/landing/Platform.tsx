"use client";

import Image from "next/image";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { historyExamples, historyLink } from "@/lib/history/links";
import WeeklyAlert from "../brief/WeeklyAlert";
import { useState } from "react";
import {
  ArrowRight, ArrowUpRight, Building2, House,
  MapPinned, Sun, Trees, Waves,
} from "lucide-react";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { examples,scenarioLink } from "@/lib/scenarios/types";
import ScenarioExamples from "../explorer/ScenarioExamples";
import LandingNav from "./LandingNav";
import AddressSearch, { type PropertyMode } from "../property/AddressSearch";
import PropertyModes from "./PropertyModes";
import type { Match } from "@/lib/address-matches";
import type { NearbyExample } from "@/lib/nearby-examples";
import NearbyShowcase from "./NearbyShowcase";
import PropertyScan from "./PropertyScan";
import StudioShowcase, { type SampleSlope } from "./StudioShowcase";
import FieldworkShowcase from "./FieldworkShowcase";
import Neighbourhood from "./Neighbourhood";
import type { StreetSample } from "@/lib/neighbourhood-sample";
import { daylightFonts } from "@/lib/daylight-fonts";
import { AddrMark } from "../shell/AddrMark";
import SiteFooter from "../shell/SiteFooter";
import LayerPreview from "./LayerPreview";
import PlaceTrack from "./PlaceTrack";
import Knows from "./Knows";
import Questions from "./Questions";
import SunHours from "./SunHours";
import Suburbs,{ type Coverage } from "./Suburbs";
import { landscapeSrc } from "@/lib/community/landscapes";
import { places,placeSearch } from "@/lib/landing-places";
import { stateNames } from "@/lib/suburbs/types";
import front from "./front.module.css";
import styles from "./platform.module.css";

const sample = "/map?address="+SAMPLE_ADDRESS.id+"&addressUuid="+SAMPLE_ADDRESS.uuid;
const HistoryShowcase=dynamic(()=>import("./HistoryShowcase"),{
  loading:()=> <div className={styles.waiting} role="status">Opening the photo archive…</div>,
});
const layers = [
  {
    id: "roofs", name: "Roofs & solar", icon: House,
    title: "Which parts of the roof are in use?",
    text: "Inspect roof planes, ridges and estimated area. Locate solar arrays and skylights before planning a site visit.",
    legend: "Roof planes and solar array",
  },
  {
    id: "buildings", name: "Buildings", icon: Building2,
    title: "Which buildings belong to this address?",
    text: "Compare building footprints with the property boundary. Inspect proposed heights and separate the main building from sheds and garages.",
    legend: "Building footprints and lot boundary",
  },
  {
    id: "landscape", name: "Landscape", icon: MapPinned,
    title: "What covers the ground?",
    text: "Inspect pools, driveways and ground cover. Follow the lot boundary to the street to check the estimated nature strip, path and tree cover.",
    legend: "Lawn, paving and pool",
  },
  {
    id: "trees", name: "Trees", icon: Trees,
    title: "How far does the canopy reach?",
    text: "Inspect individual tree crowns and see which ones extend over a roof or a neighbouring lot. Compare scans when the canopy is hard to separate.",
    legend: "Visible tree crowns",
  },
  {
    id: "shadow", name: "Shadows", icon: Sun,
    title: "Where does shade fall?",
    text: "Compare visible shade with tree crowns and roof shapes. In 3D Studio, adjust the sun angle to preview how the building casts a shadow. Lighting is illustrative.",
    legend: "Illustrative tree shadow",
  },
  {
    id: "flood", name: "Flood maps", icon: Waves,
    title: "Where does a flood overlay cross the lot?",
    text: "This illustration shows how to read an overlap. Open Hyde Park Walk to compare a real Vicmap planning overlay with a water level you choose.",
    legend: "Example extent only, no flood assessment",
  },
] as const;

type LayerId = (typeof layers)[number]["id"];

const workflows = [
  { question: "Where might solar panels fit?", summary: "Inspect the space around existing panels and check for visible shade.",
    main: "roofs", pair: "shadow", label: "Roofs and shadows", icon: Sun },
  { question: "Which branches overhang a building?", summary: "Compare crown edges with roof outlines to flag trees for a closer look.",
    main: "trees", pair: "buildings", label: "Trees and buildings", icon: Trees },
  { question: "Could water reach the driveway?", summary: "Compare a sample flood extent with paths and paving. Use official maps for actual flood risk.",
    main: "flood", pair: "landscape", label: "Flood map and landscape", icon: Waves },
] as const;

function Brand() {
  return <Link className={styles.brand} href="/" aria-label="addr home"><AddrMark size={30} />addr</Link>;
}

export default function Platform({ street, nearby, slope, coverage, initialQuery, initialMatches, communityQuery, communities }: {
  coverage?:Coverage;
  communityQuery?:string; communities?:Match[];
  street: StreetSample; nearby:NearbyExample[]; slope?:SampleSlope; initialQuery?:string; initialMatches?:Match[];
}) {
  const [active, setActive] = useState<LayerId>("roofs");
  const open=useSearchParams().get("open");
  const mode=open==="report" || open==="history" ? open : "map";
  const [index,select]=useState(0);
  const [spot,visit]=useState(0);
  const place=places[spot];
  const site=historyExamples[index];
  const example=mode==="history" ? {url:historyLink(site),label:"Compare photos of "+site.name}
    : mode==="report" ? {url:"/reports/"+site.uuid,label:"Read the report for "+site.name}
    : {url:sample,label:"Try 27 Cambridge Road, Mooroolbark"};
  const changeMode=(next:PropertyMode)=>{
    const url=new URL(window.location.href);
    if (next==="map") url.searchParams.delete("open");
    else url.searchParams.set("open",next);
    window.history.replaceState(null,"",url);
  };
  const [secondary, setSecondary] = useState<LayerId | "">("");
  const layer = layers.find(entry => entry.id === active)!;
  const comparison = layers.find(entry => entry.id === secondary);

  function chooseLayer(id: LayerId) {
    if (id === secondary) setSecondary(active);
    setActive(id);
  }

  return (
    <div className={`${styles.platform} ${daylightFonts}`}>
      <LandingNav example={nearby[0]}><Brand /></LandingNav>
      <main>
        <section id="search" className={front.hero} data-mode={mode}>
          {mode!=="history" && <div className={front.view}>
            <Image key={place.sal} src={landscapeSrc(place.sal)} alt={"Illustration of "+place.name+", "+stateNames[place.state]} fill sizes="100vw" preload={spot===0}/>
            <p>Illustration, not a photo of {place.name}. <Link href={placeSearch(place.sal)} prefetch={false}>See the suburb</Link></p>
          </div>}
          <div className={front.say}>
            <WeeklyAlert/>
            <h1>{mode==="history" ? "See what changed on one block" : mode==="report" ? "Read up on any address" : "What’s it like in "+place.name+"?"}</h1>
            <p>{mode==="history" ? "Compare dated aerial photos of the same lot. Coverage varies by address." :
              mode==="report" ? "Check land size, buildings, planning and nearby sales evidence for an Australian property." :
              "Look up any address, street or suburb in Australia. See its light, its land and its neighbours before you go."}</p>
            <PropertyModes mode={mode} choose={changeMode}/>
            <AddressSearch key={initialQuery} propertyMode={mode} initialQuery={initialQuery} initialMatches={initialMatches} />
            <Link className={styles.example} href={example.url} prefetch={false}>
              <span>{example.label}</span><ArrowUpRight size={15} aria-hidden />
            </Link>
          </div>
          {mode==="history" ? <div className={front.archive}><HistoryShowcase index={index} select={select}/></div> : <PlaceTrack at={spot} choose={visit}/>}
        </section>
        <Questions slope={slope}/>
        <SunHours href={sample}/>
        <section id="layers" className={`${styles.layers} ${styles.bounds}`} tabIndex={-1} aria-labelledby="layers-title">
          <div className={front.scan} data-scan>
            <div><h2 id="layers-title">Look under the picture</h2>
              <p>Slide across the house to see it as addr measures it. Then pick a layer below to see what each one can tell you.</p></div>
            <PropertyScan onLayer={chooseLayer} />
          </div>
          <div className={styles.layerPicker} role="group" aria-label="Illustrated property layers">
            {layers.map(entry => <button key={entry.id} type="button" aria-pressed={active === entry.id}
              aria-controls="layer-inspection" onClick={() => chooseLayer(entry.id)}>
              <entry.icon size={19} aria-hidden />{entry.name}
            </button>)}
          </div>
          <div className={styles.inspection} id="layer-inspection">
            <LayerPreview key={active + secondary} layer={layer} comparison={comparison} />
            <div className={styles.copy}>
              <div aria-live="polite" aria-atomic>
                <h3>{layer.title}</h3>
                <p>{layer.text}</p>
              </div>
              <label className={styles.compare}>
                Compare with
                <select value={secondary} onChange={event => setSecondary(event.target.value as LayerId | "")}>
                  <option value="">Aerial only</option>
                  {layers.filter(entry => entry.id !== active).map(entry =>
                    <option key={entry.id} value={entry.id}>{entry.name}</option>)}
                </select>
              </label>
              <Link href={active === "flood" ? scenarioLink(examples[0],"flood") : `/explore?address=29790&layer=${active === "trees" ? "trees" : active === "landscape" ? "street" : ["roofs","buildings"].includes(active) ? "roofs" : "overview"}`}>
                {active === "flood" ? "Explore Hyde Park Walk" : active === "landscape" ? "Inspect the nature strip" : "Explore the property data"} <ArrowRight size={17} aria-hidden />
              </Link>
            </div>
          </div>
        </section>
        <StudioShowcase href={sample} slope={slope} showPhoto={!street.illustrated} />
        <Suburbs coverage={coverage}/>
        <section id="community" className={styles.community} aria-labelledby="community-title">
          <Image src="/addr/community/neighbourhood.webp" alt="" width={2173} height={724}
            className={styles.street} sizes="(max-width: 760px) 100vw, 62vw" />
          <div className={styles.bounds}>
            <h2 id="community-title">Find your community</h2>
            <p>Ask neighbours a question, share local news and follow council updates.</p>
            <AddressSearch destination="community" key={communityQuery} initialQuery={communityQuery} initialMatches={communities} />
          </div>
        </section>
        <Knows/>
        <NearbyShowcase examples={nearby}/>
        <section id="scenarios" className={styles.bounds} aria-labelledby="scenario-examples">
          <ScenarioExamples landing/>
        </section>
        <Neighbourhood sample={street} />
        <FieldworkShowcase />
        <section id="workflows" data-daylight="night" className={styles.workflows} aria-labelledby="workflows-title">
          <div className={styles.bounds}>
            <h2 id="workflows-title">Start with a question</h2>
            <div className={styles.paths}>
              {workflows.map(item => <article key={item.main}>
                <item.icon size={26} aria-hidden />
                <h3>{item.question}</h3>
                <p>{item.summary}</p>
                <a href="#layers" onClick={() => {
                  setActive(item.main);
                  setSecondary(item.pair);
                }}>{item.label}<ArrowRight size={16} aria-hidden /></a>
              </article>)}
            </div>
          </div>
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
