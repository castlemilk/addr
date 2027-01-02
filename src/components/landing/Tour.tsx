"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight, Building2, House, MapPinned, Sun, Trees, Waves } from "lucide-react";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { tour } from "@/lib/landing-tour";
import type { NearbyExample } from "@/lib/nearby-examples";
import type { StreetSample } from "@/lib/neighbourhood-sample";
import { examples,scenarioLink } from "@/lib/scenarios/types";
import ScenarioExamples from "../explorer/ScenarioExamples";
import FieldworkShowcase from "./FieldworkShowcase";
import Knows from "./Knows";
import LayerPreview from "./LayerPreview";
import NearbyShowcase from "./NearbyShowcase";
import Neighbourhood from "./Neighbourhood";
import PropertyScan from "./PropertyScan";
import ReadSuburb,{ type Homes } from "./ReadSuburb";
import StudioShowcase,{ type SampleSlope } from "./StudioShowcase";
import SunHours from "./SunHours";
import front from "./front.module.css";
import styles from "./platform.module.css";

const sample = "/map?address="+SAMPLE_ADDRESS.id+"&addressUuid="+SAMPLE_ADDRESS.uuid;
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

export type Shown={street:StreetSample;nearby:NearbyExample[];slope?:SampleSlope;homes?:Homes};

/** Each thing addr does, working on a real place. They stood on the front page before, so `tour` keeps their old addresses. */
export default function Tour({street,nearby,slope,homes}:Shown) {
  const [active, setActive] = useState<LayerId>("roofs");
  const [secondary, setSecondary] = useState<LayerId | "">("");
  const layer = layers.find(entry => entry.id === active)!;
  const comparison = layers.find(entry => entry.id === secondary);

  function chooseLayer(id: LayerId) {
    if (id === secondary) setSecondary(active);
    setActive(id);
  }

  return <>
        <section id="tour" className={front.tour} aria-labelledby="tour-title">
          <h2 id="tour-title">Try it here</h2>
          <p>Each of these works on this page, on a real place wherever there is one.</p>
          <ul>{tour.filter(([id])=>id!=="nearby" || nearby.length>0).map(([id,name])=><li key={id}><a href={"#"+id}>{name}</a></li>)}</ul>
        </section>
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
        <ReadSuburb homes={homes}/>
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
  </>;
}
