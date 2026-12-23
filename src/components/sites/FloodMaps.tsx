"use client";

import { useEffect,useId,useMemo,useRef,useState,useSyncExternalStore } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { sitesLink } from "@/lib/explorer/street";
import { localMercator } from "@/lib/local-mercator";
import { useAssessment,useSites } from "@/lib/sites/client";
import { areaOf,mapSays,onThisComputer,split,type Side } from "@/lib/sites/flood";
import { positive,streetLabel,type SiteGeometry,type SiteRecordJson } from "@/lib/sites/types";
import { count,number,percent,streetLabel as nice } from "@/lib/suburbs/format";
import { Counts } from "../views/Charts";
import Pick from "../views/Pick";
import views from "../views/views.module.css";
import { metres } from "./FloodMeasures";
import ui from "./flood-maps.module.css";

const names:Record<Side,string>={planning:"The planning map",study:"The water study"};
const never=()=>()=>{};
const useHere=()=>useSyncExternalStore(never,()=>onThisComputer(window.location.hostname),()=>false);
const rings=(g:SiteGeometry)=>g.type==="Polygon" ? g.coordinates : g.coordinates.flat();

/** One map on one block. Both plans share a frame, so an edge can be followed from one to the other. */
function Plan({site,side}:{site:SiteRecordJson;side:Side}) {
  const hatch=useId();
  const drawn=useMemo(()=>{
    if (!site.lot) return;
    const {project}=localMercator(site.addresses[0]);
    const path=(g:SiteGeometry)=>rings(g).map(r=>"M"+r.map(([lon,lat])=>{const [x,y]=project(lon,lat);return x.toFixed(2)+","+(-y).toFixed(2);}).join("L")+"Z").join("");
    const points=rings(site.lot).flat().map(([lon,lat])=>project(lon,lat)),xs=points.map(p=>p[0]),ys=points.map(p=>-p[1]);
    const pad=Math.max(3,(Math.max(...xs)-Math.min(...xs))*.06),x=Math.min(...xs)-pad,y=Math.min(...ys)-pad;
    const of=(kind:string)=>site.layers.filter(l=>l.kind===kind).map(l=>path(l.geometry)).join("");
    return {lot:path(site.lot),house:of("footprint"),marked:of(side),box:[x,y,Math.max(...xs)+pad-x,Math.max(...ys)+pad-y].map(v=>v.toFixed(2)).join(" ")};
  },[site,side]);
  const area=areaOf(site,side);
  return <article className={ui.map} data-side={side}><h3>{names[side]}</h3>
    {drawn && <svg viewBox={drawn.box} role="img" aria-label={names[side]+(positive(area) ? " marks "+metres(area)+" of this block" : " marks nothing on this block")}>
      <defs><pattern id={hatch} width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V3"/></pattern></defs>
      <path d={drawn.lot} className={ui.lot}/>{drawn.marked && <path d={drawn.marked} className={ui.marked} fill={"url(#"+hatch+")"}/>}
      {drawn.house && <path d={drawn.house} className={ui.house}/>}<path d={drawn.lot} className={ui.edge}/></svg>}
    <p><strong>{area==null ? "No reading" : positive(area) ? metres(area) : "Not marked"}</strong>{positive(area) && <> of the block, or {percent(area/site.lotM2*100)}</>}</p>
    <p>{mapSays(site,side)}</p></article>;
}

export default function FloodMaps({uuid,street}:{uuid:string;street?:string}) {
  const {data}=useAssessment(uuid),here=useHere();
  const [wide,setWide]=useState(!street);
  const snapshot=data?.release.version;
  const group=useSites(data ? {limit:1,snapshot,...(!wide && street ? {streetName:streetLabel(street)} : {})} : undefined);
  const section=useRef<HTMLElement>(null),ready=!!data;
  // The browser looks for #flood long before this has loaded.
  useEffect(()=>{ if (ready && window.location.hash==="#flood") section.current?.scrollIntoView(); },[ready]);
  if (!data) return null;
  const {site,release}=data,study=here && !!release.study,totals=group.data?.totals;
  const where=wide || !street ? "Mooroolbark" : nice(street);
  return <section id="flood" ref={section} className={views.band} data-tint aria-labelledby="flood-title">
    <div className={views.head}><div><h2 id="flood-title">{study ? "Two flood maps, side by side" : "A flood overlay, and what it doesn’t say"}</h2>
      <p>The planning map says where a permit is needed, not where water will reach.{study && " The study estimates where a flood with a 1% chance each year would reach. They were made for different reasons, so addr never merges them."}</p></div>
      <Link className="su-button" href={sitesLink(uuid)+"&clips=1"} prefetch={false}>Open on the map <ArrowRight size={16} aria-hidden/></Link></div>
    <div className={ui.maps}><Plan site={site} side="planning"/>
      {study ? <Plan site={site} side="study"/> : <article className={ui.absent}><h3>The second map</h3>
        <p>{release.study ? "A water study is installed, and only shows on the computer that holds it." : "addr can set a water study beside this one: the blocks on one map only, on both, and whether either reaches the house. No study is installed here."}</p></article>}</div>
    {study && positive(site.planningM2) && positive(site.studyM2) && <p className={ui.shared}>Both maps mark the same {metres(site.commonM2)} of this block. {positive(site.commonM2) ? "The rest is on one map only." : "They mark different parts of it."}</p>}
    <div className={ui.blocks}><div className={views.row}><h3>How many blocks {study ? "each map marks" : "it marks"}</h3>
      {street && <Pick label="Blocks to count" value={wide ? "district" : "street"} choose={v=>setWide(v==="district")} options={[["street",nice(street)],["district","Mooroolbark"]]}/>}</div>
      {group.pending && <p role="status">Counting…</p>}{group.error && <p role="alert">{group.error} <button type="button" className="su-text" onClick={group.retry}>Try again</button></p>}
      {totals && <><p>{count(totals.sites,"block")} in {where}.</p><Counts max={totals.sites} rows={split(totals,study).map(([label,value])=>[label,value,number(value)])}/></>}</div>
    <p className={views.source}>Vicmap Planning{study && ", and a Melbourne Water study kept on this computer. Don’t share this page or a picture of it until the study’s terms are confirmed"}. No map shows that a home is safe from flooding. Ask the council and your insurer.</p>
  </section>;
}
