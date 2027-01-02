"use client";

import { useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowRight } from "lucide-react";
import { addressParts } from "@/lib/explorer/display";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { streetKey } from "@/lib/community/model";
import { propertyPath } from "@/lib/property-links";
import { useEvidence } from "@/lib/sites/client";
import { ABOVE,SCANNED } from "@/lib/scan/ladder";
import closeups from "@/lib/scan/closeups.json";
import { full,measures,squareAt,squareName,squares,type Measure } from "@/lib/scan/squares";
import { count,number,streetLabel,unit } from "@/lib/suburbs/format";
import { suburbUrl } from "@/lib/suburbs/links";
import { ENOUGH_LOTS,isOwn,lotsOf,oddness,placeAmong,streetMeasures,verdict,type StreetKey } from "@/lib/suburbs/street";
import { locationPath,type Properties,type Valuation } from "@/lib/suburbs/types";
import Discuss from "../community/Discuss";
import AddressTop from "../property/AddressTop";
import FloodMaps from "../sites/FloodMaps";
import { Failure,Loading,Shell } from "../suburbs/Common";
import type { Property } from "../suburbs/ReportEvidence";
import { Spread } from "../views/Charts";
import Pick from "../views/Pick";
import Rungs,{type Rung} from "../views/Rungs";
import Track from "../views/Track";
import views from "../views/views.module.css";
import ui from "./beside.module.css";

const LIMIT=200;
const Tube=({share,own}:{share:number|null;own?:boolean})=>
  <span className={ui.stop}><span className={ui.tube} data-own={own}>{share!=null && <i style={{height:Math.max(4,share*100)+"%"}}/>}</span></span>;

function Street({uuid,name,properties,address,home}:{uuid:string;name:string;properties:Properties;address:string;home:Properties["results"][number]}) {
  // A long street stops at LIMIT, and this home can sit past that. It still has to be in its own comparison.
  const lots=lotsOf([...properties.results,home],uuid);
  const [key,show]=useState<StreetKey>("areaM2");
  const [at,choose]=useState(()=>Math.max(0,lots.findIndex(a=>isOwn(a,uuid))));
  const places=streetMeasures.map(m=>({...m,place:placeAmong(lots,uuid,m.key)}));
  const odd=places.flatMap(m=>{const text=verdict(m.place,m);return text && oddness(m.place)>=.5 ? [{...m,text,about:m.text,far:oddness(m.place)}] : [];}).sort((a,b)=>b.far-a.far).slice(0,3);
  const measure=streetMeasures.find(m=>m.key===key)!,most=Math.max(1e-9,...lots.map(a=>a[key] ?? 0));
  const here=lots[at],own=lots.find(a=>isOwn(a,uuid)),value=here?.[key];
  const say=(v:number|null|undefined)=>v==null ? "Not measured" : unit(v,measure.suffix,measure.places);
  const numberOf=(i:number)=>lots[i].number || String(i+1);
  if (lots.length<2) return <section className={views.band}><h2>No neighbours to compare yet</h2>
    <p className="su-note">addr has one measured lot on {name}. This page fills in when the register holds more.</p></section>;
  return <>
    <section className={views.band} aria-labelledby="odd-title">
      <h2 id="odd-title">What stands out</h2>
      {odd.length ? <div className={views.three+" "+ui.walk}>{odd.map(m=><article key={m.key} className={ui.odd}>
        <h3>{m.name}</h3><strong>{unit(m.place.value,m.suffix,m.places)}</strong><p>{m.text}.</p>
        <p className="su-meta">The middle of the street is {unit(m.place.median,m.suffix,m.places)}. {m.about}</p></article>)}</div> :
        <p className="su-note">{places.some(m=>oddness(m.place)>=0) ? address+" is close to the middle of its street on everything measured." :
          "A home needs its own reading, and "+ENOUGH_LOTS+" measured lots on its street. "+address+" doesn’t have both yet."}</p>}
    </section>

    <section className={views.band} data-tint aria-labelledby="walk-title">
      <h2 id="walk-title">Walk along {name}</h2>
      <p>{count(lots.length,"lot")} in street order. {properties.page.total>LIMIT ? "The street has "+number(properties.page.total)+" addresses, and this is the first "+LIMIT+"." : "Units on one lot are counted once."}</p>
      <div className={views.row+" "+views.tools}><Pick label="Show" value={key} choose={show} options={streetMeasures.map(m=>[m.key,m.name] as const)}/></div>
      <Track label="House number" at={at} choose={choose} play={700} every={Math.max(1,Math.ceil(lots.length/14))}
        stops={lots.map((a,i)=>({label:numberOf(i),name:streetLabel(addressParts(a.name).street),say:measure.name+", "+say(a[key]),
          picture:<Tube share={a[key]==null ? null : a[key]!/most} own={isOwn(a,uuid)}/>}))}>
        <strong>{streetLabel(addressParts(here.name).street)}:</strong> {measure.name.toLowerCase()} {say(value).toLowerCase()}.
        {isOwn(here,uuid) ? " This is the home on this page." : <>{" "}<Link href={"/reports/"+here.uuid} prefetch={false}>Open its report</Link></>}
      </Track>
      <div className={views.row}>{own && !isOwn(here,uuid) && <button type="button" className="su-button su-small" onClick={()=>choose(lots.indexOf(own))}>Back to number {own.number}</button>}</div>
    </section>

    <section className={views.band} aria-labelledby="spread-title">
      <h2 id="spread-title">This home against every lot on the street</h2>
      <p>Each bar counts lots with a similar reading. The coloured one holds this home.</p>
      <div className={views.three+" "+ui.walk}>{places.map(m=><Spread key={m.key} label={m.name} value={m.place.value} noun="lots" format={v=>number(v,m.places)} unit={m.suffix}
        values={lots.flatMap(a=>a[m.key]==null ? [] : [a[m.key] as number])}/>)}</div>
      <p className={views.source}>Installed lot outlines, height contours, building footprints and tree scans. Measurements can be missing, and lots are used in different ways.</p>
    </section>

    <section className={views.band} data-tint aria-labelledby="list-title">
      <h2 id="list-title">The street as a table</h2>
      <div className={"su-table-wrap "+ui.walk+" "+ui.long}><table className={ui.rows}><thead><tr><th scope="col">Address</th>{streetMeasures.map(m=><th scope="col" key={m.key}>{m.name}</th>)}</tr></thead>
        <tbody>{lots.map(a=><tr key={a.uuid} data-own={isOwn(a,uuid)}><td><Link href={"/reports/"+a.uuid} prefetch={false}>{streetLabel(addressParts(a.name).street)}</Link></td>
          {streetMeasures.map(m=><td key={m.key}>{unit(a[m.key],m.suffix,m.places)}</td>)}</tr>)}</tbody></table></div>
    </section>
  </>;
}

/** The square of aerial photo a home stands in. Only Mooroolbark has squares. */
function Square({lat,lon}:{lat:number;lon:number}) {
  const at=squareAt(lat,lon),square=squares[at];
  if (!square) return null;
  return <section className={views.band} aria-labelledby="square-title">
    <div className={views.head}><div><h2 id="square-title">Its square, against the suburb</h2>
      <p>{squareName(square)} is about 240 m across and has {count(square.roofs,"roof")} in it.</p></div>
      <Link className="su-button" href={ABOVE} prefetch={false}>See every square</Link></div>
    <div className={views.three}>{(["trees","roofs","solar"] as Measure[]).map(k=><Spread key={k} label={measures[k].label} value={measures[k].read(square)} format={measures[k].format} noun="squares"
      values={full.flatMap(s=>{const v=measures[k].read(s);return v==null ? [] : [v];})}/>)}</div>
    <p className={views.source}>addr scan, September 2026. Mostly unchecked. Solar marks are often wrong: only 3 of 23 were real in five checked photos.</p>
  </section>;
}

const kinds=[["trees","Trees"],["roofs","Roofs and sheds"],["driveways","Driveways"],["solar","Solar marks"]] as const;
/** Twelve homes on Cambridge Road have a photo of their own, so their surroundings can be counted. */
function Closeups({uuid}:{uuid:string}) {
  const [key,show]=useState<typeof kinds[number][0]>("trees");
  const own=uuid===SAMPLE_ADDRESS.uuid ? "27" : "";
  const [at,choose]=useState(()=>Math.max(0,closeups.findIndex(c=>c.number===own)));
  const most=Math.max(...closeups.map(c=>c[key])),here=closeups[at],name=kinds.find(([k])=>k===key)![1];
  return <section className={views.band} aria-labelledby="closeups-title">
    <h2 id="closeups-title">Twelve homes with a photo of their own</h2>
    <p>Counts are what the model marked. Each photo is about {here.metres} m across, so it takes in the neighbours, and one tree can appear in several. Don’t add them up.</p>
    <div className={views.row+" "+views.tools}><Pick label="Show" value={key} choose={show} options={kinds}/></div>
    <Track label="House number" at={at} choose={choose} play={800} stops={closeups.map(c=>({label:c.number,name:c.number+" Cambridge Road",say:c[key]+" found around it",
      picture:<Tube share={c[key]/most} own={c.number===own}/>}))}>
      <strong>{number(here[key])} {name.toLowerCase()}</strong> found around number {here.number}, among {here.found} shapes. {here.decided==null ? "Nobody has checked this photo." : count(here.decided,"shape has","shapes have")+" been decided by a person."}
      {key==="solar" && " Solar marks are often wrong, so read these as places to look."}
    </Track>
    {(here.number==="27" || here.number==="24") && <Link className="su-text" href={"/measured"+(here.number==="24" ? "?home=24" : "")} prefetch={false}>See how number {here.number} was measured <ArrowRight size={16} aria-hidden/></Link>}
  </section>;
}

export default function Beside({uuid}:{uuid:string}) {
  const home=useEvidence<Property>(propertyPath("property",uuid)),address=home.data?.address;
  const value=useEvidence<Valuation>(address ? propertyPath("valuation",address.uuid) : undefined);
  const suburb=value.data?.evidence.suburb,version=value.data?.evidence.release.version;
  const first=useEvidence<Properties>(suburb && version && address ? suburbUrl("suburbProperties",suburb.salCode,new URLSearchParams({version,selected:address.uuid,limit:"1"})) : undefined);
  const selected=first.data?.selected;
  const street=useEvidence<Properties>(suburb && version && selected ? suburbUrl("suburbProperties",suburb.salCode,new URLSearchParams({version,street:selected.street,limit:String(LIMIT)})) : undefined);
  const origin=useSearchParams().get("origin");
  const reads=[home,value,first,street],broken=reads.find(r=>r.error),pending=reads.some(r=>r.pending);
  const line=address ? streetLabel(addressParts(address.name).street) : "This home";
  const name=selected ? streetLabel(selected.street) : "its street";
  const rungs:Rung[]=address ? [["/suburbs","Australia","Every suburb"],...(suburb ? [[locationPath(suburb),suburb.name,"One suburb"] as Rung] : []),
    ["/reports/"+address.uuid+"/street",selected ? name : "Its street",street.data ? count(street.data.page.total,"address","addresses") : "The street"],["/reports/"+address.uuid,line,"One home"]] : [];
  return <Shell active="Property" briefPlace={address?.uuid}><main className="su-width">
    <AddressTop at="street" uuid={uuid} known={address ? {id:address.id,uuid:address.uuid,full_address:address.name} : undefined} suburb={suburb} origin={origin}/>
    <header className={views.title}><h2>{line} beside {name}</h2>
      <p>A figure means more next to its neighbours. Here’s what’s ordinary about this home, and what isn’t.</p></header>
    {rungs.length>0 && <Rungs steps={rungs} at={rungs.length-2}/>}
    {pending && !broken && <Loading text="Reading the street…"/>}
    {broken && <Failure message={broken.error!} retry={broken.retry}/>}
    {first.data && !selected && <p className="su-note">The address list for {suburb?.name ?? "this suburb"} doesn’t hold this address, so there’s no street to set it beside.</p>}
    {street.data && selected && <Street key={uuid} home={selected} uuid={address!.uuid} name={name} properties={street.data} address={line}/>}
    {address && suburb?.salCode===SCANNED && <Square lat={address.lat} lon={address.lon}/>}
    {suburb?.salCode===SCANNED && /^CAMBRIDGE (?:RD|ROAD)$/i.test(selected?.street ?? "") && <Closeups uuid={address!.uuid}/>}
    {address && suburb?.salCode===SCANNED && <FloodMaps key={"flood-"+address.uuid} uuid={address.uuid} street={selected?.street}/>}
    {suburb && selected && <section className={views.band}><h2>Ask the people who live there</h2>
      <div className="su-actions"><Discuss includeUpdates variant="su-button su-long" place={streetKey(suburb.salCode,selected.street)} label={"Discuss "+name}/></div></section>}
  </main></Shell>;
}
