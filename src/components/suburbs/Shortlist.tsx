"use client";

import Link from "next/link";
import BriefLink from "../brief/BriefLink";
import { useState } from "react";
import { CalendarDays,ChevronRight,House,MapPinned,ScanSearch,X } from "lucide-react";
import { weeklyUrl } from "@/lib/brief/week";
import { addressParts } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { EvidenceRequestError,requestEvidence,useEvidence } from "@/lib/sites/client";
import { selectionFilters } from "@/lib/sites/types";
import { overviewKeys,subset,withQuery } from "@/lib/suburbs/links";
import { unit,number,money } from "@/lib/suburbs/format";
import type { Valuation } from "@/lib/suburbs/types";
import { useReportRoof,type Property } from "./ReportEvidence";
import { Failure,Loading,Section,Shell } from "./Common";
import { briefUrl } from "@/lib/brief/model";
import { isPlace,useShortlist,type SavedItem } from "./Saved";
import Print from "./Print";
import RoofDrawing from "./RoofDrawing";
import ui from "./shortlist.module.css";

const metrics=[
  ["Lot area","lot"," m²"],["Frontage","frontage"," m"],["Mapped buildings","buildings",""],
  ["Building coverage","built","%"],["Slope","grade","%"],["Ground relief","relief"," m"],
  ["Canopy","canopy","%"],["Saved roof","savedRoof"," m²"],["Solar marks in photos","solar",", mostly unchecked"],
  ["Flood planning overlap","planningOverlap","%"],
] as const;

async function readComparison(ids:string,signal:AbortSignal) {
  // Keep the chosen list in the browser. Send ordinary independent property
  // reads, never a saved list, user note or named search.
  const records=[];
  let version:string|undefined;
  for (const id of ids.split(",")) {
    const p=await requestEvidence<Property>(propertyPath("property",id),signal);
    const url=propertyPath("valuation",id)+(version ? "?"+new URLSearchParams({version}) : "");
    const value=await requestEvidence<Valuation>(url,signal).catch(error=>{
      // Missing evidence may leave an empty cell. A release switch invalidates
      // the comparison, so never combine ranges from different releases.
      if (error instanceof EvidenceRequestError && error.status===422) throw error;
      return undefined;
    });
    if (value) version=value.evidence.release.version;
    signal.throwIfAborted();
    records.push({p,value});
  }
  return records;
}

// Each home is drawn from its own model. Without a measured roof there is nothing to compare, so it has no drawing.
function OwnRoof({p,name}:{p:Property;name:string}) {
  const {data}=useReportRoof(p);
  const measured=data?.profile==="estimated" && data.catchment?.facets.length && data.points.length;
  return <span className={ui.roof}>{measured ? <RoofDrawing model={data} turn={28} label={"The roof of "+name}/> :
    <House size={30} aria-label="No measured roof"/>}</span>;
}

function CompareProperties({ids}:{ids:string[]}) {
  const {data,pending,error,retry}=useEvidence(ids.length>=2 ? ids.join(",") : undefined,readComparison);
  if (pending) return <Loading text="Comparing saved properties…"/>;
  if (error) return <Failure message={error} retry={retry}/>;
  if (!data) return <p>Choose two to four saved properties to compare.</p>;
  return <>
    <div className={"su-table-wrap "+ui.table} tabIndex={0} role="region" aria-label="Property comparison"><table className="su-compare-table">
      <thead><tr><th>Measurement</th>{data.map(({p})=>{
        const {street,place}=addressParts(p.address!.name);
        return <th key={p.address!.uuid}><OwnRoof p={p} name={street}/>
          <Link prefetch={false} href={"/reports/"+p.address!.uuid}>{street}</Link><small>{place}</small></th>;
      })}</tr></thead>
      <tbody>{metrics.map(([label,key,suffix])=>{
        const most=Math.max(0,...data.map(({p})=>p.metrics?.[key]??0));
        return <tr key={key}><th scope="row">{label}</th>{data.map(({p})=>{
          const value=p.metrics?.[key];
          // Solar marks are mostly unchecked, so they get no bar to compare by.
          return <td key={p.address!.uuid}>{unit(value,suffix,2)}{key!=="solar" && value!=null && value>0 && <i style={{width:value/most*100+"%"}}/>}</td>;
        })}</tr>;
      })}
        <tr><th scope="row">Indicative range</th>{data.map(({p,value})=><td key={p.address!.uuid}>
          {value?.available ? money(value.lowAud)+" – "+money(value.highAud) : "Unavailable"}</td>)}</tr>
        <tr><th scope="row">Addresses at pin</th>{data.map(({p})=><td key={p.address!.uuid}>{number(p.pinCount)}</td>)}</tr>
      </tbody>
    </table></div>
    <p className="su-meta">A dash means unknown. Each row has its own scale, starting at zero. Shared lots can have multiple addresses. Check each report before comparing units.</p>
  </>;
}

function link(item:SavedItem) {
  const params=new URLSearchParams(item.query);
  if (item.kind==="address") return "/reports/"+item.id;
  if (isPlace(item)) return briefUrl(item.id);
  if (item.kind==="site") return "/explore?view=sites&"+selectionFilters(params);
  return withQuery("/suburbs",subset(params,overviewKeys));
}
export default function Shortlist() {
  const {items,toggle,error}=useShortlist();
  const addresses=items.filter(item=>item.kind==="address");
  const places=items.filter(item=>item.kind==="suburb" || item.kind==="street");
  const searches=items.filter(item=>!isPlace(item));
  const [choice,choose]=useState<string[]>();
  const selected=choice?.filter(id=>addresses.some(a=>a.id===id))??addresses.slice(0,4).map(v=>v.id);
  const drop=(item:SavedItem)=><button className="su-icon" onClick={()=>toggle(item)} aria-label={"Remove "+item.label}><X size={18}/></button>;
  return <Shell active="Saved"><main className={"su-width su-profile su-shortlist "+ui.page}>
    <header className={ui.top}><h1>Saved</h1>
      <p>Saved in this browser only. Anyone using the same browser profile can see this list.</p>
      <nav aria-label="Saved lists">{[["Homes","properties",addresses.length],["Suburbs and streets","places",places.length],["Searches","searches",searches.length]].map(([text,id,n])=>
        <a key={id} href={"#"+id}>{text} <strong>{n}</strong></a>)}
        {items.some(isPlace) && <Link className={ui.weekly} href={weeklyUrl} prefetch={false}><CalendarDays size={16} aria-hidden/>Weekly digest</Link>}</nav>
    </header>
    {error && <p role="alert">{error}</p>}
    <Section id="properties" title="Homes" action={<Link className="su-button" href="/suburbs?coverage=installed">Find properties</Link>}>
      {addresses.length ? <>
        <ul className={ui.homes}>{addresses.map(item=>{
          const {street,place}=addressParts(item.label),on=selected.includes(item.id);
          return <li key={item.id} data-on={on}>
            <label className="su-check"><input type="checkbox" aria-label={"Compare "+item.label} checked={on} disabled={selected.length>=4 && !on}
              onChange={e=>choose(e.target.checked?[...selected,item.id]:selected.filter(k=>k!==item.id))}/>Compare</label>
            {drop(item)}
            <Link prefetch={false} href={link(item)}>{street}<small>{place}</small></Link>
            <BriefLink place={item.id} className="su-text su-brief-link"/>
          </li>;
        })}</ul>
        <h3 className={ui.side}>Side by side</h3>
        <CompareProperties ids={selected}/>
      </> : <p>Open a property report and choose Save property to start a list.</p>}
    </Section>
    <Section id="places" title="Suburbs and streets" action={<Link className="su-button" href="/brief" prefetch={false}>Local brief</Link>}>
      {places.length ? <ul className={ui.places}>{places.map(item=><li key={item.id}>
        <Link prefetch={false} href={link(item)}><Print s={{salCode:item.id.split(":")[0],name:item.label}}/>
          <strong>{item.label}</strong><small>{item.kind==="street" ? "Street" : "Suburb"}</small></Link>{drop(item)}
      </li>)}</ul> : <p>Save a suburb or street in Local brief to check for changes here.</p>}
    </Section>
    <Section id="searches" title="Searches" action={<Link className="su-button" href="/suburbs">Explore suburbs</Link>}>
      {searches.length ? <ul className={ui.searches}>{searches.map(item=>{
        const [title,...rest]=item.label.split(" · ");
        const Icon=item.kind==="site" ? ScanSearch : MapPinned;
        return <li key={item.id}><Link prefetch={false} href={link(item)}><Icon size={22} aria-hidden/>
          <span><strong>{title}</strong>{rest.length>0 && <small>{rest.join(" · ")}</small>}</span><ChevronRight size={18} aria-hidden/></Link>{drop(item)}</li>;
      })}</ul> : <p>Use Save search in Suburbs or Site explorer to keep a set of filters.</p>}
    </Section>
  </main></Shell>;
}
