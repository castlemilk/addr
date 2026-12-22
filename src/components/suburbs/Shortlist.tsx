"use client";

import Link from "next/link";
import BriefLink from "../brief/BriefLink";
import { useState } from "react";
import { CalendarDays, X } from "lucide-react";
import { weeklyUrl } from "@/lib/brief/week";
import { addressParts } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { EvidenceRequestError,requestEvidence,useEvidence } from "@/lib/sites/client";
import { selectionFilters } from "@/lib/sites/types";
import { overviewKeys,subset,withQuery } from "@/lib/suburbs/links";
import { unit,number,money } from "@/lib/suburbs/format";
import type { Valuation } from "@/lib/suburbs/types";
import type { Property } from "./ReportEvidence";
import { Failure,Loading,Section,Shell } from "./Common";
import { briefUrl } from "@/lib/brief/model";
import { isPlace,useShortlist,type SavedItem } from "./Saved";

const metrics=[
  ["Lot area","lot"," m²"],["Frontage","frontage"," m"],["Mapped buildings","buildings",""],
  ["Building coverage","built","%"],["Slope","grade","%"],["Ground relief","relief"," m"],
  ["Canopy","canopy","%"],["Saved roof","savedRoof"," m²"],["Solar detections","solar",""],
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

function CompareProperties({ids}:{ids:string[]}) {
  const {data,pending,error,retry}=useEvidence(ids.length>=2 ? ids.join(",") : undefined,readComparison);
  if (pending) return <Loading text="Comparing saved properties…"/>;
  if (error) return <Failure message={error} retry={retry}/>;
  if (!data) return <p>Choose two to four saved properties to compare.</p>;
  return <>
    <div className="su-table-wrap" tabIndex={0} role="region" aria-label="Property comparison"><table className="su-compare-table">
      <thead><tr><th>Measurement</th>{data.map(({p})=><th key={p.address!.uuid}>
        <Link prefetch={false} href={"/reports/"+p.address!.uuid}>{addressParts(p.address!.name).street}</Link><br/>{addressParts(p.address!.name).place}
      </th>)}</tr></thead>
      <tbody>{metrics.map(([label,key,suffix])=><tr key={key}><th scope="row">{label}</th>
        {data.map(({p})=><td key={p.address!.uuid}>{unit(p.metrics?.[key],suffix,2)}</td>)}</tr>)}
        <tr><th scope="row">Indicative range</th>{data.map(({p,value})=><td key={p.address!.uuid}>
          {value?.available ? money(value.lowAud)+" – "+money(value.highAud) : "Unavailable"}</td>)}</tr>
        <tr><th scope="row">Addresses at pin</th>{data.map(({p})=><td key={p.address!.uuid}>{number(p.pinCount)}</td>)}</tr>
      </tbody>
    </table></div>
    <p className="su-meta">A dash means unknown. Shared lots can have multiple addresses. Check each report before comparing units.</p>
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
  const list=(records:SavedItem[])=><ul>{records.map(item=><li className="su-near" key={item.id}>
    {item.kind==="address" && <label className="su-check"><input type="checkbox" aria-label={"Compare "+item.label}
      checked={selected.includes(item.id)} disabled={selected.length>=4 && !selected.includes(item.id)}
      onChange={e=>choose(e.target.checked?[...selected,item.id]:selected.filter(k=>k!==item.id))}/></label>}
    <Link prefetch={false} href={link(item)}>{item.label}</Link>
    {item.kind==="address" && <BriefLink place={item.id} className="su-text su-brief-link"/>}
    <button className="su-icon" onClick={()=>toggle(item)} aria-label={"Remove "+item.label}><X size={18}/></button>
  </li>)}</ul>;
  return <Shell active="Saved"><main className="su-width su-profile su-shortlist">
    <h1>Saved places and searches</h1>
    <p>Saved in this browser only. Anyone using the same browser profile can see this list.</p>
    {items.some(isPlace) && <Link className="su-text" href={weeklyUrl} prefetch={false}>
      <CalendarDays size={16}/>Weekly digest
    </Link>}
    {error && <p role="alert">{error}</p>}
    <Section title="Properties" action={<Link className="su-button" href="/suburbs?coverage=installed">Find properties</Link>}>
      {addresses.length ? list(addresses) : <p>Open a property report and choose Save property to start a list.</p>}
    </Section>
    {!!addresses.length && <Section title="Compare properties"><CompareProperties ids={selected}/></Section>}
    <Section title="Suburbs and streets" action={<Link className="su-button" href="/brief" prefetch={false}>Local brief</Link>}>
      {places.length ? list(places) : <p>Save a suburb or street in Local brief to check for changes here.</p>}
    </Section>
    <Section title="Searches" action={<Link className="su-button" href="/suburbs">Explore suburbs</Link>}>
      {searches.length ? list(searches) : <p>Use Save search in Suburbs or Site explorer to keep a set of filters.</p>}
    </Section>
  </main></Shell>;
}
