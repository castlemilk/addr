"use client";

import { useState } from "react";
import { publicSite } from "@/lib/public/mode";
import { count,date,growth,money,number,period } from "@/lib/suburbs/format";
import type { Profile } from "@/lib/suburbs/types";
import { Facts } from "./Common";

type Month={frequency:string|null;period:string};
/** Where a period sits in a run of years, or of quarters. */
const slot=({frequency,period}:Month)=>frequency==="Q" ? Number(period.slice(0,4))*4+Math.ceil(Number(period.slice(5,7))/3)-1 : Number(period.slice(0,4));

const [WIDE,HIGH]=[640,210];
function Chart({market}:{market:Profile["market"]}) {
  const [focus,inspect]=useState<number>();
  const latest=market.length-1,at=focus??latest,selected=market[at];
  const start=slot(market[0]),slots=Math.max(4,slot(market[latest])-start+1),step=WIDE/slots,gap=Math.min(5,step*.18);
  const most=Math.max(...market.map(r=>r.value)),known=new Set(market.map(r=>slot(r)-start));
  const bar=(value:number)=>Math.max(3,value/most*(HIGH-6));
  // A label for about every eighth part of the width, counted back from the newest year.
  const every=Math.max(1,Math.ceil(market.length/8));
  return <div className="su-chart">
    <div className="su-section-title" aria-live="polite"><div><strong>{money(selected.value)}</strong>
      <span>{period(selected)}{selected.preliminary && " · Preliminary"}</span></div>
      <p>{selected.growth==null ? "Prior year unavailable" : growth(selected.growth)+" over one year"}</p></div>
    <svg viewBox={"0 0 "+WIDE+" "+(HIGH+30)} role="img" aria-label="Official house median in Australian dollars by period"
      onPointerLeave={e=>{if (e.pointerType==="mouse") inspect(undefined);}}>
      {Array.from({length:slots},(_,i)=>!known.has(i) && i<=slot(market[latest])-start &&
        <path key={i} className="su-gap" d={"M"+(i*step+gap)+" "+(HIGH-3)+"H"+((i+1)*step-gap)}/>)}
      {market.map((r,i)=>{
        const x=(slot(r)-start)*step;
        return <g key={r.period} data-on={i===at} onPointerEnter={()=>inspect(i)} onClick={()=>inspect(i)}>
          <rect className="su-reach" x={x} y={0} width={step} height={HIGH}/>
          <rect x={x+gap/2} y={HIGH-bar(r.value)} width={Math.max(1.5,step-gap)} height={bar(r.value)} rx={Math.min(7,step/5)}/>
          {(latest-i)%every===0 && <text x={x+step/2} y={HIGH+23} textAnchor="middle">{r.period.slice(0,4)}</text>}
        </g>;
      })}
      <path className="su-floor" d={"M0 "+HIGH+"H"+WIDE}/>
    </svg>
    {market.length>1 && <input type="range" className="su-years" min={0} max={latest} step={1} value={at} aria-label="House median by period"
      aria-valuetext={period(selected)+", "+money(selected.value)} onChange={e=>inspect(Number(e.target.value))}/>}
    <details><summary>{market.length===1 ? "1 observation" : "All "+count(market.length,"observation")}</summary>
      <div className="su-table-wrap"><table><thead><tr><th>Period</th><th>House median</th><th>Annual change</th><th>Retrieved</th></tr></thead>
        <tbody>{market.slice().reverse().map(r=><tr key={r.period}><td>{period(r)}{r.preliminary && " · Preliminary"}</td>
          <td>{money(r.value)}</td><td>{growth(r.growth)}</td><td>{date(r.fetchedAt)}</td></tr>)}</tbody></table></div>
    </details>
  </div>;
}

export function HouseMedians({data}:{data:Profile}) {
  const {suburb:s,market,release}=data;
  const source=release.sources.find(src=>src.id===market.at(-1)?.source);
  return market.length ? <>
    <Chart market={market}/>
    <p className="su-meta">{source?.attribution} · {s.frequency==="Q" ? "Quarterly" : "Annual"} · AUD, from zero. A dashed line marks a missing period.</p>
  </> : <p className="su-note">No eligible official house price series is available for {s.name}.</p>;
}

export default function Market({data}:{data:Profile}) {
  const {suburb:s,listings}=data;
  return <div className="su-split">
    <div className="su-block">
      <h3>Official house medians</h3>
      <HouseMedians data={data}/>
    </div>
    <div className="su-block">
      <h3>{publicSite ? "Housing costs" : "Housing costs and supply"}</h3>
      <Facts rows={[
        ["Median weekly rent · 2021",money(s.medianRent)],
        ["Median monthly mortgage · 2021",money(data.census.median_monthly_mortgage)],
        ...(publicSite ? [] : [["Observed listings",listings ? number(listings.observed_listings) : "Unavailable"],
          ["Listing snapshot",listings ? date(listings.snapshot_date) : "—"]] as [string,string][]),
      ]}/>
      <p className="su-meta">Rent and mortgage figures come from the Census.{!publicSite && " Listing counts cover observed ads only. Counts below three are withheld."}</p>
      <p className="su-meta">A suburb median describes a market. Individual properties need separate sales evidence.</p>
    </div>
  </div>;
}
