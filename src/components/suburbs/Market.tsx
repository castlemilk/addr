"use client";

import { useState } from "react";
import { count,date,growth,money,number,period } from "@/lib/suburbs/format";
import type { Profile } from "@/lib/suburbs/types";
import { Facts } from "./Common";

function Chart({market}:{market:Profile["market"]}) {
  const [focus,inspect]=useState<number>();
  const latest=market.length-1;
  const selected=market[focus??latest];
  const values=market.map(r=>r.value);
  const step=Math.max(25000,Math.ceil((Math.max(...values)-Math.min(...values))/100000)*25000);
  const floor=Math.max(0,Math.floor(Math.min(...values)/step)*step-step);
  const top=Math.ceil(Math.max(...values)/step)*step+step;
  const range=top-floor;
  const times=market.map(r=>Date.parse(r.period));
  const x=(i:number)=>market.length===1 ? 324 : 68+(times[i]-times[0])/(times[latest]-times[0])*544;
  const y=(i:number)=>177-152*(values[i]-floor)/range;
  const path=market.map((v,i)=>(!i || (times[i]-times[i-1])/86400000>(v.frequency==="A"?367:93)?"M":"L")+x(i)+","+y(i)).join(" ");
  const selectedX=x(focus??latest);
  return <div className="su-chart">
    <div className="su-section-title"><div><strong>{money(selected.value)}</strong>
      <span>{period(selected)}{selected.preliminary && " · Preliminary"}</span></div>
      <p>{selected.growth==null ? "Prior year unavailable" : growth(selected.growth)+" over one year"}</p></div>
    <svg viewBox="-48 -4 712 222" role="img" aria-label="Official house median in Australian dollars by period"
      onPointerLeave={e=>{if (e.pointerType==="mouse") inspect(undefined);}}>
      {[0,.25,.5,.75,1].map(v=><g key={v}>
        <line x1="64" x2="618" y1={177-152*v} y2={177-152*v} stroke="#dcdcec"/>
        <text x="55" y={182-152*v} textAnchor="end">{"$"+number((floor+range*v)/1000,1)+"k"}</text>
      </g>)}
      <path d={path} fill="none" stroke="#1c1a45" strokeWidth="3.2" strokeLinejoin="round"/>
      <line x1={selectedX} x2={selectedX} y1="17" y2="177" stroke="#8f8bc9" strokeDasharray="4 4"/>
      {market.map((r,i)=><g key={r.period} onPointerEnter={()=>inspect(i)} onClick={()=>inspect(i)}>
        <circle cx={x(i)} cy={y(i)} r={(focus??latest)===i?6:3.5} fill="#1c1a45" stroke="white" strokeWidth={1.5}/>
        {(i===latest || x(latest)-x(i)>56 && (i%Math.ceil(market.length/7)===0)) &&
          <text x={x(i)} y="202" textAnchor="middle">{r.period.slice(0,4)}</text>}
        <rect x={x(i)-Math.min(16,270/market.length)} y="10" width={Math.min(32,540/market.length)} height="172" fill="transparent"/>
      </g>)}
    </svg>
    {market.length>1 && <input type="range" className="su-years" min={0} max={latest} step={1} value={focus??latest} aria-label="House median by period"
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
    <p className="su-meta">{source?.attribution} · {s.frequency==="Q" ? "Quarterly" : "Annual"} · AUD. Gaps indicate missing periods.</p>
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
      <h3>Housing costs and supply</h3>
      <Facts rows={[
        ["Median weekly rent · 2021",money(s.medianRent)],
        ["Median monthly mortgage · 2021",money(data.census.median_monthly_mortgage)],
        ["Observed listings",listings ? number(listings.observed_listings) : "Unavailable"],
        ["Listing snapshot",listings ? date(listings.snapshot_date) : "—"],
      ]}/>
      <p className="su-meta">Rent and mortgage figures come from the Census. Listing counts cover observed ads only. Counts below three are withheld.</p>
      <p className="su-meta">A suburb median describes a market. Individual properties need separate sales evidence.</p>
    </div>
  </div>;
}
