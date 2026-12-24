"use client";

import Link from "next/link";
import { X } from "lucide-react";
import { publicSite } from "@/lib/public/mode";
import { useEvidence } from "@/lib/evidence-client";
import { field,isSal,measures,type Comparison,type Measure } from "@/lib/suburbs/types";
import { compareUrl,suburbPath } from "@/lib/suburbs/links";
import { metric,period,zone } from "@/lib/suburbs/format";
import { Failure,Loading,PlacePicker } from "./Common";

export function codesFrom(value:string|null,base?:string) {
  return Array.from(new Set([base??"",...(value??"").split(",")].filter(isSal))).slice(0,6);
}
export function toggleCode(codes:string[],sal:string) {
  return (codes.includes(sal) ? codes.filter(k=>k!==sal) : [...codes,sal]).slice(0,6);
}
const labels:Partial<Record<Measure,string>>={income:"Household income / week",rent:"Rent / week",price:"House price",amenities:"Amenity score / 100"};

export default function Compare({codes,change,version,base,from=""}:{codes:string[];change:(codes:string[])=>void;version:string;base?:string;from?:string}) {
  const {data,pending,error,retry}=useEvidence<Comparison>(codes.length>=2 ? compareUrl(codes,version) : undefined);
  return <div className="su-compare">
    <div className="su-section-title">
      <h3>{codes.length<2 ? "Choose a second suburb" : "Compare suburbs"}</h3>
      {codes.length<6 && <PlacePicker exclude={codes} choose={s=>change([...codes,s.salCode])}/>}
    </div>
    {pending && <Loading/>}
    {error && <Failure message={error} retry={retry}/>}
    {data && <>
      <div tabIndex={0} className="su-table-wrap" role="region" aria-label="Suburb comparison">
        <table className="su-compare-table"><thead><tr><th scope="col">Measure</th>
          {data.results.map(s=><th scope="col" key={s.salCode}>
            <Link prefetch={false} href={suburbPath(s,from,codes.join(","))}>{s.name} · {s.state}</Link>
            {s.salCode!==base && <button className="su-icon" aria-label={"Remove "+s.name} onClick={()=>change(toggleCode(codes,s.salCode))}><X size={14}/></button>}
          </th>)}
        </tr></thead>
        <tbody>
          <tr><th scope="row">Price period</th>{data.results.map(s=><td key={s.salCode}>{period(s)}</td>)}</tr>
          {(Object.keys(measures) as Measure[]).filter(k=>k!=="properties" || !publicSite).map(k=>{
            const top=Math.max(...data.results.map(s=>Math.abs(s[field[k]]??0)));
            return <tr key={k}>
              <th scope="row">{labels[k]??measures[k]}</th>
              {data.results.map(s=>{
                const value=s[field[k]];
                // Prices from different periods don't share a scale.
                const bar=value!=null && top>0 && (data.samePeriod || (k!=="price" && k!=="growth"));
                return <td key={s.salCode}>{metric(k,value)}
                  {bar && <i aria-hidden data-below={value<0} style={{width:Math.abs(value)/top*100+"%"}}/>}</td>;
              })}
            </tr>;
          })}
          <tr><th scope="row">Dominant zone</th>{data.results.map(s=><td key={s.salCode}>{s.zone ? zone(s.zone) : "—"}</td>)}</tr>
          {!publicSite && <tr><th scope="row">Mapped lots</th>{data.results.map(s=><td key={s.salCode}>{s.sites.toLocaleString("en-AU")}</td>)}</tr>}
        </tbody></table>
      </div>
      {data.notes.map(n=><p key={n} className="su-meta">{n}</p>)}
    </>}
  </div>;
}
