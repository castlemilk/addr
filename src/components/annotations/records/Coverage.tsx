"use client";

import { Fragment, useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { recordQuery } from "../../../lib/records/client";
import { coverageTotals, type AddressCoverage } from "../../../lib/records/coverage";

export default function Coverage({records,total}:{records:AddressCoverage[];total:number}) {
  const groups = useMemo(()=>coverageTotals(records),[records]);
  const [expanded,setExpanded] = useState("");
  const open = groups.reduce((n,g)=>n+g.open,0);
  return <details className="pr-coverage">
    <summary>Coverage by dimension · {open.toLocaleString("en-AU")} {open===1 ? "field" : "fields"} with no value yet</summary>
    <p>Based on {records.length} of {total} {total===1 ? "address" : "addresses"} in this queue.
      {" "}A check fills a blank when its observation is approved. Optional fields can stay blank.</p>
    <table>
      <thead><tr><th scope="col">Dimension</th><th scope="col">Source</th><th scope="col">Filled by checks</th><th scope="col">No value yet</th></tr></thead>
      <tbody>{groups.map(g=>{
        const count = g.source+g.filled+g.open;
        const showing = expanded===g.id;
        return <Fragment key={g.id}>
          <tr data-dimension={g.id}>
            <th scope="row">
              {g.open ? <button type="button" aria-expanded={showing} onClick={()=>setExpanded(showing ? "" : g.id)}>
                {showing ? <ChevronDown size={14}/> : <ChevronRight size={14}/>}{g.name}
              </button> : g.name}
              {count>0 && <span className="pr-coverage-bar" aria-hidden="true">
                <i style={{width:100*g.source/count+"%"}}/><i style={{width:100*g.filled/count+"%"}}/>
              </span>}
            </th>
            <td>{g.source}</td><td>{g.filled}</td><td>{g.open}</td>
          </tr>
          {showing && <tr><td colSpan={4}><div className="pr-coverage-links">
            {g.addresses.map(a=><a key={a.uuid} href={recordQuery(a.uuid)+"&gaps="+encodeURIComponent(g.id)}>
              <span>{a.name}</span><strong>{a.count} {a.count===1?"field":"fields"}</strong><ChevronRight size={15}/></a>)}
          </div></td></tr>}
        </Fragment>;
      })}</tbody>
    </table>
  </details>;
}
