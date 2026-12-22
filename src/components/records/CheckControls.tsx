"use client";

import Link from "next/link";
import { ArrowUpRight, RefreshCw } from "lucide-react";
import { explorerLink } from "../../lib/explorer/street";
import { FIELDWORK_URL } from "../../lib/fieldwork-url";
import { recordQuery } from "../../lib/records/client";
import { formatReading, methods, type Method } from "../../lib/records/types";
import type { MapChecks } from "./useMapChecks";

export default function CheckControls({control,address}:{control:MapChecks;address:{uuid:string;id:number}}) {
  const {active,set,selected,data,pending,error,refresh,key} = control;
  const approved = selected?.reviewed;
  return <section className="property-checks" aria-label="Fieldwork checks">
    <div><label><input type="checkbox" checked={active} onChange={e=>set(e.target.checked)}/>Fieldwork checks</label>
      <Link prefetch={false} href={explorerLink(address)+"&record=1"}>Property record <ArrowUpRight size={14}/></Link></div>
    {control.height?.applied && <p>Applied roof peak · {formatReading(control.height,control.height.applied.value)}</p>}
    {active && <>
      {pending && <p role="status">Looking up shared checks…</p>}
      {error && <p role="alert">{error}</p>}
      {data && (data.fieldwork!=="connected" ? <p role="status">{data.notes[0]}</p> :
        !data.readings.length ? <p role="status">No checks shared for the current source.</p> :
          <>
            <select aria-label="Shared observation" value={selected?.key || ""} onChange={e=>set(true,e.target.value)}>
              {!selected && <option value="">Choose a current check</option>}
              {data.readings.map(r=><option key={r.key} value={r.key}>{r.label} · {r.subject}</option>)}
            </select>
            {key && !selected && <p role="status">That check is no longer shared for this source.</p>}
            {selected && approved && <>
              <p className="property-check-value"><strong>{formatReading(selected,approved.value)}</strong>
                {selected.applied ? "Applied · source "+formatReading(selected) : approved.confirmed ? "Confirmed" : "Source · "+formatReading(selected)}</p>
              <p>{methods[approved.method as Method]} · {approved.observedOn} · r{approved.revision}</p>
              <p>{approved.geometry ? "Observed "+approved.geometry.type.toLowerCase() :
                selected.geometry ? "Source position · no separate field location" : "Property level · no position recorded"}</p>
            </>}
          </>)}
      <div><a href={FIELDWORK_URL+recordQuery(selected?.applied?.sourceUuid ?? address.uuid,selected?.key)}>Open in Fieldwork <ArrowUpRight size={13}/></a>
        <button onClick={refresh} disabled={pending}><RefreshCw size={13}/>Refresh</button></div>
    </>}
  </section>;
}
