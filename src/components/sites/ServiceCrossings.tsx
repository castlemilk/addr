import { useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { changeQuery, format } from "@/lib/explorer/display";
import type { LineIndex, SiteQuery } from "@/lib/sites/types";
import styles from "./sites.module.css";

export const insetLabels:Record<string,string>={
  retained:"At least 1 m retained",below:"Below 1 m on every line",unavailable:"Inset unavailable",
};

type Props={index:LineIndex;query:SiteQuery};
const options=(index:LineIndex)=>index.options.map(s=><option value={s.layer} key={s.layer}>
  {s.label} · {format(s.sites)}
</option>);

function InsetOptions() {
  return <>
    <option value="">Any crossing</option>
    {Object.entries(insetLabels).map(([key,label])=><option key={key} value={key}>{label}</option>)}
  </>;
}

export function CrossingFilters({index,query}:Props) {
  const [layer,setLayer]=useState(query.utilityLayer??"");
  return <>
    <label>Service crossing
      <select name="utilityLayer" value={layer} onChange={e=>setLayer(e.target.value)}>
        <option value="">No requirement</option>
        {options(index)}
      </select>
      <small>Site counts across the district. Only provider lines crossing the interior count.</small>
    </label>
    {layer && <label>After a {index.insetM} m inset
      <select name="utilityInset" defaultValue={query.utilityInset??""}><InsetOptions/></select>
      <small>Checks how much of each line stays inside when the site edge moves inwards.</small>
    </label>}
  </>;
}

export function CrossingResults({index,query}:Props) {
  const layer=index.options.find(s=>s.layer===query.utilityLayer);
  if (!layer) return null;
  const choose=(values:Record<string,string|null>)=>changeQuery({
    ...values,theme:"utilities",detail:null,focus:null,site:null,panel:"results",
  });
  return <section className={styles.selectionSummary} aria-label="Service crossing filters">
    <strong>Service crossings</strong>
    <select aria-label="Provider line layer" value={layer.layer}
      onChange={e=>choose({utilityLayer:e.target.value,utilityInset:null})}>
      {options(index)}
    </select>
    <select aria-label="Inset test" value={query.utilityInset??""}
      onChange={e=>choose({utilityInset:e.target.value||null})}>
      <InsetOptions/>
    </select>
    <span>Retained means at least {index.minLineM} m of a line stays inside after a {index.insetM} m inset.</span>
    <small>District total · {format(layer.sites)} sites · {format(layer.retainedSites)} retained
      {layer.unavailableSites>0 && " · "+format(layer.unavailableSites)+" unavailable"}</small>
    <details className={styles.lineSource}>
      <summary>{layer.provider} · Local review</summary>
      <p>Dots mark addresses. A crossing covers the whole site and cannot establish legal rights or a connection.</p>
      <p>{layer.limitations}</p><p>{layer.credit}</p>
      <p>{layer.reuse} Retrieved {index.retrieved}.{layer.sourceDate && " Source edit "+layer.sourceDate+"."}</p>
      <a href={layer.url} rel="noreferrer" target="_blank">Layer source <ArrowUpRight size={14}/></a>
    </details>
  </section>;
}
