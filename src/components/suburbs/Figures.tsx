import type { ReactNode } from "react";
import { percent } from "@/lib/suburbs/format";
import ui from "./figures.module.css";

export type Value=number|null|undefined;
export const known=(values:[string,Value][])=>values.filter((row):row is [string,number]=>row[1]!=null && row[1]>0);

/** One bar split between parts of a whole. What the source leaves out stays blank, and the key says so. */
export function Share({label,parts,rest}:{label:string;parts:[string,Value][];rest:string}) {
  const rows=known(parts);
  const left=100-rows.reduce((sum,[,value])=>sum+value,0);
  if (!rows.length) return null;
  return <figure className={ui.share} aria-label={label}>
    <div aria-hidden>{rows.map(([name,value],i)=><i key={name} data-part={i} style={{flexGrow:value}}/>)}
      {left>.5 && <i data-part="rest" style={{flexGrow:left}}/>}</div>
    <ul>{rows.map(([name,value],i)=><li key={name} data-part={i}><strong>{percent(value)}</strong> {name}</li>)}
      {left>.5 && <li data-part="rest"><strong>{percent(left)}</strong> {rest}</li>}</ul>
  </figure>;
}

export function Bars({values}:{values:[string,Value][]}) {
  return <dl className="su-bars">{values.map(([label,value])=><div key={label}>
    <dt>{label}</dt><dd><span>{value!=null && <i style={{width:Math.max(0,Math.min(100,value))+"%"}}/>}</span>{percent(value)}</dd>
  </div>)}</dl>;
}

export function Figure({value,label,note}:{value:string;label:string;note:ReactNode}) {
  return <div className={ui.figure} data-missing={value==="—"}>
    <strong>{value==="—" ? "Not available" : value}</strong><span>{label}</span><small>{note}</small></div>;
}
