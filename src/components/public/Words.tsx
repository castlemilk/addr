import type { ReactNode } from "react";
import { owner,said } from "@/lib/public/owner";
import { Shell } from "../suburbs/Common";
import styles from "./words.module.css";

/** Who runs addr, linked to their own site. */
export const Runner=()=>owner.name && owner.site ? <a href={owner.site} target="_blank" rel="noreferrer">{owner.name}</a> : said("name");
export const Contact=()=>owner.contact ? <a href={"mailto:"+owner.contact}>{owner.contact}</a> : said("contact");

/** A page of plain text: privacy, terms and credits. */
export default function Words({title,lead,children,dated}:{title:string;lead:string;children:ReactNode;dated?:boolean}) {
  return <Shell active=""><main className={"su-width "+styles.words}>
    <header><h1>{title}</h1><p>{lead}</p>
      {dated && <small>In effect from {owner.from ? new Intl.DateTimeFormat("en-AU",{dateStyle:"long",timeZone:"UTC"}).format(new Date(owner.from)) : said("from")}</small>}</header>
    {children}
  </main></Shell>;
}
export const Part=({title,children}:{title:string;children:ReactNode})=><section><h2>{title}</h2><div>{children}</div></section>;
