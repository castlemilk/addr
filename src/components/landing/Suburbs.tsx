import Link from "next/link";
import Image from "next/image";
import { ArrowRight } from "lucide-react";
import { landscapeSrc } from "@/lib/community/landscapes";
import { morePlaces,places,placePage } from "@/lib/landing-places";
import { number } from "@/lib/suburbs/format";
import { stateNames } from "@/lib/suburbs/types";
import Reel from "../shell/Reel";
import styles from "./front.module.css";

export type Coverage={localities:number;installed:number;addresses:number;priced:number};
const all=[...morePlaces,...places];
const print=(sal:string,sizes:string)=><span><Image alt="" src={landscapeSrc(sal)} fill sizes={sizes} draggable={false}/></span>;

export default function Suburbs({coverage}:{coverage?:Coverage}) {
  return <section id="suburbs" className={styles.suburbs} aria-labelledby="suburbs-title">
    <div className={styles.heading}><div><h2 id="suburbs-title">{coverage ? "A page for each of "+number(coverage.localities)+" suburbs" : "A page for every suburb"}</h2>
      <p>People, homes, prices, land and what the council is up to.</p></div>
      <Link href="/suburbs" prefetch={false}>Browse Australia <ArrowRight size={18} aria-hidden/></Link></div>
    <Reel label="Suburbs" noun="suburbs here" width={290} strip={all.map(p=><span key={p.sal} className={styles.mini}>{print(p.sal,"80px")}</span>)}>
      {all.map(({sal,name,state})=><Link key={sal} className={styles.suburb} href={placePage(sal)} prefetch={false}>
        {print(sal,"300px")}<strong>{name}</strong><small>{stateNames[state]}</small></Link>)}
    </Reel>
  </section>;
}

/** How much of Australia addr has so far, from the installed snapshot. */
export function Reach({coverage}:{coverage:Coverage}) {
  return <dl className={styles.reach}>
      <div><dt>suburbs with a profile</dt><dd>{number(coverage.localities)}</dd></div>
      {coverage.priced>0 && <div><dt>with official house prices</dt><dd>{number(coverage.priced)}</dd></div>}
      <div><dt>with addresses to browse</dt><dd>{number(coverage.installed)}</dd></div>
      <div><dt>addresses</dt><dd>{number(coverage.addresses)}</dd></div>
    </dl>;
}
