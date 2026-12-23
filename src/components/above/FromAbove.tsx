"use client";

import { useMemo,useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { ABOVE } from "@/lib/scan/ladder";
import { squareName,squares,total } from "@/lib/scan/squares";
import { count,number } from "@/lib/suburbs/format";
import { Section } from "../suburbs/Common";
import Pick from "../views/Pick";
import Towers from "../views/Towers";
import ui from "../views/views.module.css";

const kinds={trees:["Trees","Where the trees are","tree crowns"],roofs:["Roofs","Where the roofs are","roofs"]} as const;
type Kind=keyof typeof kinds;

/** The scan on the suburb's own page. Only Mooroolbark has one. */
export default function FromAbove() {
  const [kind,show]=useState<Kind>("trees"),[at,choose]=useState<number>();
  const towers=useMemo(()=>squares.map(s=>({x:s.x,y:s.y,name:squareName(s),value:s[kind]})),[kind]);
  const here=at==null ? undefined : squares[at],[,title,things]=kinds[kind];
  return <Section id="above" title={title} tone="sky" split>
    <div className={ui.stack}>
      <p>Each tower is the number of {things} addr found on that square of aerial photo. Press one to read it.</p>
      <Pick label="Show" value={kind} choose={show} options={Object.entries(kinds).map(([key,[name]])=>[key as Kind,name])}/>
      <p aria-live="polite">{here ? <><strong className={ui.reading}>{number(here[kind])}</strong> in {squareName(here).toLowerCase()}, with {kind==="trees" ? count(here.roofs,"roof") : count(here.trees,"tree")}</> :
        <><strong className={ui.reading}>{number(total(squares,kind))}</strong> marked in {number(squares.length)} squares</>}</p>
      <p><Link className="su-text" href={ABOVE} prefetch={false}>See and compare every square <ArrowRight size={16} aria-hidden/></Link></p>
      <p className="su-meta">addr scan, September 2026. Mostly not yet checked by a person.</p>
    </div>
    <Towers label={title} squares={towers} kind={kind} at={at} choose={choose}/>
  </Section>;
}
