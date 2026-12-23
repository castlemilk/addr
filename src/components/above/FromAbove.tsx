"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { ABOVE } from "@/lib/scan/ladder";
import { measures,squareName,squares,total,type Measure } from "@/lib/scan/squares";
import { number } from "@/lib/suburbs/format";
import { Section } from "../suburbs/Common";
import { Counts } from "../views/Charts";
import Pick from "../views/Pick";
import SquareMap from "../views/SquareMap";
import ui from "../views/views.module.css";

/** The scan on the suburb's own page. Only Mooroolbark has one. */
export default function FromAbove() {
  const [key,show]=useState<Measure>("trees");
  const [at,choose]=useState<number>();
  const here=at==null ? undefined : squares[at],{label,top,read}=measures[key];
  return <Section id="above" title="Mooroolbark from above" action={<Link className="su-text" href={ABOVE} prefetch={false}>Compare the squares <ArrowRight size={16} aria-hidden/></Link>}>
    <div className={ui.two}>
      <SquareMap label={label} at={at} choose={choose}
        squares={squares.map(s=>{const v=read(s);return {x:s.x,y:s.y,name:squareName(s),value:v==null ? null : v/top};})}/>
      <div className={ui.stack}>
        <Pick label="Show" value={key} choose={show} options={[["trees","Trees"],["roofs","Roofs"]]}/>
        <p>{label}, one square of aerial photo at a time. Bigger and yellower is more. A small dot has too few roofs to read.</p>
        <div aria-live="polite"><h3>{here ? squareName(here) : number(squares.length)+" squares"}</h3>
          <Counts rows={[["Roofs",here ? here.roofs : total(squares,"roofs")],["Trees",here ? here.trees : total(squares,"trees")]]}/></div>
        <p className="su-meta">addr scan, September 2026. Mostly unchecked.</p>
      </div>
    </div>
  </Section>;
}
