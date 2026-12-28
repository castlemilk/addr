"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { ABOVE,SCANNED,ladder,rung } from "@/lib/scan/ladder";
import { bands,decisions,faces,openedPhotos,type Coverage } from "@/lib/scan/record";
import { squareName,squares } from "@/lib/scan/squares";
import { count,number } from "@/lib/suburbs/format";
import { Shell } from "../suburbs/Common";
import { Counts,Flow } from "../views/Charts";
import Rungs from "../views/Rungs";
import SquareMap from "../views/SquareMap";
import ui from "../views/views.module.css";

const share=(part:number,whole:number)=>whole ? (part/whole*100>=1 || part===0 ? Math.round(part/whole*100) : (part/whole*100).toFixed(1))+"%" : "—";
const opened=squares.filter(s=>s.opened);

/** The scan from its first photo to the roofs that a person has settled. `live` says the totals come from the installed register. */
export default function Scan({coverage:c,live}:{coverage:Coverage;live:boolean}) {
  const [step,setStep]=useState(3),[band,setBand]=useState(1);
  const [at,choose]=useState(()=>Math.max(0,squares.findIndex(s=>s.decided>0)));
  const here=squares[at],roofs=bands.strong+bands.mixed+bands.weak;
  return <Shell briefPlace={SCANNED}><main className="su-width">
    <header className={ui.title}>
      <h1>From {number(squares.length)} photos to a roof you can trust</h1>
      <p>The scan finished, with no square left behind. What’s left is the slower part: working out which shapes are right.</p>
    </header>
    <Rungs steps={ladder} at={rung(ABOVE)}/>

    <section className={ui.band} aria-labelledby="narrow-title">
      <h2 id="narrow-title">Every address, narrowing down</h2>
      <p>Mooroolbark’s numbered addresses. Pick a step for the reason.</p>
      <div className={ui.tools}><Flow label="Addresses by how much is known" at={step} choose={setStep} steps={[
        {label:"numbered addresses",value:c.numbered,note:"Every active, numbered address in the state’s register."},
        {label:"seen whole in the photos",value:c.scanned,note:number(c.numbered-c.scanned)+" run off the edge of what was scanned. Joining neighbouring photos brought back most of the others that did."},
        {label:"have a roof on the block",value:c.evidence,parts:[{value:c.agreement,tone:"good"},{value:c.evidence-c.agreement,tone:"part"}],
          note:"Green is one roof that the photo and a separate building map both put on this address. Blue has a roof on the block, but it’s shared, unclear, or only one source shows it."},
        {label:"had roof faces drawn, November 2026",value:faces.drawn,parts:[{value:faces.drawn-faces.uncertain,tone:"good"},{value:faces.uncertain,tone:"weak"}],
          note:"On "+number(faces.uncertain)+" of these, addr itself isn’t sure of the roof’s form. That’s "+share(faces.uncertain,faces.drawn)+". The outline can still be good when the faces aren’t."},
      ]}/></div>
      <p className={ui.source}>Vicmap Address and Property, with addr’s scan. {live ? "Counted from the installed register just now, except the last step." : "Counted on 21 November 2026."}</p>
    </section>

    <section className={ui.band} data-tint><div className={ui.even}>
      <div><h2>How strong is the evidence?</h2><p>{number(roofs)} roofs, sorted by what backs them up. It’s a reason to look, not a chance of being right.</p>
        <div className={ui.tools}><Flow label="Roofs by evidence" at={band} choose={setBand} steps={[
          {label:"strong",value:bands.strong,tone:"good",note:"A confident outline, a shape that holds together, and at least three lines seen in the photo."},
          {label:"mixed",value:bands.mixed,tone:"part",note:"The shape holds together, but something nags: a tree, a shadow, too few lines, or many corners."},
          {label:"weak",value:bands.weak,tone:"weak",note:"The shape fails a check, the photo cuts it off, or the model wasn’t confident."}]}/></div>
        <p className={ui.note}>There aren’t enough fully checked areas yet to say how often addr is right, so it doesn’t.</p></div>
      <div><h2>What’s been decided</h2><p>{number(decisions.reduce((sum,[,v])=>sum+v,0))} shapes in the {openedPhotos} photos someone has opened: {number(opened.length)} squares of this scan and {number(openedPhotos-opened.length)} other photos.</p>
        <div className={ui.tools}><Counts rows={decisions}/></div>
        <p className={ui.note}>Some were agreed by a rule and not by a person. addr keeps the two apart.</p></div>
    </div><p className={ui.source}>Roof inventory, September 2026.</p></section>

    <section className={ui.band} aria-labelledby="looked-title">
      <h2 id="looked-title">Where anyone has looked</h2><p>{number(opened.length)} of {number(squares.length)} squares have been opened.</p>
      <div className={ui.two}><SquareMap label="Squares opened by a reviewer" at={at} choose={choose} squares={squares.map(s=>({x:s.x,y:s.y,name:squareName(s),value:s.opened ? s.decided ? 1 : .6 : null}))}/>
        <div className={ui.stack} aria-live="polite"><h3>{squareName(here)}</h3>
          <Counts rows={[["Roofs",here.roofs],["Trees",here.trees],["Solar marks",here.solar]]}/>
          <p>{!here.opened ? "Nobody has opened this square." : here.decided ? count(here.decided,"shape has","shapes have")+" a decision." : "Opened, with nothing decided yet."}</p>
          <Link className="su-text" href={ABOVE} prefetch={false}>Compare squares <ArrowRight size={16} aria-hidden/></Link></div></div>
    </section>

    <section className={ui.band} data-tint aria-labelledby="zones-title">
      <h2 id="zones-title">Houses are easier than shops</h2><p>A row of shops under one long roof can’t be split from above, so addr leaves it for a person.</p>
      <div className={"su-table-wrap "+ui.tools}><table><thead><tr>{["Zone","Addresses","Roof on the block","One roof, both sources"].map(k=><th scope="col" key={k}>{k}</th>)}</tr></thead>
        <tbody>{c.zones.map(z=><tr key={z.name}><th scope="row">{z.name}</th><td>{number(z.total)}</td><td>{share(z.evidence,z.total)}</td><td>{share(z.agreement,z.total)}</td></tr>)}</tbody></table></div>
      <p className={ui.note}>Some of these groups are small, so read their shares loosely.</p>
    </section>
  </main></Shell>;
}
