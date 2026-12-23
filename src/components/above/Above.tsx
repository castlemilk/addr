"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight,Download } from "lucide-react";
import { csv,download } from "@/lib/explorer/display";
import { SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { ABOVE,SCANNED,ladder,rung } from "@/lib/scan/ladder";
import { ENOUGH,full,measures,parts,quarters,rate,squareName,squares,strips,total,type Measure,type Part,type Square } from "@/lib/scan/squares";
import { number } from "@/lib/suburbs/format";
import { Facts,Shell } from "../suburbs/Common";
import { Columns,Counts,Finding,Scatter,Spread } from "../views/Charts";
import Pick from "../views/Pick";
import Rungs from "../views/Rungs";
import SquareMap from "../views/SquareMap";
import ui from "../views/views.module.css";

export type Depth={label:string;value:number};

const groups=quarters(),lines=strips();
const guide=groups.map((q):[number,number]=>[total(q,"roofs")/q.length,total(q,"trees")/q.length]);
const [fewest,most]=[groups[0],groups[groups.length-1]];
const each=(list:Square[],key:"roofs"|"trees")=>Math.round(total(list,key)/list.length);
const [west,east]=[lines.slice(0,4).flat(),lines.slice(-4).flat()];

function exportSquares() {
  download(csv([["square_x","square_y","roofs","trees","solar_marks","opened_by_reviewer","shapes_decided"],
    ...squares.map(s=>[s.x,s.y,s.roofs,s.trees,s.solar,s.opened ? "yes" : "no",s.decided])]),"addr-mooroolbark-squares.csv","text/csv;charset=utf-8");
}

/** `home` is the square that holds the sample address. */
export default function Above({home,depth,localities}:{home:number;depth:Depth[];localities?:number}) {
  const [key,show]=useState<Measure>("trees");
  const [part,narrow]=useState<Part>("all");
  const [at,choose]=useState(()=>Math.max(0,squares.findIndex(s=>s.x===14 && s.y===12)));
  const [kept,keep]=useState(home);
  const [line,setLine]=useState(Math.max(0,lines.length-3));
  const measure=measures[key],here=squares[at],value=measure.read(here),other=kept!==at ? squares[kept] : undefined;
  const inside=full.filter(parts[part].has);
  const title=(i:number)=>i===home ? "The square with number 27" : squareName(squares[i]);
  const onChart=full.indexOf(here);

  return <Shell briefPlace={SCANNED}><main className="su-width">
    <header className={ui.title}>
      <h1>Mooroolbark from above</h1>
      <p>addr read {number(squares.length)} squares of aerial photo and marked {number(total(squares,"roofs"))} roofs, {number(total(squares,"trees"))} trees
        and {number(total(squares,"solar"))} possible solar arrays. People have checked very few of them. Trust the pattern more than any one square, and don’t trust the solar yet.</p>
    </header>
    <Rungs steps={ladder} at={rung(ABOVE)}/>

    <section className={ui.band} aria-labelledby="squares-title">
      <h2 id="squares-title">Pick a square</h2>
      <p>Each one is about 240 m across.</p>
      <div className={ui.row+" "+ui.tools}>
        <Pick label="Show" value={key} choose={show} options={[["trees","Trees"],["roofs","Roofs"],["solar","Solar marks"]]}/>
        <Pick label="Part of the suburb" value={part} choose={narrow} options={(Object.keys(parts) as Part[]).map(k=>[k,parts[k].name] as const)}/>
      </div>
      <div className={ui.two}>
        <div>
          <SquareMap label={measure.label} at={at} choose={choose} pin={squares[home]} lit={part==="all" ? undefined : i=>parts[part].has(squares[i])}
            squares={squares.map(s=>{const v=measure.read(s);return {x:s.x,y:s.y,name:squareName(s),value:v==null ? null : v/measure.top};})}/>
          <p className={ui.key}><span><i style={{background:"#575196"}}/>Fewer</span><span><i style={{background:"#ffd21f"}}/>More</span>
            <span><i data-dot/>{key==="roofs" ? "No roofs" : "Fewer than "+ENOUGH+" roofs"}</span><span><i data-ring/>27 Cambridge Road</span></p>
        </div>
        <div className={ui.stack} aria-live="polite">
          <h3>{title(at)}</h3>
          <Spread label={measure.label} value={value} format={measure.format} noun="squares" values={squares.map(measure.read).filter(v=>v!=null)}/>
          {value==null && <p className={ui.note}>Only {here.roofs} {here.roofs===1 ? "roof" : "roofs"} here, too few to compare.</p>}
          {other ? <div className="su-table-wrap"><table>
            <thead><tr><th scope="col">Counted</th><th scope="col">{title(at)}</th><th scope="col">{title(kept)}</th></tr></thead>
            <tbody>{([["Roofs","roofs"],["Trees","trees"],["Solar marks","solar"]] as const).map(([name,k])=>
              <tr key={k}><th scope="row">{name}</th><td>{number(here[k])}</td><td>{number(other[k])}</td></tr>)}</tbody></table></div> :
            <Counts rows={[["Roofs",here.roofs],["Trees",here.trees],["Solar marks",here.solar]]}/>}
          <div className={ui.row}>
            <button type="button" className="su-button su-small" disabled={kept===at} onClick={()=>keep(at)}>Keep this one to compare</button>
            {at!==home && <button type="button" className="su-text" onClick={()=>choose(home)}>Go to number 27</button>}
          </div>
          <Facts rows={[[parts[part].name+", trees for each roof",inside.length ? rate(inside,"trees").toFixed(2) : "—"],
            ["Opened by a reviewer",here.opened ? here.decided+" shapes decided" : "Not yet"]]}/>
        </div>
      </div>
      <p className={ui.source}>addr scan of Mooroolbark, September 2026. Counts are estimates and mostly unchecked.
        {" "}<button type="button" className="su-text" onClick={exportSquares}><Download size={15} aria-hidden/>All squares as CSV</button></p>
    </section>

    <section className={ui.band} data-tint>
      <Finding title="Where there are more roofs, each one has fewer trees" basis={number(full.length)+" squares with "+ENOUGH+" roofs or more"}
        caution="Squares on the edge are partly outside the suburb. One big gum and one small shrub both count as one crown."
        chart={<Scatter label="Roofs and trees in each square" at={onChart<0 ? undefined : onChart} choose={i=>choose(squares.indexOf(full[i]))} guide={guide}
          x={{label:"Roofs in the square",ticks:[0,25,50,75,100],max:112}} y={{label:"Trees in the square",ticks:[0,20,40,60,80],max:92}}
          points={full.map(s=>({name:squareName(s),x:s.roofs,y:s.trees,faint:!parts[part].has(s)}))}/>}>
        <p>The quarter with the fewest roofs has about {each(fewest,"roofs")} roofs and {each(fewest,"trees")} trees in a square. The quarter with the most has {each(most,"roofs")} roofs
          and {each(most,"trees")} trees. So the trees for each roof fall from {rate(fewest,"trees").toFixed(2)} to {rate(most,"trees").toFixed(2)}. Pick a dot to find its square above.</p>
      </Finding>
    </section>

    <section className={ui.band}>
      <Finding flip title="The solar count isn’t ready to use" basis="Five photos that a person checked in September 2026"
        caution="Five photos is a small test. It’s enough to hold the figure back, and too few to say how wrong it is."
        chart={<div className={ui.stack}><h3>In the five checked photos</h3><Counts max={23} rows={[["Marked as solar",23],["Really solar",3]]}/></div>}>
        <p>Only 3 of 23 marks were real panels. The model sometimes takes a whole roof for a panel, so addr says “marks” and never adds them up as solar homes.</p>
      </Finding>
    </section>

    <section className={ui.band} data-tint>
      <Finding title="The east has far more solar marks. Is that real?" basis={lines.length+" strips running north to south, each with 100 roofs or more"}
        caution="It could be solar. It could also be a newer kind of roof that fools the model. A person has to look to know."
        chart={<Columns label="Solar marks for every 100 roofs, from west to east" at={line} choose={setLine} ends={["West","East"]}
          values={lines.map((list,i)=>({name:"for every 100 roofs in strip "+(i+1)+", which has "+number(total(list,"roofs"))+" roofs",
            value:rate(list,"solar")*100,text:String(Math.round(rate(list,"solar")*100))}))}/>}>
        <p>Marks climb from {Math.round(rate(west,"solar")*100)} for every 100 roofs in the four western strips to {Math.round(rate(east,"solar")*100)} in the four eastern ones.</p>
      </Finding>
    </section>

    {depth.length>0 && localities && <section className={ui.band} aria-labelledby="depth-title">
      <div className={ui.head}><div><h2 id="depth-title">Every suburb has a page. This one has the most.</h2>
        <p>How many of Australia’s {number(localities)} suburbs and localities have each reading. A gap stays a gap.</p></div>
        <Link className="su-button" href="/suburbs" prefetch={false}>Browse Australia</Link></div>
      <Counts max={localities} rows={depth.map(row=>[row.label,row.value])}/>
    </section>}

    <section className={ui.band}>
      <div className={ui.onward}>
        {([["/reports/"+SAMPLE_ADDRESS.uuid,"27 Cambridge Road","The home in the ringed square, measured roof to fence."],
          ["/explore?view=sites","Find a block that fits","Search Mooroolbark by slope, trees, land and planning."],
          ["/suburbs/vic/mooroolbark","Mooroolbark on paper","People, homes, prices and what the council is up to."]]).map(([href,name,text])=>
          <Link key={href} href={href} prefetch={false}><h3>{name}</h3><p>{text}</p><ArrowRight size={20} aria-hidden/></Link>)}
      </div>
    </section>
  </main></Shell>;
}
