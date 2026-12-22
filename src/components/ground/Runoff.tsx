import { ArrowDownRight, ChevronLeft, ChevronRight } from "lucide-react";
import type { Incoming } from "@/lib/ground/types";
import { areaRange, entryTotals, stopName } from "@/lib/ground/view";
import type { GroundControl } from "./useGround";

const display=(n:number)=>n.toLocaleString("en-AU",n>0 && n<.01 ? {maximumSignificantDigits:2} : {maximumFractionDigits:2});
const litres=(n:number)=>display(n)+" L";
const area=(n:number)=>display(n)+" m²";

function placement(areas?:readonly [number,number]) {
  if(!areas)return "Unavailable";
  if(areas[0]===areas[1])return area(areas[0]);
  return display(areas[0])+"–"+area(areas[1]);
}

function GridCheck({r}:{r:Incoming}) {
  const range=areaRange(r);
  if(!range)return <p className="gs-note">Ground gaps prevent the grid placement check.</p>;
  const [lo,hi]=range;
  const values=r.excessMm===0 ? placement(range) :
    lo===hi ? litres(lo*r.excessMm) : display(lo*r.excessMm)+"–"+litres(hi*r.excessMm);
  return <details className="gs-sensitivity">
    <summary><b>{values}</b> {lo===hi ? "at all four grid positions" : "across four grid positions"}</summary>
    <p>We moved the grid 1 m east, north and both ways. Across all four positions, <b>{placement(range)}</b> drained toward the lot.
      This only tests grid placement. Terrain errors and drains can also change the result.</p>
    {r.toBuildingL!=null && <p>Paths from {placement(areaRange(r,true))} reached a building footprint in these runs.</p>}
    <table><thead><tr><th>Shift</th><th>Area</th><th>At boundary</th></tr></thead>
      <tbody>{[{eastM:0,northM:0,contributingM2:r.contributingM2},...r.shifts].map(s=>
        <tr key={s.eastM+"/"+s.northM}><td>{[s.eastM && s.eastM+" m E",s.northM && s.northM+" m N"].filter(Boolean).join(" + ") || "Original"}</td>
          <td>{area(s.contributingM2)}</td><td>{litres(s.contributingM2*r.excessMm)}</td></tr>)}</tbody>
    </table>
  </details>;
}

export function Runoff({control,compact=false}:{control:GroundControl;compact?:boolean}) {
  const {data,set,entry}=control;
  const r=data?.runoff;
  if(!r)return <div className="gs-message" role="status">{data?.runoffUnavailable}
    {control.options.marginM===80 && <button type="button" onClick={()=>set({marginM:40})}>Try the 40 m window</button>}</div>;
  const upstream=r.upstream;
  const total=upstream ?? r;
  const limits=upstream && [
    upstream.terrainGaps && "missing terrain",
    upstream.reachedCellLimit && display(upstream.cellLimit)+" additional cells",
    upstream.reachedDistanceLimit && display(upstream.distanceLimitM)+" m from the centre",
  ].filter(Boolean);
  const index=r.entries.indexOf(entry);
  const cells=entry && entryTotals(entry,r).cells;
  const move=(i:number)=>set({entry:r.entries[i].id});
  const boundary=r.entries.filter(e=>e.atEdge).length;
  const shiftedEdge=r.shifts.some(s=>s.atEdge);
  const windows=[{marginM:r.marginM,contributingM2:r.contributingM2,atEdge:boundary>0},r.comparison]
    .filter(w=>w!=null).sort((a,b)=>a.marginM-b.marginM);
  return <section className="gs-flow" aria-label="Surrounding runoff">
    <form key={r.excessMm} onSubmit={e=>{
      e.preventDefault();
      const value=Number(new FormData(e.currentTarget).get("excess"));
      if(value!==r.excessMm)set({excessMm:value});
    }}>
      <label>Water after losses
        <span><input type="number" name="excess" inputMode="decimal" min="0" max="1000" step="any" defaultValue={r.excessMm} required/>mm</span>
      </label>
      <button type="submit">Apply</button>
    </form>
    <h3>{!r.entries.length ? "No paths enter in this grid" : r.excessMm===0 ? "Dry terrain paths" :
      litres(total.incomingL)+" could reach the lot"}</h3>
    <p className="gs-note">{area(total.contributingM2)} of surrounding ground × {r.excessMm} mm after losses. {!upstream && <>The grid extends about {r.marginM} m beyond the lot.</>}</p>
    {(!!boundary || control.options.upstream) && <div className="gs-upstream">
      <label><input type="checkbox" checked={!!control.options.upstream} onChange={e=>set({upstream:e.target.checked})}/>
        Trace farther upstream</label>
      {upstream && <p className="gs-note" role="status">{upstream.additionalCells ?
        <><b>+{area(upstream.contributingM2-r.contributingM2)}</b> shown in green. This total includes the {r.marginM} m window.</> :
        "No additional paths found."} {!!upstream.returnedCells && <>{display(upstream.returnedCells)} cells drain out of the window and back in.</>}</p>}
      {!!limits?.length && <p className="gs-message">Partial estimate. The search stopped at {limits.join(" and ")}.</p>}
    </div>}
    {upstream && <p className="gs-note">Grid shifts below cover the {r.marginM} m window only.</p>}
    <GridCheck r={r}/>
    {!r.entries.length && <p className="gs-message">All paths either stop or leave the window before entering this lot. This result cannot rule out flooding.</p>}
    {boundary>0 && !upstream && <p className="gs-message"><b>Study edge reached.</b> Orange marks show where contributing ground for {boundary} of {r.entries.length} paths reaches the window edge. More water could arrive from beyond it.</p>}
    {r.comparison ? <div className="gs-windows" role="group" aria-label="Compare study windows">
      {windows.map(w=><button type="button" key={w.marginM} onClick={()=>{if(w.marginM!==r.marginM)set({marginM:w.marginM});}} aria-pressed={w.marginM===r.marginM}>
        <span>{w.marginM} m window</span><b>{area(w.contributingM2)}</b>
        <small>{w.atEdge ? "Reaches edge" : "Inside window"}</small>
      </button>)}
    </div> : <p className="gs-note">Gaps in the surrounding terrain prevent an 80 m comparison.</p>}
    <div className="gs-estimate">
      <div><span>Entry points</span><b>{r.entries.length}</b></div>
      <div><span>To a footprint</span><b>{total.toBuildingL==null ? "Unknown" : litres(total.toBuildingL)}</b></div>
      <div><span>Grid size</span><b>{r.stepM} m</b></div>
    </div>
    {entry && <>
      <div className="gs-select">
        <button type="button" aria-label="Previous entry" onClick={()=>move(index-1)} disabled={index<=0}><ChevronLeft size={17}/></button>
        <select aria-label="Runoff entry" value={index} onChange={e=>move(Number(e.target.value))}>
          {r.entries.map((e,i)=><option key={e.id} value={i}>Path {i+1} · {area(entryTotals(e,r).areaM2)} · {litres(entryTotals(e,r).litres)}</option>)}
        </select>
        <button type="button" aria-label="Next entry" onClick={()=>move(index+1)} disabled={index>=r.entries.length-1}><ChevronRight size={17}/></button>
      </div>
      <div className="gs-route" aria-live="polite">
        <ArrowDownRight size={18} aria-hidden/>
        <strong>{stopName(entry.stop)}</strong>
        <span>{display(cells)} {cells===1 ? "cell" : "cells"}{entry.additionalCells ? " · extended" : entry.atEdge && " · window edge"}</span>
      </div>
      <p className="gs-note">The highlighted line follows the longest branch to this entry and stops at the first {({
        building:"mapped footprint.",exit:"lot exit.",tie:"tie between slopes.",low:"cell without a lower neighbour.",
      } as Record<string,string>)[entry.stop]}</p>
    </>}
    <details className="gs-counts">
      <summary>Where the {display(r.outsideCells)} exterior cells drain{upstream && " within "+r.marginM+" m"}</summary>
      <dl>
        <div><dt>Enter the lot</dt><dd>{display(r.contributingCells)}</dd></div>
        <div><dt>Leave the study window</dt><dd>{display(r.leavingCells)}</dd></div>
        <div><dt>Stop at low points, flats or ties</dt><dd>{display(r.stoppedCells)}</dd></div>
      </dl>
      <p>Each cell counts once. Paths stop when two downhill directions are equally steep.</p>
    </details>
    {!boundary && shiftedEdge && <p className="gs-message">Contributing ground reaches the window edge in a shifted grid.</p>}
    {!data.hasFootprint && <p className="gs-message">No verified building outline. Paths may cross structures.</p>}
    <p className="gs-note">{!compact && "Each exterior cell follows its steepest downhill neighbour. "}
      Water starts outside the lot. Drains, walls and flood depths are unknown. Keep this estimate separate from site rainfall.</p>
  </section>;
}
