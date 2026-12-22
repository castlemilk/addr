import type { Shape } from "../explorer/types";
import type { Grid, ShadeDuration, StudyResult } from "./types";

export function gridIndex(grid:Pick<Grid,"rows"|"cols"|"step"|"west"|"north">,east:number,north:number) {
  const x=Math.floor((east-grid.west)/grid.step), y=Math.floor((grid.north-north)/grid.step);
  return x>=0 && x<grid.cols && y>=0 && y<grid.rows ? x+y*grid.cols : undefined;
}

export const palettes={
  flood:["#dce7db","#a4f6ed","#41dfef","#19b9f6","#0688ec","#2352cb","#202685"],
  heat:["#253362","#7856a8","#b4688f","#ef8a69","#f8aa4a","#ffcd4f","#fff47d"],
  wind:["#3b276d","#494a9e","#326cbe","#188eb0","#19bfa8","#73e6b2","#e2ffaa"],
};

export function pathOf(rings:Shape) {
  return rings.map(ring=>"M"+ring.map(([x,y])=>Number(x.toFixed(2))+","+Number(y.toFixed(2))).join("L")+"Z").join("");
}

export type Daylight = "addedShade" | "directSun" | "newShade";
export type DaylightLayer = { kind:Daylight; duration:ShadeDuration };

export function daylightGrid({kind,duration}:DaylightLayer) {
  const grid=duration[kind];
  if (!grid) throw Error("This daylight layer needs a proposed planting.");
  return grid;
}

export function daylightMeasure(kind:Daylight) {
  return kind==="newShade" ? "new shade" : kind==="addedShade" ? "added shade" : "direct sun";
}

/** Join horizontal runs into one path per interval, not thousands of SVG nodes. */
export function cartography(result:StudyResult,hours?:DaylightLayer,change=false) {
  const {scenario}=result;
  const grid=hours ? daylightGrid(hours) : result.grid;
  const {cols,values,step,west,north}=grid;
  const colours=change ? (scenario==="heat" ? ["#dae8e0","#09ac88"] :
    ["#dae8e0","#a7d8bb","#6dbdab","#388e92","#195f77","#193759"]) : hours && hours.kind!=="directSun" ? ["#f4f2dc","#d9ecd1","#a7d8bb","#6dbdab","#388e92","#195f77","#193759"] : palettes[scenario];
  const max=hours ? 9 : scenario==="flood" ? Math.max(.5,Math.ceil(result.maxDepth*2)/2) : 100;
  const band=(n:number)=>n===0 ? 0 : Math.min(colours.length-1,Math.ceil(n/max*(colours.length-1)));
  const paths=colours.map(fill=>({fill,d:""}));
  let i=0;
  while (i<values.length) {
    const value=values[i];
    if (value===null) { i++; continue; }
    const level=band(value), start=i;
    i++;
    while (i%cols!==0 && values[i]!=null && band(values[i]!)===level) i++;
    const x=west+start%cols*step, y=north-Math.floor(start/cols)*step;
    paths[level].d+="M"+x+" "+y+"h"+(i-start)*step+"v-"+step+"h-"+(i-start)*step+"Z";
  }
  return {colours,paths,max};
}

/** Measure the difference on the same sampled centres, leaving unmeasured
 * cells empty. For shade this is a binary mask, for wind a percentage point delta. */
export function plantingChange(result:StudyResult,existing:Grid) {
  return result.grid.values.map((after,i)=>{
    const before=existing.values[i];
    if (before==null || after==null) return null;
    if (result.scenario==="heat") return before>0 && after===0 ? 100 : 0;
    return Number((before-after).toFixed(2));
  });
}

export function label(result:StudyResult,n:number,hours?:DaylightLayer) {
  if (hours) return n+" h "+daylightMeasure(hours.kind);
  if (result.scenario==="flood") return n===0 ? "Dry" : n<.01 ? "<0.01 m deep" : n.toFixed(2)+" m deep";
  if (result.scenario==="heat") return n===0 ? "Shade" : n<1 ? "<1% direct sun" : Math.round(n)+"% direct sun";
  return Math.round(n)+"% open";
}
