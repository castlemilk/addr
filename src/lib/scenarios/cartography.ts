import type { Shape } from "../explorer/types";
import type { StudyResult } from "./types";

export const palettes={
  flood:["#dce7db","#a4f6ed","#41dfef","#19b9f6","#0688ec","#2352cb","#202685"],
  heat:["#253362","#7856a8","#b4688f","#ef8a69","#f8aa4a","#ffcd4f","#fff47d"],
  wind:["#3b276d","#494a9e","#326cbe","#188eb0","#19bfa8","#73e6b2","#e2ffaa"],
};

export function pathOf(rings:Shape) {
  return rings.map(ring=>"M"+ring.map(([x,y])=>Number(x.toFixed(2))+","+Number(y.toFixed(2))).join("L")+"Z").join("");
}

/** Join horizontal runs into one path per interval, not thousands of SVG nodes. */
export function cartography(result:StudyResult) {
  const {grid,scenario}=result;
  const {cols,values,step,west,north}=grid;
  const colours=palettes[scenario];
  const max=scenario==="flood" ? Math.max(.5,Math.ceil(result.maxDepth*2)/2) : 100;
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

export function label(result:StudyResult,n:number) {
  if (result.scenario==="flood") return n===0 ? "Dry" : n<.01 ? "<0.01 m deep" : n.toFixed(2)+" m deep";
  if (result.scenario==="heat") return n===0 ? "Shade" : n<1 ? "<1% direct sun" : Math.round(n)+"% direct sun";
  return Math.round(n)+"% open";
}
