import { format } from "../explorer/display";
import { sitesLink } from "../explorer/street";
import type { HeatReading, SiteHeat } from "./types";

export const heatLabel="Heat · 2018";
export const heatQuery={minHeatC:"8",blockTreesBelow:"15",canopyBelow:"10"};
export const heatScopes:Record<string,string>={
  all:"Include all sites",
  mapped:"Pin inside a mapped block",
  unmapped:"No reading at the pin",
  multiple:"Lot spans several blocks",
  partial:"Lot partly covered",
};

export const blockScales={
  heat:{label:"Surface heat",unit:"°C",steps:[5,6,7,8,9],colours:["#509898","#9ecfc4","#f2dfac","#f4b36e","#e57452","#b7374f"]},
  trees:{label:"Tree cover",unit:"%",steps:[5,10,15,20,30],colours:["#f7e4b3","#d5de9a","#9ccf95","#5ab692","#228777","#075562"]},
};
export type BlockMetric=keyof typeof blockScales;

export function blockColour(reading:HeatReading,metric:BlockMetric) {
  const {colours,steps}=blockScales[metric];
  const value=metric==="heat" ? reading.excessC : reading.treePercent;
  const bin=steps.findIndex(v=>value<v);
  return colours[bin===-1 ? steps.length-1 : bin];
}

export function excess(value:number) {
  return (value>=0 ? "+" : "−")+Math.abs(value).toFixed(2)+"°C";
}
export function share(value:number) {
  return format(value,"%");
}
export function blockSummary({treePercent,excessC}:HeatReading) {
  return excess(excessC)+" · "+share(treePercent)+" trees";
}
export function pinSummary(heat:SiteHeat) {
  return heat.block ? blockSummary(heat.block) : heat.pinStatus==="boundary" ? "Pin on a boundary" : "Pin outside mapped blocks";
}

export function heatLink(uuid:string) {
  return sitesLink(uuid,"heat")+"&theme=heat";
}
