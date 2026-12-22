import type { RecordLine } from "./types";
import type { Flow, Surface } from "./runoff";

export const serviceKeys = ["drain","sewer","water","easement","power"] as const;
export const communityKeys = ["osmPoles","osmPower","osmDrains","osmCovers"] as const;
export const isCommunity = (row:Pick<RecordLine,"group">) => communityKeys.some(key=>key===row.group);
export const layers = {
  drain: { label:"Stormwater", colour:"#00805f" },
  sewer: { label:"Sewer", colour:"#8652bd" },
  water: { label:"Water", colour:"#2274ce" },
  easement: { label:"Easements", colour:"#c36b1d" },
  power: { label:"Power", colour:"#ae4667" },
  osmPoles: { label:"Power poles", colour:"#ac2865" },
  osmPower: { label:"Power routes", colour:"#982766" },
  osmDrains: { label:"Drains", colour:"#007987" },
  osmCovers: { label:"Drain covers", colour:"#086155" },
  roof: { label:"Estimated roof", colour:"#435a68" },
  flowArrows: { label:"Ground flow", colour:"#105990" },
  mainExits: { label:"Main exits", colour:"#155dba" },
  surfaceWater: { label:"Water remaining", colour:"#579cb8" },
  buildings: { label:"Building footprint", colour:"#425d64" },
  trees: { label:"Tree crowns", colour:"#578f62" },
  contours: { label:"Contours", colour:"#4f8676" },
  street: { label:"Nature strip", colour:"#98b599" },
  control: { label:"Map control", colour:"#6351a5" },
  setbacks: { label:"Sketch area", colour:"#007c69" },
  parcel: { label:"Parcel lines", colour:"#75502a" },
  streetEdge: { label:"Street edges", colour:"#1469a0" },
  planning: { label:"Flood controls", colour:"#3664ab" },
  study: { label:"Flood study", colour:"#924598" },
  newShade: { label:"New shade", colour:"#693499" },
  overlap: { label:"Already shaded", colour:"#365872" },
} as const;
export const flowKeys=["flowArrows","mainExits","surfaceWater"] as const;
// Only offer a layer when at least one mark can be drawn. These thresholds
// affect the display alone. The balance and exported cells retain every litre.
export const flowThreshold={movement:.001,exit:.01,remaining:.1};
export function flowLayers(surface?:Surface,flow?:Flow):Layer[] {
  if (!surface || !flow) return [];
  const available:Layer[]=[];
  if (surface.cells.some(({i})=>Math.hypot(flow.east[i],flow.north[i])>=flowThreshold.movement)) available.push("flowArrows");
  if (surface.cells.some(({i})=>flow.leaving[i]>flowThreshold.exit)) available.push("mainExits");
  if (surface.cells.some(({i,area})=>flow.water[i]/area>flowThreshold.remaining)) available.push("surfaceWater");
  return available;
}

// Use one real vector per group of cells. Sampling just every nth index
// can skip the entire route from a narrow strip or an isolated roof outlet.
export function flowArrows({grid,cells}:Surface,flow:Flow,stride:number) {
  const selected=new Map<number,{i:number; offset:number; length:number}>();
  const width=Math.ceil(grid.cols/stride)+1;
  let peak=1;
  for (const {i} of cells) {
    const length=Math.hypot(flow.east[i],flow.north[i]);
    if (length<flowThreshold.movement) continue;
    peak=Math.max(peak,length);
    const x=i%grid.cols, y=Math.floor(i/grid.cols);
    const col=Math.round(x/stride), row=Math.round(y/stride);
    const key=row*width+col;
    const offset=(x-col*stride)**2+(y-row*stride)**2;
    const prev=selected.get(key);
    if (!prev || offset<prev.offset || (offset===prev.offset && length>prev.length)) {
      selected.set(key,{i,offset,length});
    }
  }
  return {arrows:selected.values(),peak};
}

export const shadeKeys = ["newShade","overlap"] as const;
export type Layer = keyof typeof layers;
export const planningKeys = ["control","setbacks","parcel","streetEdge"] as const;
export type Panel = "services" | "rain" | "proposal" | "planning";
export const recordKey = (record: Pick<RecordLine,"layer"|"sourceId">) => record.layer+"/"+record.sourceId;
export const utilityColour = (record: RecordLine) => layers[record.group as Layer].colour;
export const isService = (record: RecordLine) => ["sewer","water"].includes(record.group) || record.layer==="mw_drains_survey_2021";
export const insideLine=(r:RecordLine)=>!isCommunity(r) && r.relation==="inside" && (r.insideM??0)>0;

// Keep the same preference as the district index. A retained site may
// still have other crossings that run along its edge.
export function lineRecords(records:RecordLine[],layer:string) {
  return records.filter(r=>r.layer===layer && insideLine(r)).sort((a,b)=>
    Number(!!b.inset)-Number(!!a.inset) || (a.sourceId<b.sourceId ? -1 : a.sourceId>b.sourceId ? 1 : 0));
}

export const lineLabel = (record: RecordLine) => record.label.replace(" · 2021","");
export function firstRecord(records: RecordLine[]) {
  return records.find(r => r.relation==="inside" && r.group==="drain")
    ?? records.find(r => r.relation==="inside") ?? records[0];
}
