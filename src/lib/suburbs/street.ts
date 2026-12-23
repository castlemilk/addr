import type { Address } from "./types";

export type StreetKey="areaM2"|"builtPercent"|"gradePercent"|"canopyPercent"|"frontageM";
/** What an address list holds for every measured lot, so a home can be set beside its street. */
export const streetMeasures:{key:StreetKey;name:string;suffix:string;places:number;most:string;least:string;text:string}[]=[
  {key:"areaM2",name:"Land",suffix:" m²",places:0,most:"the biggest",least:"the smallest",text:"The size of the lot."},
  {key:"frontageM",name:"Frontage",suffix:" m",places:1,most:"the widest",least:"the narrowest",text:"How wide the lot is at the street."},
  {key:"gradePercent",name:"Slope",suffix:"%",places:1,most:"the steepest",least:"the flattest",text:"The fall across the lot, from height contours."},
  {key:"canopyPercent",name:"Trees",suffix:"%",places:0,most:"the leafiest",least:"the barest",text:"The share of the lot under tree crowns."},
  {key:"builtPercent",name:"Built on",suffix:"%",places:0,most:"the most built on",least:"the least built on",text:"The share of the lot under mapped buildings."},
];

const own=(a:Address,uuid:string)=>a.uuid===uuid || a.peerUuid===uuid;

/** One entry for each lot, in street order. Units on a shared lot carry the same readings, so they count once. */
export function lotsOf(addresses:Address[],uuid:string) {
  const lots=new Map<string,Address>();
  for (const a of addresses) {
    const key=a.parcel ?? a.uuid;
    if (!lots.has(key) || own(a,uuid)) lots.set(key,a);
  }
  return [...lots.values()].sort((a,b)=>(parseInt(a.number) || 0)-(parseInt(b.number) || 0) || a.name.localeCompare(b.name));
}
export const isOwn=own;

export type Place={value:number|null;count:number;median:number|null;higher:number;lower:number};
/** Where one lot sits among those with a reading. `count` includes this one. */
export function placeAmong(lots:Address[],uuid:string,key:StreetKey):Place {
  const measured=lots.flatMap(a=>a[key]==null ? [] : [a[key] as number]).sort((a,b)=>a-b);
  const value=lots.find(a=>own(a,uuid))?.[key] ?? null,n=measured.length;
  return {value,count:n,median:n ? (measured[Math.floor((n-1)/2)]+measured[Math.floor(n/2)])/2 : null,
    higher:value==null ? 0 : measured.filter(v=>v>value).length,lower:value==null ? 0 : measured.filter(v=>v<value).length};
}

/** Fewer than this and a street has no pattern to stand out from. */
export const ENOUGH_LOTS=5;
/** A plain sentence for a place among neighbours, or nothing when there are too few to say. */
export function verdict({value,count,higher,lower}:Place,{most,least}:{most:string;least:string}) {
  if (value==null || count<ENOUGH_LOTS) return;
  if (higher===0 && lower===0) return "The same as every measured lot here";
  if (higher===0) return (lower===count-1 ? "The "+most.slice(4) : "Equal to "+most)+" of "+count+" measured lots";
  if (lower===0) return (higher===count-1 ? "The "+least.slice(4) : "Equal to "+least)+" of "+count+" measured lots";
  return lower>=higher ? "Higher than "+lower+" of the "+(count-1)+" others" : "Lower than "+higher+" of the "+(count-1)+" others";
}
/** How far from the middle of the street, from 0 to 1. */
export const oddness=({value,count,higher,lower}:Place)=>value==null || count<ENOUGH_LOTS ? -1 : Math.abs(higher-lower)/(count-1);
