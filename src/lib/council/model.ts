import { count,number } from "../suburbs/format";
import type { Found } from "./credits";
import { groupOf,measures,MISSING,ZONE,zones,type Measure,type Values } from "./lenses";

export type Place=Values & {
  sal:string;name:string;path:string;
  /** The part of its people who live in this council, from 0 to 1. */
  share:number;also:{name:string;share:number}[];
  /** Whole-suburb counts. Multiply by `share` for this council's part. */
  people:number|null;homes:number|null;areaKm2:number;
};
export type Shape={d:string;x:number;y:number;box:[number,number,number,number]};
export type Council={code:string;name:string;state:string;slug:string;areaKm2:number|null;website?:string};
export type Outline={width:number;height:number;kmWide:number;shapes:Record<string,Shape>;around:{name:string;d:string}[];lived:[number,number,number,number]};
export type Beside=Council & {places:Place[];found:Found};
export type Detail={council:Council;places:Place[];landFits:boolean;outline:Outline;found:Found;version:string;createdAt:string};

/** A suburb with less than this share of its people here is left out. */
export const SMALLEST=.05;
/** Below this share a suburb is mostly somewhere else. */
export const MOSTLY=.5;

export type Filter={id:string;keys?:string[];min?:number;max?:number};
/** `rented.2-3` keeps groups. `rented:25~40` keeps a range, with either end open. */
export function readFilters(values:string[]):Filter[] {
  const seen=new Set<string>();
  return values.flatMap((text):Filter[]=>{
    const [,id,kind,rest]=/^([a-z_]+)([.:])(.*)$/.exec(text) ?? [];
    const m=measures.get(id);
    if (!m || seen.has(id)) return [];
    if (kind===".") {
      const keys=[...new Set(rest.split("-"))].filter(key=>/^[a-z_0-9]{1,20}$/.test(key));
      if (!keys.length) return [];
      seen.add(id);
      return [{id,keys}];
    }
    if (id===ZONE) return [];
    const [low,high,more]=rest.split("~"),end=(text?:string)=>text && Number.isFinite(Number(text)) ? Number(text) : undefined;
    const min=end(low),max=end(high);
    if (more!==undefined || (min===undefined && max===undefined)) return [];
    seen.add(id);
    return [{id,min,max}];
  }).slice(0,8);
}
export const writeFilter=(f:Filter)=>f.keys ? f.id+"."+f.keys.join("-") : f.id+":"+(f.min ?? "")+"~"+(f.max ?? "");

export function passes(f:Filter,place:Values) {
  const m=measures.get(f.id);
  if (!m) return true;
  if (f.keys) return f.keys.includes(groupOf(m,place));
  const value=place.figures[f.id];
  return value!=null && (f.min===undefined || value>=f.min) && (f.max===undefined || value<=f.max);
}
/** The suburbs every filter keeps. `except` leaves one measure's filter out, so its groups can still be counted. */
export const keep=(places:Place[],filters:Filter[],except?:string)=>
  places.filter(place=>filters.every(f=>f.id===except || passes(f,place)));

/** Adds a group to a filter, or takes it out. The filter goes when no group is left. */
export function toggle(filters:Filter[],id:string,key:string):Filter[] {
  const old=filters.find(f=>f.id===id),keys=old?.keys ?? [];
  const next=keys.includes(key) ? keys.filter(k=>k!==key) : [...keys,key];
  const rest=filters.filter(f=>f.id!==id);
  if (!next.length) return rest;
  return old ? filters.map(f=>f===old ? {id,keys:next} : f) : [...rest,{id,keys:next}];
}

export type Sum={places:number;people:number;homes:number;areaKm2:number};
/** This council's part of a set of suburbs. People, homes and land in a shared suburb are split by where its people live. */
export function total(places:Place[]):Sum {
  const sum={places:places.length,people:0,homes:0,areaKm2:0};
  for (const p of places) {
    sum.people+=(p.people ?? 0)*p.share;sum.homes+=(p.homes ?? 0)*p.share;sum.areaKm2+=p.areaKm2*p.share;
  }
  return sum;
}
export function split(places:Place[],m:Measure) {
  const found=new Map<string,Place[]>();
  for (const place of places) {
    const key=groupOf(m,place),list=found.get(key);
    if (list) list.push(place);
    else found.set(key,[place]);
  }
  return found;
}

/** The fewest suburbs that hold half of something, largest first. */
export function half(places:Place[],amount:(p:Place)=>number|null) {
  const rows=places.map(place=>({place,value:amount(place) ?? 0})).filter(row=>row.value>0).sort((a,b)=>b.value-a.value);
  const all=rows.reduce((sum,row)=>sum+row.value,0);
  let sum=0;
  const top:typeof rows=[];
  for (const row of rows) {
    if (sum>=all/2) break;
    top.push(row);sum+=row.value;
  }
  return {all,sum,top:top.map(row=>row.place),of:rows.length};
}

export type Finding={id:string;by:string;figure:string;text:string;names?:Place[];where?:Filter;places?:number};
/** Patterns worth a look, each from the figures and with the words that say how it was counted. A council without a reading skips it. */
export function findings(places:Place[]):Finding[] {
  const list:Finding[]=[],all=total(places).people,people=(n:number)=>number(about(n));
  const gathered=(id:string,by:string,what:string,amount:(p:Place)=>number|null)=>{
    const {top,of,all:sum}=half(places,amount);
    if (sum>0 && of>3 && top.length<=Math.min(8,of*.4)) list.push({id,by,figure:count(top.length,"suburb"),text:"hold"+(top.length===1 ? "s" : "")+" half of "+what+".",names:top});
  };
  const exposed=(id:string,where:Filter,what:string)=>{
    const m=measures.get(id);
    if (!m || !measured(places,m)) return;
    const found=keep(places,[where]),sum=total(found).people;
    if (sum>=50 && all>0) list.push({id,by:id,figure:people(sum),text:(sum>=all*.995 ? "people, nearly everyone here, live in " : "people live in ")+count(found.length,"suburb")+" "+what+".",where,places:found.length});
  };
  const part=(p:Place,id:string)=>{const v=p.figures[id];return v==null ? null : v/100;};
  const homes=(id:string)=>(p:Place)=>{const v=part(p,id);return v==null || p.homes==null ? null : p.homes*p.share*v;};
  exposed("bushfire",{id:"bushfire",keys:["4"]},"where 80% or more of the land is bushfire-prone");
  gathered("rented","rented","the rented homes",homes("rented"));
  gathered("land_work","land_work","the land zoned for centres and industry",p=>{const v=part(p,"land_work");return v==null ? null : v*p.areaKm2*p.share;});
  exposed("shop_km",{id:"shop_km",keys:["3","4"]},"5 km or more from a supermarket");
  exposed("flood",{id:"flood",keys:["3","4"]},"where flood planning covers 5% or more of the land");
  gathered("flats","flats","the flats and apartments",homes("flats"));
  exposed("train_km",{id:"train_km",keys:["3","4"]},"5 km or more from a train station");
  exposed("low",{id:"low",keys:["3","4"]},"where 10% or more of the land is under 5 metres");
  return list;
}

/** The figure in the middle: half the people live in suburbs at or above it, and half at or below. Land shares are averaged by area instead. */
export function typical(places:Place[],m:Measure):number|null {
  const rows=places.flatMap(p=>{const value=p.figures[m.id];return value==null ? [] : [{value,people:(p.people ?? 0)*p.share,land:p.areaKm2*p.share}];});
  if (m.id.startsWith("land_") || ["bushfire","flood","heritage","low"].includes(m.id)) {
    const land=rows.reduce((sum,r)=>sum+r.land,0);
    return land ? rows.reduce((sum,r)=>sum+r.value*r.land,0)/land : null;
  }
  const all=rows.reduce((sum,r)=>sum+r.people,0);
  if (!all) return null;
  let sum=0;
  for (const r of rows.sort((a,b)=>a.value-b.value)) if ((sum+=r.people)>=all/2) return r.value;
  return null;
}

/** Round to what a sum of shared suburbs can bear. */
export function about(n:number) {
  if (n<100) return Math.round(n);
  const step=n<1000 ? 10 : n<100000 ? 100 : 1000;
  return Math.round(n/step)*step;
}
/** People or homes in words. A council where nobody has counted them isn’t empty. */
export const counted=(places:Place[],what:"people"|"homes",sum:number)=>places.some(p=>p[what]!=null) ? number(about(sum)) : "—";
export const noun=(what:"people"|"homes",sum:number)=>about(sum)===1 ? {people:"person",homes:"home"}[what] : what;
export const measured=(places:Place[],m:Measure)=>places.filter(p=>groupOf(m,p)!==MISSING).length;
/** The first measure with something to show, so a council without zoning doesn't open on a grey map. */
export const opening=(places:Place[],ids:string[]=[...measures.keys()],without?:string):Measure=>
  ids.flatMap(id=>measures.get(id) ?? []).find(m=>m.id!==without && measured(places,m)>0) ?? [...measures.values()].find(m=>m.id!==without)!;

/** A spreadsheet of the suburbs in view, with every figure and where it's from. */
export function sheet(council:Council,places:Place[],credits:string[]) {
  const list=[...measures.values()].filter(m=>m.id!==ZONE);
  // A leading sign would run as a formula in a spreadsheet. Numbers keep theirs.
  const cell=(value:string|number|null)=>value==null ? "" : typeof value==="number" ? String(value) : '"'+value.replace(/^(?=[=+\-@\t\r])/,"'").replaceAll('"','""')+'"';
  const rows:(string|number|null)[][]=[["SAL code","Suburb","Share of its people in "+council.name+" (%)","People in the whole suburb","Homes in the whole suburb","Area (km²)","Largest zone",...list.map(m=>m.label+(m.unit==="%" || m.unit==="change" ? " (%)" : m.unit==="km" ? " (km)" : m.unit==="m" ? " (m)" : ""))],
    ...places.map(p=>[p.sal,p.name,Math.round(p.share*1000)/10,p.people,p.homes,p.areaKm2,zones.find(([key])=>key===p.zone)?.[1] ?? null,...list.map(m=>p.figures[m.id] ?? null)]),
    [],...credits.map(text=>[text])];
  return "\ufeff"+rows.map(row=>row.map(cell).join(",")).join("\r\n")+"\r\n";
}
