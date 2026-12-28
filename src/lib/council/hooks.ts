import { count,number } from "../suburbs/format";
import { nothing } from "./credits";
import { lenses,measures,say,type Lens,type Zone } from "./lenses";
import { about,half,keep,measured,total,typical,type Place } from "./model";

/** Why someone would open a lens on this council: a question it can answer, and one figure of the council's own. */
export type Hook={by:string;ask:string;fact:string}|{by:string;none:string};

// A range skips the smallest suburbs, where one household can set the figure. It says so when that changes the range, and never says which suburb is at either end.
const SMALL=200;
const m=(id:string)=>measures.get(id)!;
const between=(places:Place[],id:string)=>{
  const ends=(list:Place[])=>{const read=list.flatMap(p=>p.figures[id] ?? []);return read.length>1 ? [say(m(id),Math.min(...read)),say(m(id),Math.max(...read))] : null;};
  const read=ends(places.filter(p=>(p.people ?? 0)>=SMALL)),whole=ends(places);
  return read && read[0]!==read[1] ? "from "+read[0]+" to "+read[1]+" between suburbs"+(whole?.join()===read.join() ? "" : " of "+SMALL+" people or more") : null;
};
const living=(places:Place[],id:string,keys:string[],where:string)=>{
  const sum=total(keep(places,[{id,keys}])).people;
  return measured(places,m(id)) && sum>=50 ? number(about(sum))+" people live "+where : null;
};
const holding=(places:Place[],what:string,amount:(p:Place)=>number|null)=>{
  const {top,of,all}=half(places,amount);
  return all>0 && of>3 && top.length<=of*.4 ? count(top.length,"suburb")+(top.length===1 ? " holds" : " hold")+" half of "+what+"." : null;
};
const shops=(n:number,of:number)=>count(n,"suburb")+" of "+of+(n===1 ? " has" : " have")+" a supermarket.";
const part=(p:Place,id:string,whole:number|null)=>p.figures[id]==null || whole==null ? null : p.figures[id]!/100*whole*p.share;

const kept:[string,Zone[]][]=[["for homes",["res_low","res_medium_high"]],["rural",["rural"]],["for conservation",["conservation"]],["for parks",["open_space"]],["for services and public land",["infrastructure"]],
  ["for centres and industry",["centre_mixed","industrial"]]];
function land(places:Place[]) {
  const mapped=places.filter(p=>p.mix),all=mapped.reduce((sum,p)=>sum+p.areaKm2*p.share,0);
  if (!all) return null;
  const rows=kept.map(([name,keys])=>({name,value:mapped.reduce((sum,p)=>sum+p.areaKm2*p.share*keys.reduce((n,key)=>n+(p.mix?.[key] ?? 0),0),0)/all}));
  const homes=rows[0],[first,second]=[...rows].sort((a,b)=>b.value-a.value),then=first===homes ? second : homes;
  return say(m("land_homes"),first.value)+" of the land is zoned "+first.name+", and "+say(m("land_homes"),then.value)+" "+then.name+".";
}

const lines:Record<string,(places:Place[])=>(false|{by:string;ask:string;fact:string|false|null|undefined})[]>={
  land:p=>[{by:"zone",ask:"Which suburbs are zoned for homes, and which are kept rural or green?",fact:land(p)}],
  people:p=>[{by:"age",ask:"Where do young families and older people live?",fact:between(p,"age") && "The median age runs "+between(p,"age")+"."}],
  homes:p=>[{by:"rented",ask:"Where do people rent, and where do they own?",fact:holding(p,"the rented homes",x=>part(x,"rented",x.homes)) ?? (between(p,"rented") && "Renting runs "+between(p,"rented")+".")}],
  work:p=>[{by:"income",ask:"How different are household incomes and jobs?",fact:between(p,"income") && "The typical week’s income runs "+between(p,"income")+"."}],
  business:p=>[{by:"land_work",ask:"Where is land set aside for shops, offices and industry?",fact:holding(p,"the land zoned for it",x=>part(x,"land_work",x.areaKm2)) ??
      (typical(p,m("land_work"))!=null && say(m("land_work"),typical(p,m("land_work")))+" of the land is zoned for it.") as string|null},
    {by:"supermarkets",ask:"Which suburbs have shops and pubs of their own?",fact:measured(p,m("supermarkets"))>0 && shops(p.filter(x=>(x.figures.supermarkets ?? 0)>0).length,measured(p,m("supermarkets")))}],
  overlays:p=>{
    const flood=measured(p,m("flood"))>0,fire=measured(p,m("bushfire"))>0,mapped=[fire && "bushfire",flood && "flood",measured(p,m("heritage"))>0 && "heritage"].filter(Boolean).join(", ").replace(/, ([^,]*)$/," and $1");
    return [fire && {by:"bushfire",ask:"Where do "+mapped+" controls apply?",fact:living(p,"bushfire",["4"],"where 80% or more of the land is bushfire-prone.") ?? say(m("bushfire"),typical(p,m("bushfire")))+" of the land is bushfire-prone."},
      flood && {by:"flood",ask:"Where do "+mapped+" controls apply?",fact:say(m("flood"),typical(p,m("flood")))+" of the land is in a flood planning area."},
      {by:"elevation",ask:"How high does each suburb sit above the sea?",fact:between(p,"elevation") && "Height runs "+between(p,"elevation")+"."}];
  },
  services:p=>[{by:"shop_km",ask:"Who lives far from shops, trains, schools or a hospital?",fact:living(p,"shop_km",["3","4"],"5 km or more from a supermarket.")},
    {by:"train_km",ask:"Who lives far from trains, schools or a hospital?",fact:living(p,"train_km",["3","4"],"5 km or more from a train station.")},
    {by:"shop_km",ask:"How far are shops, trains, schools and hospitals?",fact:between(p,"shop_km") && "A supermarket is "+between(p,"shop_km")+"."}],
  prices:p=>[{by:"price",ask:"What do houses cost, and where are prices moving?",fact:between(p,"price") && "The median price runs "+between(p,"price")+"."}],
};

export function hook(lens:Lens,places:Place[]):Hook {
  for (const line of lines[lens.id](places)) if (line && line.fact) return {...line,fact:line.fact};
  // Too few suburbs for a figure still leaves the question. With no reading at all, the lens says so.
  const read=lens.measures.find(x=>measured(places,x)>0);
  return read ? {by:read.id,ask:lens.question,fact:""} : {by:lens.measures[0].id,none:nothing(lens.measures[0].id)};
}
export const hooks=(places:Place[])=>lenses.map(lens=>({lens,hook:hook(lens,places)}));
