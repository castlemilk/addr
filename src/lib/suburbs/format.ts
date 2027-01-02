import type { Measure,Suburb } from "./types";

export function number(n:number|null|undefined,places=0) {
  return n==null || !Number.isFinite(n) ? "—" : n.toLocaleString("en-AU",{maximumFractionDigits:places});
}
export function count(n:number,single:string,multiple=single+"s") {
  return number(n)+" "+(n===1 ? single : multiple);
}
export function unit(n:number|null|undefined,suffix:string,places=1) {
  return n==null ? "—" : number(n,places)+suffix;
}
export const money=(n?:number|null)=>n==null?"—":"$"+number(n);
export const percent=(n?:number|null)=>n!=null && n>0 && n<.01 ? "<0.01%" : n!=null && n>99.99 && n<100 ? ">99.99%" : unit(n,"%",2);
/** A share in the words people use for one, or the figure when no words are close enough. */
export const portion=(n:number)=>n>=95 ? "Nearly all" : n>=75 ? "Most" : n>52 ? "More than half" : n>=48 ? "About half" : n>=45 ? "Nearly half" :
  n>=30 && n<=36 ? "About a third" : n>=22 && n<=28 ? "About a quarter" : number(n)+"%";
export const growth=(n?:number|null)=>(n!=null && n>0 ? "+" : "")+percent(n);
export function period({frequency,period}:Pick<Suburb,"frequency"|"period">) {
  if (!period) return "Unavailable";
  return (frequency==="Q" ? "Q"+Math.ceil(Number(period.slice(5,7))/3)+" " : "")+period.slice(0,4);
}
export function date(value:string) {
  if (!value || !Number.isFinite(Date.parse(value))) return "Date unavailable";
  return new Date(value).toLocaleDateString("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
}
export function metric(kind:Measure,value?:number|null) {
  if (["price","rent","income"].includes(kind)) return money(value);
  if (kind==="growth") return growth(value);
  if (["bushfire","flood","planning"].includes(kind)) return percent(value);
  if (kind==="elevation") return unit(value," m");
  return number(value,1);
}
export const context:Record<Measure,string>={
  population:"2021 Census · residents", income:"2021 Census · per week", rent:"2021 Census · per week",
  price:"Latest official period · VIC annual, SA quarterly", growth:"Year-on-year · latest official period",
  amenities:"Local amenity density · 0–100", elevation:"Median elevation · metres",
  flood:"Share of area in mapped planning controls", bushfire:"Share of area mapped as bushfire prone",
  planning:"Share of locality covered by mapped zones", properties:"Both registers · linked pairs counted once",
};
const zones:Record<string,string>={res_low:"Low-density residential",res_medium_high:"Medium and high-density residential",
  open_space:"Open space",centre_mixed:"Centres and mixed use",infrastructure:"Infrastructure",industrial:"Industrial",
  rural:"Rural",conservation:"Conservation",other:"Other",water:"Water"};
export const zone=(code:string)=>zones[code]??code.replaceAll("_"," ");
export function title(text:string) {
  return text.toLowerCase().replace(/\b[a-z]/g,c=>c.toUpperCase());
}
export function streetLabel(text:string) {
  return title(text).replace(/(\d)[a-z]\b/g,s=>s.toUpperCase());
}

/** "Maroondah council", and "Monash City Council" as it is. */
export const councilName=(name:string)=>/\b(?:council|city|shire)\b/i.test(name) ? name : name+" council";
