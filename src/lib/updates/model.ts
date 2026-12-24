import type { Level } from "../community/model";

export const categories = {
  news:"News", data:"Government data", council:"Council announcements", legislation:"Legislation", planning:"Planning",
  works:"Public works", consultation:"Consultations", market:"Market", transport:"Transport", environment:"Environment",
} as const;
export const stages = {
  closed:"Consultation closed", upcoming:"Consultation upcoming", unconfirmed:"Check closing date",
  proposal:"Proposal", registered:"Registered", compilation:"Compilation", enacted:"Enacted", withdrawn:"Withdrawn",
} as const;
export const levels = {
  country:"National", state:"State or territory", council:"Council", suburb:"Suburb", street:"Street", property:"Property",
} as const;
export type Category = keyof typeof categories;
export type Scope = {key:string; label:string; level:Level|"council"};
export const measures=["approvals","population","meanPrice","weeklyRent","completions","firstBuyerLoans"] as const;
export type Observation = {
  measure:(typeof measures)[number];
  period:string;
  value:number;
  previous?:{period:string;value:number};
  preliminary?:boolean;
  geography?:string;
};
export const months="January February March April May June July August September October November December".split(" ");
export function describe(measure:Observation["measure"],period:string) {
  if (/^\d{4}$/.test(period)) return "June "+period;
  const [year,suffix]=period.split("-");
  if (suffix.startsWith("Q")) return months[Number(suffix[1])*3-1]+(measure==="population"?" ":" quarter ")+year;
  return months[Number(suffix)-1]+" "+year;
}
export type Update = {
  observation?:Observation;
  title:string;
  summary?:string;
  url:string;
  category:Category;
  stage?:keyof typeof stages;
  publishedOn?:string;
  registeredOn?:string;
  issuedOn?:string;
  updatedOn?:string;
  // Operator check of the linked page. Never a publisher event.
  reviewedOn?:string;
  effectiveOn?:string;
  closesOn?:string;
  reference?:string;
  publisher?:string;
  match?:"headline"|"permit"|"project";
  scopes:Scope[];
};
export type Entry = Update & {
  withdrawn?:boolean;
  id:string;
  source:string;
  firstSeen:number;
  revision:number;
  changed:number;
};
const calendar=(timeZone:string)=>new Intl.DateTimeFormat("en-CA",{timeZone,year:"numeric",month:"2-digit",day:"2-digit"});
export const australian=calendar("Australia/Sydney");
export const brisbane=calendar("Australia/Brisbane");
export const queenslandStatements="https://statements.qld.gov.au/";
// Use the publisher's calendar on both sides of the date boundary. In
// summer Sydney can be a day ahead during the last hour in Brisbane.
export function publisherDay(url:string,now=Date.now()) {
  return (url.startsWith(queenslandStatements) ? brisbane : australian).format(now);
}
/** A publisher's credit line. `{year}` is when the item came out, and `{checked}` is when addr last read the source. */
export function creditLine(credit:string,year:string|undefined,checked:number|null|undefined) {
  const read=checked ? new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"long",year:"numeric",timeZone:"Australia/Sydney"}).format(checked) : "the date shown";
  return credit.replace(" {year}",year ? " "+year : "").replace("{checked}",read);
}
export const eventDay=(update:Update)=>update.updatedOn??update.publishedOn??update.registeredOn??update.issuedOn;
export type Publisher = {
  id:string;
  name:string;
  url:string;
  scopes:Scope[];
  success:number|null;
  failed:boolean;
  skipped:number;
  manual:boolean;
  stale:boolean;
  credit?:string;
};
export type Updates = {
  sources:Publisher[];
  partial:Scope[];
  councils:Scope[];
  results:Entry[];
  counts:Partial<Record<Scope["level"],number>>;
  total:number;
  offset:number;
};
export type History = {revision:number; changed:number; update:Update}[];
export const pageSize=12;
export const updateKeys=["place","q","kind","scope","source","sort","offset","following"] as const;
