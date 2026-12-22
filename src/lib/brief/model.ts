import { threadUrl, topicsUrl, type Citation, type Location, type Member, type Place } from "../community/model";
import type { Scope, Update } from "../updates/model";
import type { Release } from "../suburbs/types";

export type Highlight = Citation & {checked:number|null; stale:boolean; credit?:string; match?:Update["match"]; contentRevision?:number};
export type Conversation = {
  id:number; title:string; place:Place; author:Member; replies:number; active:number;
  respondents:number; lastParticipation:number;
};
export type Question={title:string; source:string; suburb:Place; thread?:number; author?:Member};
export const questionUrl=(q:Question)=>q.thread ? threadUrl(q.thread) : topicsUrl(q.suburb.key)+"&question="+q.source;
export type LocalFacts = {
  residents?:number|null;
  dwellings?:number|null;
  houses?:number|null;
  apartments?:number|null;
  median?:{price:number;period:string};
  sources:Pick<Release["sources"][number],"attribution"|"url"|"licence"|"vintage">[];
};
export type Brief = {
  location:Location;
  facts:LocalFacts;
  councils:Scope[];
  partial:boolean;
  highlights?:{news:Highlight[]; housing:Highlight[]};
  conversations?:Conversation[];
  question?:Question;
};
export const briefUrl=(place:string)=>"/brief?"+new URLSearchParams({place});

// This snapshot stays with the saved place in the browser. Remember only the
// items the person could actually see, not a timestamp cutoff on publication.
// An imported back issue, a corrected figure and a new reply all count.
export type Review = {at:number; versions:Record<string,string>};
export function versions(brief:Brief,review?:Review) {
  const result:Record<string,string>={};
  // Track just the public values that appear here. A release change for an
  // unrelated suburb should not mark every brief in the country as updated.
  const {residents,dwellings,houses,apartments,median}=brief.facts;
  if (residents!=null || dwellings!=null || median) result.suburb=JSON.stringify([residents,dwellings,houses,apartments,median]);
  if (brief.highlights) {
    for (const item of [...brief.highlights.news,...brief.highlights.housing]) {
      const previous=Number(review?.versions[item.id]);
      // Retain the exact edition reviewed across incidental feed changes.
      result[item.id]=String(previous>=(item.contentRevision??item.revision) && previous<=item.revision ? previous : item.revision);
    }
  }
  for (const thread of brief.conversations??[]) result["thread-"+thread.id]=thread.active+"/"+thread.replies;
  return result;
}

export function changes(previous:Review|undefined,now:Review["versions"]) {
  const labels:Record<string,string>={};
  if (previous) for (const [id,value] of Object.entries(now)) {
    const before=previous.versions[id];
    if (!before) labels[id]="New";
    else if (before!==value) labels[id]="Updated";
  }
  return labels;
}
