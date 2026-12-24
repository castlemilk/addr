import { publicSite } from "../public/mode";
import type { Category, Scope, Update } from "../updates/model";
import type { Conversation, Question } from "./model";

export const weeklyUrl="/brief/weekly";
const topics={projects:"Local notices",housing:"Housing",discussions:"Discussions"} as const;
export type Group=keyof typeof topics;
/** What a digest can hold. The public site has no discussions. */
export const groups:Partial<typeof topics>=publicSite ? {projects:topics.projects,housing:topics.housing} : topics;
export type Bulletin={
  id:string;
  url:string;
  title:string;
  summary?:string;
  scope:Scope;
  day:string;
  changed:number;
  kind:"published"|"firstSeen"|"revised"|"closing"|"issued"|"registered"|"updated"|"question"|"response";
  group:Group;
  category?:Category;
  match?:Update["match"];
  publisher?:string;
  credit?:string;
  reference?:string;
  checked?:number;
  discussion?:Conversation;
  question?:Question;
};
export type Week={
  place:string;
  sal:string;
  landscape:string;
  today:string;
  start:string;
  notices?:Bulletin[];
  threads?:Bulletin[];
  // Background for a quiet week. Never part of alert or trial counts.
  project?:{title:string;url:string;reviewedOn:string;question:Question};
  held:number;
};
export type Settings={weekday:number; groups:Group[]; council:boolean};
export const defaultSettings:Settings={weekday:1,groups:Object.keys(groups) as Group[],council:true};
export const weekdays=["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"];

// Use date-only Sydney days for the weekly period, including DST transitions.
export function shift(day:string,days:number) {
  const date=new Date(day+"T00:00:00Z");
  date.setUTCDate(date.getUTCDate()+days);
  return date.toISOString().slice(0,10);
}

export function cycle(today:string,weekday:number) {
  return shift(today,-((new Date(today+"T00:00:00Z").getUTCDay()-weekday+7)%7));
}

export function distinct(items:Bulletin[]) {
  const byLink=new Map<string,Bulletin>();
  const rank={property:0,street:1,suburb:2,council:3,state:4,country:5};
  for (const item of items) {
    const prev=byLink.get(item.url);
    if (!prev || rank[item.scope.level]<rank[prev.scope.level] ||
      (rank[item.scope.level]===rank[prev.scope.level] && item.day>prev.day)) byLink.set(item.url,item);
  }
  return [...byLink.values()].sort((a,b)=>{
    const closing=Number(b.kind==="closing")-Number(a.kind==="closing");
    return closing || (a.kind==="closing" ? a.day.localeCompare(b.day) : 0) ||
      rank[a.scope.level]-rank[b.scope.level] || b.day.localeCompare(a.day) || a.title.localeCompare(b.title);
  });
}

export function collect(weeks:Week[],settings:Settings) {
  const items=weeks.flatMap(week=>[...(week.notices??[]),...(week.threads??[])]);
  return distinct(items.filter(item=>settings.groups.includes(item.group) && (settings.council || item.scope.level!=="council")));
}
