import { publicSite } from "../public/mode";
import type { Entry, Updates } from "../updates/model";

export const animals = ["Koala", "Galah", "Wombat", "Fairy-wren", "Kangaroo", "Platypus", "Cockatoo", "Possum"] as const;
export const skies = ["Eucalyptus", "Apricot", "Blue gum", "Lilac", "Wattle", "Rose", "Lagoon", "Twilight"] as const;
export const accessories = ["Natural", "Glasses", "Sunglasses", "Scarf", "Bow tie"] as const;
export const topics = ["Discussion", "Question", "Local news", "Planning", "Transport", "Environment", "Housing", "Local services", "Consultation"] as const;
export const reasons = ["Personal information", "Harassment", "Spam", "Other"] as const;
export const sorts = ["Active", "New", "Top"] as const;
export const titleLimit = 160;
export const bodyLimit = 4000;
export const pageSize = 15;

// These are writing voices, never accounts. A post always belongs to the
// signed-in member, even when that member writes both sides of a Q&A.
export const voices = {
  maya: {name:"Maya", portrait:0, interest:"Everyday questions", bio:"Asks what a change would mean for an ordinary day in the neighbourhood."},
  theo: {name:"Theo", portrait:1, interest:"Facts and figures", bio:"Looks at dates, boundaries and the difference between two numbers."},
  nia:  {name:"Nia", portrait:2, interest:"Homes and renting", bio:"Brings the conversation back to housing choices, cost and accessibility."},
  gus:  {name:"Gus", portrait:3, interest:"Council decisions", bio:"Looks for the original notice, what’s decided and where to give feedback."},
  tess: {name:"Tess", portrait:4, interest:"Parks and streets", bio:"Asks about public space, shade, trees and who can use them."},
  leon: {name:"Leon", portrait:5, interest:"Getting around", bio:"Checks how a trip works on foot, on wheels or on public transport."},
} as const;
export type Voice = keyof typeof voices;
export const voiceIds=Object.keys(voices) as Voice[];
export function isVoice(value:unknown):value is Voice {
  return typeof value==="string" && Object.hasOwn(voices,value);
}
export const maxTurns=6;
export const turnLimit=1000;
// 0 is the question. Other parent numbers refer to preceding replies, from 1.
export type Turn={persona:Voice;body:string;parent:number};

export type AvatarStyle = { animal:number; sky:number; accessory:number };
export type Member = { name:string; avatar:AvatarStyle; persona?:Voice };
export type Level = "country" | "state" | "suburb" | "street" | "property";
export type Place = { key:string; label:string; level:Level };
export type Location = {
  trail:Place[];
  landscape:string;
  starterFocus?:"access"|"nature";
  evidence:string;
  description:string;
};
export type PlaceChoice = Place & { landscape?:string };
export type Children = { results:PlaceChoice[]; total:number };
export type Topic = (typeof topics)[number];
export type Message = {
  id:number;
  parent:number|null;
  author:Member|null;
  body:string;
  created:number;
  edited:number|null;
  score:number;
  vote:number;
  own:boolean;
  reported:boolean;
  removed:string|null;
};
export type SourceRef=Pick<Entry,"id"|"revision"> & {target?:string};
export type Citation=Pick<Entry,"id"|"revision"|"observation"|"title"|"url"|"category"|"scopes"|"publisher"|"publishedOn"|"updatedOn"|"reviewedOn"|"issuedOn"|"registeredOn"|"reference"|"closesOn"|"firstSeen"|"stage"|"summary"> & {
  changedSincePost?:boolean; withdrawn?:boolean;
};
export type Prompt={title:string;body:string;topic:Topic;sources:Citation[]};
export type DiscussionLink={id:number;title:string;topic:Topic;replies:number;author:Member;sources?:Citation[]};
export type Links=Record<string,DiscussionLink>;
export type Thread = Message & {
  sources?:Citation[];
  sourceCount?:number;
  title:string;
  topic:Topic;
  trail:Place[];
  replies:number;
  active:number;
  response?:Message;
  answer?:Message;
  /** The hour of the day this is about, from 0 to 23. */
  hour?:number;
};
/** One hour that people have written about, and the newest thing said. */
export type HourNote={hour:number;notes:number;id:number;title:string;author:Member};
// An address is left out on purpose: when a home is busy or empty is its residents' business.
export const takesHour=(level:Level)=>level==="street" || level==="suburb";
export type Page = {
  me:Member|null;
  localWriter?:boolean;
  /** `gone` marks a place that has left the register. Only the pages that list what someone follows check for it. */
  following:(Place&{gone?:boolean})[];
  unread:number;
  latestReply:number;
  location:Location;
  children:Children;
};
export type Listing = Page & {
  mode:"listing";
  results:Thread[];
  more:boolean;
  hours?:HourNote[];
  starters?:{prompts:Prompt[];stale:boolean};
};
export type Conversation = Page & {
  mode:"thread";
  post:Thread;
  comments:Message[];
  lastReplyId:number;
  more:boolean;
};
export type UpdatePage = Page & {mode:"updates"; feed:Updates; links:Links; draftable:string[]};
export type TopicPage = Page & {mode:"topics"; prompts:Prompt[]; links:Links; stale:boolean; partial:string[]};
export type CommunityPage = Listing | Conversation | UpdatePage | TopicPage;
type DraftSubject={action:"draft";place:string;topic:Topic;title:string;body:string;sources?:SourceRef[]};
export type DraftCommand =
  | DraftSubject & {mode:"conversation";persona?:Voice}
  | DraftSubject & {mode:"turn";persona:Voice;branch:string[]}
  | {action:"draft";mode:"reply";thread:number;parent:number;persona:Voice};
export type Command =
  | DraftCommand
  | { action:"join"; name:string; password:string; avatar:AvatarStyle }
  | { action:"login"; name:string; password:string }
  | { action:"logout" }
  | { action:"avatar"; avatar:AvatarStyle }
  | { action:"post"; place:string; title:string; body:string; topic:Topic; nonce:string; sources?:SourceRef[];persona?:Voice;replies?:Turn[];hour?:number }
  | { action:"reply"; thread:number; parent:number; body:string; nonce:string;persona?:Voice }
  | { action:"edit"; id:number; body:string; title?:string; revision:number }
  | { action:"remove"; id:number; revision:number }
  | { action:"vote"; id:number; value:number }
  | { action:"report"; id:number; reason:string }
  | { action:"follow"; place:string; value:boolean }
  | { action:"read"; through:number };

export function citation(record:Entry,publisher?:string):Citation {
  const {id,revision,url,title,summary,observation,category,scopes,publishedOn,issuedOn,registeredOn,updatedOn,reference,closesOn,firstSeen,stage}=record;
  return {id,revision,url,title,summary,observation,category,scopes,publishedOn,issuedOn,registeredOn,updatedOn,reference,closesOn,
    firstSeen,stage,reviewedOn:record.reviewedOn,publisher:record.publisher??publisher};
}

export const australia:Place = { key:"AU", label:"Australia", level:"country" };
export const streetKey = (sal:string, street:string) => sal+":"+street.trim().toUpperCase();
export function placeUrl(key:string) {
  return !key || key==="AU" ? "/community" : "/community?"+new URLSearchParams({place:key});
}
export function updatesUrl(place:string,following=false) {
  if (publicSite) return place==="AU" ? "/news" : "/news?"+new URLSearchParams({place});
  const params=new URLSearchParams({view:"updates"});
  if (following) params.set("following","1");
  else if (place!=="AU") params.set("place",place);
  return "/community?"+params;
}
export function topicsUrl(place:string) {
  const params=new URLSearchParams({view:"topics"});
  if (place!=="AU") params.set("place",place);
  return "/community?"+params;
}
export const threadUrl = (id:number, reply?:number) => "/community?thread="+id+(reply ? "#reply-"+reply : "");
export const current = (trail:Place[]) => trail[trail.length-1];
export function placeLabel(trail:Place[]) {
  const last = current(trail);
  if (last.level==="suburb") return last.label+", "+trail[1].key;
  if (last.level==="street" || last.level==="property") return last.label+", "+trail[2].label+" "+trail[1].key;
  return last.label;
}
