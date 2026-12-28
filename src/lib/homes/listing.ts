import type { Listing,Opening,Photo,Source } from "./types";

export type Feed={source?:Source;homes:Listing[];reason?:string;problems:string[]};

const states=["NSW","VIC","QLD","SA","WA","TAS","NT","ACT"];
const addressKey=/^(?:vicmap-addr-[1-9]\d{0,14}|[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})$/;
export const photoName=/^[a-z0-9][a-z0-9_-]{0,80}\.(?:webp|jpe?g|png|avif)$/;
type Raw=Record<string,unknown>;
class Problem extends Error {}
const bad=(text:string):never=>{ throw new Problem(text); };
const object=(value:unknown,name:string)=>value && typeof value==="object" && !Array.isArray(value) ? value as Raw : bad(name+" has to be an object.");

function words(row:Raw,key:string,max:number) {
  const value=row[key];
  return typeof value==="string" && value.trim() && value.length<=max ? value.trim() : bad("`"+key+"` has to be text of up to "+max+" characters.");
}
function count(row:Raw,key:string,max:number,whole=true) {
  const value=row[key];
  if (value==null) return;
  return typeof value==="number" && value>=0 && value<=max && (!whole || Number.isInteger(value)) ? value :
    bad("`"+key+"` has to be a "+(whole ? "whole " : "")+"number from 0 to "+max+". Leave it out if it isn’t known.");
}
export function isDate(value:unknown):value is string {
  return typeof value==="string" && /^\d{4}-\d\d-\d\d$/.test(value) && new Date(value+"T00:00:00Z").toJSON()?.slice(0,10)===value;
}
const day=(row:Raw,key:string)=>isDate(row[key]) ? row[key] : bad("`"+key+"` has to be a date like 2027-01-31.");
function web(row:Raw,key:string) {
  if (row[key]==null) return;
  const text=words(row,key,500);
  if (!URL.canParse(text) || new URL(text).protocol!=="https:" || new URL(text).username) bad("`"+key+"` has to be a full https address.");
  return text;
}
function list<T>(row:Raw,key:string,max:number,read:(value:unknown)=>T) {
  const value=row[key]??[];
  return Array.isArray(value) && value.length<=max ? value.map(read) : bad("`"+key+"` has to be a list of up to "+max+".");
}
function opening(value:unknown):Opening {
  const row=object(value,"An open time"),date=day(row,"date"),{from,to}=row,time=/^(?:[01]\d|2[0-3]):[0-5]\d$/;
  if (typeof from!=="string" || typeof to!=="string" || !time.test(from) || !time.test(to) || from>=to) return bad("An open time needs `from` and `to` like 11:00 and 11:30.");
  return {date,from,to};
}
function photo(value:unknown):Photo {
  const row=object(value,"A photo"),file=words(row,"file",90);
  if (!photoName.test(file)) bad("A photo’s `file` has to be a plain lower-case file name ending in webp, jpg, png or avif.");
  return {file,alt:words(row,"alt",200)};
}

function listing(value:unknown):Listing {
  const row=object(value,"A home"),id=words(row,"id",64),state=words(row,"state",3),postcode=words(row,"postcode",4);
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(id)) bad("`id` can hold small letters, numbers and single dashes.");
  if (!states.includes(state)) bad("`state` has to be one of "+states.join(", ")+".");
  if (!/^\d{4}$/.test(postcode)) bad("`postcode` has to be four digits.");
  const property=row.property==null ? undefined : words(row,"property",64);
  if (property && !addressKey.test(property)) bad("`property` has to be the address record from the end of its report’s link.");
  const status=row.status??"for-sale";
  if (status!=="for-sale" && status!=="under-offer") return bad("`status` has to be for-sale or under-offer. Take sold homes out of the file.");
  const low=count(row,"low",1e9),high=count(row,"high",1e9);
  if (low!=null && high!=null && low>high) bad("`low` is more than `high`.");
  const agent=object(row.agent,"`agent`");
  return {id,street:words(row,"street",120),suburb:words(row,"suburb",80),state,postcode,property,kind:words(row,"kind",80),price:words(row,"price",80),
    low,high,beds:count(row,"beds",50),baths:count(row,"baths",50),cars:count(row,"cars",50),landM2:count(row,"landM2",1e8,false),status,
    text:row.text==null ? "" : words(row,"text",8000),photos:list(row,"photos",30,photo),opens:list(row,"opens",30,opening),
    agent:{name:words(agent,"name",120),link:web(agent,"link")},until:row.until==null ? undefined : day(row,"until")};
}

/** Read a listings file. One bad home is left out and named. Without the right to show it, nothing is used. */
export function readFeed(text:string,today:string):Feed {
  const none=(reason:string,problems=[reason]):Feed=>({homes:[],reason,problems});
  let source:Source,rows:unknown[];
  try {
    const file=object(JSON.parse(text),"The file");
    if (file.format!==1) bad("`format` has to be 1.");
    const from=object(file.source,"`source`");
    if (from.mayShow!==true) return none("The listings file doesn’t say addr may show it, so nothing from it is used.");
    source={name:words(from,"name",120),licence:words(from,"licence",300),link:web(from,"link"),asOf:day(from,"asOf"),showUntil:day(from,"showUntil")};
    rows=list(file,"homes",500,v=>v);
  } catch (error) {
    return none("The listings file can’t be read.",[error instanceof Problem ? error.message : "It isn’t valid JSON."]);
  }
  if (source.asOf>today) return none("The listings file is dated in the future.");
  if (source.showUntil<today) return {...none("The listings ran out on "+source.showUntil+". A newer file will bring them back."),source};
  const homes:Listing[]=[],problems:string[]=[],seen=new Set<string>();
  rows.forEach((row,i)=>{
    const name="Home "+(i+1)+(row && typeof row==="object" && typeof (row as Raw).id==="string" ? " ("+String((row as Raw).id).slice(0,64)+")" : "");
    try {
      const home=listing(row);
      if (seen.has(home.id)) bad("Another home already has this `id`.");
      seen.add(home.id);
      if (home.until && home.until<today) return;
      homes.push({...home,opens:home.opens.filter(o=>o.date>=today).sort((a,b)=>(a.date+a.from).localeCompare(b.date+b.from))});
    } catch (error) {
      if (!(error instanceof Problem)) throw error;
      problems.push(name+": "+error.message);
    }
  });
  return {source,homes,problems};
}

/** The date in the east, where a listing's own day ends first. */
export const todayInAustralia=(now=new Date())=>new Intl.DateTimeFormat("en-CA",{timeZone:"Australia/Melbourne",year:"numeric",month:"2-digit",day:"2-digit"}).format(now);

const plain=(text:string)=>text.toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
/** A home may only borrow the readings of the address it names. The postcode and every number in the street have to be there. */
export function sameAddress(home:Pick<Listing,"street"|"postcode">,address:string) {
  const there=plain(address).split(" "),numbers=plain(home.street).match(/\d+[a-z]?/g)??[];
  const name=plain(home.street).split(" ").find(w=>/^[a-z]{3,}$/.test(w) && !["unit","flat","shop","lot","apt"].includes(w));
  return numbers.length>0 && !!name && [home.postcode,...numbers,name].every(w=>there.includes(w));
}

const zones:Record<string,string>={NSW:"Sydney",ACT:"Sydney",VIC:"Melbourne",TAS:"Hobart",QLD:"Brisbane",SA:"Adelaide",NT:"Darwin",WA:"Perth"};
/** The open times that haven't ended yet, by the clock where the home is. */
export function coming({opens,state}:Pick<Listing,"opens"|"state">,now=new Date()) {
  const here=now.toLocaleString("sv-SE",{timeZone:"Australia/"+(zones[state]??"Melbourne")}).slice(0,16);
  return opens.filter(o=>o.date+" "+o.to>here);
}
