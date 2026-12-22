import { snapshot, words } from "../../src/lib/suburbs/database";
import { check, link, type Input } from "./normalize";

export const newswire="https://councilnewswire.au/rss/";

type Directory=Map<string,Set<string>>;
function add(index:Directory,key:string,value:string) {
  if (!key) return;
  const entries=index.get(key)??new Set<string>();
  entries.add(value);
  index.set(key,entries);
}
function single(values?:Set<string>) {
  if (values?.size===1) return [...values][0];
}
const hostname=(url:string)=>new URL(url).hostname.replace(/^www\./,"");
const nameKey=(name:string)=>words(name).replace(
  /\b(the|city|of|council|municipal|regional|town|shire|district|borough|rural|aboriginal|corporation|and)\b/g,""
).replace(/\s+/g,"");

// Council headlines often start with the local facility's full name.
// Restrict this to unambiguous public uses. Streets, councils, regions,
// sports teams and general business names can all share a town's name.
const localFacility=/^(?:town centre|township|library|civic centre|community centre|community hall|public toilets?|swimming pool|aquatic centre|netball courts?|playground|playspace|water supply|waste transfer station|refuse site|development control plan|place plan)\b/;

// Match RSS attribution, never headline words. Both sources of evidence must
// agree when present. A state-wide feed is a delivery channel, not the area
// affected by every story in it.
export function councilDirectory() {
  const names:Directory=new Map(),hosts:Directory=new Map(),states=new Map<string,string>();
  const {db}=snapshot();
  for (const {code,info} of db.prepare("SELECT code,info FROM council").all()) {
    const row=JSON.parse(String(info));
    if (row.kind!=="council") continue;
    states.set(String(code),row.stateCode);
    for (const name of [row.name,row.displayName]) {
      if (name && nameKey(name)) add(names,row.stateCode+":"+nameKey(name),String(code));
    }
  }
  const namesByCouncil=new Map<string,Directory>();
  const profiles=db.prepare(`SELECT sal,name,state,json_extract(evidence,'$.council') AS data
    FROM profile JOIN locality USING(sal)`).iterate();
  for (const {sal,name,state,data} of profiles) {
    if (!data) continue;
    const {lga,website,overlaps,displayName}=JSON.parse(String(data));
    if (website && URL.canParse(website)) add(hosts,hostname(website),lga);
    const key=words(String(name));
    if (key.length<4 || key===words(displayName??"")) continue;
    for (const part of overlaps?.length ? overlaps : [{lga}]) {
      if (states.get(part.lga)!==state) continue;
      const localities=namesByCouncil.get(part.lga)??new Map();
      add(localities,key,String(sal));
      namesByCouncil.set(part.lga,localities);
    }
  }
  function lookup(state:string,item:Input) {
    const host=hostname(item.url);
    if (state==="ACT") return host==="act.gov.au" || host.endsWith(".act.gov.au") ? state : undefined;
    const byName=names.get(state+":"+nameKey(item.publisher??""));
    const byHost=hosts.get(host);
    const code=single(byHost)??single(byName);
    if (!code || states.get(code)!==state || (byName && !byName.has(code)) || (byHost && !byHost.has(code))) return;
    return "LGA:"+code;
  }
  // Narrow only an explicit, unique locality reference inside the matched
  // council. This is a mention, never evidence about an individual site.
  function mention(key:string,title:string) {
    const choices=namesByCouncil.get(key.slice(4));
    if (!choices) return;
    const line=words(title);
    // A final address clause can name the suburb. Keep hyphenated names intact.
    const parts=title.split(/[:,]|\s[-–—]\s/u);
    const tail=parts.length>1 ? words(parts[parts.length-1]) : "";
    const names=[...choices.keys()];
    const matches=names.filter(name=>name===tail || line.startsWith(name+" residents ") ||
      line.endsWith(" in "+name) || line.endsWith(" at "+name));
    if (!matches.length) {
      const clauses=parts.map(words);
      const extra=names.filter(name=>
        (parts.length>1 && clauses.some(part=>part===name || part.endsWith(" in "+name) || part.endsWith(" at "+name))) ||
        (line.startsWith(name+" ") && localFacility.test(line.slice(name.length+1))) ||
        line.endsWith(" place plan for "+name));
      if (extra.length!==1) return;
      const [name]=extra;
      // Do not turn a list of localities into a single-location notice.
      const rest=(" "+line+" ").replace(" "+name+" "," ");
      if (names.some(other=>other!==name && rest.includes(" "+other+" "))) return;
      return single(choices.get(name));
    }
    if (matches.length!==1) return;
    const [name]=matches;
    // Keep lists such as “in A, B” and “in A and at B” at council level.
    // Remove the whole match first so East Brisbane stays one place.
    const rest=line.startsWith(name+" residents ")
      ? line.slice(name.length)+" " : " "+line.slice(0,-name.length);
    if (names.some(other=>other!==name && (
      (tail===name && rest.includes(" "+other+" ")) ||
      rest.includes(" in "+other+" ") || rest.includes(" at "+other+" ")
    ))) return;
    return single(choices.get(name));
  }
  return {lookup,mention};
}

// Some relay entries are navigation links. Keep only public articles.
// In Townsville the direct council URL is wrapped in a search link. Never
// save or follow the wrapper, its tracking fields or another destination.
function article(raw:string) {
  const url=new URL(raw);
  if (url.pathname.startsWith("/cdn-cgi/")) return;
  if (url.origin==="https://tcc-search.funnelback.squiz.cloud" && url.pathname==="/s/redirect") {
    const destination=new URL(url.searchParams.get("url")??"");
    if (destination.origin!=="https://www.townsville.qld.gov.au" ||
      !destination.pathname.startsWith("/about-council/news-and-publications/media-releases/")) return;
    return link(destination.origin+destination.pathname);
  }
  if (url.origin==="http://www.southgippsland.vic.gov.au" && url.pathname.startsWith("/news/article/")) url.protocol="https:";
  return link(url.href);
}

export function councilItems(items:Input[],directory:ReturnType<typeof councilDirectory>,state:string,council?:string) {
  const matched:Input[]=[];
  for (const raw of items) {
    let url;
    try { url=article(raw.url); } catch { continue; }
    if (!url || /^(email protected|read more|click here|learn more)$/i.test(raw.title)) continue;
    const item={...raw,url};
    const key=directory.lookup(state,item);
    if (!key || (council && key!==council)) continue;
    const consultation=/\b(have your say|help shape|seeks? (community )?feedback|public consultation|on exhibition)\b/i;
    const category=consultation.test(item.title) ? "consultation" : state==="ACT" ? "news" : "council";
    const suburb=directory.mention(key,item.title);
    matched.push({...item,category,places:[suburb??key],match:suburb ? "headline" : undefined});
  }
  check(matched.length || !items.length,"No council attribution matched");
  return {items:matched,skipped:items.length-matched.length};
}
