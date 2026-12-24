import { load } from "cheerio/slim";
import { brisbane, type Category } from "../../src/lib/updates/model";
import { snapshot } from "../../src/lib/suburbs/database";
import { syndication } from "./feeds";
import { australian, check, day, link, type Input } from "./normalize";

const building=/\b(NCC|codes?|construction|building|homes|housing|planning|development|apartments?|renovations?|zoning|standards?)\b/i;
const market=/\b(buyers?|mortgages?|rba|inflation|auctions?|agents?|landlords?|real estate|property|properties|rent(?:ing|al|ers?|s)?|housing market|tenan(?:cy|ts?)|interest rates?|home loans?)\b/i;
const infrastructure=/\b(showgrounds?|infrastructure|road|street|avenue|highway|freeway|motorway|drive|bridge|lanes?|overpass|upgrades?|parks?|paths?|playgrounds?|sports?|pools?|libraries|library)\b/i;
const transport=/\b(rail|stations?|trains|train (?:services?|lines?|stations?)|bus(?:es)?|tram|cycling|bikes?|metro)\b/i;
const environment=/\b(floods?|coastline|creek|bushfire|environment|landslide|wetlands?|biodiversity|waterways?)\b/i;
const consultation=/\b(have your say|get their say|consultation open|help (?:us )?(?:shape|plan|improve|design|decide)|(?:community|public) feedback)\b/i;
const clean=(raw:string)=>raw.trim().replace(/\s+/g," ");
function category(title:string):Category|undefined {
  if (/\b(awards?|nominees|finalists)\b|^building (?:an? |our )/i.test(title)) return;
  if (consultation.test(title)) return "consultation";
  if (transport.test(title) && !/mountain bike/i.test(title)) return "transport";
  if (environment.test(title)) return "environment";
  if (infrastructure.test(title)) return "works";
  if (building.test(title)) return "planning";
  if (market.test(title)) return "market";
}

function calendar(raw:string) {
  check(/^\d{1,2} [a-z]{3,9} \d{4}$/i.test(raw),"Unexpected publisher date");
  const date=new Date(raw+" 00:00 UTC");
  check(date.getUTCDate()===Number(raw.split(" ")[0]),"Invalid publisher date");
  return day(date.toISOString().slice(0,10));
}

const pages={
  nsw:{row:".nsw-list-item__content",link:".nsw-list-item__title a",date:".nsw-list-item__info"},
  consumer:{row:".article-list article",link:".heading a",date:".date"},
  abcb:{row:".card-list .card",link:".image-card-title a",date:".image-card-meta"},
};
export function bulletin(page:keyof typeof pages,body:string,base:string) {
  const $=load(body),spec=pages[page];
  const rows=$(spec.row);
  check(rows.length>0 && rows.length<=100,"Missing or unexpected published notices");
  const items:Input[]=[];
  for (const node of rows.toArray()) {
    const anchor=$(node).find(spec.link).first();
    const title=clean(anchor.text());
    const href=anchor.attr("href");
    check(title && href,"Missing bulletin link");
    const publishedOn=calendar(clean($(node).find(spec.date).first().text()));
    const kind=category(title);
    if (!kind || (page==="consumer" && !market.test(title)) ||
      (page==="abcb" && /webinar|CPD|Tutor modules|worked examples/i.test(title))) continue;
    items.push({url:new URL(href,base).href,title,publishedOn,category:page==="consumer"?"news":kind});
  }
  return items;
}

/**
 * Consumer Affairs Victoria's feed of law changes. Its other news is mostly court cases and fines, and its labels don't
 * say which: some cases are only "News alerts". The feed's name is checked, in case the site ever answers with another.
 */
export function lawChanges(xml:string,base:string):Input[] {
  check(!/<!DOCTYPE|<!ENTITY/i.test(xml),"Invalid XML feed");
  const $=load(xml,{xml:true});
  check(clean($("rss > channel > title").text())==="Consumer Affairs Victoria - Legislation updates","Not the law changes feed");
  const nodes=$("rss > channel > item");
  check(nodes.length>0 && nodes.length<=100,"Missing or unexpected law changes");
  return nodes.toArray().flatMap(node=>{
    const field=(name:string)=>clean($(node).children(name).first().text());
    const title=field("title"),href=field("link");
    // The time has no zone and no am or pm, so only its day is used.
    const date=/^[A-Z][a-z]{2}, (\d{2} [A-Z][a-z]{2} \d{4}) \d{2}:\d{2}:\d{2}$/.exec(field("pubDate"));
    check(title && href && date,"Incomplete law change");
    return market.test(title) || building.test(title) ? [{url:new URL(href,base).href,title,publishedOn:calendar(date[1])}] : [];
  });
}

function statements(body:string) {
  const $=load(body);
  const articles=$('script[type="application/ld+json"]').toArray()
    .map(node=>JSON.parse($(node).text())).filter(data=>data["@type"]==="NewsArticle");
  check(articles.length>0 && articles.length<=100,"Missing Queensland statements");
  return articles;
}

// A statement can mention several dates. Accept an explicit consultation
// deadline on the matching article, never a construction or opening date.
function statementDeadline(html:string,url:string,title:string):Pick<Input,"stage"|"closesOn"> {
  const article=statements(html).find(item=>typeof item.mainEntityOfPage==="string" &&
    new URL(item.mainEntityOfPage,url).href===url && clean(item.headline)===title);
  check(typeof article?.articleBody==="string","Cannot verify Queensland statement");
  const $=load(article.articleBody);
  $("script,style,noscript").remove();
  const line=clean($.root().text());
  const ends=/\b(?:consultation(?: period| process)?|submissions?|feedback)(?: (?:will be|is|are|remains?) (?:open|accepted|invited))? (?:closes?(?: on)?|until|by) (?:[A-Za-z]+day,? )?(\d{1,2} [A-Za-z]{3,9} \d{4})\b/gi;
  const dates=new Set(Array.from(line.matchAll(ends),m=>calendar(m[1])));
  return dates.size===1 ? {stage:"proposal",closesOn:[...dates][0]} : {stage:"unconfirmed"};
}

export async function queensland(body:string,base:string,read:(url:string)=>Promise<string>) {
  const items:Input[]=[];
  for (const data of statements(body)) {
    const title=clean(data.headline);
    const kind=category(title);
    if (!kind) continue;
    const date=new Date(data.datePublished);
    check(title && typeof data.mainEntityOfPage==="string" && Number.isFinite(date.getTime()),"Incomplete Qld statement");
    const url=new URL(data.mainEntityOfPage,base);
    check(url.origin===new URL(base).origin && !url.username && !url.password && !url.search && !url.hash &&
      /^\/statements\/\d+$/i.test(url.pathname),"Unknown Qld statement link");
    const publishedOn=brisbane.format(date);
    const timing=kind==="consultation" ? statementDeadline(await read(url.href),url.href,title) : {};
    items.push({title,publishedOn:day(publishedOn),url:url.href,category:kind,...timing});
  }
  return items;
}

export function canberra(body:string,base:string) {
  const origin="https://www.cmtedd.act.gov.au/open_government/inform/act_government_media_releases/";
  return syndication(body,base).flatMap(item=>{
    check(item.url.startsWith(origin),"Unexpected ACT media release URL");
    if (/\b(prescribed burns?|hazard reduction burn)\b/i.test(item.title)) return [];
    const kind=/\b(library|libraries|pools?|parks?)\b/i.test(item.title) &&
      !/\b(upgrades?|upgraded|design|feedback|proposal|construction|tender)\b/i.test(item.title) ? "news" : category(item.title);
    return kind ? [{...item,category:kind}] : [];
  });
}

// The housing and environment feeds include international stories. Require
// explicit Australian context for those feeds.
export function analysis(body:string,base:string,edition:"business"|"housing"|"environment") {
  const entries=syndication(body,base);
  const $=load(body,{xml:true});
  const articles=$("feed > entry");
  check(entries.length===articles.length,"Unexpected analysis feed");
  const items:Input[]=[];
  for (const [index,item] of entries.entries()) {
    const australian=/\b(australia(?:ns?)?|melbourne|sydney|brisbane|perth|adelaide|hobart|canberra|darwin)\b/i.test(item.title);
    if (edition==="business" ? !market.test(item.title) && !building.test(item.title) : !australian) continue;
    if (edition==="environment" && !/\b(heatwaves?|floods?|droughts?|bushfires?|coastal erosion|water supply|urban heat)\b/i.test(item.title)) continue;
    const article=articles.eq(index);
    const names=article.children("author").children("name").toArray().map(el=>clean($(el).text()).split(",")[0]);
    check(names.length && /Creative Commons/i.test(article.children("rights").text()),"Missing analysis attribution");
    const publisher="The Conversation · "+names.join(", ");
    items.push({...item,publisher,category:edition==="environment"?"environment":"news",places:/\bremote NT\b/.test(item.title)?["NT"]:["AU"]});
  }
  return items;
}

export function infrastructureNews(body:string,base:string) {
  // These RSS dates contain a local calendar day and no UTC offset.
  const xml=body.replace(/<pubDate>[a-z]{3}, (\d{4}-\d\d-\d\d) \d\d:\d\d<\/pubDate>/gi,"<pubDate>$1</pubDate>");
  const items:Input[]=[];
  for (const item of syndication(xml,base)) {
    if (!item.url.includes("/media-release/")) continue;
    const kind=category(item.title);
    if (!kind) continue;
    const national=/\b(australia(?:ns?)?|national|nationwide)\b/i.test(item.title);
    if (!national) continue;
    // The feed uses a mutable headline as its GUID. Use the article URL instead.
    items.push({url:item.url,title:item.title,publishedOn:item.publishedOn,category:kind});
  }
  return items;
}

export function rate(body:string,url:string,today=australian.format(new Date())):Input[] {
  const $=load(body);
  const table=$("table").filter((_,t)=>/Cash rate target/i.test($(t).find("thead").text())).first();
  const rows=table.find("tbody tr");
  check(rows.length>=2,"Missing RBA decision table");
  function decision(index:number) {
    const row=rows.eq(index);
    const date=calendar(clean(row.find("th").first().text()));
    const value=clean(row.find("td").eq(1).text());
    check(/^\d{1,2}\.\d\d$/.test(value),"Unknown RBA target");
    return {date,value};
  }
  const current=decision(0),previous=decision(1);
  check(current.date>previous.date && current.date<=today,"Check RBA decision dates");
  const label=(d:string)=>new Date(d).toLocaleDateString("en-AU",{day:"numeric",month:"long",year:"numeric",timeZone:"UTC"});
  return [{id:"target",url,title:"RBA cash rate target is "+current.value+"%",effectiveOn:current.date,
    summary:"The target was "+current.value+"% on "+label(current.date)+" and "+previous.value+"% on "+label(previous.date)+".",
    updatedOn:current.date}];
}

// Some project cards omit the year. Confirm the same month and day in
// the public participation form or page. Never assume the current year.
async function participationDates(summary:string,url:string,read:(url:string)=>Promise<string>):Promise<Pick<Input,"stage"|"closesOn">> {
  if (/\b(has closed|engagement closed|reviewing the feedback|submissions are (currently )?being reviewed|endorsed by)\b/i.test(summary)) {
    return {stage:"closed"};
  }
  if (/\b(engagement opens|opening soon|consultation opens)\b/i.test(summary)) return {stage:"upcoming"};
  const match=/\b(?:closes?(?: on)?|before|until|by) (?:[A-Za-z]+day )?(\d{1,2}) (January|February|March|April|May|June|July|August|September|October|November|December)(?: (\d{4}))?\b/i.exec(summary);
  if (!match) return {};
  const [,date,month,explicit]=match;
  if (explicit) return {stage:"proposal",closesOn:calendar(date+" "+month+" "+explicit)};
  const html=await read(url);
  const suffix=calendar(date+" "+month+" 2000").slice(4);
  const dates=new Set<string>();
  for (const form of html.matchAll(/"endDate"\s*:\s*"(\d{4}-\d\d-\d\d)[ T]/g)) {
    if (form[1].endsWith(suffix)) dates.add(day(form[1]));
  }
  const $=load(html);
  $("script,style,noscript").remove();
  const visible=clean($.root().text());
  const full=new RegExp("\\b0?"+Number(date)+" "+month+" (20\\d\\d)\\b","ig");
  for (const mention of visible.matchAll(full)) dates.add(day(mention[1]+suffix));
  if (dates.size!==1) return {stage:"unconfirmed"};
  return {stage:"proposal",closesOn:[...dates][0]};
}

// The card's location field identifies an audience. A council-wide list,
// ambiguous name or malformed tag gives us no more precision than the feed.
function projectArea(value:string|undefined,council:string|undefined) {
  if (!value || !council || value.length>512) return {};
  let names:unknown;
  try {names=JSON.parse(value);} catch {return {};}
  if (!Array.isArray(names) || names.length!==1 || typeof names[0]!=="string") return {};
  const name=clean(names[0]).toLowerCase();
  if (!name) return {};
  const rows=snapshot().db.prepare(`SELECT sal FROM locality JOIN profile USING(sal)
    WHERE name=? AND (json_extract(evidence,'$.council.lga')=? OR
      EXISTS(SELECT 1 FROM json_each(evidence,'$.council.overlaps') WHERE json_extract(value,'$.lga')=?))`)
    .all(name,council,council);
  return rows.length===1 ? {places:[String(rows[0].sal)],match:"project" as const} : {};
}

export async function projects(html:string,base:string,roads:boolean,read:(url:string)=>Promise<string>,council?:string) {
  const $=load(html);
  const rows=$("article.project");
  check(rows.length && rows.length<=100,"No project listing");
  const items:Input[]=[];
  let skipped=0;
  for (const node of rows.toArray()) {
    const row=$(node),anchor=row.find("a").first(),title=clean(row.find(".card-heading").first().text());
    const href=anchor.attr("href");
    const stamp=row.find("time.dt-updated").first().attr("datetime");
    if (!href || !title || new URL(href,base).origin!==new URL(base).origin) {skipped++;continue;}
    const url=link(new URL(href,base).href);
    const status=roads ? {} : await participationDates(clean(row.find(".card-summary").text()),url,read);
    const area=projectArea(row.attr("data-project-location"),council);
    items.push({title,url,category:roads?"works":"consultation",updatedOn:stamp?day(stamp):undefined,...status,...area});
  }
  check(items.length,"No council project links");
  return {items,skipped};
}
