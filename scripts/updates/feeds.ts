import { load } from "cheerio/slim";
import { australian, check, day, type Input } from "./normalize";

const clean=(value:string)=>value.replace(/\s+/g," ").trim();


function feedDay(value:string) {
  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) return day(value);
  const parsed=new Date(value);
  check(Number.isFinite(parsed.getTime()) && /(?:GMT|UTC|Z|[+-]\d\d:?\d\d)$/i.test(value),"Missing or invalid feed date");
  // Preserve the local calendar date in ISO timestamps. Council News Wire
  // sends RFC 822 instants, including midnight in eastern Australia.
  return /^\d{4}-\d{2}-\d{2}T/.test(value) ? day(value.slice(0,10)) : day(australian.format(parsed));
}

export function syndication(xml:string,base:string):Input[] {
  check(!/<!DOCTYPE|<!ENTITY/i.test(xml) && /<\/(?:rss|rdf:RDF|feed)>\s*$/i.test(xml),"Invalid XML feed");
  const $=load(xml,{xml:true});
  const atom=$("feed").length>0;
  check(atom || $("channel").length,"No RSS or Atom channel");
  const nodes=atom ? $("feed > entry") : $("channel > item, rdf\\:RDF > item");
  check(nodes.length>0 && nodes.length<=5000,"Missing or excessive feed entries");
  return nodes.toArray().map(node=>{
    const el=$(node);
    const field=(name:string)=>clean(el.children(name).first().text());
    const title=field("title");
    const href=atom ? el.children('link[rel="alternate"],link:not([rel])').first().attr("href") : field("link");
    const id=field(atom ? "id" : "guid");
    const published=field(atom ? "published" : "pubDate") || field("dc\\:date");
    const updated=field("updated");
    check(href && title && (published || updated),"Incomplete feed entry");
    return {id:id && !/^https?:\/\//i.test(id) ? id : undefined,title,url:new URL(href,base).href,
      publishedOn:published ? feedDay(published) : undefined,updatedOn:updated ? feedDay(updated) : undefined,
      publisher:field("dc\\:creator")||undefined};
  });
}

const federalSubjects=/\b(housing|help to buy|home (?:guarantee|equity|loans?|ownership)|foreign acquisitions|real property|affordable housing|residential (?:premises|land|tenancies)|construction code|building code|national rental|biodiversity conservation (?:regulations|act|amendment)|urban development)\b/i;

export function register(body:string):Input[] {
  const {value}=JSON.parse(body);
  check(Array.isArray(value) && value.length>0 && value.length<=500,"Invalid Federal Register response");
  const items:Input[]=[];
  for (const record of value) {
    const {name,registeredAt,titleId,registerId,compilationNumber}=record;
    check(typeof name==="string" && typeof registerId==="string" && typeof titleId==="string" &&
      typeof registeredAt==="string","Incomplete registration");
    if (!federalSubjects.test(name) || !/^[CF]\d{4}[ACL]\d{5}$/.test(registerId)) continue;
    check(/^[A-Z]\d{4}[A-Z]\d{5}$/.test(titleId),"Invalid legislation identifier");
    const compilation=Number(compilationNumber)>0;
    items.push({id:registerId,title:clean(name),reference:registerId,stage:compilation?"compilation":"registered",
      registeredOn:day(registeredAt.slice(0,10)),url:"https://www.legislation.gov.au/"+titleId+"/"+(compilation?registerId:"asmade")});
  }
  return items;
}

export const waSubjects=/\b(housing|building|strata|land (?:tax|act|administration|management)|property|tenanc(?:y|ies)|planning and development|valuation of land|transfer of land|built environment|local government|environmental protection)\b/i;
const listings={
  housing:{row:".view-content .item",link:"h2 a",date:"time",attr:"datetime",include:/./},
  abs:{row:".abs-media-release",link:"h2 a",date:"time",attr:"datetime",
    include:/\b(dwelling|dwellings|construction|building|housing|home|loans|rent|rents|inflation|CPI|economy|wage|population|unemployment|investors|living costs?)\b/i},
  rba:{row:"article.rss-mr-item",link:".title a",date:"time",attr:"datetime",include:/monetary policy decision/i},
  sro:{row:"[data-date][data-tags]",link:"a",date:"",attr:"data-date",
    include:/land_tax|transfer_stamp_duty|home_owner|property|land_transfer|vacant_residential|suburban rail loop|land tax|bushfire|duty revenue|building legislation/i},
  nsw:{row:".nsw-card__content",link:".nsw-card__title a",date:".nsw-card__date",attr:"",
    include:/planning|hazard|housing|rezoning|application|BASIX|development|finance guarantee/i},
};

export function listing(key:keyof typeof listings,body:string,base:string):Input[] {
  const $=load(body);
  const spec=listings[key];
  const rows=$(spec.row);
  check(rows.length>0 && rows.length<=1000,"Publisher listing changed");
  const items:Input[]=[];
  for (const node of rows.toArray()) {
    const row=$(node),anchor=row.find(spec.link).first();
    const title=clean((key==="sro" ? anchor.find("h3") : anchor).text());
    const date=spec.date ? row.find(spec.date).first() : row;
    const raw=spec.attr ? date.attr(spec.attr) : clean(date.text()).replace(/^Published on:\s*/i,"");
    if (key==="nsw" && !raw) continue;
    if (key==="housing" && clean(row.find(".badge").text())!=="Media release") continue;
    check(title && raw && anchor.attr("href"),"Listing missing title, date or link");
    let publishedOn:string;
    if (key==="nsw") {
      check(/^\d{1,2} [A-Za-z]{3,9} \d{4}$/.test(raw),"Unexpected planning date");
      publishedOn=new Date(raw+" 00:00 UTC").toISOString().slice(0,10);
    } else publishedOn=day(raw.slice(0,10));
    if (!spec.include.test(title+" "+(row.attr("data-tags")??""))) continue;
    const act=key==="sro" && /Amendment Act \d{4}$/.test(title);
    items.push({title,url:new URL(anchor.attr("href")!,base).href,publishedOn,
      category:act ? "legislation" : /^have your say/i.test(title) ? "consultation" : undefined});
  }
  return items;
}
