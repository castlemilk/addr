import { queenslandStatements } from "../../src/lib/updates/model";
import { states } from "../../src/lib/suburbs/types";
import { snapshot } from "../../src/lib/suburbs/database";
import { councilDirectory, councilItems, newswire } from "./councils";
import { listing, register, syndication, waSubjects } from "./feeds";
import { check, link, object, prepareSource, type Source } from "./normalize";
import { permitFeed, permits, permitTable } from "./permits";
import regions from "./regions.json";
import supplemental from "./council-feeds.json";
import { analysis, bulletin, canberra, infrastructureNews, lawChanges, projects, queensland, rate } from "./news";
import { rentCatalogue, rentRelease } from "./rents";
import { release, statistics, type Statistic } from "./statistics";
import victoria from "./victoria.json";
import notices from "./yarra-ranges.json";
import { publicMode } from "../../src/lib/public/mode";
import { publicSource } from "../public/sources";
import { projectSources } from "../../src/lib/updates/local-projects";

type ReadPage=(url:string)=>Promise<string>;
type Parsed={items:unknown;skipped:number};

export type Channel={
  source:Source;
  minutes:number;
  readsDetails?:boolean;
} & (
  {feed?:string; parse:(body:string,read:ReadPage)=>Parsed|Promise<Parsed>; release?:never} |
  {feed:string; release:(body:string)=>ReturnType<typeof release | typeof rentRelease>}
);
const results=(items:unknown)=>({items,skipped:0});
type Parser=(body:string,url:string,read:ReadPage)=>Parsed|Promise<Parsed>;

function channel(value:unknown,feed:string,parse:Parser,{minutes=360,version=1,readsDetails=false}={}):Channel {
  const url=link(feed);
  // A changed parser must see the feed again even if its ETag is unchanged.
  const source=prepareSource(value,JSON.stringify([url,version,snapshot().release.version]));
  return {source,feed:url,minutes,readsDetails:readsDetails || source.category==="consultation",parse:(body,read)=>parse(body,url,read)};
}

export function manual(data:unknown):Channel {
  object(data);
  check(Array.isArray(data.items) && data.items.length,"No items to import");
  const source=prepareSource(data.source);
  return {source,minutes:0,parse:()=>results(data.items)};
}

// This is an operator-owned, local manifest. Publishable feed URLs only.
// No HTTP endpoint accepts sources, network locations, credentials or HTML.
export function configured(data:unknown):Channel[] {
  check(Array.isArray(data) && data.length>0 && data.length<=100,"Expected a list of feeds");
  return data.map(item=>{
    object(item);
    check(item.format==="rss" || item.format==="atom" || item.format==="json","Unknown feed format");
    return channel(item,link(item.feed),(body,url)=>results(item.format==="json" ?
      JSON.parse(body).items : syndication(body,url)),{minutes:60});
  });
}

function abs(key:Statistic):Channel {
  const {name,path}=statistics[key];
  const url="https://www.abs.gov.au/statistics/"+path+"/latest-release";
  const source=prepareSource({id:"abs-"+key,name:"ABS · "+name,url,category:"data",places:["AU"],
    credit:"© Commonwealth of Australia, Australian Bureau of Statistics. CC BY 4.0. Selected observations formatted by addr."},
    JSON.stringify([url,1,snapshot().release.version]));
  return {source,feed:url,minutes:360,release:body=>release(key,body)};
}

function news() {
  function outlet(id:string,name:string,place:string,url:string,credit:string,read:(body:string,base:string)=>unknown,
    feed=url,category="news") {
    return channel({id,name,places:[place],url,category,credit},feed,(body,base)=>results(read(body,base)));
  }
  function consultation(id:string,name:string,code:string,url:string) {
    const roads=id==="yarra-roads";
    return channel({id,name,places:["LGA:"+code],url,category:roads?"works":"consultation",
      credit:"Council project register. Check the project page for participation dates and how to submit feedback."},
      url,(body,base,read)=>projects(body,base,roads,read,code),{version:2});
  }
  const act="https://www.cmtedd.act.gov.au/open_government/";
  const actNews=act+"inform/act_government_media_releases";
  const actRss=act+"functions/functionality/media_release_rss_feeds/latest_";
  const actCredit="© Australian Capital Territory. ACT Government media release. See original for attribution.";
  const attribution="The Conversation. CC BY-ND. Headlines link to the original analysis by the named authors.";
  return [
    consultation("yarra-projects","Shaping Yarra Ranges","27450","https://shaping.yarraranges.vic.gov.au/consultations"),
    consultation("yarra-roads","Shaping Yarra Ranges · Roads","27450","https://shaping.yarraranges.vic.gov.au/roads"),
    consultation("maroondah-projects","Your Say Maroondah","24410","https://yoursay.maroondah.vic.gov.au/"),
    consultation("knox-projects","Have Your Say Knox","23670","https://haveyoursay.knox.vic.gov.au/"),
    consultation("melbourne-projects","Participate Melbourne","24600","https://participate.melbourne.vic.gov.au/"),
    outlet("conversation-business","The Conversation · Business","AU","https://theconversation.com/au/business",
      attribution,(xml,base)=>analysis(xml,base,"business"),"https://theconversation.com/au/business/articles.atom"),
    outlet("conversation-housing","The Conversation · Housing","AU","https://theconversation.com/topics/housing-376",
      attribution,(xml,base)=>analysis(xml,base,"housing"),"https://theconversation.com/topics/housing-376/articles.atom"),
    outlet("conversation-environment","The Conversation · Environment","AU","https://theconversation.com/au/environment",
      attribution,(xml,base)=>analysis(xml,base,"environment"),"https://theconversation.com/au/environment/articles.atom","environment"),
    outlet("act-ministers","ACT Government · Ministers","ACT",actNews,actCredit,canberra,actRss+"minister_media_releases_rss"),
    outlet("act-directorates","ACT Government · Directorates","ACT",actNews,actCredit,canberra,actRss+"directorate_media_releases_rss"),
    outlet("infrastructure","Australian Government · Infrastructure","AU","https://minister.infrastructure.gov.au/",
      "© Commonwealth of Australia. Department of Infrastructure ministerial media releases.",infrastructureNews,
      "https://minister.infrastructure.gov.au/rss.xml"),
    outlet("building-codes","Australian Building Codes Board","AU","https://www.abcb.gov.au/news",
      "© Australian Building Codes Board. See original for licence.",(body,base)=>bulletin("abcb",body,base)),
    outlet("nsw-government","NSW Government","NSW","https://www.nsw.gov.au/ministerial-releases",
      "© State of New South Wales. For current information go to www.nsw.gov.au. CC BY 4.0.",
      (body,base)=>bulletin("nsw",body,base)),
    channel({id:"qld-government",name:"Queensland Government",places:["QLD"],url:queenslandStatements,
      category:"news",credit:"© State of Queensland. CC BY 4.0."},queenslandStatements,
      async (body,url,read)=>results(await queensland(body,url,read)),{version:2,readsDetails:true}),
    outlet("vic-consumer","Consumer Affairs Victoria","VIC","https://www.consumer.vic.gov.au/latest-news",
      "© State of Victoria (Consumer Affairs Victoria). CC BY 4.0.",(body,base)=>bulletin("consumer",body,base)),
    // The public site takes this in place of the list above, which names people in court cases.
    ...(publicMode() ? [outlet("vic-consumer-law","Consumer Affairs Victoria · Law changes","VIC",
      "https://www.consumer.vic.gov.au/resources-and-tools/legislation","© State of Victoria (Consumer Affairs Victoria). CC BY 4.0.",
      lawChanges,"https://www.consumer.vic.gov.au/RSS.aspx?RssType=legislationupdates","legislation")] : []),
    outlet("cash-rate","Reserve Bank of Australia · Cash rate","AU","https://www.rba.gov.au/statistics/cash-rate/",
      "© Reserve Bank of Australia. CC BY 4.0. Target rates from the decision table.",rate,undefined,"data"),
  ];
}

const registerUrl="https://api.prod.legislation.gov.au/v1/Versions?$select=titleId,name,registeredAt,registerId,compilationNumber&$orderby=registeredAt%20desc&$top=500";
export function builtins():Channel[] {
  const all=installed();
  return publicMode() ? all.filter(({source})=>publicSource(source.id)) : all;
}

function installed():Channel[] {
  let lookup:ReturnType<typeof councilDirectory>|undefined;
  const council=(state:string,local?:{code?:string;slug:string;name:string})=>{
    const slug=local?.slug??state.toLowerCase();
    const place=local?.code ? "LGA:"+local.code : state;
    const regional=local && !local.code;
    const feed=newswire+(regional ? "" : local ? "council/" : "state/")+slug+".xml";
    return channel({id:(regional ? "region-" : "council-")+slug,name:(local?.name??state)+" · Council News Wire",url:newswire,
      category:"council",places:[place],credit:"Relayed by Council News Wire, Jonathon Marsden for LG News Roundup."},
      feed,(body,url)=>councilItems(syndication(body,url),lookup??=councilDirectory(),state,local?.code ? place : undefined),
      {version:2,minutes:regional || Object.hasOwn(supplemental,slug) ? 360 : 30});
  };
  const html=(id:"abs"|"rba"|"sro"|"nsw"|"housing",name:string,url:string,place:string,category:string,credit:string)=>
    channel({id,name,url,places:[place],category,credit},url,(body,base)=>results(listing(id,body,base)));
  return [
    manual(notices),
    manual(victoria),
    ...projectSources.map(manual),
    ...news(),
    {source:prepareSource({id:"vic-rents",name:"Homes Victoria · Rental Report",places:["VIC"],url:rentCatalogue,category:"data",
      credit:"© State of Victoria, Homes Victoria. CC BY 4.0. Quarterly median rents by local government area, All properties."},
      JSON.stringify([rentCatalogue,1,snapshot().release.version])),feed:rentCatalogue,minutes:360,release:rentRelease},
    ...(Object.keys(statistics) as Statistic[]).map(abs),
    channel({id:"melbourne-permits",name:"City of Melbourne",category:"planning",places:["LGA:24600"],url:permitTable,
      credit:"City of Melbourne, Building Permits (CC BY). Matched to the most specific register location available. Verify the site using the permit reference."},
      permitFeed,body=>permits(body)),
    html("housing","National Housing Supply and Affordability Council","https://nhsac.gov.au/news","AU","news",
      "© Commonwealth of Australia. CC BY 4.0."),
    channel({id:"federal-register",name:"Federal Register of Legislation",url:"https://www.legislation.gov.au/",
      category:"legislation",places:["AU"],credit:"Based on content from the Federal Register of Legislation at {checked}. For the latest information on Australian Government legislation please go to https://www.legislation.gov.au. CC BY 4.0. Selected by addr."},
      registerUrl,body=>results(register(body))),
    channel({id:"wa-acts",name:"WA Legislation",url:"https://www.legislation.wa.gov.au/legislation/statutes.nsf/feeds.html",
      category:"legislation",places:["WA"],credit:"Parliamentary Counsel’s Office of Western Australia. Selected Acts as passed."},
      "https://www.legislation.wa.gov.au/legislation/statutes.nsf/aspassed.atom",(body,url)=>
        results(syndication(body,url).filter(item=>waSubjects.test(item.title)).map(item=>({...item,stage:"enacted"})))),
    html("abs","Australian Bureau of Statistics","https://www.abs.gov.au/media-centre/media-releases","AU","market",
      "© Commonwealth of Australia, Australian Bureau of Statistics. CC BY 4.0."),
    html("rba","Reserve Bank of Australia","https://www.rba.gov.au/media-releases/","AU","market",
      "Source: Reserve Bank of Australia {year}. CC BY 4.0."),
    html("sro","State Revenue Office Victoria","https://www.sro.vic.gov.au/news","VIC","news",
      "© State of Victoria (State Revenue Office). CC BY 4.0."),
    html("nsw","NSW Planning","https://www.planning.nsw.gov.au/news","NSW","planning",
      "© State of New South Wales and Department of Planning, Housing and Infrastructure {year}. CC BY 4.0."),
    ...states.map(state=>council(state)),
    ...Object.entries(regions).map(([slug,name])=>council(slug.split("-")[0].toUpperCase(),{slug,name})),
    ...Object.entries(supplemental).flatMap(([slug,code])=>{
      const row=snapshot().db.prepare("SELECT info FROM council WHERE code=?").get(code);
      if (!row) return [];
      const {stateCode,displayName}=JSON.parse(String(row.info));
      return [council(stateCode,{code,slug,name:displayName})];
    }),
    council("VIC",{code:"27450",slug:"yarra-ranges",name:"Yarra Ranges"}),
    council("VIC",{code:"24410",slug:"maroondah",name:"Maroondah"}),
  ];
}
