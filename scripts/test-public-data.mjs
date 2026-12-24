// The public copy of the suburb release and the public news archive hold only what may be published. All figures are invented.
import assert from "node:assert/strict";
import { existsSync,mkdtempSync,readFileSync,readdirSync,rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { build } from "esbuild";
import { places,release,secrets } from "./public-fixture.mjs";

const folder=mkdtempSync(path.join(tmpdir(),"addr-public-data-")),at=name=>path.join(folder,name);
// The public setting is read when the code runs, so one bundle serves both kinds of site.
const {outputFiles}=await build({stdin:{resolveDir:process.cwd(),loader:"ts",contents:`
  export { credits,publicProfile,publicSummary,publish } from "./scripts/public/release";
  export { accuses,held } from "./scripts/public/people";
  export { publicSource } from "./scripts/public/sources";
  export { lawChanges } from "./scripts/updates/news";
  export { refresh } from "./scripts/updates/refresh";
  export { builtins } from "./scripts/updates/sources";
  export { prune,store,previous,writer } from "./scripts/updates/storage";
  export { batch } from "./scripts/updates/normalize";
  export { creditLine } from "./src/lib/updates/model";
  export { withReader } from "./src/lib/updates/database";
  export { compareSuburbs,mapSelection,profile,searchSuburbs } from "./src/lib/suburbs/search";
  export { snapshot } from "./src/lib/suburbs/database";
  export { resolvePlace } from "./src/lib/community/places";`},bundle:true,write:false,format:"cjs",platform:"node",packages:"external"});
const require=(await import("node:module")).createRequire(path.resolve("package.json"));
// Packages resolve from the repo, not from the temporary folder.
const loaded={exports:{}};
new Function("module","exports","require",outputFiles[0].text)(loaded,loaded.exports,require);
const lib=loaded.exports;
const throws=(run,pattern)=>assert.throws(run,pattern);

try {
  release(at("full"));
  const first=await lib.publish(at("full"),at("suburbs"));
  assert.equal(first.suburbs,3);
  assert.equal((await lib.publish(at("full"),at("suburbs"))).version,first.version,"The same release publishes to the same version");
  assert.deepEqual(readdirSync(at("suburbs/releases")),[first.version+".sqlite"],"No draft is left behind");
  await assert.rejects(lib.publish(at("suburbs"),at("again")),/already the public one/);
  await assert.rejects(lib.publish(at("full"),at("full")),/folder of its own/);

  // Nothing private anywhere in the file, free pages included.
  const bytes=readFileSync(at("suburbs/releases/"+first.version+".sqlite")).toString("latin1");
  for (const [name,secret] of Object.entries(secrets)) assert(!bytes.toLowerCase().includes(String(secret).toLowerCase()),name);
  for (const word of ["Shorted","G-NAF","leafy-suburban","nswFsr"]) assert(!bytes.includes(word),word);
  const db=new DatabaseSync(at("suburbs/releases/"+first.version+".sqlite"),{readOnly:true});
  const tables=db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'geo_index_%' AND name NOT LIKE 'sqlite_%'").all().map(r=>r.name).sort();
  assert.deepEqual(tables,["address","boundary","council","geo_index","locality","manifest","map_part","postcode","profile"]);
  assert.equal(db.prepare("SELECT count(*) AS n FROM address").get().n,0);
  for (const row of db.prepare("SELECT state,flood,bushfire,planning,properties,summary,evidence FROM locality JOIN profile USING(sal)").all()) {
    const evidence=JSON.parse(row.evidence),vic=row.state==="VIC";
    for (const value of [row.flood,row.bushfire,row.planning,evidence.planning,evidence.hazards.floodSource,evidence.heat]) assert.equal(value!=null,vic,"Victoria alone");
    assert.equal(row.properties,0);
    assert(evidence.listings===null && evidence.benchmarks===null && evidence.hazards.permanentWaterSharePct===.5 && evidence.census.population>0);
    assert.equal(evidence.census.seifa_irsad_decile_aus,7,"The page shows this ranking, so the public copy keeps it");
  }
  db.close();
  // A field nobody has read about stays behind.
  const odd=lib.publicProfile({amenities:{parksCount:1,surprise:1},census:{population:1,surprise:1},hazards:{surprise:1},market:[{source:"other",value:1}],surprise:1},"VIC");
  assert(!JSON.stringify(odd).includes("surprise") && odd.market.length===0);
  assert(!("surprise" in lib.publicSummary({state:"VIC",surprise:1})));

  // A source whose licence note changed stops the copy.
  const full=path.join(at("full/releases"),readdirSync(at("full/releases"))[0]);
  const edit=new DatabaseSync(full),manifest=JSON.parse(edit.prepare("SELECT document FROM manifest").get().document);
  edit.prepare("UPDATE manifest SET document=?").run(JSON.stringify({...manifest,sources:manifest.sources.map(s=>s.id==="census" ? {...s,licence:"All rights reserved"} : s)}));
  await assert.rejects(lib.publish(at("full"),at("suburbs")),/terms noted for census changed/);
  edit.prepare("UPDATE manifest SET document=?").run(JSON.stringify(manifest));edit.close();
  // The notes match the ones the release is built with.
  const evidence=readFileSync("scripts/suburbs/evidence.py","utf8").split("CREDITS = {")[1].split("\n}\n")[0];
  for (const [id,{read}] of Object.entries(lib.credits)) {
    const entry=evidence.split('"'+id+'": (')[1]?.split("\n    ),")[0].split("\n    \"")[0];
    assert(entry?.includes('"'+read+'"'),"Read the terms for "+id+" again");
  }

  // The site refuses the full release and answers from the public one.
  process.env.ADDR_PUBLIC="1";process.env.ADDR_UPDATES_DIR=at("updates");
  process.env.ADDR_SUBURBS_DIR=at("full");
  throws(()=>lib.snapshot(),/unavailable/);
  process.env.ADDR_SUBURBS_DIR=at("suburbs");
  assert.equal(lib.searchSuburbs({q:"fixture"}).results.length,3);
  assert.equal(lib.mapSelection({measure:"elevation"}).length,3);
  for (const measure of ["flood","bushfire","planning","properties"]) throws(()=>lib.mapSelection({measure}),/public site/);
  for (const coverage of ["installed","profile"]) throws(()=>lib.searchSuburbs({coverage}),/public site/);
  const vale=lib.profile({sal:places[0].sal});
  assert(!vale.notes.some(n=>/register/.test(n)) && vale.release.sources.every(s=>s.attribution && s.licence && s.url));
  assert(lib.compareSuburbs({codes:"29991,29992"}).notes.some(n=>/Victoria only/.test(n)));
  throws(()=>lib.resolvePlace("29991:"+secrets.street),/find that location/);
  throws(()=>lib.resolvePlace("00000000-0000-4000-8000-000000000001"),/find that location/);

  // News: only sources on the list, a notice about a street shown for its suburb, and an archive of its own.
  const source={id:"abs",name:"Fixture source",url:"https://example.org/",category:"works",manual:true,config:"c",targets:[{scope:{key:"VIC",label:"Victoria",level:"state"},ancestors:["AU","VIC"]}]};
  const rows=lib.batch(source,[{title:"Works",url:"https://example.org/1",places:["29991:MADE UP STREET","29991"]}]);
  assert.deepEqual(rows[0].update.scopes.map(s=>s.key),["29991"]);
  const archive=lib.writer();
  for (const id of ["abs","council-vic"]) {const s={...source,id};lib.store(archive,s,lib.previous(archive,s),{rows:lib.batch(s,[{title:"Works",url:"https://example.org/"+id,places:["29991"]}]),skipped:0});}
  assert.deepEqual(lib.prune(archive,lib.publicSource),["council-vic"]);
  assert.deepEqual(archive.prepare("SELECT DISTINCT source FROM items").all().map(r=>r.source),["abs"]);
  assert.equal(archive.prepare("SELECT count(*) AS n FROM locations").get().n,archive.prepare("SELECT count(*) AS n FROM locations JOIN items ON id=item").get().n);

  // Nobody a government has acted against. The headlines are made up, in the forms regulators and ministers use.
  const about=(title,category="news",summary)=>lib.accuses({title,category,summary});
  for (const title of ["Estate agent charged over trust fund misuse","Example agency fined for underquoting","Agents accused of rental bidding",
    "Builder to face court on multiple charges","VCAT cancels licence of Sample Vale agent","Company to pay $20,000 and change its practices",
    "Conveyancer's licence cancelled over client funds","Unlicensed building works costs Example Person $57,100","REAL ESTATE AGENT BANNED FOR LIFE",
    "Real estate agent ordered to pay more than $22,000","First prosecution under building law","Example Pty Ltd - Public warning","Supreme Court orders second shutdown"])
    assert(about(title),title);
  assert(about("Notice","news","A builder allegedly took deposits."));
  for (const title of ["Two bridge upgrades a step closer","$10 million commitment for a community hub","More than 1,200 homes declared State Significant",
    "Wattle Court footpath","Tennis court upgrade","Planning permit process for up to four dwellings","Australia’s population up 1.4% in June"]) assert(!about(title),title);
  assert(!about("Building Legislation (Enforcement) Amendment Act 2026","legislation"));

  // A source that covers every subject shows only the kinds addr needs, so wording the check doesn't know stays out too.
  for (const id of ["nsw-government","nsw","qld-government","sro"]) {
    assert(lib.publicSource(id),id);
    for (const title of ["Sample agency representative exits industry for six months","Bandit caught in Fair Trade dragnet","Example Pty Ltd inspected","Building sites on notice",
      "Fined builder leaves 20 new homes unfinished"]) assert(lib.held(id,{title,category:"news"}),title);
    for (const title of ["Rezoning to unlock hundreds more homes","Example Road upgrade complete","Changes to state taxes December 2026","$50 million funding package for a sample suburb","Draft regional plan open for comment",
      "650 new homes fast tracked across a sample region","New rent bidding rules start today"]) assert(!lib.held(id,{title,category:"news"}),title);
  }
  assert(!lib.held("abs",{title:"Household wealth falls 1.4% in the September quarter",category:"market"}));

  const feed=(name,items)=>`<?xml version="1.0"?><rss version="2.0"><channel><title><![CDATA[Consumer Affairs Victoria - ${name}]]></title>${items.map(title=>
    `<item><title><![CDATA[${title}]]></title><pubDate><![CDATA[Wed, 26 Nov 2025 01:25:00]]></pubDate><link><![CDATA[https://www.consumer.vic.gov.au/latest-news/a]]></link></item>`).join("")}</channel></rss>`;
  const base="https://www.consumer.vic.gov.au/RSS.aspx?RssType=legislationupdates";
  assert.deepEqual(lib.lawChanges(feed("Legislation updates",["New rights for renters","Unrelated change"]),base),
    [{url:"https://www.consumer.vic.gov.au/latest-news/a",title:"New rights for renters",publishedOn:"2025-11-26"}]);
  throws(()=>lib.lawChanges(feed("News alerts",["New rights for renters"]),base),/Not the law changes feed/);
  throws(()=>lib.lawChanges("<html>Sorry</html>",base),/Not the law changes feed/);

  assert.match(readFileSync("scripts/updates/sources.ts","utf8"),/publicMode\(\) \? \[outlet\("vic-consumer-law"/);

  // A refresh drops one, and the next clears what an earlier version let in.
  const notices=[["Example agency fined","fined"],["New homes approved","homes"]].map(([title,path])=>({title,url:"https://example.org/"+path}));
  await lib.refresh(archive,{source,minutes:0,parse:()=>({items:notices,skipped:0})});
  const titles=()=>archive.prepare("SELECT document FROM items").all().map(row=>JSON.parse(row.document).title).sort();
  assert.deepEqual(titles(),["New homes approved","Works"]);
  lib.store(archive,source,lib.previous(archive,source),{rows:lib.batch(source,notices),skipped:0});
  assert.equal(titles().length,3);
  lib.prune(archive,lib.publicSource,lib.held);
  assert.deepEqual(titles(),["New homes approved","Works"]);
  assert.equal(archive.prepare("SELECT count(*) AS n FROM locations WHERE item NOT IN (SELECT id FROM items)").get().n,0);
  archive.close();
  assert(lib.withReader(open=>open!==null));
  delete process.env.ADDR_PUBLIC;
  throws(()=>lib.writer(),/folder of their own/);
  process.env.ADDR_UPDATES_DIR=at("other");lib.writer().close();
  process.env.ADDR_PUBLIC="1";
  throws(()=>lib.withReader(()=>1),/Not a public archive/);
  throws(()=>lib.writer(),/folder of their own/);
  for (const id of ["vic-consumer","council-vic","region-vic-east","council-yarra-ranges","melbourne-permits","cash-rate","conversation-housing","act-ministers","building-codes","infrastructure","housing","wa-acts","anything-new"])
    assert(!lib.publicSource(id),id);
  for (const id of ["abs","abs-approvals","rba","sro","vic-rents","maroondah-works"]) assert(lib.publicSource(id),id);
  // Every name on the list is a source addr really has, and each says whose it is.
  const names=readFileSync("scripts/public/sources.ts","utf8").match(/new Set\(\[([^]*?)\]\)/)[1].match(/"[a-z-]+"/g).map(n=>n.slice(1,-1));
  const code=["scripts/updates/sources.ts","scripts/updates/yarra-ranges.json","scripts/updates/victoria.json","src/lib/updates/local-projects.ts"].map(f=>readFileSync(f,"utf8")).join("\n");
  for (const name of names) assert(new RegExp('(?:id"?: ?|html\\(|outlet\\(|consultation\\()"'+name+'"').test(code),name);
  assert.match(lib.creditLine("Read at {checked}, {year}.","2026",Date.UTC(2026,11,1)),/^Read at 1 December 2026, 2026\.$/);
  assert.equal(lib.creditLine("Department {year}. CC BY",undefined,0),"Department. CC BY");
  assert(!existsSync(at("community")));
  console.log("PASS public data: private fields, listings and unsettled records stay behind, and news keeps to its list");
} finally {
  rmSync(folder,{recursive:true,force:true});
}
