// Offline by default. A temporary release includes a split suburb, repeated
// street names and units with the same site address. No real accounts or feeds.
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { NextRequest } from "next/server";
import { GET } from "../src/app/api/updates/route";
import { GET as briefRoute } from "../src/app/api/brief/route";
import { readBrief } from "../src/lib/brief/read";
import { changes, versions } from "../src/lib/brief/model";
import { resolvePlace } from "../src/lib/community/places";
import { read } from "../src/lib/community/read";
import { communityFile, database } from "../src/lib/community/storage";
import { snapshot } from "../src/lib/suburbs/database";
import { readUpdates, history } from "../src/lib/updates/read";
import { updatesFile } from "../src/lib/updates/database";
import { australian, eventDay, pageSize, type Entry } from "../src/lib/updates/model";
import { projectQuestion, projectSources } from "../src/lib/updates/local-projects";
import { cycle, shift } from "../src/lib/brief/week";
import { advance, outcome, parsePilot, type Pilot } from "../src/lib/brief/pilot";
import { reminder } from "../src/lib/brief/calendar";
import { councilDirectory, councilItems, newswire } from "./updates/councils";
import { listing, register, syndication } from "./updates/feeds";
import { batch, normalize, prepareSource } from "./updates/normalize";
import { permits } from "./updates/permits";
import { refresh } from "./updates/refresh";
import { configured, manual } from "./updates/sources";
import { testTopics } from "./test-topics";
import { previous, rematchCouncils, store, writer } from "./updates/storage";

const root=mkdtempSync(join(tmpdir(),"addr-updates-test-"));
const sal="21111",other="21112",street=sal+":TEST ROAD",first="unit-one",second="unit-two",peer="vicmap-addr-111";
const west="LGA:24600",east="LGA:24410";
function setup() {
  process.env.ADDR_SUBURBS_DIR=root;
  process.env.ADDR_UPDATES_DIR=join(root,"updates");
  process.env.ADDR_COMMUNITY_DIR=join(root,"accounts");
  const active="b".repeat(64);
  mkdirSync(join(root,"releases"));
  writeFileSync(join(root,"current.json"),JSON.stringify({active}));
  const db=new DatabaseSync(join(root,"releases",active+".sqlite"));
  db.exec(`PRAGMA user_version=1;
    CREATE TABLE manifest(document);
    INSERT INTO manifest VALUES('{"schema":1,"geographicLocalities":3,"sources":[{}]}');
    CREATE TABLE locality(sal,name,state,summary);
    CREATE TABLE profile(sal,evidence);
    CREATE TABLE council(code,info);
    CREATE TABLE address(id,uuid,peer,sal,number,unit,street,street_sort,query);`);
  for (const [code,name] of [["24600","Example West"],["24410","Example East"]]) {
    db.prepare("INSERT INTO council VALUES(?,?)").run(code,JSON.stringify({name,displayName:name,stateCode:"VIC",kind:"council"}));
  }
  for (const [key,name,state] of [[sal,"Example","VIC"],[other,"Elsewhere","VIC"],["11111","Example","NSW"]]) {
    db.prepare("INSERT INTO locality VALUES(?,?,?,?)").run(key,name.toLowerCase(),state,
      JSON.stringify({name,salCode:key,state,slug:name.toLowerCase(),postcodes:["3000"]}));
    const council=key===sal ? {lga:"24600",displayName:"Example West",share:.8,website:"https://west.example.org",
      overlaps:[{lga:"24600",share:.8},{lga:"24410",share:.2}]} :
      key===other ? {lga:"24410",displayName:"Example East",website:"https://east.example.org",share:1} : null;
    db.prepare("INSERT INTO profile VALUES(?,?)").run(key,JSON.stringify({council}));
  }
  for (const [key,unit,place,road] of [[first,"1",sal,"TEST ROAD"],[second,"2",sal,"TEST ROAD"],
    ["third","",other,"TEST ROAD"],["fourth","",sal,"OTHER ROAD"]]) {
    db.prepare("INSERT INTO address VALUES(?,?,?,?,?,?,?,?,?)").run(key,key,key===first?peer:null,place,"12",unit,road,"12",unit+road);
  }
  db.close();
}

const info={id:"community-office",name:"Local office",url:"https://west.example.org/",category:"news",places:["AU"]};
const story=(id:string,...places:string[])=>({id,url:info.url+id,title:id+" update",publishedOn:"2026-11-01",places});
const page=(where:string|string[],options="")=>readUpdates(new URLSearchParams(options),
  [where].flat().map(p=>resolvePlace(p).trail));
const get=(query:string)=>GET(new NextRequest("http://localhost/api/updates?"+query));

async function geography() {
  assert.equal((await get("place="+sal).json()).total,0);
  const brief=(q:string)=>briefRoute(new NextRequest("http://localhost/api/brief?"+q));
  for (const q of ["","place=","place=AU","place=NSW","place=21111&place=21112","place=21111&view=all",
    "place=21111&view=week&view=week","place=AU&view=week"]) assert.equal(brief(q).status,400,q);
  assert.equal(brief("place=39999").status,404);
  assert.equal(brief("place=21111").headers.get("cache-control"),"no-store");
  assert.equal(readBrief(sal).highlights,undefined);
  const weekly=brief("place=21111&view=week");
  assert.equal(weekly.headers.get("cache-control"),"no-store");
  const body=await weekly.json();
  assert.equal(body.notices,undefined);
  assert.deepEqual(body.threads,[]);
  assert.equal(cycle("2026-10-04",1),"2026-09-28"); // Sydney's 23-hour day
  assert.equal(cycle("2026-04-05",0),"2026-04-05"); // Sydney's 25-hour day
  assert.equal(shift("2026-12-31",1),"2027-01-01");
  const event=reminder("https://example.org/brief?place=21111","2026-10-04",1,new Date("2026-10-04T10:00Z"));
  assert.match(event,/DTSTART:20261005T090000\r\n/);
  assert.match(event,/RRULE:FREQ=WEEKLY;BYDAY=MO\r\n/);
  assert(!event.includes("21111") && !event.includes("place="));
  assert(event.split("\r\n").every(line=>line.length<=75));
  const pilot:Pilot={start:"2026-12-31",stage:"saved"};
  const at=Date.parse("2026-12-31T01:00Z");
  assert.equal(parsePilot("not a result"),null);
  assert.equal(parsePilot('{"start":"2026-02-29","stage":"saved"}'),null);
  assert.deepEqual(parsePilot(JSON.stringify({...pilot,place:sal})),pilot);
  assert.equal(advance(pilot,pilot.start,at,"opened"),pilot);
  assert.equal(advance(pilot,"2027-01-01",at+86400000,"opened"),pilot);
  assert.equal(advance(pilot,"2027-01-31",at,"opened"),pilot);
  const returned=advance(pilot,"2027-01-01",at,"returned");
  assert.equal(outcome(returned,"2027-01-01").shownChange,false);
  assert.equal(outcome(returned,"2027-01-31").returned,true);
  const opened=advance(returned,"2027-01-30",at,"opened");
  assert.equal(advance(opened,"2027-01-30",at,"returned"),opened);
  assert.deepEqual(outcome(opened,"2027-01-31"),{study:"addr-brief-30d-v1",
    complete:true,returned:true,shownChange:true,openedChange:true});
  assert.ok(!existsSync(communityFile()));
  assert.ok(!existsSync(updatesFile()));
  const rows=[story("National","AU"),story("State","VIC"),story("NSW","NSW"),story("West",west),story("East",east),
    story("Street",street),story("Sibling",other+":TEST ROAD"),story("Unit",first,peer),story("Neighbour",second),
    story("Region",sal,other),story("StreetB",sal+":OTHER ROAD")];
  const channel=manual({source:info,items:rows});
  const db=writer();
  assert.deepEqual(await refresh(db,channel),{added:rows.length,revised:0,skipped:0});
  db.close();
  const reopened=writer();
  try {
    assert.deepEqual(await refresh(reopened,channel),{added:0,revised:0,skipped:0});
    assert.equal(page("AU").total,rows.length);
    assert.equal(page("NSW").total,2);
    assert.equal(page(sal).partial.length,2);
    assert.equal(page(sal,"scope=council").total,2);
    assert.equal(page(first,"scope="+east).total,1);
    assert.equal(page(other,"scope="+west).total,0);
    assert.equal(page(first,"scope=here").total,1);
    assert.equal(page(sal,"scope=within").total,5);
    assert.equal(page(street,"scope=within").total,3);
    assert.equal(page([first,street,sal],"scope=property").total,2);
    assert.equal(page(sal,"scope=here").results[0].title,"Region update");
    assert.deepEqual(page(peer),page(first));
    assert.equal(page(first,"scope=property").results[0].scopes.length,1);
    assert.equal(page(other,"scope=street").total,1);
    assert.equal(page(first).total,7);
    assert.equal(page(first,"q=neighbour").total,0);
    assert.equal(page(first,"q=sibling").total,0);
    const now=Date.parse("2026-11-03T01:00:00Z");
    const local=readBrief(first,now);
    assert.deepEqual(readBrief(peer,now),local);
    assert.deepEqual(local.highlights?.news.map(item=>item.title),["Unit update","Street update","Region update"]);
    assert.equal(local.partial,true);
    assert.deepEqual(local.conversations,[]);
    assert.ok(!existsSync(communityFile()));
    assert.deepEqual(readBrief(other+":TEST ROAD",now).highlights?.news.map(n=>n.scopes[0].key),
      [other+":TEST ROAD",other,east]);
    assert.deepEqual(readBrief(first,now-10*86400000).highlights,{news:[],housing:[]});
    const review={at:now,versions:versions(local)};
    assert.deepEqual(changes(undefined,versions(local)),{});
    assert.deepEqual(changes(review,versions(local)),{});
    const sourceId=local.highlights!.news[0].id;
    assert.deepEqual(changes(review,{...review.versions,[sourceId]:"2","thread-1":"25/0"}),
      {[sourceId]:"Updated","thread-1":"New"});
    assert.deepEqual(changes({at:now,versions:{"thread-5":"16/1"}},{"thread-5":"28/2"}),{"thread-5":"Updated"});
    assert.equal(page("AU","q=unit&kind=news").total,2); // also searches both unit labels
    assert.equal(page("AU","kind=planning").total,0);
    assert.equal(page(sal,"source=missing").total,0);
    const before=page(first,"scope=here").results[0];
    const revised={...story("Unit",second),title:"Updated scope",summary:"Relocated crossing",stage:"withdrawn"};
    await refresh(reopened,manual({source:info,items:[revised]}));
    assert.equal(page(first,"scope=here").total,0);
    assert.equal(page(second,"scope=here").total,2);
    const after=page(second,"q=updated").results[0];
    assert.equal(before.id,after.id);
    assert.equal(after.firstSeen,before.firstSeen);
    assert.equal(after.revision,2);
    assert.equal(after.stage,"withdrawn");
    assert(!readBrief(second,now).highlights?.news.some(n=>n.id===after.id));
    assert.equal(page(second,"q=relocated").total,1);
    assert.deepEqual(history(before.id).map(h=>h.update.title),["Updated scope","Unit update"]);
    assert.equal(get("history="+before.id).status,200);
    assert.equal(get("history="+"a".repeat(32)).status,404);
    assert.equal(get("place=LONDON").status,404);
    for (const query of ["offset=-3","offset=NaN","scope=town","kind=__proto__","sort=unsafe","history=none"]) {
      assert.equal(get(query).status,400,query);
    }
    assert.equal(get("place="+sal).headers.get("cache-control"),"no-store");
    // A failed source batch cannot leave a partly retargeted item.
    await assert.rejects(refresh(reopened,manual({source:info,items:[rows[7],story("Unknown","29999")]})));
    assert.equal(page(first,"scope=here").total,0);
    assert.equal(history(before.id).length,2);
    assert.equal(page(second).sources[0].failed,true);
    const prior=previous(reopened,channel.source);
    await refresh(reopened,manual({source:info,items:[revised]}));
    assert.throws(()=>store(reopened,channel.source,prior,{rows:[],skipped:0}),/Concurrent/);
    assert.equal(page(second).sources[0].failed,false);
    const more=[...Array(27)].map((_,i)=>story("Pagination"+i,street,other));
    await refresh(reopened,manual({source:info,items:more}));
    const listings=[0,pageSize,2*pageSize].flatMap(offset=>page([street,other],"q=pagination&offset="+offset).results);
    assert.equal(listings.length,27);
    assert.equal(new Set(listings.map(t=>t.id)).size,27);
    // A second source carrying the same canonical URL is one result.
    await refresh(reopened,manual({source:{...info,id:"syndicated"},items:[{...more[0],url:more[0].url+"?utm_source=x"}]}));
    assert.equal(page("AU","q=pagination").total,27);
    assert.equal(page("AU","source=syndicated").total,1);
    // A locality without a mapped council can use named statewide context.
    // A generic state headline or the identically named VIC locality cannot substitute.
    await refresh(reopened,manual({source:info,items:[
      {...story("NSW building","NSW"),category:"data",observation:{measure:"approvals",period:"2026-10",value:88}},
      {...story("NSW planning","NSW"),category:"planning"},
    ]}));
    const fallback=readBrief("11111",now);
    assert.deepEqual(fallback.highlights?.news.map(n=>n.title),["NSW planning update"]);
    assert.deepEqual(fallback.highlights?.housing.map(n=>[n.scopes[0].key,n.observation?.value]),[["NSW",88]]);
    assert.deepEqual(readBrief(first,now).highlights?.housing,[]);
  } finally { reopened.close(); }
}

function parsing() {
  const base=info.url;
  const source=prepareSource({...info,places:[west]});
  for (const bad of [{title:" "},{summary:"a".repeat(601)},{url:"javascript:alert(1)"},{url:"https://user:pw@example.org"},
    {url:"https://example.org/?token=secret"},{url:"http://localhost"},{category:"invalid"},
    {publishedOn:"2026-02-29"},{stage:"proposal",effectiveOn:"2027-05-01"},{stage:"approved"},
    {places:[]},{places:[other]},{places:["AU"]},{places:["LGA:99999"]},{places:[sal+":FAKE STREET"]},{html:"<b>"}]) {
    assert.throws(()=>normalize(source,{...story("Bad",first),...bad}));
  }
  const one=story("Same",street);
  const today=australian.format(Date.now());
  const reviewed={...one,publishedOn:shift(today,-2),reviewedOn:today};
  assert.equal(eventDay(normalize(source,reviewed).update),reviewed.publishedOn);
  assert.throws(()=>normalize(source,{...reviewed,reviewedOn:shift(today,1)}),/manual source/);
  assert.throws(()=>normalize(source,{...reviewed,reviewedOn:shift(today,-3)}),/manual source/);
  assert.throws(()=>normalize(prepareSource(info,"feed"),reviewed),/manual source/);
  for (const {source:publisher,items} of projectSources) for (const record of items) {
    assert(!("question" in record));
    const key=record.places[0];
    const entry:Entry={...record,source:publisher.id,id:"example",category:publisher.category,
      scopes:[{key,label:"Example",level:key.includes(":")?"street":"suburb"}],firstSeen:0,changed:0,revision:1};
    assert(projectQuestion(entry)?.title.endsWith("?"));
    assert(!projectQuestion({...entry,source:"mirror"}));
    assert(!projectQuestion({...entry,summary:"Revised project"}));
    assert(!projectQuestion({...entry,match:"permit"}));
    assert(!projectQuestion({...entry,scopes:[{...entry.scopes[0],key:"11111"}]}));
  }
  assert.equal(batch(source,[one,one]).length,1);
  assert.throws(()=>batch(source,[one,{...one,title:"Different"}]));
  const rss=`<rss xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><item>
    <title>Example residents invited to comment</title><dc:creator>Example West Council</dc:creator>
    <link>https://west.example.org/council</link><pubDate>Sun, 01 Nov 2026 13:00:00 GMT</pubDate>
    <description>Never store this</description></item></channel></rss>`;
  const news=syndication(rss,base);
  assert.equal(news[0].publishedOn,"2026-11-02");
  assert(!JSON.stringify(news).includes("Never store"));
  assert.throws(()=>syndication(rss.slice(0,-15),base));
  assert.throws(()=>syndication("<!DOCTYPE html>"+rss,base));
  const directory=councilDirectory();
  const matching=councilItems([...news,{...news[0],publisher:"Example East Council"},
    {...news[0],url:"https://west.example.org/news?auth=private"}],directory,"VIC");
  assert.equal(matching.skipped,2);
  assert.equal(matching.items[0].match,"headline");
  assert.deepEqual(matching.items[0].places,[sal]);
  assert.throws(()=>councilItems(news,directory,"NSW"));
  // Council notices often use a trailing locality, as in "Lane closure, Bowen Hills".
  // Both Example and Elsewhere are served by the eastern council in this fixture.
  const eastNotice=(title:string)=>councilItems([{...news[0],title,publisher:"Example East Council",
    url:"https://east.example.org/notice"}],directory,"VIC").items[0];
  for (const title of ["Lane closure, Example","Supply interruption – Example","Road works: EXAMPLE",
    "Sullivans Rd, Example, reopens to traffic","Example – Kerbside rubbish collection update",
    "Footpath repairs in Example – Progress update","Example Library repair works to start",
    "Help create a Place Plan for Example","Example town centre road works complete",
    "Car park closed at Example","Works on Test Road, Example","Footpath repairs in Example",
    "Elsewhere Industry Hub officially opens in Example"]) {
    assert.deepEqual(eastNotice(title).places,[sal],title);
    assert.equal(eastNotice(title).match,"headline",title);
  }
  for (const title of ["Works on Example Road","Lane closure, Unknown","Lane closure, Example East",
    "Example Road upgrade keeps communities moving","Example Coast summer swim season",
    "Example Island Road upgrade","Example Council annual report","Example – work at Elsewhere Library",
    "Works at Elsewhere, Example, and other towns","Example Library and Elsewhere Pool close early",
    "Works in Elsewhere, Example","Water outages in Example and Elsewhere","Updates, Elsewhere, Example",
    "Closures in Elsewhere and at Example","Works at Elsewhere, then in Example",
    "Sessions in Elsewhere & in Example","Works in Elsewhere, repairs at Example",
    "Example residents can now visit the office in Elsewhere"]) {
    assert.deepEqual(eastNotice(title).places,["LGA:24410"],title);
    assert.equal(eastNotice(title).match,undefined,title);
  }
  const atom=syndication(`<feed><entry><title>Title &amp; more</title>
    <link href="/test"/><updated>2026-12-10T01:00:00+08:00</updated></entry></feed>`,base);
  assert.equal(atom[0].updatedOn,"2026-12-10");
  assert.equal(atom[0].title,"Title & more");
  assert.equal(atom[0].url,base+"test");
  const act={name:"Housing Act",titleId:"C2020A00110",registerId:"C2026C01000",registeredAt:"2026-12-01T06:00:00",compilationNumber:"2"};
  const records=register(JSON.stringify({value:[act,{...act,name:"Unrelated Act"}]}));
  assert.equal(records.length,1);
  assert.equal(records[0].stage,"compilation");
  assert.equal(records[0].registeredOn,"2026-12-01");
  assert.equal(records[0].publishedOn,undefined);
  assert.equal(records[0].effectiveOn,undefined);
  const html=`<div class="abs-media-release"><h2><a href="/a">Home loans</a></h2>
    <time datetime="2026-12-01T00:00:00Z">1 December 2026</time></div>`;
  assert.equal(listing("abs",html,base)[0].url,base+"a");
  assert.throws(()=>listing("abs","<html>Sorry</html>",base));
  const permit=(addr:string,id:string)=>({council_ref:id,issue_date:"2026-10-01",
    address:addr+", EXAMPLE VIC 3000",permit_certificate_type:"Building Permit"});
  const results=[permit("Unit 1, Level 1, 12 Test Road","BP-1"),permit("12 Test Road","BP-2"),
    permit("12-14 Test Road","BP-3"),permit("12 Other Road","BP-4"),permit("112 Unknown Road","BP-5"),
    permit("12 Other Road","BP-2"),{...permit("12 Other Road","BP-6"),issue_date:"2027-01-12"},
    {...permit("12 Other Road","BP-7"),address:"12 Other Road, EXAMPLE VIC 3002"}];
  const importable=permits(JSON.stringify({results}),"2026-12-01");
  assert.equal(importable.skipped,2);
  assert.deepEqual(importable.items.map(i=>i.places),[[first],[street,"fourth"],[street],["fourth"],[sal]]);
}

async function network() {
  const [feed]=configured([{...info,id:"test-news",format:"json",feed:info.url+"items.json"}]);
  const db=writer();
  let requests=0;
  const input={...story("Local",first),updatedOn:"2026-11-11"};
  const send=async (items:unknown[])=>refresh(db,feed,false,async ()=>{
    requests++;
    return new Response(JSON.stringify({items}),{headers:{etag:"v1","last-modified":"Thu, 12 Nov 2026 12:00:00 GMT"}});
  });
  try {
    await send([input]);
    assert.deepEqual(await refresh(db,feed,true,async()=>{throw new Error("Too early");}),{deferred:true});
    await refresh(db,feed,false,async(_,init)=>{
      requests++;
      assert.equal(init?.redirect,"error");
      assert.equal(new Headers(init.headers).get("if-none-match"),"v1");
      assert.ok(new Headers(init.headers).get("if-modified-since"));
      return new Response(null,{status:304});
    });
    assert.equal(requests,2);
    const firstRead=()=>page(first,"source=test-news").results[0];
    assert.equal(firstRead().revision,1);
    await send([{...input,title:"Old",updatedOn:"2026-11-06"}]);
    assert.equal(firstRead().title,input.title);
    await send([{...input,title:"New",updatedOn:"2026-11-14"}]);
    assert.equal(firstRead().revision,2);
    for (const response of [new Response("private diagnostic",{status:503}),new Response("{"),
      new Response("x",{headers:{"content-length":"5000000"}}),new Response("")]) {
      await assert.rejects(refresh(db,feed,false,async()=>response));
      const existing=page(first,"source=test-news");
      assert.equal(existing.results[0].title,"New");
      assert(existing.sources.find(s=>s.id==="test-news")?.failed);
      assert(!JSON.stringify(existing).includes("private diagnostic"));
    }
    await send([]);
    assert.equal(firstRead().title,"New");
    assert(!page(first).sources.find(s=>s.id==="test-news")?.failed);
  } finally { db.close(); }
}

function olderNotices() {
  const db=writer();
  const make=(id:string)=>prepareSource({...info,id,url:newswire,category:"council",places:["VIC"]},"feed");
  const local=make("test-region"),relay=make("test-state");
  const link="https://east.example.org/traffic";
  const notice={...story("stable-guid",east),url:link,title:"Bridge closure, Example",publisher:"Example East Council"};
  const query="q=bridge+closure";
  const metadata=()=>db.prepare("SELECT * FROM sources WHERE id=?").get(relay.id);
  try {
    // Only the regional copy remains in the current feed. The older copy
    // should not continue to put the notice into every neighbouring suburb.
    store(db,local,previous(db,local),{rows:batch(local,[{...notice,places:[sal],match:"headline"}]),skipped:0});
    const inputs=[notice,{...notice,id:"two",url:link+"2",title:"Works in Elsewhere and in Example"},
      {...notice,id:"three",url:link+"3",title:"Market, Example",publisher:"Example West Council"}];
    store(db,relay,previous(db,relay),{rows:batch(relay,inputs),skipped:2,etag:"unchanged"});
    store(db,relay,previous(db,relay),{failure:"HTTP 503"});
    const prior=metadata();
    const before=page(other,query).results[0];
    assert.equal(before.scopes[0].key,east);
    assert.equal(rematchCouncils(db,[{...relay,config:"different release"}]),0);
    assert.equal(rematchCouncils(db,[local,relay]),1);
    assert.equal(rematchCouncils(db,[local,relay]),0);
    assert.deepEqual(metadata(),prior);
    assert.equal(page(other,query).total,0);
    assert.equal(page(other,"source=test-state").total,2);
    assert.equal(page(sal,query).total,1);
    const corrected=page(sal,query+"&scope=here&source=test-state").results[0];
    assert.equal(corrected.id,before.id);
    assert.equal(corrected.firstSeen,before.firstSeen);
    assert.equal(corrected.match,"headline");
    assert.deepEqual(history(before.id).map(h=>h.update.scopes[0].key),[sal,east]);
  } finally { db.close(); }
}

function following() {
  const db=database();
  db.exec(`INSERT INTO members(id,name,avatar,salt,digest) VALUES(1,'user','{}','',''),(2,'other','{}','','');
    INSERT INTO follows VALUES (1,'21111','Example','suburb'),(1,'21111:TEST ROAD','Test Road','street'),
      (1,'29999','Retired','suburb'),(2,'NSW','New South Wales','state');`);
  const query=new URLSearchParams("view=updates&following=1&q=pagination");
  const member={id:1,name:"user",readThrough:0,avatar:{animal:0,sky:0,accessory:0}};
  assert.throws(()=>read(db,null,query));
  const mine=read(db,member,query);
  const other=read(db,{...member,id:2},query);
  assert(mine.mode==="updates" && mine.feed.total===27);
  assert(other.mode==="updates" && other.feed.total===0);
  assert(!mine.following.some(p=>p.key==="NSW"));
  assert.deepEqual(other.following.map(p=>p.key),["NSW"]);
  db.close();
}

async function test() {
  setup();
  try {
    parsing();
    await geography();
    await network();
    await testTopics(root);
    following();
    olderNotices();
    console.log("Updates passed. Scope, unit identity, imports, revisions, failed refreshes, pagination, following and API validation.");
  } finally {
    snapshot().db.close();
    rmSync(root,{recursive:true,force:true});
  }
}
test().catch(e=>{console.error(e);process.exitCode=1;});
