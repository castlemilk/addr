// Uses the synthetic suburb release owned by test-updates.ts.
import assert from "node:assert/strict";
import { strToU8, zipSync } from "fflate";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { change } from "../src/lib/community/actions";
import { readBrief, readWeek } from "../src/lib/brief/read";
import { collect, defaultSettings, shift } from "../src/lib/brief/week";
import { weeklyGroup } from "../src/lib/brief/relevance";
import { changes, versions } from "../src/lib/brief/model";
import { AlreadyDiscussed, resolveSources, sourceRefs } from "../src/lib/community/citations";
import { buildDialogue, localQuestions, localStory, postFromUpdate, suggestTurn, withoutTurn } from "../src/lib/community/dialogue";
import { type Command, type Prompt } from "../src/lib/community/model";
import { resolvePlace } from "../src/lib/community/places";
import { read } from "../src/lib/community/read";
import { database } from "../src/lib/community/storage";
import { draftable, featured, suggestions } from "../src/lib/community/suggestions";
import { councilDirectory, councilItems } from "./updates/councils";
import { analysis, bulletin, canberra, infrastructureNews, projects, queensland, rate } from "./updates/news";
import { australian } from "./updates/normalize";
import { refresh } from "./updates/refresh";
import { rentRelease } from "./updates/rents";
import { manual } from "./updates/sources";
import { release } from "./updates/statistics";
import { writer } from "./updates/storage";

function statistics() {
  const page=(reference:string,dataset:string)=>`<div class="field--name-field-abs-reference-period">
    <span class="field__item">${reference}</span></div><div class="field--name-field-abs-release-date">
    <span class="field__item">08/12/2026 11:30am AEDT</span></div>
    <a href="https://dataexplorer.abs.gov.au/vis?df[id]=${dataset}"></a>`;
  const series=(id:string,attrs:string,points:string)=>`<message:StructureSpecificData>
    <message:DataSetID>${id}</message:DataSetID><Series ${attrs}>${points}</Series>
    </message:StructureSpecificData>`;
  const landing=page("October 2026","BA_LGA2026");
  assert.throws(()=>release("approvals",landing,"2026-12-07"));
  assert.throws(()=>release("approvals",page("October 2026","unknown"),"2026-12-10"));
  const reader=release("approvals",landing,"2026-12-10");
  assert.equal(reader.url,"https://data.api.abs.gov.au/rest/data/BA_LGA2026/1.9.TOT.TOT...M?lastNObservations=2&format=structurespecificdata");
  const xml=series("BA_LGA2026",'MEASURE="1" SECTOR="9" WORK_TYPE="TOT" BUILDING_TYPE="TOT" REGION_TYPE="LGA2025" REGION="24600" FREQ="M" UNIT_MEASURE="NUM" UNIT_MULT="0"',
    '<Obs TIME_PERIOD="2026-09" OBS_VALUE="25"/><Obs TIME_PERIOD="2026-10" OBS_VALUE="38"/>');
  const first=reader.read(xml).items[0];
  assert.equal(first.observation?.value,38);
  assert.equal(first.observation?.previous?.value,25);
  assert.deepEqual(first.places,["LGA:24600"]);
  assert.equal(first.publishedOn,"2026-12-08");
  assert.match(first.url,/LGA2025\.24600\.M/);
  assert.equal(reader.read(xml.replace('"38"','"0"')).items[0].observation?.value,0);
  assert.throws(()=>reader.read(xml.replace('"38"','"" OBS_STATUS="n"')));
  assert.throws(()=>reader.read(xml.replace('UNIT_MULT="0"','UNIT_MULT="3"')));
  assert.throws(()=>reader.read(xml.replace("2026-10","2026-08")));
  assert.throws(()=>reader.read(xml.replace("24600","29999")));
  assert.throws(()=>reader.read(xml.replace("BA_LGA2026","ERP_Q")));
  const price=release("prices",page("September Quarter 2026",""),"2026-12-10").read(series("RES_DWELL_ST",
    'MEASURE="5" REGION="2" FREQ="Q" UNIT_MEASURE="AUD" UNIT_MULT="3"',
    '<Obs TIME_PERIOD="2026-Q3" OBS_VALUE="891.8" OBS_STATUS="p"/>')).items[0];
  assert.deepEqual(price.places,["VIC"]);
  assert.equal(price.observation?.value,891800);
  assert.equal(price.observation?.preliminary,true);
  assert.equal(price.observation?.previous,undefined);
  const people=release("regional",page("2024-25 financial year","ERP_LGA2025"),"2026-12-10").read(
    series("ERP_LGA2025",'MEASURE="ERP" REGION="24410" REGION_TYPE="LGA2025" FREQ="A" UNIT_MEASURE="PSNS"',
      '<Obs TIME_PERIOD="2025" OBS_VALUE="160906" REPYEAREND="30-6"/>')).items[0];
  assert.match(people.title,/160,906 residents in June 2025/);
  const population=release("population",page("March 2026","ERP_Q"),"2026-12-10").read(
    series("ERP_Q",'MEASURE="1" SEX="3" AGE="TOT" REGION="AUS" FREQ="Q" UNIT_MEASURE="PSNS"',
      '<Obs TIME_PERIOD="2026-Q1" OBS_VALUE="20000000"/>')).items[0];
  assert.deepEqual(population.places,["AU"]);
  const completions=release("completions",page("June 2026",""),"2026-12-10");
  const built=series("BUILDING_ACTIVITY",
    'MEASURE="M7" REGION="2" PRICE_ADJ="CUR" BLD_WORK_TYPE="TOT" SECTOR_OWN="9" TYPE_BLDG="TOT" TSEST="10" FREQ="Q" UNIT_MEASURE="NUM" UNIT_MULT="0"',
    '<Obs TIME_PERIOD="2026-Q2" OBS_VALUE="14412"/>');
  assert.match(completions.read(built).items[0].title,/14,412 dwellings completed in Victoria/);
  assert.throws(()=>completions.read(built.replace("M7","M6")));
  const loans=release("buyers",page("September Quarter 2026",""),"2026-12-10");
  const firstHomes=series("LEND_HOUSING",
    'MEASURE="FIN_NUM" DATA_ITEM="NEWCOMMITS" LOAN_TYPE="DV8368" LOAN_PURPOSE="TOTHOUS" LENDER_TYPE="TOT" HOUSING_PURPOSE="DV5167_FHB" TSEST="10" REGION="2" FREQ="Q" UNIT_MEASURE="NUM" UNIT_MULT="0"',
    '<Obs TIME_PERIOD="2026-Q3" OBS_VALUE="8220"/>');
  const loan=loans.read(firstHomes).items[0];
  assert.equal(loan.observation?.measure,"firstBuyerLoans");
  assert.equal(new URL(loan.url).searchParams.get("df[vs]"),"1.1");
  assert.throws(()=>loans.read(firstHomes.replace("DV5167_FHB","DV5168_FHB")));
}

function rentalReport() {
  const url="https://www.dffh.vic.gov.au/quarterly-median-rents-local-government-area-june-quarter-2026";
  const page=`<table><tr><td property="dct:updated">04/11/2026</td></tr></table>
    <li class="resource-item"><p class="resource-summary">Quarterly: Median Rents by LGA Jun 2026</p>
    <a href="${url}">Download</a></li>`;
  const report=rentRelease(page,"2026-12-10");
  assert.throws(()=>rentRelease(page,"2026-10-01"));
  assert.throws(()=>rentRelease(page.replace("june-quarter","march-quarter"),"2026-12-10"));
  const target="https://www.dffh.vic.gov.au/sites/default/files/documents/202610/report.xlsx";
  assert.equal(report.redirect(target),target);
  assert.throws(()=>report.redirect(target.replace("vic.gov.au","vic.gov.au.example")));
  assert.throws(()=>report.redirect(target.replace("xlsx","html")));
  const labels=["Quarterly median rents by Local Government Area","All properties","Mar 2026","Jun 2026",
    "Count","Median","Example West","Example East","-"];
  function file(names=labels) {
    const shared=(k:string,v:number)=>'<c t="s" r="'+k+'"><v>'+v+'</v></c>';
    const row=(n:number,...cells:string[])=>'<row r="'+n+'">'+cells.join("")+'</row>';
    const table=[
      row(1,shared("A1",0)),
      row(2,shared("A2",1),shared("C2",2),shared("D2",2),shared("E2",3),shared("F2",3)),
      row(3,shared("C3",4),shared("D3",5),shared("E3",4),shared("F3",5)),
      row(4,shared("B4",6),'<c r="D4"><v>500</v></c><c r="E4"><v>77</v></c><c r="F4"><v>550</v></c>'),
      row(5,shared("B5",7),'<c r="D5"><v>490</v></c>',shared("F5",8)),
    ].join("");
    return zipSync({
      "xl/workbook.xml":strToU8('<sheet name="All properties" r:id="rId7"/>'),
      "xl/_rels/workbook.xml.rels":strToU8('<Relationship Id="rId7" Target="worksheets/sheet5.xml"/>'),
      "xl/sharedStrings.xml":strToU8('<sst>'+names.map(n=>'<si><t>'+n+'</t></si>').join("")+'</sst>'),
      "xl/worksheets/sheet5.xml":strToU8('<sheetData>'+table+'</sheetData>'),
    });
  }
  const {items,skipped}=report.read(file());
  assert.equal(skipped,1);
  assert.equal(items.length,1);
  assert.deepEqual(items[0].places,["LGA:24600"]);
  assert.equal(items[0].reference,"XLSX · All properties · F4");
  assert.deepEqual(items[0].observation,{measure:"weeklyRent",value:550,period:"2026-Q2",previous:{value:500,period:"2026-Q1"}});
  assert.throws(()=>report.read(file(labels.map(n=>n==="Jun 2026"?"Sep 2026":n))));
  assert.throws(()=>report.read(file(labels.map(n=>n==="Example West"?"Elsewhere":n))));
  assert.throws(()=>report.read(file(labels.map(n=>n==="Count"?"Median":n))));
  assert.throws(()=>report.read(new Uint8Array()));
}

async function sources() {
  const base="https://example.org/";
  const article=(title:string)=>`<div class="nsw-list-item__content">
    <h3 class="nsw-list-item__title"><a href="/x">${title}</a></h3><span class="nsw-list-item__info">1 December 2026</span></div>`;
  const notices=bulletin("nsw",article("Rail timetable changes")+article("New syllabus"),base);
  assert.equal(notices.length,1);
  assert.equal(notices[0].category,"transport");
  assert.throws(()=>bulletin("nsw","",base));
  const statement=`<script type="application/ld+json">{"@type":"NewsArticle","headline":"New homes for the region",
    "datePublished":"2026-12-01T14:15:00Z","mainEntityOfPage":"/statements/1185"}</script>`;
  const unexpected=async()=>{throw new Error("Unexpected detail request");};
  assert.equal((await queensland(statement,base,unexpected))[0].publishedOn,"2026-12-02");
  assert.equal((await queensland(statement.replace("New homes for the region","How to train apprentices"),base,unexpected)).length,0);
  const notice=statement.replace("New homes for the region","Have your say on the new precinct");
  const detail=(content:string,id="1185")=>notice.replace("1185",id).replace('{"@type"','{"articleBody":'+JSON.stringify(content)+',"@type"');
  const due="<p>The public statutory consultation process will be open until <b>21 January 2027</b>.</p>";
  const [consult]=await queensland(notice,base,async url=>{
    assert.equal(url,base+"statements/1185");
    return detail("<p>Works continue until 16 March 2027.</p>"+due);
  });
  assert.equal(consult.closesOn,"2027-01-21");
  assert.equal(consult.stage,"proposal");
  assert(!JSON.stringify(consult).includes("Works continue"));
  for (const text of ["Open until 24 December", "Works continue until 15 January 2027.",
    due+" Submissions close on 24 January 2027."]) {
    const [row]=await queensland(notice,base,async()=>detail(text));
    assert(!row.closesOn);
    assert.equal(row.stage,"unconfirmed");
  }
  await assert.rejects(queensland(notice,base,async()=>detail(due,"1184")),/statement/);
  await assert.rejects(queensland(notice.replace("/statements/1185","https://elsewhere.example/statements/1185"),base,unexpected),/statement/);
  const atom=`<feed><entry><title>Renting in Australia</title><link href="/rent"/>
    <author><name>Author Name, Researcher</name></author><rights>Creative Commons</rights>
    <published>2026-11-11T10:00:00Z</published><content>Private article body</content></entry></feed>`;
  const item=analysis(atom,base,"housing")[0];
  assert.match(item.publisher!,/Author Name/);
  assert(!JSON.stringify(item).includes("Private article body"));
  assert.equal(analysis(atom.replace("Australia","Canada"),base,"housing").length,0);
  assert.equal(analysis(atom.replace("Renting in Australia","Cash at home"),base,"business").length,0);
  assert.equal(analysis(atom.replace("Renting","Floods"),base,"environment")[0].category,"environment");
  assert.equal(analysis(atom,base,"environment").length,0);
  const rss=`<rss><channel><item><title>National infrastructure plan</title><link>/minister/media-release/plan</link>
    <pubDate>Tue, 2026-12-15 12:00</pubDate></item></channel></rss>`;
  assert.equal(infrastructureNews(rss,base)[0].publishedOn,"2026-12-15");
  const news=rss.replace("National infrastructure plan","New light rail stops").replace("Tue, 2026-12-15 12:00","2026-12-15");
  assert.throws(()=>canberra(news,base));
  const act="https://www.cmtedd.act.gov.au/open_government/inform/act_government_media_releases/";
  const transit=news.replace("/minister/",act);
  assert.equal(canberra(transit,base)[0].category,"transport");
  assert.equal(canberra(transit.replace("New light rail stops","Sports awards finalists announced"),base).length,0);
  assert.equal(canberra(transit.replace("New light rail stops","Help us help you"),base).length,0);
  assert.equal(canberra(transit.replace("New light rail stops","Library reopens next week"),base)[0].category,"news");
  const project=`<article class="project"><a href="/public-ev-charging-council-land-policy">
    <h4 class="card-heading">Charging policy</h4><time class="dt-updated" datetime="2026-12-09"></time>
    <div class="card-summary">Closes 20 December.</div></a></article>`;
  const host="https://shaping.yarraranges.vic.gov.au/";
  const form=async()=>'<script>{"endDate":"2026-12-20 23:59:59"}</script>';
  const tagged=async (locations:string,council="24600")=>(await projects(
    project.replace("class=\"project\"","class=\"project\" data-project-location='"+locations+"'"),host,true,form,council)).items[0];
  assert.deepEqual((await tagged('["Example"]')).places,["21111"]);
  assert.equal((await tagged('["example"]',"24410")).match,"project"); // partial council
  assert.equal((await tagged('["Elsewhere"]')).places,undefined); // outside this council
  assert.equal((await tagged('["Example", "Elsewhere"]',"24410")).places,undefined);
  assert.equal((await tagged('["Example"]',"11111")).match,undefined);
  assert.equal((await tagged("malformed")).match,undefined);
  const card=async (description:string,read=form)=>(await projects(project.replace("Closes 20 December.",description),host,false,read)).items[0];
  assert.equal((await card("Closes 20 December.")).closesOn,"2026-12-20");
  assert.equal((await card("Have your say before Monday 14 December",async()=>"<p>Until 14 December 2026</p>")).closesOn,"2026-12-14");
  assert.equal((await card("Apply by 13 January 2027.",async()=>{throw new Error("No request needed");})).closesOn,"2027-01-13");
  assert.equal((await card("Closes 18 January")).stage,"unconfirmed");
  assert.equal((await card("Closes 20 December",async()=>"<p>20 December 2026 or 20 December 2027</p>")).stage,"unconfirmed");
  assert.equal((await card("Community engagement has closed.")).stage,"closed");
  assert.equal((await card("Engagement opens in early 2027.")).stage,"upcoming");
  await assert.rejects(projects(project.replace('href="/','href="https://elsewhere.example/'),host,false,form));
  const rates=`<table><thead><tr><th>Cash rate target</th></tr></thead><tbody>
    <tr><th>9 Dec 2026</th><td>0.00</td><td>4.85</td></tr><tr><th>4 Nov 2026</th><td>0.25</td><td>4.85</td></tr></tbody></table>`;
  assert.equal(rate(rates,base,"2026-12-10")[0].effectiveOn,"2026-12-09");
  assert.throws(()=>rate(rates,base,"2026-12-08"));
  const directory=councilDirectory(),valid={title:"Park update",url:"https://west.example.org/news",publisher:"Example West Council"};
  const {skipped}=councilItems([valid,{...valid,url:"https://west.example.org/cdn-cgi/l/email-protection"},
    {...valid,url:"https://tcc-search.funnelback.squiz.cloud/s/redirect?url=https://example.org/a&auth=private"}],directory,"VIC");
  assert.equal(skipped,2);
}


export async function testTopics(directory:string) {
  statistics();
  rentalReport();
  await sources();
  const original=process.env.ADDR_COMMUNITY_DIR, archive=process.env.ADDR_UPDATES_DIR;
  process.env.ADDR_UPDATES_DIR=join(directory,"official");
  process.env.ADDR_COMMUNITY_DIR=join(directory,"previous");
  const old=database();
  const user={id:1,name:"Kookaburra",readThrough:0,avatar:{animal:1,sky:2,accessory:3}};
  const other={...user,id:2,name:"RedGum"};
  const insert=old.prepare("INSERT INTO members(id,name,avatar,salt,digest) VALUES(?,?,?,'','')");
  for (const u of [user,other]) insert.run(u.id,u.name,JSON.stringify(u.avatar));
  const post={action:"post",nonce:"initial-discussion",title:"Before migration",topic:"Housing",body:"",place:"21111"} as const;
  const normal=change(old,user,post);
  // Create a previous-format fixture in a separate folder, preserve its members and posts.
  old.exec("DROP TABLE citations; ALTER TABLE posts DROP COLUMN persona; PRAGMA user_version=1");
  process.env.ADDR_COMMUNITY_DIR=join(directory,"migrated");
  mkdirSync(process.env.ADDR_COMMUNITY_DIR);
  old.prepare("VACUUM INTO ?").run(join(process.env.ADDR_COMMUNITY_DIR,"community.sqlite"));
  const db=database();
  const saved=writer();
  try {
    const query=(q:string)=>read(db,null,new URLSearchParams(q));
    const thread=(id:number)=>{
      const page=query("thread="+id);
      assert(page.mode==="thread");
      return page.post;
    };
    assert.equal(thread(Number(normal)).title,post.title);
    assert.equal(db.prepare("PRAGMA user_version").get()!.user_version,3);
    const today=australian.format(Date.now());
    const civic=(title:string)=>weeklyGroup({title,category:"council",scopes:[{key:"LGA:24410",level:"council",label:"Example East"}]});
    assert.equal(civic("Council seeks developer for a housing estate"),"housing");
    assert.equal(civic("More homes in the next residential development"),"housing");
    assert.equal(civic("A new home for community sport"),undefined);
    assert.equal(civic("Home Care holiday hours"),"projects");
    assert.equal(civic("Homes and streets shine in the Christmas lights competition"),undefined);
    assert.equal(civic("New footpath and crossing upgrades"),"projects");
    assert.equal(civic("Record number of responses received for hard rubbish survey"),"projects");
    assert.equal(civic("Mayor’s column about housing"),undefined);
    assert.equal(civic("Council welcomes new Chamber CEO"),undefined);
    assert.equal(civic("December newsletter"),undefined);
    const temp={id:"public-consultations",url:"https://example.org/",name:"Council",category:"consultation",places:["AU"]};
    const item=(id:string,title:string,place="LGA:24600")=>({id,title,url:temp.url+id,places:[place],publishedOn:today});
    const ev={...item("ev","Draft public EV charging policy"),closesOn:today};
    const approval=(place:string,n:number)=>({...item(place,String(n)+" homes",place),category:"data",
      observation:{measure:"approvals",period:"2026-10",value:n}});
    const street={...item("footpath","Footpath repairs"),places:["11111","21111:TEST ROAD"],category:"works"};
    const unit={...item("one","Building code revision","unit-one"),category:"legislation"};
    const lapsed={...item("closed","Old consultation"),closesOn:"2020-01-10"};
    const inactive=["unconfirmed","closed","upcoming"].map(stage=>({...item("project-"+stage,stage),stage}));
    const source=manual({source:temp,items:[ev,approval("LGA:24600",38),approval("LGA:24410",22),street,unit,lapsed,...inactive]});
    await refresh(saved,source);
    const topics=()=>{
      const page=query("view=topics&place=21111");
      assert(page.mode==="topics");
      return page;
    };
    const local=topics();
    const brief=readBrief("21111");
    assert.deepEqual(brief.highlights?.news.map(n=>n.title),["Footpath repairs",ev.title]);
    assert.deepEqual(brief.highlights?.housing.map(h=>[h.scopes[0].key,h.observation?.value]).sort(),
      [["LGA:24410",22],["LGA:24600",38]]);
    assert.equal(brief.conversations?.[0].title,post.title);
    assert(!Object.hasOwn(brief.conversations![0],"body"));
    const week=readWeek("21111"),unitWeek=readWeek("unit-one");
    assert.equal(week.today,today);
    assert.equal(week.notices?.length,4);
    assert.equal(week.notices?.[0].kind,"closing");
    assert.equal(week.notices?.[0].url,ev.url);
    assert.equal(week.notices?.[0].question?.suburb.key,"21111");
    assert(!week.notices?.[0].question?.thread);
    assert.equal(week.notices?.find(n=>n.url===street.url)?.scope.key,"21111:TEST ROAD");
    assert(!week.notices?.some(n=>n.url===unit.url));
    assert(unitWeek.notices?.some(n=>n.url===unit.url));
    assert(!unitWeek.notices?.find(n=>n.url===unit.url)?.question);
    assert.equal(collect([week,unitWeek],{...defaultSettings,groups:["housing"]}).length,2);
    assert.deepEqual(collect([week,unitWeek],{...defaultSettings,groups:["projects"],council:false}).map(n=>n.url),
      [unit.url,street.url]);
    assert(!readWeek("21111",Date.now()+2*86400000).notices?.some(n=>n.url===ev.url));
    assert(!readBrief("21111",Date.now()+2*86400000).highlights?.news.some(n=>n.title===ev.title));
    assert.equal(local.partial.length,2);
    const housing=local.prompts.find(p=>p.topic==="Housing")!;
    assert.deepEqual(housing.sources.map(s=>s.observation?.value).sort(),[22,38]);
    assert.equal(local.prompts.filter(p=>p.topic==="Consultation").length,1);
    assert(local.prompts.some(p=>p.title.includes("Test Road")));
    assert(!local.prompts.some(p=>p.title.includes("Building code")));
    assert(!suggestions(resolvePlace("21111").trail,Date.now()+2*86400000).prompts.some(p=>p.topic==="Consultation"));
    assert(!suggestions(resolvePlace("AU").trail).prompts.length);
    const prompt=local.prompts.find(p=>p.topic==="Consultation")!;
    assert.match(prompt.title,/EV charging/);
    const preview=query("place=21111&starters=1");
    assert(preview.mode==="listing" && preview.starters?.prompts.length);
    const direct=query("place=21111&starters=1&q=before");
    assert(direct.mode==="listing" && !direct.starters);
    const trail=local.location.trail;
    const chargers=buildDialogue(prompt,trail);
    assert.deepEqual(chargers.replies.map(r=>r.parent),[0,1,2,0]);
    const names=buildDialogue({...prompt,sources:[{...prompt.sources[0],title:"Have your say on the island’s dual name",
      closesOn:"2027-01-21"}]},trail);
    assert.match(names.title,/both names/);
    assert.match(names.replies[3].body,/21 Jan 2027/);
    assert.doesNotMatch(JSON.stringify(names),/bus stop/);
    assert.match(chargers.title,/chargers/i);
    assert.match(chargers.replies[3].body,/closing date/);
    assert.deepEqual(withoutTurn(chargers.replies,0).map(r=>r.parent),[0,1,0]);
    assert.deepEqual(withoutTurn(chargers.replies,1).map(r=>r.parent),[0,1,0]);
    assert.deepEqual(withoutTurn(chargers.replies,2).map(r=>r.parent),[0,1,0]);
    assert.deepEqual(withoutTurn(chargers.replies,3).map(r=>r.parent),[0,1,2]);
    const approvals=buildDialogue(housing,trail);
    const words=approvals.replies.map(r=>r.body).join(" ");
    const answers=approvals.replies.map(r=>r.body);
    assert.match(suggestTurn(housing,"theo","Would comparing a full year help?",answers),/smooth out/);
    assert(!words.includes(suggestTurn(housing,"theo","Could you explain?",answers)));
    for (const entry of housing.sources) {
      assert(words.includes(String(entry.observation!.value)));
      assert(words.includes(entry.scopes[0].label+" council area"));
    }
    const testPrompt=(value:number):Prompt=>({...housing,sources:[{...housing.sources[0],
      observation:{...housing.sources[0].observation!,value}}]});
    const zero=buildDialogue(testPrompt(0),trail),single=buildDialogue(testPrompt(1),trail);
    assert.match(zero.title,/No approvals/);
    assert.doesNotMatch(zero.body,/which ones/);
    assert.match(zero.replies[0].body,/approved earlier/);
    assert.match(single.title,/One dwelling/);
    assert.match(single.replies[0].body,/no finish date/);
    assert.equal(localStory("Recycling and general kerbside collection delay, Example"),"collection");
    assert.equal(localStory("Christmas tree recycling at Example"),"waste");
    assert.equal(localStory("Car park changes"),"parking");
    assert.equal(localStory("Volunteer day at the dog park"),"parks");
    assert.equal(localStory("Holiday hours for the waste transfer station"),"hours");
    assert.equal(localStory("Car park closure for line marking"),"hours");
    assert.equal(localStory("Temporary closure of online services"),"online");
    assert.equal(localStory("Temporary road closures in Example"),"traffic");
    assert.equal(localStory("Upcoming closure of Gregory Terrace, Spring Hill"),"traffic");
    assert.equal(localStory("Closure of parking bays on Test Road"),"hours");
    const services:Prompt={...housing,topic:"Local services",sources:housing.sources.map((s,i)=>({...s,
      observation:{measure:"population",period:"2025",value:i?5000:1200,previous:{period:"2024",value:1000}}}))};
    const split=buildDialogue(services,trail);
    assert.match(split.title,/Example/);
    assert.match(split.replies[0].body,/1,200.*5,000/);
    assert.match(split.replies[2].body,/other places/);
    const singleArea={...services,sources:[services.sources[0]]};
    const uptick=buildDialogue(singleArea,trail);
    assert.match(uptick.title,/Example/);
    assert.match(uptick.body,/rose by 200.*June 2024.*June 2025/);
    assert.match(uptick.body,/council area/);
    const decline=buildDialogue({...singleArea,sources:[{...singleArea.sources[0],
      observation:{measure:"population",period:"2025",value:998,previous:{period:"2024",value:1000}}}]},trail);
    assert.match(decline.body,/fell by 2 /);
    assert.notEqual(decline.title,uptick.title);
    const lending=buildDialogue({...housing,sources:[{...housing.sources[0],scopes:[trail[1]],
      observation:{measure:"firstBuyerLoans",period:"2026-Q3",value:20,previous:{period:"2026-Q2",value:22}}}]},trail);
    assert.match(lending.title,/Example/);
    assert.match(lending.body,/Victoria/);
    assert.match(lending.replies[0].body,/20 first home buyer loan commitments.*Victoria/);
    const nearby:Prompt={...prompt,topic:"Local news",sources:[{...prompt.sources[0],
      title:"Changes at the pool",category:"council",closesOn:undefined,scopes:[trail[2]]}]};
    assert.deepEqual(featured([housing,prompt,nearby],trail),[nearby,prompt,housing]);
    const evidence=buildDialogue({...housing,sources:[{...housing.sources[0],observation:{
      measure:"weeklyRent",period:"2026-Q2",value:610,previous:{period:"2026-Q1",value:580}}}]},trail);
    assert.match(evidence.replies[0].body,/\$610.*the June quarter 2026.*for the March quarter 2026.*\$580/);
    assert.match(suggestTurn(evidence,"theo","What about the whole year?"),/quarter a year apart/);
    assert(!suggestTurn({...prompt,sources:[{...prompt.sources[0],closesOn:"2020-01-01"}]},"gus","").includes("send"));
    const updated={...housing,sources:[{...housing.sources[0],changedSincePost:true}]};
    assert(!suggestTurn(updated,"theo",housing.title).includes("approved"));
    const byStreet=query("place=unit-one&starters=1");
    assert(byStreet.mode==="listing" && byStreet.starters);
    const near=byStreet.location.trail;
    assert.equal(byStreet.starters.prompts[0].sources[0].url,street.url);
    const repair=byStreet.starters.prompts[0].sources[0];
    const repairRef={id:repair.id,revision:repair.revision};
    assert.equal(repair.scopes[0].key,"21111:TEST ROAD");
    assert.deepEqual(resolveSources(near,[repairRef])[0].scopes,repair.scopes);
    assert.throws(()=>resolveSources(near,[{...repairRef,target:"11111"}]),/doesn’t match/);
    // Both ends are valid at national level. Preserve the one the editor saw.
    assert.deepEqual(resolveSources(near.slice(0,1),[{...repairRef,target:"21111:TEST ROAD"}])[0].scopes,repair.scopes);
    for (const idea of [...localQuestions(near),...byStreet.starters.prompts]) {
      const draft=buildDialogue(idea,near);
      assert(!JSON.stringify(draft).includes(near.at(-1)!.label));
      assert(draft.title.endsWith("?"));
      assert(draft.replies.every(({parent,body},i)=>parent<=i && body.trim() && body.length<=1000));
    }
    const news=query("view=updates&place=21111&kind=consultation");
    assert(news.mode==="updates");
    assert.deepEqual(news.draftable,[prompt.sources[0].id]);
    const entry=news.feed.results.find(e=>e.url===ev.url)!;
    assert.equal(buildDialogue(postFromUpdate(entry),trail).title,chargers.title);
    const imported=postFromUpdate({...entry,title:"Neighbourhood parking review\u200b"});
    assert.equal(imported.title,"Neighbourhood parking review");
    assert.equal(imported.sources[0].title,"Neighbourhood parking review\u200b");
    assert(!buildDialogue(imported,trail).body.includes("\u200b"));
    const long=postFromUpdate({...entry,title:"a".repeat(158)+"📚 More"});
    assert.equal(long.title,"a".repeat(158)+"…");
    const works=buildDialogue(postFromUpdate({...entry,category:"works",title:"Test Road repairs between Alpha Lane and Beta St",
      summary:"Main Street divides the work into two stages."}),trail);
    assert.match(works.title,/Test Road/);
    assert.match(works.replies[0].body,/Main Street/);
    const lane={...item("lane","Lane closure, Example","21111"),category:"council",match:"headline",publisher:"Example West Council"};
    await refresh(saved,manual({source:temp,items:[lane]}));
    const notices=query("view=updates&place=21111&q=lane+closure");
    assert(notices.mode==="updates");
    const closure=notices.feed.results.find(e=>e.url===lane.url)!;
    assert(notices.draftable.includes(closure.id));
    // Earlier warnings and later withdrawals can be in the same archive.
    // Keep the originals readable without proposing a persona conversation.
    for (const title of ["Boil Water Alert - Example","Boil Water Alert Lifted - Example",
      "Bushfire Advice – Example","Heatwave warning for Example","EMERGENCY Gas Outage: Example",
      "Boil water notice for Example","Evacuation order for Example","Product safety recall – Emergency torches"]) {
      assert.deepEqual(draftable(trail,{...notices.feed,results:[{...closure,title}]}),[],title);
    }
    const workshop={...closure,title:"Bushfire season preparation workshop"};
    assert.deepEqual(draftable(trail,{...notices.feed,results:[workshop]}),[closure.id]);
    const lastHour=Date.parse("2027-01-21T13:59:59Z");
    const localDeadline={...closure,category:"consultation" as const,title:"Public feedback",
      url:"https://statements.qld.gov.au/statements/123",publishedOn:"2026-12-14",closesOn:"2027-01-21"};
    const eligible=(url:string,when:number)=>draftable(trail,{...notices.feed,results:[{...localDeadline,url}]},when);
    assert.deepEqual(eligible(localDeadline.url,lastHour),[closure.id]);
    assert.deepEqual(eligible(localDeadline.url,lastHour+1000),[]);
    assert.deepEqual(eligible("https://example.vic.gov.au/",lastHour),[]);
    const fromUpdate=postFromUpdate(closure);
    assert.equal(fromUpdate.topic,"Transport");
    const fromTopics=topics().prompts.find(p=>p.sources[0].url===lane.url)!;
    assert.equal(fromTopics.topic,"Transport");
    const discussion=buildDialogue(fromUpdate,trail);
    assert.deepEqual(discussion,buildDialogue(fromTopics,trail));
    assert.match(discussion.title,/closure.*Example/);
    assert.match(discussion.body,/Lane closure, Example/);
    assert.deepEqual(discussion.replies.map(t=>t.parent),[0,1,2,0]);
    assert.doesNotMatch(JSON.stringify(discussion.replies),/timetable|holiday hours/);
    const later=Date.now()+9*86400000;
    assert(!draftable(trail,notices.feed,later).includes(closure.id));
    const bins={...closure,title:"Kerbside collection delay, Example"};
    assert(!draftable(trail,{...notices.feed,results:[bins]},later).length);
    assert.match(buildDialogue(postFromUpdate(bins),trail).title,/next bin day in Example/);
    const web={...closure,title:"Temporary closure of online services"};
    assert.match(buildDialogue(postFromUpdate(web),trail).title,/online/);
    assert(!draftable(trail,{...notices.feed,results:[web]},later).length);
    assert(!suggestions(trail,later).prompts.some(p=>p.sources[0].url===lane.url));
    const lead=prompt.sources[0];
    const ref={id:lead.id,revision:lead.revision,url:"https://invented.example/",title:"Untrusted"};
    const second={id:housing.sources[0].id,revision:housing.sources[0].revision};
    const cmd:Extract<Command,{action:"post"}>={...post,nonce:"post-from-a-release",title:prompt.title,sources:[ref,second]};
    assert.throws(()=>change(db,null,cmd),/Sign in/);
    assert.throws(()=>change(db,user,{...cmd,place:"21112"}),/doesn’t match/);
    assert.throws(()=>change(db,user,{...cmd,sources:[ref,ref]}),/distinct/);
    assert.throws(()=>change(db,user,{...cmd,sources:[ref,ref,ref,ref]}),/up to three/);
    assert.throws(()=>change(db,user,{...cmd,sources:[{id:"future",revision:1}]}),/saved updates/);
    assert.throws(()=>sourceRefs([{...ref,target:15}]),/saved updates/);
    const atUnit=query("view=updates&place=unit-one&kind=legislation");
    assert(atUnit.mode==="updates");
    assert.deepEqual(atUnit.draftable,[]);
    assert.throws(()=>change(db,user,{...cmd,place:"unit-two",sources:[atUnit.feed.results[0]]}),/doesn’t match/);
    const id=Number(change(db,user,cmd));
    const refreshed=query("place=21111&starters=1");
    assert(refreshed.mode==="listing" && !refreshed.starters?.prompts.some(x=>x.sources[0].id===ref.id));
    assert.equal(change(db,user,cmd),id);
    assert.throws(()=>change(db,user,{...cmd,sources:[{...ref,target:"another"},second]}),/already been posted/);
    assert.throws(()=>change(db,user,{...cmd,sources:[ref]}),/already been posted/);
    const listing=query("place=21111");
    assert(listing.mode==="listing" && listing.results.find(t=>t.id===id)?.sourceCount===2);
    const published=thread(id);
    assert.deepEqual(published.sources?.map(x=>x.url),[ev.url,housing.sources[0].url]);
    assert.equal(published.sources?.[0].title,ev.title);
    const joined=topics().links[ref.id];
    assert.equal(joined.id,id);
    const openThread=()=>readWeek("21111").notices?.find(n=>n.url===ev.url)?.question;
    assert.equal(openThread()?.thread,id);
    assert.deepEqual(openThread()?.author,joined.author);
    assert.equal(joined.topic,post.topic);
    assert.deepEqual(joined.sources,published.sources);
    await refresh(saved,manual({source:{...temp,id:"another-channel"},items:[ev]}));
    const relay=()=>query("view=updates&place=21111&source=another-channel");
    const copy=relay();
    assert(copy.mode==="updates");
    const repeat=copy.feed.results[0];
    assert.notEqual(repeat.id,ref.id);
    assert.equal(readWeek("21111").notices?.filter(n=>n.url===ev.url).length,1);
    assert.equal(copy.links[repeat.id].id,id);
    assert.throws(()=>change(db,other,{...cmd,sources:[repeat]}),AlreadyDiscussed);
    assert.equal(db.prepare("SELECT count(*) AS n FROM posts").get()?.n,2);
    const neighbour=Number(change(db,other,{...cmd,place:"21111:TEST ROAD",sources:[ref]}));
    assert.notEqual(neighbour,id);
    // A labelled Q&A and its creator's comments cannot look like a
    // conversation between neighbours or trigger a reply alert.
    db.prepare("UPDATE posts SET persona='maya' WHERE id=?").run(id);
    change(db,user,{action:"reply",thread:id,parent:id,body:"An extra example",nonce:"reply-of-my-own-to-topic"});
    assert(!readWeek("21111").threads?.some(t=>t.discussion?.id===id));
    assert.equal(readBrief("21111").conversations?.find(t=>t.id===id)?.respondents,0);
    assert.equal(openThread()?.author?.persona,"maya");
    db.prepare("UPDATE posts SET persona=NULL WHERE id=?").run(id);
    db.prepare("UPDATE posts SET hidden=1 WHERE thread=?").run(id);
    change(db,other,{action:"reply",thread:id,parent:id,body:"By the shops",nonce:"reply-to-a-discussion"});
    assert.equal(Object.values(topics().links)[0].replies,1);
    const answered=readWeek("21111").threads?.find(t=>t.discussion?.id===id);
    assert.equal(answered?.kind,"response");
    assert.equal(answered?.discussion?.respondents,1);
    assert.equal(readBrief("21111").conversations?.find(t=>t.id===id)?.respondents,1);
    assert(!JSON.stringify(answered).includes("By the shops"));
    assert(!Object.hasOwn(answered!.discussion!.author,"id"));
    db.prepare("UPDATE posts SET hidden=1 WHERE id=?").run(id);
    assert(!openThread()?.thread);
    assert(!readWeek("21111").threads?.some(t=>t.discussion?.id===id));
    assert(!readBrief("21111").conversations?.some(thread=>thread.id===id));
    assert(!Object.keys(topics().links).length);
    assert.throws(()=>thread(id),/no longer available/);
    db.prepare("UPDATE posts SET hidden=null WHERE id=?").run(id);
    await refresh(saved,manual({source:temp,items:[{...ev,title:"Revised policy",stage:"withdrawn"}]}));
    const withdrawn=relay();
    assert(!readBrief("21111").highlights?.news.some(n=>n.url===ev.url));
    assert(!readWeek("21111").notices?.some(n=>n.url===ev.url));
    assert(withdrawn.mode==="updates" && withdrawn.feed.results[0].withdrawn);
    assert(!topics().prompts.some(p=>p.sources.some(s=>s.url===ev.url)));
    assert.throws(()=>change(db,other,{...cmd,nonce:"withdrawn-mirror",sources:[repeat]}),/withdrawn/);
    assert(thread(id).sources?.[0].withdrawn);
    assert(thread(id).sources?.[0].changedSincePost);
    assert.throws(()=>change(db,user,{...cmd,nonce:"outdated-record-id"}),/source changed/);
    assert.throws(()=>change(db,user,{...cmd,nonce:"withdrawn-record",sources:[{...ref,revision:2}]}),/withdrawn/);
    change(db,user,{action:"remove",id,revision:published.created});
    assert.equal(thread(id).sources,undefined);
    assert(!Object.keys(topics().links).length);
    assert.equal(db.prepare("SELECT count(*) AS n FROM citations WHERE thread=?").get(id)?.n,0);
    assert.deepEqual(db.prepare("PRAGMA foreign_key_check").all(),[]);
    // Rank within an already matched council, without attributing a project
    // to another place that shares a road name or a prefix with this suburb.
    const inCouncil=(id:string,title:string)=>({...item(id,title,"LGA:24410"),category:"council"});
    const library={...inCouncil("library","Elsewhere Library reopening"),
      publishedOn:australian.format(Date.now()-2*86400000)};
    const homes=inCouncil("housing","Council seeks more housing");
    const deadline={...inCouncil("deadline","Consultation on rates"),closesOn:today};
    await refresh(saved,manual({source:temp,items:[library,homes,deadline,
      inCouncil("lane","Elsewhere Road repair"),inCouncil("prefix","Elsewheretown Railway"),
      inCouncil("south","South Elsewhere upgrades"),inCouncil("award","Housing award for Elsewhere"),
      {...inCouncil("weekend","Elsewhere pool hours this weekend"),publishedOn:library.publishedOn}]}));
    const ranked=readBrief("21112").highlights!.news;
    assert.deepEqual(ranked.map(n=>n.title),[deadline.title,library.title,homes.title]);
    assert(ranked.every(n=>n.scopes[0].key==="LGA:24410"));
    assert(!readBrief("21112",Date.now()+10*86400000).highlights!.news.some(n=>n.title.includes("this weekend")));
    const check={...temp,id:"weekly-checks"};
    const notice={...item("works","Reserve improvements","21112"),category:"works"};
    const backfill={...notice,id:"past",url:temp.url+"past",publishedOn:shift(today,-30)};
    const closing={...backfill,id:"closing",url:temp.url+"closing",closesOn:shift(today,6)};
    const nextWeek={...backfill,id:"future",url:temp.url+"future",closesOn:shift(today,10)};
    const outage={...notice,id:"outage",url:temp.url+"outage",title:"Power outage today",publishedOn:shift(today,-1)};
    await refresh(saved,manual({source:check,items:[notice,backfill,closing,nextWeek,outage]}));
    const noticeFor=(url:string)=>readWeek("21112").notices?.find(n=>n.url===url);
    const review={at:Date.now(),versions:versions(readBrief("21112"))};
    assert.equal(noticeFor(backfill.url),undefined);
    assert.equal(noticeFor(closing.url)?.kind,"closing");
    assert.equal(noticeFor(nextWeek.url),undefined);
    assert.equal(noticeFor(outage.url),undefined);
    saved.prepare("UPDATE sources SET failure='HTTP 503' WHERE id=?").run(check.id);
    const failed=readWeek("21112");
    assert(failed.held>=2);
    assert(!failed.notices?.some(n=>n.url===notice.url || n.url===closing.url));
    const moved={...notice,publishedOn:shift(today,-1)};
    await refresh(saved,manual({source:check,items:[moved]}));
    assert.equal(noticeFor(notice.url)?.kind,"published");
    assert.deepEqual(changes(review,versions(readBrief("21112"),review)),{});
    const edit={...moved,summary:"The path will remain open."};
    await refresh(saved,manual({source:check,items:[edit]}));
    await refresh(saved,manual({source:check,items:[{...edit,publishedOn:today}]}));
    assert.equal(noticeFor(notice.url)?.kind,"revised");
    assert.equal(changes(review,versions(readBrief("21112"),review))[noticeFor(notice.url)!.id],"Updated");
    const old=readWeek("21112",Date.now()+8*86400000);
    assert(!old.notices?.some(n=>n.url===notice.url || n.url===closing.url));
    assert(old.held>=1 && !old.notices?.some(n=>n.url===nextWeek.url));
    const undated={...notice,id:"undated",url:temp.url+"undated",publishedOn:undefined};
    await refresh(saved,manual({source:check,items:[undated]}));
    assert.equal(noticeFor(undated.url),undefined);
    await refresh(saved,manual({source:check,items:[{...undated,summary:"An older project."}]}));
    assert.equal(noticeFor(undated.url),undefined);
    // A check can keep a long-running project visible without labelling
    // its original announcement a fresh change on installation or re-import.
    const school={...item("school","School facilities","11111"),category:"works",
      publishedOn:shift(today,-240),reviewedOn:shift(today,-1)};
    const path={...item("path","New footpath to the shops","11111"),category:"works",publishedOn:undefined,reviewedOn:today};
    const service={...item("bus","A new bus route","11111"),category:"transport",
      publishedOn:shift(today,-60),effectiveOn:shift(today,-36),reviewedOn:today};
    await refresh(saved,manual({source:check,items:[school,path]}));
    const latest=()=>readBrief("11111");
    const checked=latest().highlights!.news;
    assert(checked.some(x=>x.url===school.url && !x.stale));
    assert(checked.some(x=>x.url===path.url && !x.stale));
    assert.deepEqual(readWeek("11111").notices!.map(n=>n.url),[street.url]);
    const savedReview={at:Date.now(),versions:versions(latest())};
    await refresh(saved,manual({source:check,items:[{...school,reviewedOn:today}]}));
    assert.deepEqual(changes(savedReview,versions(latest(),savedReview)),{});
    assert.deepEqual(readWeek("11111").notices!.map(n=>n.url),[street.url]);
    assert(!readWeek("11111").project);
    await refresh(saved,manual({source:temp,items:[{...street,publishedOn:shift(today,-15)}]}));
    const quiet=readWeek("11111");
    assert.equal(quiet.project?.url,path.url);
    assert.equal(quiet.project?.question.suburb.key,"11111");
    assert.equal(collect([quiet],defaultSettings).length,0);
    assert(!readWeek("11111",Date.now()+8*86400000).project);
    assert(readBrief("11111",Date.now()+8*86400000).highlights!.news.find(n=>n.url===school.url)?.stale);
    assert(!readBrief("11111",Date.now()+31*86400000).highlights!.news.some(n=>n.url===school.url));
    await refresh(saved,manual({source:check,items:[service]}));
    assert(latest().highlights!.news.some(n=>n.url===service.url));
    assert(!readBrief("11111",Date.now()+31*86400000).highlights!.news.some(n=>n.url===school.url || n.url===service.url));
    await refresh(saved,manual({source:check,items:[{...path,summary:"The project covers the eastern side."},
      {...school,summary:"The plans include a library."}]}));
    assert(!readWeek("11111").notices!.some(n=>n.url===school.url || n.url===path.url));
    // Simulate a later review of an item already in this disposable register.
    saved.prepare("UPDATE items SET first_seen=? WHERE url=?").run(Date.now()-8*86400000,path.url);
    await refresh(saved,manual({source:check,items:[{...path,summary:"A new link to the station is planned."}]}));
    assert.equal(readWeek("11111").notices!.find(n=>n.url===path.url)?.kind,"revised");
    assert(!readWeek("11111").project);
    // Upgrade a v2 database with an existing citation, including the archived
    // text from before withdrawal. The one real author must remain unchanged.
    const oldEdition=thread(neighbour);
    assert(oldEdition.sources?.[0].withdrawn);
    db.exec("ALTER TABLE posts DROP COLUMN persona; PRAGMA user_version=2");
    process.env.ADDR_COMMUNITY_DIR=join(directory,"from-v2");
    mkdirSync(process.env.ADDR_COMMUNITY_DIR);
    db.prepare("VACUUM INTO ?").run(join(process.env.ADDR_COMMUNITY_DIR,"community.sqlite"));
    const upgraded=database();
    const retained=read(upgraded,null,new URLSearchParams({thread:String(neighbour)}));
    assert(retained.mode==="thread");
    assert.deepEqual(retained.post,oldEdition);
    assert.equal(upgraded.prepare("PRAGMA user_version").get()!.user_version,3);
    assert.deepEqual(upgraded.prepare("PRAGMA foreign_key_check").all(),[]);
  } finally {
    saved.close();
    process.env.ADDR_COMMUNITY_DIR=original;
    process.env.ADDR_UPDATES_DIR=archive;
  }
  console.log("Topics passed. Official statistics, date and scope checks, migration, paired councils, posting, duplicates, moderation and revisions.");
}
