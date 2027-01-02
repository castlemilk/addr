// Homes for sale: the file's rules, the checks on an ad, the list's order and every state of the pages.
// The homes in here are made up, and live only in this file and a temporary folder.
import assert from "node:assert/strict";
import { existsSync,mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,statSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import ts from "typescript";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { coming,readFeed,sameAddress,todayInAustralia } from "../src/lib/homes/listing.ts";

const today="2027-01-10";
const source={name:"Test source",licence:"Shown with permission",mayShow:true,asOf:"2027-01-09",showUntil:"2027-02-01"};
const home=(id,more={})=>({id,street:"1 Nowhere Street",suburb:"Testville",state:"VIC",postcode:"3999",kind:"House",price:"$1",agent:{name:"Nobody"},...more});
const feed=(homes,from=source,rest={})=>readFeed(JSON.stringify({format:1,source:from,homes,...rest}),today);

// The right to show it comes first, and an old file takes itself down.
assert.equal(feed([home("a")]).homes.length,1);
for (const mayShow of [undefined,false,"true",1]) {
  const refused=feed([home("a")],{...source,mayShow});
  assert.deepEqual([refused.homes.length,refused.source],[0,undefined],"no homes without the right to show them");
  assert.match(refused.reason,/may show it/);
}
assert.equal(feed([home("a")],{...source,showUntil:"2027-01-10"}).homes.length,1,"the last day still counts");
assert.match(feed([home("a")],{...source,showUntil:"2027-01-09"}).reason,/ran out/);
assert.match(feed([home("a")],{...source,asOf:"2027-01-11"}).reason,/future/);
for (const text of ["","[]","{}","null",'{"format":2}',"{"]) {
  const {homes,reason,problems}=readFeed(text,today);
  assert.deepEqual([homes.length,typeof reason,problems.length],[0,"string",1],"unreadable: "+text);
}
assert.equal(feed([],{...source,link:"http://example.test"}).homes.length,0,"only https links");

// One bad home never takes the rest with it.
const wrong=[{id:"Bad Id"},{state:"Victoria"},{postcode:"399"},{property:"../../etc"},{status:"sold"},{low:3,high:2},{beds:1.5},{beds:-1},{price:""},{agent:undefined},
  {agent:{name:"x",link:"javascript:alert(1)"}},{agent:{name:"x",link:"https://user:pass@example.test"}},{photos:[{file:"../secret.png",alt:"x"}]},{photos:[{file:"a.svg",alt:"x"}]},{photos:[{file:"a.png"}]},
  {opens:[{date:"2027-02-30",from:"10:00",to:"11:00"}]},{opens:[{date:"2027-01-12",from:"11:00",to:"10:00"}]},{until:"soon"}];
for (const change of wrong) {
  const {homes,problems}=feed([home("good"),{...home("bad"),...change}]);
  assert.deepEqual([homes.map(h=>h.id),problems.length],[["good"],1],JSON.stringify(change));
}
assert.deepEqual(feed([home("a"),home("a",{price:"$2"}),null]).problems.length,2,"a repeated id and an empty row are both named");
assert.deepEqual(feed([home("a",{until:"2027-01-09"}),home("b",{until:"2027-01-10"})]).homes.map(h=>h.id),["b"]);
assert.deepEqual(feed([home("a",{opens:[{date:"2027-01-20",from:"10:00",to:"10:30"},{date:"2027-01-02",from:"10:00",to:"10:30"},{date:"2027-01-12",from:"10:00",to:"10:30"}]})]).homes[0].opens.map(o=>o.date),["2027-01-12","2027-01-20"]);
{ // An open time goes once it has ended, by the home's own clock: 11:30 in Perth is 14:30 in Melbourne.
  const opens=[{date:"2027-01-10",from:"11:00",to:"11:30"},{date:"2027-01-12",from:"09:00",to:"09:30"}],left=(state,now)=>coming({opens,state},new Date(now)).length;
  assert.deepEqual([left("VIC","2027-01-10T00:29:00Z"),left("VIC","2027-01-10T00:30:00Z"),left("WA","2027-01-10T00:30:00Z"),left("WA","2027-01-10T03:30:00Z")],[2,1,2,1]);
}
assert.match(todayInAustralia(),/^\d{4}-\d\d-\d\d$/);
assert.equal(todayInAustralia(new Date("2027-01-09T14:00:00Z")),"2027-01-10");

// A listing can't borrow the readings of the house next door.
const record="1 NOWHERE STREET TESTVILLE VIC 3999";
assert(sameAddress({street:"1 Nowhere St",postcode:"3999"},record));
for (const [street,postcode] of [["11 Nowhere Street","3999"],["1 Nowhere Street","3998"],["1 Elsewhere Street","3999"],["2/1 Nowhere Street","3999"],["Nowhere Street","3999"]])
  assert(!sameAddress({street,postcode},record),street+" "+postcode);
assert(sameAddress({street:"Unit 2, 1 Nowhere Street",postcode:"3999"},"UNIT 2 1 NOWHERE STREET TESTVILLE VIC 3999"));

// Load the app's own files, with its data readers swapped for small stand-ins.
const require=createRequire(import.meta.url),root=process.cwd(),modules=new Map();
const state={evidence:{},count:0};
const stubs={
  "next/link":{__esModule:true,default:({href,children,prefetch,...rest})=>React.createElement("a",{href,...rest},children)},
  "next/image":{__esModule:true,default:({src,alt})=>React.createElement("img",{src,alt})},
  "next/navigation":{useSearchParams:()=>new URLSearchParams(),useRouter:()=>({}),usePathname:()=>"/homes",notFound(){throw new Error("not found");}},
  "lucide-react":new Proxy({},{get:(_,name)=>name==="__esModule" ? true : ()=>React.createElement("svg")}),
  [path.join(root,"src/lib/daylight-fonts")]:{daylightFonts:""},
  [path.join(root,"src/lib/sites/client")]:{useEvidence:url=>({pending:false,retry(){},...state.evidence[url]})},
  [path.join(root,"src/components/brief/WeeklyAlert")]:{__esModule:true,default:()=>null},
  [path.join(root,"src/components/community/Discuss")]:{__esModule:true,default:({place,label})=>React.createElement("a",{href:"/community?place="+place},label)},
  [path.join(root,"src/lib/address-details")]:{addressByKey:key=>key==="vicmap-addr-1" ? {district:true,address:{id:1,uuid:key,full_address:record,lat:-37.8,lon:145.3}} : {error:"absent",status:404}},
  [path.join(root,"src/lib/explorer/property")]:{registerContext:()=>({data:{metrics:{grade:2},items:[{kind:"lot",area:640}]},planning:{percent:0}}),propertyContext:async()=>({data:{metrics:{canopy:20}}})},
  [path.join(root,"src/lib/records/effective")]:{effectiveContext:async c=>({...c,data:{metrics:{canopy:c.data.metrics.canopy+(state.correction??0)}}})},
  [path.join(root,"src/lib/scenarios/study")]:{prepare:()=>({})},
  [path.join(root,"src/lib/scenarios/packet")]:{evaluate:(_,{season,hour})=>({result:{scenario:"heat",shadePercent:season==="winter" ? 100-hour*4 : 10}})},
  [path.join(root,"src/lib/suburbs/database")]:{words:t=>t.toLowerCase(),suburbForAddress:()=>null,suburbBySlug:(state,slug)=>{ if (slug!=="testville") throw new Error("absent");return {name:"Testville",state,slug,salCode:"29999"}; }},
};
function load(file) {
  if (modules.has(file)) return modules.get(file).exports;
  const record={exports:{}};
  modules.set(file,record);
  const code=ts.transpileModule(readFileSync(file,"utf8"),{fileName:file,compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022,jsx:ts.JsxEmit.ReactJSX,esModuleInterop:true}}).outputText;
  new Function("exports","require","module",code)(record.exports,id=>find(id,file),record);
  return record.exports;
}
function find(id,from) {
  if (id.endsWith(".css")) return {__esModule:true,default:new Proxy({},{get:(_,name)=>String(name)})};
  const base=id.startsWith("@/") ? path.join(root,"src",id.slice(2)) : id.startsWith(".") ? path.resolve(path.dirname(from),id) : null;
  if (stubs[base??id]) return stubs[base??id];
  if (!base) return require(id);
  const file=[base,base+".ts",base+".tsx"].find(f=>existsSync(f) && statSync(f).isFile());
  return file.endsWith(".json") ? JSON.parse(readFileSync(file,"utf8")) : load(file);
}
const app=file=>load(path.join(root,"src",file));

// What an ad says, against what addr has.
const {checkClaims}=app("lib/homes/claims.ts");
const facts={lotM2:640,slope:2,floodPercent:0,canopy:20,sun:{winter:Array(15).fill(0).map((_,i)=>i===6 ? 70 : 10),summer:Array(15).fill(90)}};
const check=(text,change={},landM2)=>checkClaims({text,landM2},{...facts,...change}).map(c=>c.verdict);
assert.deepEqual(check("Sun-drenched north-facing garden on a level block with established trees. Flood free!",{},645),["agrees","agrees","agrees","unknown","agrees"]);
assert.deepEqual(check("",{},700),["differs"]);
assert.deepEqual(check("",{lotM2:null},700),["unknown"]);
assert.deepEqual(check("",{sharedBy:12},55),["unknown"],"a unit's own land isn't the whole block's");
assert.match(checkClaims({text:"",landM2:55},{...facts,sharedBy:12})[0].finding,/640 m², and 12 addresses share it/);
assert.deepEqual(check("level block",{slope:12}),["differs"]);
assert.deepEqual(check("no flood risk",{floodPercent:3}),["differs"]);
assert(!["Flood free","no flood overlay","never floods"].some(t=>[0,3,null].some(floodPercent=>check(t,{floodPercent}).some(v=>v==="agrees" || v==="partly"))),"addr never backs a claim that a home won’t flood");
assert.deepEqual(check("sunny kitchen and a quiet street"),[],"what addr can’t measure stays in the ad");
assert.deepEqual(check("sunny backyard, flat land, mature trees",{sun:undefined,slope:null,canopy:null}),["unknown","unknown","unknown"]);

// The reader, on a real file in a temporary folder.
const folder=mkdtempSync(path.join(tmpdir(),"addr-homes-")),file=path.join(folder,"homes.json");
process.env.ADDR_LISTINGS_FILE=file;
process.env.ADDR_LOCAL_REGISTER_DIR=folder;
try {
  const read=app("lib/homes/read.ts"),live={...source,asOf:"2020-01-01",showUntil:"2999-01-01"};
  assert.deepEqual([read.homeCount(),read.homesForSale().homes,await read.homeDetail("a"),read.homePhoto("a.png")],[0,[],null,null],"nothing installed, nothing shown");
  mkdirSync(path.join(folder,"photos"));
  writeFileSync(path.join(folder,"photos","a.png"),"picture");
  writeFileSync(path.join(folder,"photos","b.png"),"not listed");
  writeFileSync(file,JSON.stringify({format:1,source:live,homes:[home("a",{property:"vicmap-addr-1",photos:[{file:"a.png",alt:"Front"}],landM2:640,text:"Sunny yard."}),
    home("b",{property:"vicmap-addr-1",street:"3 Nowhere Street"}),home("c",{property:"vicmap-addr-2",suburb:"Elsewhere"})]}));
  const [a,b,c]=read.homesForSale().homes;
  assert.equal(read.homeCount(),3);
  assert.deepEqual([a.reading,a.at,a.place.path],[{lotM2:640,slope:2,floodPercent:0},{lat:-37.8,lon:145.3},"/suburbs/vic/testville"]);
  assert.deepEqual([b.property,b.at,b.reading,b.place.sal],[undefined,undefined,undefined,"29999"],"the wrong address lends nothing");
  assert.deepEqual([c.property,c.place],[undefined,undefined]);
  const before=read.homesForSale();
  assert.equal(read.homesForSale(),before,"one list while nothing changes");
  writeFileSync(path.join(folder,"current.sqlite"),"");
  assert.notEqual(read.homesForSale(),before,"a new property register has every home read again");
  const detail=await read.homeDetail("a");
  assert.deepEqual([detail.sun.winter.length,detail.sun.winter[0],detail.sun.winter[6],detail.sun.summer[6],detail.canopy],[15,0,48,90,20],"no sun before it’s up in July");
  assert.deepEqual(detail.checks.map(x=>x.verdict),["agrees","agrees"]);
  assert.match((await read.homeDetail("b")).sunIssue,/isn’t linked/);
  state.correction=5;
  assert.equal((await read.homeDetail("a")).canopy,20,"worked out once");
  const clock=Date.now;
  try { Date.now=()=>clock()+11*60_000;assert.equal((await read.homeDetail("a")).canopy,25,"a correction accepted since shows, as it does in the report"); }
  finally { Date.now=clock;state.correction=0; }
  assert.equal(await read.homeDetail("nope"),null);
  assert.equal(read.homePhoto("a.png").bytes.toString(),"picture");
  for (const name of ["b.png","../homes.json","homes.json","A.png",""]) assert.equal(read.homePhoto(name),null,"no photo route to "+name);
  writeFileSync(file,JSON.stringify({format:1,source:{...live,mayShow:false},homes:[home("a",{photos:[{file:"a.png",alt:"Front"}]})]}));
  assert.deepEqual([read.homeCount(),read.homePhoto("a.png"),await read.homeDetail("a")],[0,null,null],"taking back permission takes down homes, photos and pages at once");
} finally { rmSync(folder,{recursive:true,force:true}); }

// The pages.
const {default:Homes,ordered,fitting,asked,inAddress}=app("components/homes/Homes.tsx"),{Body}=app("components/homes/Home.tsx"),{ForSale}=app("components/homes/Parts.tsx");
const html=(type,props={})=>renderToStaticMarkup(React.createElement(type,props)),text=s=>s.replace(/<[^>]+>/g," ").replace(/&#x27;/g,"'").replace(/\s+/g," ");
const list=(homes,more={})=>{ state.evidence["/api/homes"]={data:{homes,source,...more}}; };
list([],{source:undefined,reason:"No listings are installed."});
const none=html(Homes);
assert.match(text(none),/No homes for sale on addr yet/);
assert(!/<article|\$\d|Sample/.test(none),"no homes means no cards, prices or samples");
assert.equal(html(ForSale,{title:"For sale nearby",choose:h=>h}),"","no empty shelf on other pages");
assert(!none.slice(0,none.indexOf("</header>")).includes('href="/suburbs/homes"'));
const rows=[{...home("a"),photos:[],opens:[],status:"for-sale",text:"",low:900,reading:{lotM2:1200,slope:3,floodPercent:0}},{...home("b",{price:"$2"}),photos:[],opens:[],status:"for-sale",text:"",low:500,reading:{lotM2:600,slope:12,floodPercent:5}},
  {...home("c"),photos:[],opens:[],status:"under-offer",text:"",high:700}];
const ids=l=>l.map(h=>h.id).join("");
assert.equal(ids(ordered(rows,"price",()=>undefined)),"bca");
assert.equal(ids(ordered(rows,"land",()=>undefined)),"abc","unknown land goes last");
assert.equal(ids(ordered(rows,"sun",h=>({a:10,b:80})[h.id])),"bac","unknown sun goes last");
const fit=wants=>{ const {fits,unread}=fitting(rows,{steepest:30,large:false,dry:false,...wants});return [ids(fits),unread]; };
assert.deepEqual([fit({}),fit({steepest:5}),fit({large:true}),fit({dry:true})],[["abc",0],["a",1],["a",1],["a",1]],"a home with no reading is counted apart, never let through");
{ // The address holds every choice, and nothing when the page is as it first opens.
  const plain=asked(new URLSearchParams()),query=choices=>new URLSearchParams(Object.entries(inAddress(choices)).filter(([,v])=>v!=null).map(([k,v])=>[k,String(v)]));
  assert.deepEqual(plain,{hour:15,season:"winter",order:"sun",wants:{steepest:30,large:false,dry:false}});
  assert.equal(query(plain).size,0);
  const chosen={hour:9,season:"summer",order:"land",wants:{steepest:0,large:true,dry:true}};
  assert.equal(query(chosen).toString(),"hour=9&season=summer&order=land&slope=0&large=1&dry=1");
  assert.deepEqual(asked(query(chosen)),chosen);
  for (const bad of ["hour=3&order=cheap&season=spring&slope=-1&large=yes","hour=&slope=&order=","slope=99","slope=4.5","hour=9.5"]) assert.deepEqual(asked(new URLSearchParams(bad)),plain,bad);
}
// Every unit on a block would otherwise look like it came with all of the land.
const unit={...rows[0],id:"u",street:"1/7 Nowhere Street",beds:1,baths:2,reading:{lotM2:5000,slope:3,floodPercent:0,sharedBy:12}};
assert.equal(ids(ordered([unit,...rows],"land",()=>undefined)),"abuc");
assert.deepEqual(fitting([unit],{steepest:30,large:true,dry:false}),{fits:[],unread:1});
list([unit]);
assert.match(text(html(Homes)),/5,000 m² of land shared by 12 addresses/);
assert.match(text(html(Homes)),/1 bedroom .*2 bathrooms/);
assert.match(text(html(Body,{detail:{home:unit,source,canopy:null,checks:[]}})),/5,000 m² of ground, shared by 12 addresses.*Mapped land, all addresses 5,000 m²/);
list(rows);
const page=html(Homes);
assert.equal([...page.matchAll(/<h1[\s>]/g)].length,1);
assert.match(text(page),/Homes with sun at 3 pm/);
assert.equal([...page.matchAll(/<article/g)].length,3);
assert.match(page,/aria-expanded="false"[^>]*>(?:<svg.*?<\/svg>)?Narrow it down</,"On a phone the filters open from a button");
assert.match(text(page),/Listings from Test source.*Shown with permission/);
assert.match(html(ForSale,{title:"For sale nearby",choose:h=>h.slice(0,1)}),/For sale nearby/);
const full={home:{...rows[0],property:"vicmap-addr-1",place:{name:"Testville",state:"VIC",sal:"29999",path:"/suburbs/vic/testville"},text:"Sunny yard <script>",photos:[{file:"a.png",alt:"Front"}],opens:[{date:"2027-01-16",from:"11:00",to:"11:30"}],agent:{name:"Nobody",link:"https://example.test/ask"}},
  source,sun:facts.sun,canopy:20,checks:checkClaims({text:"sunny yard",landM2:1200},{...facts,lotM2:1200})};
const one=html(Body,{detail:full});
assert.match(text(one),/10% of the open ground is in sun at 11 am on 15 July/,"it opens at the open time");
assert.match(text(one),/Open Sat 16 Jan, 11 am to 11:30 am/);
assert(one.includes("&lt;script&gt;") && !one.includes("<script>"),"the ad is only ever text");
assert(one.includes('href="/reports/vicmap-addr-1"') && /rel="noopener noreferrer nofollow"/.test(one));
const bare=html(Body,{detail:{home:{...rows[2],reading:undefined},source,canopy:null,sunIssue:"Not linked.",checks:[]}});
assert.match(text(bare),/Not linked\..*Mapped land —/);
assert(!bare.includes("/reports/") && !bare.includes("0%"),"an unknown is a dash, never a zero or a dead link");
const four=[1,2,3,4].map(n=>({file:n+".png",alt:"Photo "+n}));
const quiet=html(Body,{detail:{home:{...rows[2],photos:four},source,canopy:null,checks:[]}});
assert(quiet.includes('alt="Photo 4"') && text(quiet).includes("More photos") && !text(quiet).includes("In the seller’s words"),"every photo shows, with or without an ad");

// Links elsewhere wait until there is something to link to.
const {useHomeCount}=app("lib/homes/client.ts");
assert.equal(html(()=>React.createElement("i",null,useHomeCount())),"<i>0</i>");
assert(!html(app("components/shell/SiteFooter.tsx").default).includes('"/homes"'),"the footer hides the link");
const sample={street:{illustrated:true,background:"M0 0H1V1Z",context:"M0 0H1V1Z",sites:[{name:"1 Example Street",area:120,lot:"M0 0H1V1Z",roof:"M0 0H1V1Z",trees:[]}]},nearby:[]};
assert(!html(app("components/everything/Everything.tsx").default,{shown:sample}).includes('"/homes"'),"so does the feature list");

// No listing, real or invented, belongs in the repository.
assert(!existsSync(path.join(root,"public/listings")) && readdirSync(path.join(root,"src/lib/homes")).every(f=>f.endsWith(".ts")));
assert.match(readFileSync(".gitignore","utf8"),/^data\/\*$/m);
console.log("PASS homes for sale: permission, dates, bad rows, borrowed readings, ad checks, photos, order, filters and every page state");
