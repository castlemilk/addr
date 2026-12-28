// All writes use a fresh temporary directory. No register, web server or
// Fieldwork credentials are needed for these account and discussion checks.
import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { execFileSync } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:http";
import { existsSync,mkdtempSync,mkdirSync,readFileSync,rmSync,statSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { nativeCodes, nativeRanges } from "./community-landscape-batch.mjs";

const root=mkdtempSync(join(tmpdir(),"addr-co-"));
const version="a".repeat(64);
const origin="http://127.0.0.1:3300";
const require=createRequire(import.meta.url);
const {NextRequest}=require("next/server");
const first=randomUUID(),second=randomUUID(),alias="vicmap-addr-33";

function setup() {
  process.env.ADDR_SUBURBS_DIR=root;
  process.env.ADDR_COMMUNITY_DIR=join(root,"discussion");
  process.env.ADDR_UPDATES_DIR=join(root,"updates");
  process.env.ADDR_COMMUNITY_ORIGIN=origin;
  mkdirSync(join(root,"releases"));
  writeFileSync(join(root,"current.json"),JSON.stringify({active:version}));
  const data=new DatabaseSync(join(root,"releases",version+".sqlite"));
  data.exec(`PRAGMA user_version=1;
    CREATE TABLE manifest(document);
    INSERT INTO manifest VALUES('{"schema":1,"geographicLocalities":2,"sources":[{}]}');
    CREATE TABLE locality(sal,name,state,summary,population,terms);
    CREATE TABLE profile(sal,evidence);
    CREATE TABLE address(id,uuid,peer,sal,number,unit,street,street_sort,query);
  `);
  // Keep test codes outside the installed ABS ranges. Real localities can acquire artwork.
  for (const [sal,state] of [["29991","VIC"],["19991","NSW"]]) {
    const summary={salCode:sal,name:"Example",state,slug:"example",officialName:state==="VIC"?"Example Island":"Example"};
    data.prepare("INSERT INTO locality VALUES(?,?,?,?,100,' example')").run(sal,"example",state,JSON.stringify(summary));
    data.prepare("INSERT INTO profile VALUES(?,?)").run(sal,JSON.stringify({amenities:{distToCoastKm:state==="VIC"?12.9:43}}));
  }
  for (const [unit,key] of [[1,first],[2,second]]) {
    data.prepare("INSERT INTO address VALUES(?,?,?,'29991','12',?,'TEST ROAD',?,?)")
      .run(unit,key,unit===1 ? alias : null,String(unit),String(unit),unit+" 12 test road");
  }
  data.close();
}

function api() {
  const contents=`
    export * from "./src/app/api/community/route";
    export { database, voiceSocket } from "./src/lib/community/storage";
    export { snapshot } from "./src/lib/suburbs/database";
    export { resolvePlace,childPlaces } from "./src/lib/community/places";
    export { animals,skies,accessories,voiceIds } from "./src/lib/community/model";
    export { hasOriginalLandscape, landscapePath, landscapeSrc } from "./src/lib/community/landscapes";
    export { localDialogues } from "./src/lib/community/dialogue";
    export { default as Avatar } from "./src/components/community/Avatar";
  `;
  const code=buildSync({stdin:{contents,resolveDir:process.cwd()},jsx:"automatic",platform:"node",packages:"external",
    format:"cjs",bundle:true,write:false}).outputFiles[0].text;
  const out={exports:{}};
  new Function("module","exports","require",code)(out,out.exports,require);
  return out.exports;
}

// Opt-in check over the installed, read-only national release. Never infer
// identity by matching a street spelling or the coordinates of a shared pin.
function verifyRegister() {
  const {snapshot,resolvePlace,childPlaces,landscapePath,landscapeSrc,hasOriginalLandscape,localDialogues}=api();
  const {db,release}=snapshot();
  const country=resolvePlace("AU");
  const states=childPlaces(country,"",0,10).results.map(s=>resolvePlace(s.key));
  const scenes=new Set([country,...states].map(p=>p.landscape));
  assert.equal(scenes.size,9,"Each region has its own print");
  for (const state of states) {
    for (const item of childPlaces(state).results) assert.equal(item.landscape,resolvePlace(item.key).landscape);
  }
  assert.equal(resolvePlace("21755").landscape,"21755","Mooroolbark retains the original neighbourhood print");
  assert.equal(resolvePlace("20766").landscape,"20766");
  const pilot=["10463","22086","30379","40002","51230","60276","70005","80038","51698","51699"];
  for (const sal of pilot) assert.equal(resolvePlace(sal).landscape,sal,"Dedicated banner for "+sal);
  const rural=localDialogues(resolvePlace("51698"));
  assert.match(rural[0].title,/roads are public in Zanthus/);
  assert.doesNotMatch(JSON.stringify(rural),/shops|bus stops|playground/i);
  assert.equal(localDialogues({...resolvePlace("51698"),starterFocus:"nature"})[0].topic,"Environment");
  assert.match(localDialogues(resolvePlace("20766"))[0].title,/walk to the shops/);
  for (const d of rural) {
    assert.deepEqual(d.sources,[]);
    assert.deepEqual(d.replies.map(r=>r.parent),[0,1,2,0]);
  }
  // A reviewed print supersedes the shared coastal, river or inland view.
  for (const [sal,shared] of [["10462","surf"],["60033","harbour"],["32587","riverfront"],["70302","inland"]]) {
    assert.equal(resolvePlace(sal).landscape,hasOriginalLandscape(sal)?sal:shared,"Landscape for "+sal);
  }
  const capitals=["13730","21640","30379","40002","51230","60276","70073","80038"];
  assert.equal(new Set(capitals.map(key=>resolvePlace(key).landscape)).size,capitals.length);
  assert.notEqual(resolvePlace("51230").landscape,resolvePlace("60503").landscape,"Perth WA and Perth TAS");
  assert.deepEqual(resolvePlace("32db808e-1bd3-454c-a020-8512ee05b6e5"),resolvePlace("vicmap-addr-50999467"));
  assert.match(resolvePlace("5d231741-7bdc-40ae-9645-de8db2bb10e8").trail.at(-1).label,/Unit 1309/);
  let linked=0,streets=0;
  const localities=new Map();
  for (const {sal,state} of db.prepare("SELECT sal,state FROM locality").iterate()) {
    const location=resolvePlace(sal);
    assert.deepEqual(location.trail.map(t=>t.key),["AU",state,sal]);
    localities.set(sal,location.landscape);
    scenes.add(location.landscape);
  }
  const crops=require("../src/lib/community/landscape-crops.json");
  const wide=nativeCodes(require("../src/lib/community/landscape-native.json"));
  const catalogue=require("../deploy/images/manifest.json");
  const {origin}=require("../src/lib/community/artwork.json");
  const useLocal=process.env.NEXT_PUBLIC_ADDR_LOCAL_ART==="1";
  for (const sal of wide) {
    assert.equal(Object.hasOwn(crops.banners,sal),false);
    assert.equal(localities.get(sal),sal,"Dedicated batch illustration for "+sal);
  }
  for (const [sal,scene] of localities) {
    assert.equal(scene===sal,wide.has(sal) || Object.hasOwn(crops.banners,sal) || sal==="21755","Exact artwork coverage "+sal);
    const path=landscapePath(sal);
    assert.equal(scene===sal,Object.hasOwn(catalogue,path),"Published artwork for "+sal);
    if (scene===sal) {
      assert.equal(catalogue[path].sal,sal);
      assert.equal(landscapeSrc(scene),wide.has(sal) && !useLocal ? origin+path : path);
    } else assert.equal(existsSync(join("public",path)),false,"Unregistered print for "+sal);
  }
  for (const sal of [...Object.keys(crops.nativeCrops), ...Object.keys(crops.notes)]) {
    assert.equal(localities.get(sal),sal,"Framing and captions belong to the locality's own print "+sal);
  }
  for (const key of Object.keys(crops.banners)) {
    if (/^\d/.test(key)) assert.equal(localities.get(key),key,"Dedicated illustration for "+key);
    else assert.equal(resolvePlace(key).landscape,key);
  }
  const hashes=new Set();
  for (const scene of new Set([...scenes,...Object.keys(crops.details)])) {
    const asset=landscapePath(scene);
    assert.match(asset,/^\/addr\/community\/(?:landscapes\/)?[a-zA-Z0-9-]+\.webp$/);
    const entry=catalogue[asset];
    assert.ok(entry,asset);
    const hash=entry.sha256;
    assert.match(hash,/^[0-9a-f]{64}$/);
    assert.ok(Number.isSafeInteger(entry.bytes) && entry.bytes>0,asset);
    const file=join("public",asset);
    if (useLocal || !wide.has(scene) || existsSync(file)) {
      const bytes=readFileSync(file);
      assert.equal(bytes.toString("ascii",8,12),"WEBP",asset);
      assert.equal(bytes.length,entry.bytes,asset);
      assert.equal(createHash("sha256").update(bytes).digest("hex"),hash,asset);
    }
    assert.ok(!hashes.has(hash),"Duplicate artwork in "+asset);
    hashes.add(hash);
  }
  const properties=new Set();
  for (const {uuid,peer,sal,street} of db.prepare("SELECT uuid,peer,sal,street FROM address").iterate()) {
    const location=resolvePlace(uuid);
    assert.equal(location.landscape,localities.get(sal));
    assert.equal(location.trail.length,5);
    assert.equal(location.trail[2].key,sal);
    assert.equal(location.trail[3].key,sal+":"+street);
    assert.equal(location.trail[4].key,uuid);
    if (peer) {assert.deepEqual(location,resolvePlace(peer));linked++;}
    properties.add(location.trail[4].key);
  }
  for (const {sal,street,n} of db.prepare("SELECT sal,street,count(*) AS n FROM address GROUP BY sal,street").iterate()) {
    const location=resolvePlace(sal+":"+street);
    assert.equal(location.landscape,localities.get(sal));
    assert.equal(childPlaces(location).total,n);
    streets++;
  }
  assert.equal(localities.size,release.geographicLocalities);
  assert.equal(properties.size,release.addresses);
  assert.equal(linked,release.linkedPairs);
  console.log("Verified community locations",{localities:localities.size,streets,properties:properties.size,linked,landscapes:scenes.size});
  db.close();
}

// Exercise both directions with the tiny test release. Use local WebPs as
// stand-ins for the provider, including responses in reverse order.
async function verifyImageBatch() {
  const run=(...args)=>execFileSync(process.execPath,["scripts/community-landscape-batch.mjs",...args],{stdio:"pipe"});
  const dir=join(root,"plan"),input=join(dir,"batch-001.jsonl");
  run("plan",dir,"--all");
  const [first,second]=readFileSync(input,"utf8").trim().split("\n").map(line=>JSON.parse(line));
  assert.match(first.custom_id,/^addr-19991-sunburst-wide-/);
  assert.match(second.custom_id,/^addr-29991-sunburst-wide-/);
  assert.notEqual(first.body.prompt,second.body.prompt,"Same name, different states");
  assert.match(first.body.prompt,/inland, no sea/,"An inland place can belong to a coastal council");
  assert.match(second.body.prompt,/Example Island/);
  assert.doesNotMatch(second.body.prompt,/inland/,"An island can be far from the mainland coast");
  assert.equal(first.url,"/v1/images/generations");
  assert.equal(first.body.size,"1536x512");
  assert.equal(first.body.quality,"high");
  assert.throws(()=>run("plan",join(root,"duplicate"),"19991","19991"),/distinct ABS/);
  assert.throws(()=>run("plan",join(root,"unknown"),"19992"),/unknown locality/);
  const sample=scene=>readFileSync("public/addr/community/landscapes/"+scene+".webp");
  const {webBanner}=await import("./community-landscape-webp.mjs");
  const {default:sharp}=await import("sharp");
  const raw=await sharp(sample("10463")).webp({lossless:true}).toBuffer();
  const compact=await webBanner(raw,"19991");
  assert.ok(compact.length<raw.length);
  assert.deepEqual(await webBanner(compact,"19991"),compact,"Do not repack a finished WebP");
  const dimensions=async bytes=>{
    const {format,width,height}=await sharp(bytes).metadata();
    return [format,width,height];
  };
  assert.deepEqual(await dimensions(compact),["webp",1536,512]);
  const [, ,cropWidth,cropHeight]=require("../src/lib/community/landscape-crops.json").nativeCrops["51698"];
  assert.deepEqual(await dimensions(await webBanner(raw,"51698")),["webp",cropWidth,cropHeight]);
  const reply=({custom_id},image)=>JSON.stringify({custom_id,response:{status_code:200,
    body:{data:[{b64_json:image.toString("base64")}]}}})+"\n";
  const result=join(root,"out.jsonl"),errors=join(root,"error.jsonl"),review=join(root,"review");
  const a=reply(first,sample("10463")),b=reply(second,sample("22086"));
  writeFileSync(result,b+a);
  run("collect",review,input,result);
  assert.deepEqual(readFileSync(join(review,"19991.webp")),sample("10463"));
  assert.deepEqual(readFileSync(join(review,"29991.webp")),sample("22086"));
  assert.throws(()=>run("collect",review,input,result),/EEXIST/);
  writeFileSync(result,a);
  const partial=join(root,"partial");
  assert.throws(()=>run("collect",partial,input,result));
  assert.deepEqual(require(join(partial,"review.json")).missing,["29991"]);
  writeFileSync(errors,JSON.stringify({custom_id:second.custom_id,error:{code:"batch_expired"}}));
  const failed=join(root,"failed");
  assert.throws(()=>run("collect",failed,input,result,errors));
  assert.equal(require(join(failed,"review.json")).failed[0].sal,"29991");
  assert.equal(existsSync(join(failed,"29991.webp")),false);
  assert.throws(()=>run("collect",join(root,"replay"),input,result,result),/duplicate result/);
  writeFileSync(result,reply({custom_id:"wrong"},sample("22086")));
  assert.throws(()=>run("collect",join(root,"mismatch"),input,result),/Unexpected/);
  writeFileSync(result,reply(first,sample("surf")));
  assert.throws(()=>run("collect",join(root,"wrong-size"),input,result),/size|pixel limit/);
  console.log("Verified offline batch selection, out-of-order results, missing and invalid images.");

  const {audit,validateApproval,runFile,installReviewed}=await import("./community-landscape-brandbrain.mjs");
  const plan=audit(dir),f=plan.files.get("001");
  const approval={pilot:"001",manifest_sha256:plan.manifestHash,total_usd_micros:plan.total,
    workspace_name:"sample",workspace_id:"org_test",key_id:"pk_sample",key_label:"example"};
  validateApproval(plan,approval);
  assert.throws(()=>validateApproval(plan,{...approval,total_usd_micros:plan.total-1}),/Approval/);
  const quote={quote_id:"iq_"+"0".repeat(64),key_id:approval.key_id,key_label:approval.key_label,
    payer_source:"organization",count:2,model:first.body.model,size:first.body.size,quality:first.body.quality,
    variation:1,estimate_usd_micros:f.cap,input_reserve_usd_micros:f.reserve,output_usd_micros:f.output};
  const workspace={id:approval.workspace_id,name:approval.workspace_name};
  const estimated={status:"ok",workspace,quote};
  const project={id:"demo"};
  const batch={quote,id:"sample",session_id:project.id,max_cost_usd_micros:f.cap,status:"completed",
    completed_at:"2026-12-01T00:00:00Z",saved:2,results:[first,second].map(({custom_id})=>({custom_id,status:"completed"}))};
  let paidCalls=0;
  const stub=(name,args)=>{
    switch (name) {
      case "estimate_image_batch": return estimated;
      case "submit_image_batch":
        paidCalls++;
        assert.equal(args.quote_id,quote.quote_id);
        assert.equal(args.max_cost_usd,f.cap/1e6);
        return {status:"unconfirmed",project,refusal:{code:"submission_unconfirmed"}};
      case "list_image_batches": return {status:"ok",batches:[{...batch,results:null}]};
      case "get_image_batch":
        assert.deepEqual(args,{project_id:project.id,batch_id:batch.id});
        return {status:"ok",batch};
      case "export_image_batch":
        writeFileSync(args.output_file,b+a);
        return {status:"ok",exported:{images:2,sha256:createHash("sha256").update(b+a).digest("hex")}};
      default: throw Error("Unexpected tool "+name);
    }
  };
  const previous=process.env.BRANDBRAIN_MAX_PROVIDER_SPEND_USD_MICROS;
  try {
    process.env.BRANDBRAIN_MAX_PROVIDER_SPEND_USD_MICROS=String(f.cap);
    const job=(cmd,call=stub)=>runFile(call,cmd,dir,f,approval);
    await assert.rejects(job("submit",()=>({...estimated,quote:{...quote,key_id:"pk_other"}})),/quote or payer/);
    await assert.rejects(job("submit",()=>({...estimated,quote:{...quote,estimate_usd_micros:f.cap+1}})),/quote or payer/);
    await assert.rejects(job("submit"),/submission_unconfirmed/);
    await assert.rejects(job("submit"),/Already attempted/);
    assert.equal((await job("status")).status,"completed");
    const out=await job("export");
    assert.deepEqual(readFileSync(join(out.review,"29991.webp")),sample("22086"));
    assert.deepEqual(await job("export",()=>assert.fail("Should reuse the verified export")),out);
    assert.equal(paidCalls,1);
    const registry=join(root,"src/lib/community"),art=join(root,"public/addr/community/landscapes");
    mkdirSync(registry,{recursive:true});
    mkdirSync(art,{recursive:true});
    const config=join(registry,"landscape-crops.json");
    writeFileSync(config,readFileSync("src/lib/community/landscape-crops.json"));
    const wide=join(registry,"landscape-native.json");
    writeFileSync(wide,"[[19990,19990],[19992,19992],[29989,29989]]");
    const hold=join(dir,"batch-001.hold.json"),later={...approval,pilot:"002"};
    writeFileSync(hold,'["19991"]');
    await assert.rejects(installReviewed(dir,[f],approval,root),/Invalid review hold/);
    writeFileSync(hold,'["19992"]');
    await assert.rejects(installReviewed(dir,[f],later,root),/Invalid review hold/);
    writeFileSync(hold,'["19991"]');
    assert.deepEqual(await installReviewed(dir,[f],later,root),{installed:1,verified:1});
    assert.equal(existsSync(join(art,"19991.webp")),false);
    assert.equal(nativeCodes(JSON.parse(readFileSync(wide))).has("19991"),false);
    writeFileSync(hold,"[]");
    assert.deepEqual(await installReviewed(dir,[f],approval,root),{installed:1,verified:2});
    assert.deepEqual(JSON.parse(readFileSync(wide)),[[19990,19992],[29989,29989],[29991,29991]]);
    assert.deepEqual(nativeRanges(nativeCodes(JSON.parse(readFileSync(wide)))),JSON.parse(readFileSync(wide)));
    assert.throws(()=>nativeCodes([[29989,29992],[29991,29993]]),/Invalid native/);
    assert.deepEqual(readFileSync(join(art,"19991.webp")),sample("10463"));
    assert.equal((await installReviewed(dir,[f],approval,root)).installed,0);
    writeFileSync(join(art,"19991.webp"),"conflicting bytes");
    await assert.rejects(installReviewed(dir,[f],approval,root),/conflicting artwork/);
    writeFileSync(input,"{}\n");
    assert.throws(()=>audit(dir),/Changed input/);
  } finally {
    if (previous===undefined) delete process.env.BRANDBRAIN_MAX_PROVIDER_SPEND_USD_MICROS;
    else process.env.BRANDBRAIN_MAX_PROVIDER_SPEND_USD_MICROS=previous;
  }
  console.log("Verified batch payer, quote, tamper detection and recovery after a lost response.");
}

try {
  if (process.argv.includes("--register")) verifyRegister();
  setup();
  await verifyImageBatch();
  const {GET,POST,database,animals,skies,accessories,voiceIds,Avatar}=api();
  const portrait=(name,animal=0,sky=0,accessory=0)=>renderToStaticMarkup(
    createElement(Avatar,{member:{name,avatar:{animal,sky,accessory}}})).replace(/data-avatar="[^"]*"/,"");
  const portraits=new Set();
  for (const animal of animals.keys()) for (const sky of skies.keys()) for (const accessory of accessories.keys()) {
    const svg=portrait("Banksia",animal,sky,accessory);
    assert.doesNotMatch(svg,/NaN|undefined|<image|href=/);
    portraits.add(svg);
  }
  assert.equal(portraits.size,animals.length*skies.length*accessories.length);
  assert.equal(portrait("Banksia"),portrait("banksia"));
  assert.notEqual(portrait("Banksia"),portrait("Wattle"));
  const faces=voiceIds.map(persona=>renderToStaticMarkup(createElement(Avatar,{member:{name:"Banksia",persona}})));
  assert.equal(new Set(faces.map(svg=>svg.match(/background-position:([^"]+)/)[1])).size,6);
  const guest={};
  const a={name:"BlueGum"}, b={name:"firetrail"};
  const password=randomUUID();
  const avatar={animal:1,sky:3,accessory:2};
  const post=(place,title="Local question",body="Details")=>({action:"post",title,topic:"Question",place,body,nonce:randomUUID()});
  const reply=(thread,parent,body)=>({action:"reply",thread,parent,body,nonce:randomUUID()});
  async function send(user,action,status=200,extra={}) {
    const headers={"content-type":"application/json",origin,host:new URL(origin).host,
      cookie:user.cookie??"","x-community-member":user.name??"",...extra};
    const response=await POST(new NextRequest(origin+"/api/community",{method:"POST",headers,body:JSON.stringify(action)}));
    const result=await response.json();
    assert.equal(response.status,status,action.action+" "+response.status+" "+JSON.stringify(result));
    if (response.headers.has("set-cookie")) {
      const raw=response.headers.get("set-cookie");
      assert.match(raw,/HttpOnly/i);
      assert.match(raw,/SameSite=strict/i);
      assert.match(raw,/Path=\/api\/community/);
      user.cookie=raw.split(";")[0];
    }
    return result;
  }
  async function read(user,params={},status=200) {
    const response=GET(new NextRequest(origin+"/api/community?"+new URLSearchParams(params),{headers:{cookie:user.cookie??""}}));
    const data=await response.json();
    assert.equal(response.status,status,JSON.stringify(params)+" "+JSON.stringify(data).slice(0,150));
    assert.match(response.headers.get("cache-control"),/no-store/);
    assert.doesNotMatch(JSON.stringify(data),/salt|digest|read_through|password|session_key/);
    return data;
  }
  const moderate=(...args)=>JSON.parse(execFileSync(process.execPath,["scripts/moderate-community.mjs",...args.map(String)],
    {encoding:"utf8",env:{...process.env,NODE_NO_WARNINGS:"1"}}));
  const dbFile=join(process.env.ADDR_COMMUNITY_DIR,"community.sqlite");
  assert.equal((await read(guest,{count:"29991"})).count,0);
  assert.equal(existsSync(dbFile),false);
  assert.equal((await read(guest)).results.length,0);
  if (process.platform!=="win32") {
    for (const suffix of ["","-wal","-shm"]) assert.equal(statSync(dbFile+suffix).mode&0o077,0);
  }
  await read(guest,{view:"following"},401);
  await send(guest,post("AU"),401);
  await send(guest,{action:"draft",mode:"conversation"},401);
  await send(a,post("AU"),403,{origin:"https://unrelated.invalid"});
  await send(a,post("AU"),415,{"content-type":"text/plain"});
  await send(a,post("AU","Big","x".repeat(35000)),413);
  const signup={action:"join",name:a.name,password,avatar};
  await send(a,{...signup,password:"short"},400);
  await send(a,{...signup,avatar:{...avatar,animal:99}},400);
  assert.equal((await send(a,signup)).name,a.name);
  await send(a,{action:"logout"},409,{"x-community-member":b.name});
  await send(a,{action:"login",name:a.name,password},409,{"x-community-member":""});
  await send(b,{...signup,name:a.name.toLowerCase()},409);
  await send(b,{...signup,name:b.name});
  const db=database();
  const actors=db.prepare("SELECT salt,digest FROM members").all();
  assert.notEqual(actors[0].digest,actors[1].digest);
  assert.ok(!JSON.stringify(actors).includes(password));
  assert.deepEqual((await read(a)).me,{name:a.name,avatar});
  await send(a,post("AU"),409,{"x-community-member":b.name});
  await send(a,post("badplace"),404);
  await send(a,post("19991:TEST ROAD"),404);
  await send(a,post("AU","   "),400);
  await send(a,post("AU","x".repeat(161)),400);
  await send(a,post("AU","Test","x".repeat(4001)),400);
  const places=["AU","VIC","29991","29991:TEST ROAD",first];
  const ids=[];
  for (const place of places) {
    const draft=post(place===first ? alias : place,"About "+place);
    const {id}=await send(a,draft);
    ids.push(id);
    assert.equal((await send(a,draft)).id,id);
    if (place===first) assert.equal((await send(a,{...draft,place})).id,id);
  }
  for (let i=0;i<places.length;i++) {
    const {results,location}=await read(b,{place:places[i]});
    assert.equal(results.length,5-i);
    assert.equal(location.trail.length,i+1);
    assert.deepEqual((await read(b,{place:places[i],only:1})).results.map(t=>t.id),[ids[i]]);
  }
  assert.equal((await read(guest,{place:second})).results.length,0);
  assert.equal((await read(guest,{place:"19991"})).results.length,0);
  const thread=ids.at(-1);
  assert.equal((await read(b,{place:alias})).results[0].id,thread);
  assert.equal((await read(b,{children:"29991:TEST ROAD"})).total,2);
  await send(b,{action:"follow",place:"29991",value:true});
  await send(b,{action:"follow",place:alias,value:true});
  assert.equal((await read(b,{view:"following"})).results.length,3);
  await send(b,{action:"follow",place:alias,value:false});
  assert.deepEqual((await read(b)).following.map(p=>p.key),["29991"]);
  // A home can leave the register after someone followed it or wrote about it.
  const gone=randomUUID();
  const moved=(await send(a,post(first,"About a home that leaves"))).id;
  const trail=JSON.parse(db.prepare("SELECT trail FROM posts WHERE id=?").get(moved).trail);
  trail.at(-1).key=gone;
  db.prepare("UPDATE posts SET place=?,trail=? WHERE id=?").run(gone,JSON.stringify(trail),moved);
  db.prepare("INSERT INTO follows SELECT id,?,'1 Gone Lane','property' FROM members WHERE name=?").run(gone,b.name);
  const remains=await read(b,{thread:moved});
  assert.equal(remains.post.title,"About a home that leaves");
  assert.deepEqual(remains.location.trail.map(p=>p.level),["country","state","suburb","street"],"Opens at the closest place left");
  assert.deepEqual((await read(b,{view:"following"})).following.filter(p=>p.gone).map(p=>p.key),[gone]);
  assert.deepEqual((await read(b,{view:"updates",following:1})).following.filter(p=>p.gone).map(p=>p.key),[gone]);
  await send(b,{action:"follow",place:gone,value:true},404);
  await send(b,{action:"follow",place:gone,value:false});
  assert.deepEqual((await read(b)).following.map(p=>p.key),["29991"]);
  await send(a,{action:"remove",id:moved,revision:remains.post.created});
  assert.equal((await read(guest,{count:alias})).count,1);
  assert.equal((await read(guest,{count:"29991"})).count,3);
  assert.equal((await read(a)).following.length,0);
  assert.equal((await read(guest)).following.length,0);
  const {post:original}=await read(a,{thread});
  const rename={action:"edit",id:thread,revision:original.created,body:"A new question",title:"Crimson rosellas"};
  await send(b,rename,403);
  await send(a,rename);
  await send(a,rename,409);
  assert.equal((await read(b,{q:"rosella"})).results.length,1);
  const accented=(await send(b,post("29991","École Übergang","Überall"))).id;
  for (const q of ["école","ÉCOLE","übergang ü"]) assert.deepEqual((await read(b,{q})).results.map(t=>t.id),[accented],"Finds "+q);
  const pasted=await send(b,reply(accented,accented,"\ufeffsoft\u00adhyphen and\u200b a gap \u{1f3f4}\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}"));
  assert.equal((await read(b,{thread:accented})).comments.find(c=>c.id===pasted.id).body,"softhyphen and a gap \u{1f3f4}\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}","Leaves out marks nobody can see");
  for (const text of ["\u200b","turned \u202e round","\u2066hidden\u2069","a\u{e0061}b"]) await send(b,reply(accented,accented,text),400);
  await send(b,{action:"remove",id:accented,revision:(await read(b,{thread:accented})).post.created});
  await send(b,reply(thread,ids[0],"Wrong place"),409);
  await send(b,reply(thread,thread,"\n "),400);
  const comment=(await send(b,reply(thread,thread,"One answer"))).id;
  const nested=(await send(a,reply(thread,comment,"Thank you"))).id;
  const vote={action:"vote",id:comment,value:1};
  await send(a,vote);
  await send(a,vote);
  const conversation=await read(b,{thread});
  assert.equal(conversation.post.replies,2);
  assert.equal(conversation.comments[0].score,1);
  assert.equal(conversation.comments[0].vote,0);
  assert.equal(conversation.comments[1].parent,comment);
  assert.equal(conversation.comments[1].id,nested);
  await send(a,{...vote,value:-1});
  assert.equal((await read(a,{thread})).comments[0].score,-1);
  await send(a,{...vote,value:0});
  assert.equal((await read(a,{thread})).comments[0].score,0);
  const inbox=await read(b,{view:"replies"});
  assert.equal(inbox.results[0].response.id,nested);
  assert.equal(inbox.unread,1);
  await send(b,{action:"read",through:inbox.latestReply});
  assert.equal((await read(b)).unread,0);
  await send(b,{action:"avatar",avatar:{...avatar,animal:4}});
  assert.equal((await read(guest,{thread})).comments[0].author.avatar.animal,4);
  const report={action:"report",id:comment,reason:"Spam"};
  await send(a,report);
  await send(a,report);
  assert.equal((await read(a,{thread})).comments[0].reported,true);
  assert.equal((await read(b,{thread})).comments[0].reported,false);
  assert.equal(moderate("list")[0].reports,1);
  moderate("hide",comment);
  const hidden=await read(guest,{thread});
  assert.equal(hidden.comments[0].author,null);
  assert.ok(!JSON.stringify(hidden).includes("One answer"));
  assert.equal(hidden.comments[1].id,nested);
  await send(a,reply(thread,comment,"invisible"),409);
  moderate("restore",comment);
  assert.equal((await read(b,{thread})).comments[0].body,"One answer");
  const remove={action:"remove",id:comment,revision:conversation.comments[0].created};
  await send(a,remove,403);
  await send(b,remove);
  assert.equal((await read(a,{thread})).comments[0].body,"");
  assert.equal(db.prepare("SELECT body FROM posts WHERE id=?").get(comment).body,"");
  const oldCookie=b.cookie;
  await send(b,{action:"logout"});
  assert.equal((await read({cookie:oldCookie})).me,null);
  await send(b,{action:"login",name:b.name,password:"unrecognised-password"},401);
  assert.equal((await send(b,{action:"login",name:b.name.toUpperCase(),password})).name,b.name);
  assert.notEqual(b.cookie,oldCookie);
  assert.equal((await read(b)).me.avatar.animal,4);
  moderate("hide",thread);
  await read(guest,{thread},404);
  assert.equal((await read(guest,{place:first})).results.length,0);
  assert.equal((await read(guest,{count:alias})).count,0);
  db.close();
  const restarted=api();
  const response=restarted.GET(new NextRequest(origin+"/api/community",{headers:{cookie:b.cookie}}));
  const data=await response.json();
  assert.equal(data.me.name,b.name);
  assert.equal(data.results.length,4);

  // Independent pages of replies must still contain the complete ancestry
  // when reassembled, including a deleted parent right on a page boundary.
  const store=restarted.database();
  const actor=store.prepare("SELECT id FROM members WHERE name=?").get(b.name).id;
  const insert=store.prepare("INSERT INTO posts(member,nonce,thread,parent,body,created) VALUES(?,?,?,?,?,?)");
  const chain=[ids[0]];
  for (let i=1;i<=205;i++) {
    chain.push(Number(insert.run(actor,randomUUID(),ids[0],chain[i-1],"Reply "+i,Date.now()+i).lastInsertRowid));
  }
  store.prepare("UPDATE posts SET deleted=?,body='' WHERE id=?").run(Date.now(),chain[100]);
  const feed=async params=>{
    const result=restarted.GET(new NextRequest(origin+"/api/community?"+new URLSearchParams(params),{headers:{cookie:b.cookie}}));
    assert.equal(result.status,200);
    return result.json();
  };
  const firstPage=await feed({thread:ids[0]});
  const middlePage=await feed({thread:ids[0],after:chain[100]});
  const lastPage=await feed({thread:ids[0],after:chain[200]});
  assert.deepEqual([firstPage.more,middlePage.more,lastPage.more],[true,true,false]);
  assert.equal(firstPage.comments.at(-1).author,null);
  assert.equal(middlePage.comments[0].parent,chain[100]);
  assert.deepEqual([firstPage,middlePage,lastPage].flatMap(p=>p.comments.map(c=>c.id)),chain.slice(1));
  assert.equal(firstPage.post.replies,204);
  assert.equal((await feed({sort:"Active"})).results[0].id,ids[0]);
  assert.equal((await feed({sort:"New"})).results[0].id,ids[3]);
  store.prepare("INSERT INTO votes VALUES(?,?,1)").run(ids[1],actor);
  assert.equal((await feed({sort:"Top"})).results[0].id,ids[1]);
  assert.equal((await feed({topic:"Transport"})).results.length,0);
  const add=store.prepare("INSERT INTO posts(member,nonce,place,trail,topic,title,body,created) "+
    "SELECT member,?,place,trail,topic,title,body,created FROM posts WHERE id=?");
  for (let i=0;i<15;i++) add.run(randomUUID(),ids[0]);
  const newest=await feed({sort:"New"});
  const older=await feed({sort:"New",offset:15});
  assert.ok(newest.more && !older.more);
  assert.equal(new Set([...newest.results,...older.results].map(p=>p.id)).size,19);
  // One member can host a whole discussion. Voices cannot sign in or
  // impersonate a different member, vote for each other or fill the inbox.
  const turns=[
    {persona:"theo",body:"Try the library.",parent:0},
    {persona:"maya",body:"Would that work on Sunday?",parent:1},
    {persona:"gus",body:"Check the opening hours.",parent:2},
    {persona:"tess",body:"I’d also look at parks.",parent:0},
  ];
  const qa={...post("29991","Where could we meet?"),persona:"maya",replies:turns};
  const act=async (user,body,status=200)=>{
    const response=await restarted.POST(new NextRequest(origin+"/api/community",{method:"POST",headers:{
      origin,host:new URL(origin).host,"content-type":"application/json",cookie:user.cookie,"x-community-member":user.name
    },body:JSON.stringify(body)}));
    const result=await response.json();
    assert.equal(response.status,status,JSON.stringify(result));
    return body.action==="draft" ? result : result.id;
  };
  const before=store.prepare("SELECT count(*) AS n FROM posts").get().n;
  for (const invalid of [null,[],[...turns,...turns],[null],[{...turns[0],parent:1}],
      [{...turns[0],body:" "}],[{...turns[0],body:"x".repeat(1001)}],[{...turns[0],persona:"constructor"}]]) {
    await act(a,{...qa,replies:invalid},400);
  }
  await act(a,{...qa,persona:"__proto__"},400);
  assert.equal(store.prepare("SELECT count(*) AS n FROM posts").get().n,before);
  const hosted=await act(a,qa);
  assert.equal(await act(a,qa),hosted);
  await act(a,{...qa,replies:turns.slice(1)},400);
  await act(a,{...qa,replies:turns.slice(0,2)},409);
  await act(a,{...qa,persona:"leon"},409);
  await act(a,{...qa,replies:undefined},409);
  assert.equal(store.prepare("SELECT count(*) AS n FROM posts").get().n,before+5);
  const saved=await feed({thread:hosted});
  assert.equal(saved.post.author.persona,"maya");
  assert.equal(saved.post.replies,4);
  assert.equal(saved.post.own,false);
  assert(saved.comments.every(m=>m.author.name===a.name));
  assert.deepEqual(saved.comments.map(m=>m.author.persona),turns.map(t=>t.persona));
  const [answer,question,clarification]=saved.comments;
  assert.equal(clarification.parent,question.id);
  assert.equal(question.parent,answer.id);
  assert.equal((await feed({q:"could we meet"})).results[0].answer.author.persona,"theo");
  assert.equal((await feed({view:"replies"})).results.some(t=>t.id===hosted),false);
  await act(b,{...reply(hosted,answer.id,"Not my thread"),persona:"theo"},403);
  await act(a,{action:"vote",id:answer.id,value:1},403);
  await act(b,{action:"vote",id:answer.id,value:1});
  await act(a,{action:"edit",id:answer.id,revision:answer.created,body:"Check the library hours."});
  await act(a,qa,409);
  await act(b,{action:"edit",id:answer.id,revision:answer.created,body:"Not allowed"},403);
  const live=await act(b,reply(hosted,answer.id,"What about transport?"));
  const followup={...reply(hosted,live,"Look for a step-free path."),persona:"leon"};
  await act(a,followup);
  await act(a,{...followup,persona:"nia"},409);
  assert.equal((await feed({view:"replies"})).results[0].response.author.persona,"leon");
  moderate("hide",answer.id);
  assert.equal((await feed({q:"could we meet"})).results[0].answer.author.persona,"tess");
  assert.equal((await feed({thread:hosted})).comments[0].author,null);
  const countBefore=store.prepare("SELECT count(*) AS n FROM posts").get().n;
  // Test the actual socket protocol, including a local model that ignores
  // its output schema. Running this test never starts or downloads a model.
  const prompt={action:"draft",mode:"conversation",place:first,topic:"Question",title:"Where could we plant a garden?",body:""};
  await act(a,prompt,503);
  const localInputs=[];
  let responseText={reply1:"I’d try beside the library.",reply2:"Would a pram fit past it?",
    reply3:"Maybe move it to the wider side.",reply4:"How about a planter at the shops?"};
  // Even plausible openers must not allow a second, invented statement.
  let rejectOnce="I’d try a garden. The park has free water.";
  const model=createServer(async (req,res)=>{
    const parts=[];
    for await (const chunk of req) parts.push(chunk);
    const content=JSON.parse(Buffer.concat(parts).toString("utf8"));
    localInputs.push({url:req.url,content:JSON.parse(content.messages[1].content)});
    const result=rejectOnce ? {...responseText,reply1:rejectOnce} : responseText;
    rejectOnce="";
    res.end(JSON.stringify({choices:[{finish_reason:"stop",message:{content:JSON.stringify(result)}}]}));
  });
  model.listen(restarted.voiceSocket(1));
  await once(model,"listening");
  try {
    const replyDraft={action:"draft",mode:"reply",thread:hosted,parent:live,persona:"leon"};
    await act(b,prompt,503);
    assert(!data.localWriter && !(await feed({})).localWriter);
    const self=restarted.GET(new NextRequest(origin+"/api/community",{headers:{cookie:a.cookie}}));
    assert((await self.json()).localWriter);
    const ownThread=await act(b,post("29991","Another member’s question"));
    await act(a,{...replyDraft,thread:ownThread,parent:ownThread},403);
    await act(a,{...replyDraft,parent:ownThread},404);
    await act(a,{...replyDraft,parent:answer.id},404);
    assert.equal(localInputs.length,0);
    const generated=await act(a,prompt);
    assert.equal(localInputs.length,2);
    assert.deepEqual(localInputs[1],localInputs[0]);
    assert.equal(generated.replies[0].body,responseText.reply1);
    assert.deepEqual(generated.replies.map(t=>t.parent),[0,1,2,0]);
    assert.equal(generated.replies[0].persona,"tess");
    assert.equal(localInputs[0].url,"/v1/chat/completions");
    assert.equal(localInputs[0].content.place,"Test Road");
    assert(!JSON.stringify(localInputs[0]).includes(first));
    responseText={reply1:"Could we use a wider path?"};
    assert.equal((await act(a,replyDraft)).replies[0].persona,"leon");
    assert.deepEqual(localInputs.at(-1).content.branch,["What about transport?"]);
    rejectOnce="How about a shed?";
    const turn=await act(a,{...prompt,mode:"turn",persona:"tess",branch:["How about a shed?"]});
    assert.equal(turn.replies[0].body,responseText.reply1);
    assert.deepEqual(localInputs.at(-1).content.branch,["How about a shed?"]);
    for (const reply1 of ["I’d charge $500 a week.","The planning notice allows up to four dwellings."]) {
      responseText={reply1};
      await act(a,replyDraft,422);
    }
    await act(a,replyDraft,429);
    assert.equal(localInputs.length,9);
    assert.equal(store.prepare("SELECT count(*) AS n FROM posts").get().n,countBefore+1);
    console.log("Verified local drafting, private scopes, hidden ancestors, review-only results and output checks.");
  } finally {
    model.close();
    await once(model,"close");
  }
  store.exec("UPDATE limits SET hits=14 WHERE bucket='write:1'");
  await act(a,{...qa,nonce:randomUUID()},429);
  assert.equal(store.prepare("SELECT count(*) AS n FROM posts").get().n,countBefore+1);
  assert.equal(store.prepare("SELECT hits FROM limits WHERE bucket='write:1'").get().hits,14);
  console.log("Verified Q&A ownership, branches, reply previews, retries, moderation and atomic limits.");
  store.exec("DELETE FROM limits");
  // A note about an hour belongs to a street or suburb, never to one address.
  const street="29991:TEST ROAD",timed=(place,hour,title)=>({...post(place,title),hour});
  const early=timed(street,7,"Quiet until the school bus"),note=await act(b,early);
  assert.equal(await act(b,early),note,"A retry keeps one note");
  await act(b,{...early,hour:8},409);
  await act(b,timed(street,24,"Late"),400);
  await act(b,timed(street,7.5,"Half past"),400);
  await act(b,timed(first,7,"When they leave"),400);
  await act(b,timed("29991",7,"Fog on the oval"));
  const listed=await feed({place:street});
  assert.deepEqual(listed.hours.map(h=>[h.hour,h.notes,h.title]),[[7,1,"Quiet until the school bus"]]);
  assert.equal(listed.results.find(t=>t.id===note).hour,7);
  const wider=await feed({place:"29991"});
  assert.deepEqual(wider.hours.map(h=>[h.hour,h.notes,h.title]),[[7,2,"Fog on the oval"]],"The newest note leads, and streets count in their suburb");
  assert.equal((await feed({place:"29991",hour:"7"})).results.length,2);
  assert.equal((await feed({place:"29991",hour:"8"})).results.length,0);
  for (const hour of ["","x","24","-1"]) {
    assert.equal(restarted.GET(new NextRequest(origin+"/api/community?"+new URLSearchParams({place:"29991",hour}))).status,400);
  }
  assert.equal((await feed({place:first})).hours,undefined);
  const kept=(await feed({thread:note})).post;
  await act(b,{action:"remove",id:note,revision:kept.edited??kept.created});
  assert.deepEqual((await feed({place:street})).hours,[],"A deleted note leaves its hour");
  store.exec("UPDATE sessions SET expires=0");
  assert.equal((await feed({})).me,null);
  assert.equal(store.prepare("PRAGMA integrity_check").get().integrity_check,"ok");
  assert.deepEqual(store.prepare("PRAGMA foreign_key_check").all(),[]);
  store.close();
  console.log("Verified accounts, locations, replies, votes, avatars, inbox, follows, moderation, permissions, restart and private responses.");
} finally {
  rmSync(root,{recursive:true,force:true});
}
