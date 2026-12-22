// Browser + real Go storage + the property worker. Every write goes to a disposable
// SQLite workspace. No existing Fieldwork project, credential or hosted service is used.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import puppeteer from "puppeteer-core";
import { verifyAreas, verifyFieldVisits, verifyPropertyDrafts } from "./verify-fieldwork-visits.mjs";
import { graphicsArgs } from "./browser-graphics.mjs";

const app = new URL(process.env.APP_URL ?? "http://127.0.0.1:3008").origin;
assert.match(app,/^http:\/\/(?:localhost|127\.0\.0\.1):\d+$/,"Use a local build of addr.");
const uuid = "32db808e-1bd3-454c-a020-8512ee05b6e5";
const address = "address=29790&addressUuid="+uuid;
const route = app+"/annotations?properties=1";
const field = route+"&addressUuid="+uuid+"&reading=roof.height";
await mkdir(".run",{recursive:true});
const out = await mkdtemp(path.resolve(".run","fieldwork-check-"));
const shots = process.env.SHOT_DIR || path.join(tmpdir(),"addr-records");
const binaries = {fw:path.join(out,"fieldwork"),api:path.join(out,"property"),worker:path.join(out,"worker.cjs")};
const children = [];
let browser;
const faults = [];
const waitMs = Number(process.env.ADDR_VERIFY_TIMEOUT_MS || 60000);
const logs = [];
async function local(binary, args, env = {}) {
  const reservation = createServer();
  await new Promise((ok,fail)=>reservation.once("error",fail).listen(0,"127.0.0.1",ok));
  const {port} = reservation.address();
  await new Promise(ok=>reservation.close(ok));
  const child = spawn(binary,args(port),{stdio:["ignore","pipe","pipe"],env:{
    ...process.env,ANNOTATION_TOKEN:"",DATABASE_URL:"",DATABASE_URL_UNPOOLED:"",FIELDWORK_SHARED_WORKSPACES:"",
    FIELDWORK_IDENTITY_BRIDGE_KEY:"",ANNOTATION_ALLOWED_ORIGINS:app,ANNOTATION_STATIC_DIR:"",ANNOTATION_ASSET_DIR:"",...env}});
  children.push(child);
  child.stdout.on("data",chunk=>logs.push(String(chunk)));
  child.stderr.on("data",chunk=>logs.push(String(chunk)));
  const origin = "http://127.0.0.1:"+port;
  for (let i=0;i<160 && child.exitCode==null;i++) {
    if (logs.some(line=>line.includes("127.0.0.1:"+port))) {
      try {await fetch(origin+"/healthz");return origin;} catch {}
    }
    await delay(80);
  }
  throw new Error("A test server did not start. "+logs.slice(-5).join(""));
}

try {
  await mkdir(shots,{recursive:true});
  execFileSync("go",["build","-trimpath","-o",binaries.fw,"./cmd/annotation-server"]);
  execFileSync("go",["build","-trimpath","-o",binaries.api,"./cmd/server"]);
  execFileSync("pnpm",["exec","esbuild","scripts/property-evidence.ts","--platform=node","--bundle","--format=cjs",
    "--external:sharp","--outfile="+binaries.worker]);
  const fw = await local(binaries.fw,p=>["--dev","--listen","127.0.0.1:"+p,"--sqlite",path.join(out,"data.db"),
    "--static",path.resolve("apps/annotation-web/dist")]);
  const api = await local(binaries.api,p=>["-properties-only","-bind","127.0.0.1","-port",String(p),"-property-worker",binaries.worker],
    {ADDR_FIELDWORK_PORT:new URL(fw).port});
  const read = async url => {
    const response = await fetch(api+"/api/v1"+url);
    assert.equal(response.status,200,url);
    return response.json();
  };
  const record = "/properties/"+uuid+"/record";
  const shared = async () => read(record+"?reviewedOnly=true&includeGeometry=true");
  const rpc = async (name,body) => {
    const response = await fetch(fw+"/api/v1/rpc/"+name,{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(body)});
    assert.equal(response.status,200,name);
    return response.json();
  };
  const items = async () => (await rpc("ListItems",{projectId:"property-data"})).items;
  const pin = await read(record+"?limit=1");
  assert.equal(pin.fieldwork,"connected");
  assert.equal(pin.dimensions.length,17);
  const original = await read("/properties/29790");
  await rpc("SaveProject",{project:{id:"images",name:"Test imagery"},expectedRevision:0});
  const proof = {id:"map-27",adapter:"map",projectId:"images",title:"27 CAMBRIDGE ROAD map",status:"unreviewed",
    source:{center:[145.3125,-37.7904]},annotations:[]};
  const evidence = await rpc("SaveItem",{item:proof,expectedRevision:0});
  browser = await puppeteer.launch({
    executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    downloadBehavior:{policy:"allow",downloadPath:out},
    headless:true,args:["--disable-background-networking",...graphicsArgs()],protocolTimeout:Math.max(180000,waitMs)});
  const page = await browser.newPage();
  page.setDefaultTimeout(waitMs);
  page.on("pageerror",err=>faults.push(err.message));
  page.on("dialog",dialog=>dialog.accept());
  await page.setViewport({width:1440,height:940});
  await page.setRequestInterception(true);
  const fault={offlineCoverage:false,reviewUnavailable:false,skipAddress:"",failWrite:0};
  let interrupt = false;
  let offlineQueue = false;
  let newerSource = false;
  let changedRoofSource = false;
  const partner=pin.identity.peer.uuid;
  let skipPhotos = false;
  page.on("request",async request=>{
    try {
      const u = new URL(request.url());
      const method = request.method();
      const annotation = u.pathname.startsWith("/annotation.v1.AnnotationService/") || u.pathname==="/api/auth/config";
      const isRecord = /^\/api\/v1\/properties\/[a-z0-9-]+\/record$/.test(u.pathname);
      const propertyRead=u.pathname.startsWith("/api/v1/properties/") || u.pathname==="/api/v1/quality" ||
        u.pathname==="/api/v1/measurement-sites" || u.pathname==="/api/v1/measurement-areas";
      if (skipPhotos && u.pathname==="/api/explore" && u.searchParams.get("original")==="1") {
        return await request.respond({status:503,contentType:"application/json",body:"{}"});
      }
      if (!annotation && !propertyRead) {
        if (!["GET","HEAD"].includes(method) || (u.protocol.startsWith("http") && !["localhost","127.0.0.1"].includes(u.hostname))) {
          return await request.abort();
        }
        return await request.continue();
      }
      const cors = {"access-control-allow-origin":app,"access-control-allow-methods":"POST,GET,OPTIONS",
        "access-control-allow-headers":request.headers()["access-control-request-headers"] || "content-type,connect-protocol-version"};
      if (method==="OPTIONS") return await request.respond({status:204,headers:cors});
      if (fault.offlineCoverage && u.pathname==="/api/v1/measurement-areas") {
        return await request.respond({status:503,headers:cors,body:"{}"});
      }
      if (isRecord && (interrupt || (fault.skipAddress && u.pathname.includes(fault.skipAddress)))) {
        return await request.respond({status:503,headers:cors,body:"{}"});
      }
      if ((fault.failWrite && u.pathname.endsWith("/SaveItem") && --fault.failWrite===0) ||
        (offlineQueue && u.pathname.endsWith("/ListItems"))) {
        return await request.respond({status:503,contentType:"application/json",headers:cors,
          body:JSON.stringify({code:"unavailable",message:"Test interruption"})});
      }
      const response = await fetch((annotation ? fw : api)+u.pathname+u.search,{method,
        headers:{"content-type":request.headers()["content-type"] || "application/json","connect-protocol-version":"1"},
        body:method==="POST" ? await request.fetchPostData() : undefined,redirect:"error"});
      let body = Buffer.from(await response.arrayBuffer());
      if (fault.beforeReceipt && response.ok && u.pathname.endsWith("/SaveItem")) {
        const callback=fault.beforeReceipt;
        fault.beforeReceipt=undefined;
        await callback();
      }
      if (isRecord && fault.reviewUnavailable && response.ok) {
        // The property service still returns source estimates if its reader
        // loses contact with Fieldwork. Approval status is then unknown.
        const data = JSON.parse(body);
        data.fieldwork = "unavailable";
        body = Buffer.from(JSON.stringify(data));
      }
      if (isRecord && (newerSource || changedRoofSource) && response.ok) {
        const data = JSON.parse(body);
        const changed = data.readings.find(r=>r.key===(changedRoofSource ? "roof.height" : "observed.street.condition"));
        if (changed) changed.version="d".repeat(32);
        body = Buffer.from(JSON.stringify(data));
      }
      await request.respond({status:response.status,contentType:response.headers.get("content-type") || "application/json",
        headers:cors,body});
    } catch (err) {
      faults.push(err.message);
      if (!request.isInterceptResolutionHandled()) await request.abort();
    }
  });
  const wait = selector=>page.waitForSelector(selector,{visible:true});
  const contains = (selector,text)=>page.waitForFunction((s,t)=>document.querySelector(s)?.innerText.includes(t),{},selector,text);
  const open = async (url,selector=".pr-editor")=>{ await page.goto(url,{waitUntil:"domcontentloaded"});await wait(selector); };
  const click = async text=>{
    const node=await page.waitForFunction(t=>[...document.querySelectorAll("button")].find(b=>b.getClientRects().length &&
      !b.disabled && b.innerText.trim()===t),{},text);
    await node.asElement().click();
    await node.dispose();
  };
  const fill = (selector,value)=>page.$eval(selector,(el,v)=>{
    const ctor = el.tagName === "TEXTAREA" ? HTMLTextAreaElement : HTMLInputElement;
    Object.getOwnPropertyDescriptor(ctor.prototype,"value").set.call(el,v);
    el.dispatchEvent(new Event("input",{bubbles:true}));
  },value);
  const screenshot = async name=>{
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true,"horizontal overflow on "+name);
    await page.screenshot({path:path.join(shots,name+".png")});
  };
  await open(route,".pr-home");
  await fill('[aria-label="Look up an address"]',"27 Cambridge Rd");
  const result = await wait(".pr-results a");
  assert.match(await result.evaluate(el=>el.href),new RegExp(uuid));
  await result.click();
  await wait(".pr-editor");
  assert.equal((await items()).length,0);
  await open(field);
  await screenshot("source");
  const proposed='[aria-label="Proposed value"]';
  await click("Visual review");await wait(proposed);
  assert.equal(await page.$eval(proposed,el=>el.value),"","model estimate copied to proposal");
  assert(await page.$(".ps-dialog footer button:disabled"));
  await page.keyboard.press("Escape");await page.waitForSelector(".ps-dialog",{hidden:true});
  await click("Correct");
  const input = '[aria-label="Observed value"]';
  assert.equal(await page.$eval(input,el=>el.value),"","model estimate copied to measurement");
  await fill(input,"-1");await click("Save for review");await wait(".pr-error");
  assert.equal((await items()).length,0);
  fault.skipAddress=partner;skipPhotos=true;
  await click("Visual review");
  await wait(".ps-scene canvas");
  await contains(".ps-image-note","Aerial photos unavailable");
  await contains(".ps-peer","could not be verified");
  await screenshot("review-interrupted");
  assert.equal(await page.$eval(proposed,el=>el.value),"-1","lost the draft on reopening visual review");
  await fill(proposed,"5.01");
  fault.skipAddress="";skipPhotos=false;
  await page.click(".ps-image-note button");await click("Retry link");
  await wait(".ps-credit");await wait('[aria-label="3D source"]');
  assert.equal(await page.$eval(proposed,el=>el.value),"5.01","retry lost the proposed height");
  assert.equal((await items()).length,0);
  console.log("PASS interrupted aerial and linked source recovered without losing the proposal");
  await fill(proposed,"1");await contains(".ps-dialog .pr-warning","above the base");
  assert(await page.$(".ps-dialog footer button:disabled"));
  await fill(proposed,"5.05");
  await wait(".ps-measures small");
  await click("Use in draft");await page.waitForSelector(".ps-dialog",{hidden:true});
  assert.equal(await page.$eval(input,el=>el.value),"5.05");
  assert.equal((await items()).length,0);
  await fill('[aria-label="Evidence"]',"Private test evidence #3811");
  await click("Link a Fieldwork item");
  await wait(".pr-link-picker a");await click("Link");
  await page.click(".pr-follow summary");
  await fill(".pr-follow input[placeholder]","Private test team");
  await fill(".pr-follow input[type=date]","2025-01-01");
  assert.equal(await page.$eval(".pr-share input",el=>el.checked),false);
  await page.click(".pr-share input");
  await click("Point");
  await page.click('[aria-label="Fit selected feature"]');
  const plan = await page.$(".pr-map>svg");
  const screen = await plan.boundingBox();
  const before = await page.$eval(".pr-map .source",el=>el.getBBox().x);
  await page.mouse.move(screen.x+60,screen.y+80);await page.mouse.down();
  await page.mouse.move(screen.x+100,screen.y+94,{steps:5});await page.mouse.up();
  await page.waitForFunction(x=>document.querySelector(".pr-map .source").getBBox().x!==x,{},before);
  assert(!await page.$(".pr-map .observed"),"a drag must not record a point");
  await plan.evaluate(svg=>svg.focus());
  assert(await plan.evaluate(svg=>document.activeElement===svg));
  await page.keyboard.press("Home");
  const centred = await page.$eval(".pr-map .source",el=>el.getBBox().x);
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(x=>document.querySelector(".pr-map .source").getBBox().x<x,{},centred);
  await page.click('[aria-label="Fit property"]');
  await page.click(".pr-map>svg");
  await page.reload({waitUntil:"domcontentloaded"});
  await contains(".pr-warning","Local draft available");await click("Restore draft");
  assert.equal(await page.$eval(input,el=>el.value),"5.05");
  await click("Save for review");await contains(".pr-save","Approve");
  assert.equal((await items())[0].metadata.reference.revision,1);
  assert.equal((await shared()).page.total,0);
  await click("Approve");await contains(".pr-save","Reopen review");
  const approved = await shared();
  assert.equal(approved.readings.length,1);
  const row = approved.readings[0];
  assert.equal(Number(row.original),original.roof.heightM);
  assert.equal(row.reviewed.value,"5.05");
  assert.equal(row.reviewed.geometry.type,"Point");
  assert.doesNotMatch(JSON.stringify(approved),/Private test|map-27|"reference"|"evidence":|"actor":|owner:|notes":"Private/i);
  assert.equal((await fetch(api+"/api/v1"+record+"?version="+pin.version)).status,422);
  assert.equal((await rpc("GetItem",{id:proof.id})).item.revision,evidence.item.revision);
  await screenshot("approval");
  await page.click(".pr-history summary");await wait(".pr-history article");
  assert.equal(await page.$$eval(".pr-history article",els=>els.length),2);
  await click("Record again");await wait(".pr-previous");
  assert.equal(await page.$eval(input,el=>el.value),"");
  assert.equal(await page.$eval('[aria-label="Evidence"]',el=>el.value),"");
  assert.equal(await page.$eval(".pr-share input",el=>el.checked),false);
  assert.equal(await page.$(".pr-map .observed"),null);
  assert.equal(await page.$('[aria-label="Remove evidence link"]'),null);
  await click("Cancel");
  assert.equal((await shared()).page.total,1,"a cancelled recheck withdrew the approved value");
  console.log("PASS lookup, bounds, draft, citation, private review, approval, version change, published shape and history");
  const mapUrl = app+"/map?"+address+"&lat=-37.79043960571289&lon=145.3125228881836&checks=1&checkField=roof.height";
  const sourceModel=await read("/properties/"+uuid+"/model?original=true");
  const peerModel=await read("/properties/"+partner+"/model");
  assert.equal(sourceModel.sourceVersion,row.version);
  assert.equal((await read("/properties/"+uuid+"/model")).measurements.peakM,original.roof.heightM);
  await click("Preview & apply");
  await wait(".ps-credit");await wait(".ps-scene canvas");await wait(".ps-measures small");
  await wait("#ps-pair:not(:disabled)");
  assert.equal(await page.$eval("#ps-pair",el=>el.checked),false);
  await screenshot("visual-review");
  await page.click("#ps-pair");
  await page.select('[aria-label="3D source"]',"peer");
  await wait(".ps-dialog footer button:not(:disabled)");
  for (const [width,height] of [[390,844],[320,640]]) {
    await page.setViewport({width,height});
    await screenshot(width===390 ? "review-mobile" : "review-narrow");
    for (const selector of [".ps-body",".ps-dialog footer",".ps-dialog footer button"]) {
      assert(await page.$eval(selector,el=>el.scrollWidth<=el.clientWidth+1),selector+" horizontally clipped at "+width);
    }
    assert(await page.$eval(".ps-dialog footer button",el=>el.getBoundingClientRect().height>=44));
  }
  await page.setViewport({width:1440,height:940});
  fault.skipAddress=partner;
  await click("Apply to both");await wait(".ps-dialog footer [role=alert]");
  assert.equal((await items())[0].revision,2,"unverified partner accepted");
  fault.skipAddress="";
  await click("Apply to both");await contains(".pr-save","Applied to both");
  const applied=await shared();
  assert.equal(applied.readings[0].applied.revision,3);
  assert.equal(applied.readings[0].applied.effect,"roof");
  assert.notEqual(applied.version,approved.version);
  for (const [key,source] of [[uuid,sourceModel],[partner,peerModel]]) {
    const model=await read("/properties/"+key+"/model");
    const current=await read("/properties/"+key);
    assert.equal(current.roof.heightM,5.05);
    assert.equal(model.measurements.peakM,5.05);
    assert.equal(model.applied.sourceUuid,uuid);
    assert.equal(model.sourceVersion,source.sourceVersion);
    assert.equal(model.measurements.planM2,source.measurements.planM2);
    assert(Math.abs(model.measurements.pitchDegrees-source.measurements.pitchDegrees)<1e-6);
    assert(Math.abs(model.measurements.volumeM3-source.measurements.volumeM3-
      (5.05-source.measurements.peakM)*source.measurements.planM2)<1e-5);
    assert.deepEqual(await read("/properties/"+key+"/model?original=true"),source);
    const preview=await read("/properties/"+key+"/model?trialHeightM=6.5");
    assert.equal(preview.measurements.peakM,6.5);
    assert.equal(preview.applied,undefined);
    assert.doesNotMatch(JSON.stringify([model,current]),/Private test|map-27|"evidence":|"actor":|owner:/i);
  }
  const paired=await read("/properties/"+partner+"/record?reviewedOnly=true&includeGeometry=true");
  assert.equal(paired.readings[0].applied.sourceUuid,uuid);
  assert(!paired.readings[0].reviewed.geometry,"peer inherited an annotation");
  await open(mapUrl.split("&checks")[0]+"&3d=1",".property-checks");
  await contains(".property-checks","5.05 m");
  await page.waitForFunction(()=>document.body.innerText.includes("Fieldwork height"));
  assert(!await page.$eval(".property-checks input",el=>el.checked));
  await screenshot("map-applied");
  await open(field);await click("Review & roll back");await click("Roll back");
  await contains(".pr-save","Rolled back");
  assert.deepEqual(await read("/properties/"+partner+"/model"),peerModel);
  assert.deepEqual(await read("/properties/"+uuid+"/model"),sourceModel);
  assert.equal((await shared()).readings[0].reviewed.value,"5.05");
  await page.click(".pr-history summary");await contains(".pr-history","Rolled back");
  assert.equal(await page.$$eval(".pr-history article",els=>els.length),4);
  console.log("PASS visual preview, invalid geometry, pair refusal, verified application, reload, tilted map, rollback and retained approval");
  await open(mapUrl,".property-check-value");
  await contains(".property-check-tag","5.05 m");
  await page.waitForFunction(()=>!!window.__addrMap?.getLayer("observed-points"));
  assert.equal(await page.$eval(".property-check-tag",el=>el.dataset.observed),"true");
  await page.evaluate(()=>window.__addrMap.jumpTo({pitch:60,bearing:-19,zoom:19}));
  await screenshot("map-check");
  await page.click(".property-checks input");
  await page.waitForFunction(()=>!window.__addrMap.getLayer("observed-points") && !document.querySelector(".property-check-tag"));
  assert(!new URL(page.url()).searchParams.has("checks"));
  await open(field);
  await contains(".pr-save","Reopen review");
  console.log("PASS opted-in observation in 3D and layer removal");

  // A second session edits after the first loaded its saved revision.
  await click("Edit");await fill(input,"6.10");
  const other = (await items())[0];
  await rpc("SaveItem",{item:{...other,metadata:{...other.metadata,value:"5.50"}},expectedRevision:other.revision});
  assert.equal((await shared()).page.total,0,"edited approval should no longer be visible");
  await click("Save for review");await contains(".pr-error","changed on the server");
  await click("Reload to compare");await contains(".pr-warning","Newer server revision");
  await screenshot("conflict");
  await click("Restore draft");await click("Save for review");await contains(".pr-save","Approve");
  const changed = (await items())[0];
  assert.equal(changed.metadata.value,"6.10");
  await rpc("SaveItem",{item:{...proof,title:"Revised evidence"},expectedRevision:1});
  await click("Approve");await contains(".pr-error","linked evidence changed");
  await click("Edit");await page.click('[aria-label="Remove evidence link"]');
  await page.click(".pr-share input");
  await click("Save for review");await contains(".pr-save","Approve");
  await click("Approve");await contains(".pr-save","Reopen review");
  assert.equal((await shared()).page.total,0,"private approval leaked");
  console.log("PASS stale write refusal, comparison, linked item revision and removal of opt-in");
  await open(field.replace("roof.height","observed.runoff.entry"));
  await wait(".pr-map .pr-entry");
  await page.select('select[aria-label="Observed value"]',"true");
  await click("Point");
  await page.click(".pr-map .pr-entry");
  await contains(".pr-compare","nearest modelled entry");
  await screenshot("water");
  await page.select('select[aria-label="Observed value"]',"false");
  assert.doesNotMatch(await page.$eval(".pr-compare",el=>el.textContent),/nearest modelled entry/);
  await click("Flag");
  await fill('[aria-label="Evidence"]',"Test flag");
  await click("Line");
  const box=await (await wait(".pr-map>svg")).boundingBox();
  for (const [x,y] of [[.32,.65],[.39,.57],[.45,.65]]) await page.mouse.click(box.x+x*box.width,box.y+y*box.height);
  await click("Finish");await click("Save for review");await contains(".pr-save","Approve");
  await click("Reject");await contains(".pr-error","reason");
  await fill('[aria-label="Review notes"]',"Insufficient detail");await click("Reject");await contains(".pr-save","Reopen review");
  const flag = (await items()).find(i=>i.metadata.action==="flag");
  assert.equal(flag.annotations[0].geometry.type,"LineString");
  assert.equal(flag.status,"rejected");
  assert.equal((await shared()).page.total,0);
  // A record from an older extract is retained in history but does not match the live source.
  const oldVersion = "1".repeat(32);
  const stale = {...flag,id:"fact-"+oldVersion,revision:0,status:"in_review",source:{...flag.source,version:oldVersion, key:"retired.field"}};
  await rpc("SaveItem",{item:stale,expectedRevision:0});
  await open(route,".pr-queue");
  await click("Check sources");await contains(".pr-scan","Sources checked");await contains(".pr-scan","1 changed");
  await screenshot("queue");await click("1 changed");
  assert.equal(await page.$$eval(".pr-queue button",els=>els.length),1);
  interrupt=true;await click("Check sources");await contains(".pr-scan","3 unavailable");
  interrupt=false;
  await page.select('[aria-label="Check status"]',"due");
  assert.equal(await page.$$eval(".pr-queue button",els=>els.length),1);
  await page.setViewport({width:390,height:844});
  await page.click(".pr-queue button");await wait(".pr-editor");await screenshot("check-phone");
  await page.click(".pr-close");await wait(".pr-table");await screenshot("list-phone");
  console.log("PASS flag geometry, rejection note, source scan, failure state, follow-up and narrow layout");

  await open(app+"/explore?"+address+"&record=1","dialog tbody tr");
  assert(await page.$eval("dialog tbody th",el=>el.clientWidth>210 && el.clientHeight<170));
  await screenshot("property-phone");
  await page.click('[aria-label="Close property record"]');
  await page.setViewport({width:1360,height:900});
  const taskKey="observed.street.kerb";
  await open(field.replace("roof.height",taskKey));
  await click("Plan check");await click("Save plan");await contains(".pr-error","owner or a due date");
  await fill(".pr-assign input[placeholder]","Survey team");
  await fill(".pr-assign input[type=date]","2025-01-02");
  await fill(".pr-assign textarea","Measure at driveway");
  await click("Save plan");await contains(".pr-save","Record observation");
  const planned = async () => (await items()).find(i=>i.source.key===taskKey);
  assert.equal((await planned()).status,"unreviewed");
  assert.equal((await planned()).metadata.observedOn,"");
  assert.equal((await shared()).page.total,0);
  await screenshot("assignment");
  await open(route,".pr-queue");
  await page.select('[aria-label="Sort checks"]',"due");
  await click("Addresses");
  await contains(".pr-queue","4 checks");
  assert.equal(await page.$$eval(".pr-queue button",els=>els.length),1);
  await screenshot("grouped");
  await page.select('[aria-label="Check status"]',"unreviewed");
  await contains(".pr-queue","Survey team");
  await page.click(".pr-queue button");
  await contains(".pr-save","Record observation");
  await click("Edit plan");await page.click(".pr-assign input[type=checkbox]");await click("Save plan");
  await contains(".pr-save","Plan closed");
  assert((await planned()).tags.includes("closed"));
  await click("Record observation");
  await fill(input,"170");await fill('[aria-label="Evidence"]',"Synthetic exercise");
  await click("Save for review");await contains(".pr-save","Approve");
  assert(!(await planned()).tags.some(t=>t==="plan" || t==="closed" || t.startsWith("due:")));
  await click("Approve");await contains(".pr-save","Reopen review");
  await click("Edit");await fill(".pr-follow input[type=date]","2027-02-01");
  await click("Save follow-up");await contains(".pr-save","Follow-up updated");
  assert.equal((await planned()).status,"approved");
  assert.equal((await planned()).metadata.value,"170");
  assert.equal((await shared()).page.total,0);
  console.log("PASS assignment without invented observations, address grouping, closure, measurement and rescheduling");
  await click("Record again");await contains(".pr-previous","170 mm");
  await fill(input,"175");await fill('[aria-label="Evidence"]',"Synthetic recheck");
  await contains(".pr-editor-head","Draft");
  await contains(".pr-table","No open plans at this address");
  await screenshot("repeat");
  await click("Save for review");await contains(".pr-save","Approve");
  const repeat = await planned();
  assert.equal(repeat.status,"in_review");
  assert.equal(repeat.metadata.share,false);
  assert(repeat.tags.includes("owner:Survey team") && !repeat.tags.some(t=>t.startsWith("due:")));
  await page.click(".pr-history summary");
  await contains(".pr-history","170 mm");await contains(".pr-history","175 mm");
  await click("Approve");await contains(".pr-save","Reopen review");
  assert.equal((await planned()).metadata.value,"175");
  console.log("PASS new measurement with fresh evidence, prior reading in history and a separate approval");
  await open(mapUrl,".property-checks");
  await contains(".property-checks","No checks shared");
  assert.equal(await page.$(".property-check-tag"),null);

  const visits = ["observed.roofs.condition","observed.trees.trunk","observed.runoff.pit"];
  const visitRows = async () => (await items()).filter(i=>visits.includes(i.source.key));
  await open(field.replace("roof.height","observed.street.condition"));
  await fill(input,"Unfinished draft");
  await open(field);
  await click("Plan visit");await wait(".pr-visit[open]");
  const visitDimension = '[aria-label="Visit dimension"]';
  await page.select(visitDimension,"street");
  assert.equal(await page.$('[data-visit-field="observed.street.condition"]'),null);
  await page.select(visitDimension,"roofs");
  assert.equal(await page.$('[data-visit-field="roof.height"]'),null);
  await page.click(".pr-visit-choose input[type=checkbox]");
  for (const key of visits) {
    await page.select(visitDimension,key.split(".")[1]);
    await page.click('[data-visit-field="'+key+'"]');
  }
  await contains(".pr-visit footer","3 selected");await screenshot("visit");
  await click("Continue");await click("Save plans");
  await contains(".pr-visit .pr-error","owner or a due date");
  await fill(".pr-visit input[placeholder]","  ");
  await contains(".pr-visit .pr-error","owner or a due date");
  await fill(".pr-visit input[placeholder]","Second team");
  assert.equal(await page.$(".pr-visit .pr-error"),null,"a valid owner should clear the assignment warning");
  await fill(".pr-visit input[placeholder]","");
  await contains(".pr-visit .pr-error","owner or a due date");
  await fill(".pr-visit input[type=date]","2027-03-07");
  assert.equal(await page.$(".pr-visit .pr-error"),null,"a due date alone should clear the assignment warning");
  await fill(".pr-visit input[placeholder]","Second team");
  await fill(".pr-visit textarea","Three synthetic checks");
  await page.setViewport({width:320,height:690});
  await screenshot("visit-phone");
  interrupt=true;await click("Save plans");await contains(".pr-visit .pr-error","unavailable");
  assert.equal((await visitRows()).length,0);
  interrupt=false;fault.failWrite=2;
  await click("Save plans");await contains(".pr-visit footer","1 saved");
  await contains(".pr-visit .pr-error","could not be reached");
  assert.equal((await visitRows()).length,1);
  await screenshot("visit-interrupted");
  await click("Save remaining");await contains(".pr-save","Record observation");
  assert.equal(await page.$(".pr-visit"),null);
  const assigned = await visitRows();
  assert.equal(assigned.length,3);
  assert(assigned.every(i=>i.revision===1 && i.metadata.action==="plan" && !i.metadata.value && !i.metadata.share &&
    i.tags.includes("owner:Second team") && i.tags.includes("due:2027-03-07")));
  assert.equal((await shared()).page.total,0);
  assert.equal(new URL(page.url()).searchParams.get("planned"),"1");
  await page.reload({waitUntil:"domcontentloaded"});await contains(".pr-save","Record observation");
  assert.equal(await page.$$eval(".pr-table [data-field]",els=>els.length),3);
  await page.click('[aria-label="Next field"]');
  await page.waitForFunction(()=>document.querySelector('[data-field][aria-current=true]')?.dataset.field==="observed.trees.trunk");
  await page.setViewport({width:1360,height:900});
  await screenshot("visit-planned");
  await open(field.replace("roof.height","observed.street.condition"));
  await contains(".pr-editor","Local draft available");
  console.log("PASS visit across dimensions, drafts, failed preflight, partial retry, mobile and planned list reload");
  offlineQueue=true;
  await open(route,".pr-empty");await contains(".pr-empty","Review queue unavailable");
  await open(field);await contains(".pr-save","Read only");
  await contains(".pr-editor-head","Unknown");
  assert(await page.$eval(".pr-address .fw-primary",button=>button.disabled));
  await screenshot("source-only");
  offlineQueue=false;
  await click("Reconnect");await contains(".pr-editor-head","Approved");
  assert.equal(new URL(page.url()).searchParams.get("reading"),"roof.height");
  console.log("PASS unavailable queue, read-only source and reconnection to the selected field");
  await open(route,".pr-local");
  await page.click(".pr-local summary");
  await contains(".pr-resume","Path condition");
  await screenshot("local-drafts");
  newerSource=true;
  await page.click(".pr-resume");
  await contains(".pr-warning","earlier source");
  assert.equal(await page.$eval(input,el=>el.value),"");
  assert.equal(await page.$(".pr-editor .pr-warning"),null);
  newerSource=false;
  await open(route,".pr-local");
  await page.click(".pr-local summary");
  await page.click(".pr-resume");
  await contains(".pr-editor","Local draft available");
  await click("Restore draft");
  assert.equal(await page.$eval(input,el=>el.value),"Unfinished draft");
  await click("Cancel");
  await open(route,".pr-queue");
  assert.equal(await page.$(".pr-local"),null);
  console.log("PASS private draft index, changed-source isolation, exact field recovery and cancellation");
  await open(app+"/explore?"+address+"&layer=trees",".ex-object-title");
  await click("Check this feature");
  await wait("dialog tbody tr");
  const subjects = await page.$$eval("dialog tbody th small",nodes=>nodes.map(n=>n.textContent));
  assert(subjects.length>=2 && new Set(subjects).size===1);
  const target = await page.$eval("dialog tbody a[aria-label]",a=>new URL(a.href).search);
  assert.equal(new URLSearchParams(target).get("addressUuid"),uuid);
  assert.match(new URLSearchParams(target).get("reading"),/^trees\./);
  await screenshot("tree-record");
  await open(app+"/annotations"+target);
  assert.match(await page.$eval(".pr-editor-head",el=>el.innerText),/Tree/i);
  await page.click('[aria-label="Next field"]');
  const selected = new URL(page.url()).searchParams.get("reading");
  await page.click('[aria-label="Reload source and checks"]');
  await wait(".pr-editor");
  assert.equal(await page.$eval("[data-field][aria-current=true]",el=>el.dataset.field),selected);
  console.log("PASS feature-specific readings, plan navigation and same-field reload");
  await open(app+"/explore?address=30288",".ex-sources");
  const savedFact = await page.waitForSelector('[aria-label="Check Garage 1 in property record"]');
  await savedFact.evaluate(el=>el.closest("details").querySelector("summary").click());
  const previousScan = await read("/properties/30288");
  const garages = previousScan.saved.filter(f=>f.name.startsWith("Garage "));
  assert.equal(garages.length,2);
  const targets = new Set();
  for (const garage of garages) {
    await page.click('button[aria-label="Check '+garage.name+' in property record"]');
    await wait("dialog tbody tr");
    assert.equal(await page.$$eval("dialog tbody tr",els=>els.length),1);
    await contains("dialog tbody",String(garage.value));
    const search = await page.$eval("dialog tbody a[aria-label]",a=>new URL(a.href).search);
    assert.equal(new URLSearchParams(search).get("reading"),garage.recordKey);
    targets.add(garage.recordKey);
    await page.click('[aria-label="Close property record"]');
  }
  assert.equal(targets.size,2);
  console.log("PASS both saved garages at the same address open distinct readings");
  await open(route+"&addressUuid="+previousScan.address.uuid+"&reading="+garages[0].recordKey);
  await click("Plan check");
  await fill(".pr-assign input[placeholder]","Second property");
  await click("Save plan");await contains(".pr-save","Record observation");
  await open(route,".pr-queue");await click("Check sources");
  await contains(".pr-scan","Sources checked");
  await page.click(".pr-coverage summary");
  await contains(".pr-coverage","2 of 2 addresses");
  assert.equal(await page.$$eval(".pr-coverage [data-dimension]",els=>els.length),17);
  const streetCoverage = '.pr-coverage [data-dimension="street"]';
  const counts = await page.$$eval(streetCoverage+" td",nodes=>nodes.map(n=>Number(n.innerText)));
  assert.equal(counts[1],1,"approved private kerb height fills one blank");
  await page.click(streetCoverage+" button");
  const link = '.pr-coverage-links a[href*="'+uuid+'"]';
  await wait(link);
  assert.equal((await page.$$(".pr-coverage-links a")).length,2);
  await screenshot("coverage");
  await page.setViewport({width:360,height:790});
  await page.$eval(streetCoverage,el=>el.scrollIntoView({block:"center"}));
  await screenshot("coverage-phone");
  await page.click(link);
  await wait(".pr-table");
  assert.equal(await page.$eval('[aria-label="Filter field status"]',el=>el.value),"gaps");
  assert.equal(await page.$eval('[aria-label="Choose dimension"]',el=>el.value),"street");
  assert.equal(await page.$('[data-field="observed.street.kerb"]'),null);
  await wait('[data-field="observed.street.condition"]');
  await click("Plan visit");await wait(".pr-visit[open]");
  assert.equal(await page.$eval(visitDimension,el=>el.value),"street");
  assert(await page.$eval(".pr-visit-choose input[type=checkbox]",el=>el.checked));
  await page.click('[aria-label="Close visit planner"]');
  await page.setViewport({width:1360,height:900});
  fault.skipAddress=previousScan.address.uuid;
  await open(route,".pr-queue");await click("Check sources");
  await contains(".pr-scan","Sources checked");
  await contains(".pr-scan","1 unavailable");
  await page.click(".pr-coverage summary");
  await contains(".pr-coverage","1 of 2 addresses");
  await page.click(streetCoverage+" button");
  assert.equal((await page.$$(".pr-coverage-links a")).length,1);
  fault.skipAddress="";
  console.log("PASS cross-address coverage, private approvals, partial scan, phone and targeted visit planning");
  // A filtered dialog still has to export the entire record. Compare the actual
  // browser download with independent API pages before opening it in Fieldwork.
  await open(app+"/explore?"+address+"&record=1&recordField=roof.height","dialog tbody tr");
  assert.equal((await page.$$("dialog tbody tr")).length,1);
  const file = path.join(out,"addr-29790-record.json");
  await click("Full record JSON");
  const deadline = Date.now()+waitMs;
  while (!existsSync(file) && Date.now()<deadline) await delay(100);
  const data = JSON.parse(await readFile(file,"utf8"));
  const first = await read(record+"?limit=250&includeGeometry=true");
  const expected = [...first.readings];
  let offset = first.page.nextOffset;
  while(offset!=null) {
    assert.equal(offset,expected.length);
    const more = await read(record+"?includeGeometry=true&limit=250&offset="+offset+"&version="+first.version);
    assert(more.readings.length);
    expected.push(...more.readings);offset=more.page.nextOffset;
  }
  assert.equal(expected.length,first.page.total);
  assert.deepEqual(data,{...first,readings:expected,page:{...first.page,limit:expected.length,nextOffset:null}});
  await open(fw+"/?properties=1",".pr-home");
  const upload = await page.$('input[type=file]');
  const bad = path.join(out,"duplicate.json");
  const duplicate = structuredClone(data);
  duplicate.readings[1].version = duplicate.readings[0].version;
  await writeFile(bad,JSON.stringify(duplicate));
  await upload.uploadFile(bad);
  await contains(".pr-error","duplicate field");
  assert.equal(await page.$(".pr-editor"),null);
  await upload.uploadFile(file);
  await wait(".pr-editor");
  assert.equal(await page.$(".pr-error"),null);
  await contains(".pr-name","Imported snapshot");
  await screenshot("standalone");
  const quality=route+"&quality=1&signal=conflict";
  await open(quality,".pq-diff");await contains(".pq-diff","Roof height");
  await contains(".pq-scope","Roof height on saved outlines");
  assert.match(await page.$eval(".pq-scope",e=>e.innerText),/\d conflicts? in [\d,]+ pairs?/);
  await contains(".pq-list","Roof height");
  await contains(".ex-map-label","0.735 m apart");
  await screenshot("quality-conflict");
  assert.equal(await page.$eval('[data-filter="stale"] strong',el=>el.textContent),"—");
  changedRoofSource=true;
  await click("Check sources");
  await contains(".pq-checks","Checked ");
  changedRoofSource=false;
  await page.click('[data-filter="stale"]');
  await contains(".pq-detail","Source changed");
  const checkSelect='[aria-label="Choose a property check"]';
  assert(await page.$(checkSelect+' [data-reading="retired.field"]'));
  const roofCheck=await page.$eval(checkSelect+' [data-reading="roof.height"]',el=>el.value);
  await page.select(checkSelect,roofCheck);
  const changedLink=new URL(await page.$eval(".pq-detail a",el=>el.href));
  assert.equal(changedLink.searchParams.get("reading"),"roof.height");
  assert.equal(changedLink.searchParams.get("item"),roofCheck);
  await page.click('[data-filter="verified"]');
  await contains(".pq-detail","Approved");
  await page.click('[data-filter="review"]');
  await contains(".pq-detail a","Check address match");
  await page.click('[data-filter="conflict"]');
  await contains(".pq-diff","Roof height");
  console.log("PASS district map signal, private approval, changed measurement and ambiguous address actions");
  await page.click(".pq-detail a");await wait('[data-pair="roof.height"][data-changed=true]');
  await screenshot("compare-linked");
  await page.click('[data-pair="roof.height"] a');await wait(".pr-editor");
  assert.equal(new URL(page.url()).searchParams.get("addressUuid"),partner);
  assert.equal(new URL(page.url()).searchParams.get("reading"),"roof.height");
  await page.reload({waitUntil:"domcontentloaded"});await contains(".pr-evidence","5.542");
  await open(route+"&addressUuid=4fd133e1-4202-4e1e-a78e-f4c4d38b448a&compare=1",".pq-compare");
  assert.equal(await page.$(".pq-registers"),null);
  await contains(".pq-compare","Check identity");
  console.log("PASS conflict map, source switch, deep link reload and unresolved unit");

  const benchmark=route+"&benchmark=1";
  await open(benchmark,".pb");
  await fill('[aria-label="Address for independent measurement"]',"16 Cambridge Road");
  await wait(".pb .pr-results a");await page.click(".pb .pr-results a");
  const independent='[aria-label="Independent field"]';
  await wait(independent);await page.select(independent,"metric.width");
  await fill('[aria-label="Independent value"]',"2.3");
  await fill('[aria-label="Measurement evidence"]',"Synthetic private field record");
  assert(!await page.$eval(".pb-blind",el=>el.innerText.includes("23.25")));
  await page.setViewport({width:390,height:844});
  await page.click(".pb-attest input");await screenshot("blind-measurement");
  await click("Submit measurement");await wait(".pb-blind a.fw-primary");await page.click(".pb-blind a.fw-primary");await wait(".pr-save");
  await click("Approve");await contains(".pr-save","Reopen review");
  await open(benchmark,".pb");
  const release='[aria-label="Release name"]';
  fault.reviewUnavailable=true;
  await fill(release,"Test A");await click("Freeze");await contains(".pb-excluded","Review status unavailable");
  assert.equal(await page.$(".pb-report"),null);
  fault.reviewUnavailable=false;
  await click("Freeze");await wait(".pb-report");await screenshot("baseline");
  await click("Download baseline");
  const holdout=async()=>(await readdir(out)).find(name=>/^holdout-.*\.json$/.test(name));
  const savedBy=Date.now()+waitMs;
  while (!await holdout() && Date.now()<savedBy) await delay(100);
  const savedFile=path.join(out,await holdout());
  const sample=JSON.parse(await readFile(savedFile,"utf8"));
  assert.equal(sample.rows.length,1);
  assert.equal(sample.rows[0].measured,2.3);
  assert.doesNotMatch(JSON.stringify(sample),/Synthetic private|annotations|evidence|agentReviews|actor/);
  await page.setViewport({width:1360,height:900});
  await open(benchmark,".pb");
  const baseline=await page.$(".pb input[type=file]");
  await writeFile(bad,JSON.stringify({...sample,name:"Edited"}));
  await baseline.uploadFile(bad);await contains(".pb .pr-error","Invalid or changed");
  await baseline.uploadFile(savedFile);await contains(".pb-actions","Compare with Test A");
  fault.reviewUnavailable=true;
  await fill(release,"Test B");await click("Compare");await contains(".pb-excluded","Review status unavailable");
  await contains(".pb-report","Error is unknown");
  fault.reviewUnavailable=false;
  await click("Compare");await contains(".pb-report","No source revision changed");
  console.log("PASS review outage excludes the measurement on freeze and comparison, then recovers");
  await page.click(".pb-metrics summary");await screenshot("benchmark");
  const ref=sample.rows[0];
  assert.equal((await read("/properties/"+ref.uuid+"/record?reviewedOnly=true")).readings.some(r=>r.key===ref.key),false);
  const captured=(await rpc("GetItem",{id:"fact-"+ref.version})).item;
  await rpc("SaveItem",{item:{...captured,status:"in_review"},expectedRevision:captured.revision});
  await click("Compare");await contains(".pb-report","Error is unknown");await contains(".pb-excluded","Approval changed");
  console.log("PASS hidden estimate, private holdout, baseline download, checksum, neutral comparison and revoked approval");
  const visitBrowser={page,open,route,wait,click,contains,items,screenshot,rpc,out,fill,fault};
  await verifyAreas(visitBrowser);
  await verifyFieldVisits(visitBrowser);
  await verifyPropertyDrafts(visitBrowser);
  assert.deepEqual(faults,[]);
  console.log("PASS filtered Explorer download, API page comparison and standalone Fieldwork import",data.readings.length,"fields");
} finally {
  await browser?.close();
  await Promise.all(children.map(async child=>{
    if (child.exitCode!=null || child.signalCode!=null) return;
    const done = new Promise(ok=>child.once("exit",ok));
    child.kill("SIGTERM");await done;
  }));
  await rm(out,{recursive:true,force:true});
}
