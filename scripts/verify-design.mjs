// Fresh local browser and real Connect/HTTP evidence. The public release
// works without the opt-in utility and study layers.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync } from "node:fs";
import path from "node:path";
import { tmpdir } from "node:os";
import puppeteer from "puppeteer-core";
import sharp from "sharp";
import { browserDownloads } from "./browser-downloads.mjs";
import { verifyRainfall } from "./verify-rainfall.mjs";
import { verifyPlanning } from "./verify-planning.mjs";
import { verifyServices } from "./verify-services.mjs";
import { verifyReport } from "./verify-design-report.mjs";
import { verifyDesignCells } from "./verify-design-cells.mjs";
import { verifySurfaces } from "./verify-surfaces.mjs";
import { verifyObservations } from "./verify-observations.mjs";

const origin = process.env.APP_URL||"http://127.0.0.1:3008";
const output = process.env.SHOT_DIR||path.join(tmpdir(),"addr-design");
mkdirSync(output,{recursive:true,mode:0o700});
const downloads = mkdtempSync(path.join(output,"download-"));
const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS)||90000;
const browser = await puppeteer.launch({
  executablePath:process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless:true,timeout,protocolTimeout:Math.max(timeout,180000),args:["--disable-background-networking"],
});
const page = await browser.newPage();
const errors = [];
page.on("pageerror",e=>errors.push(e.message));
page.setDefaultTimeout(timeout);
const download = await browserDownloads(browser,downloads,timeout);
const frame = ()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const open = id=>page.goto(origin+"/explore?view=design&address="+id,{waitUntil:"domcontentloaded"});
const contains = (text,selector="main")=>page.waitForFunction((s,t)=>document.querySelector(s)?.innerText.includes(t),{},selector,text);
const read = (selector="main")=>page.$eval(selector,e=>e.innerText);
const click = async(text,selector="main button")=>{
  const button = await page.waitForFunction((t,s)=>[...document.querySelectorAll(s)].find(el=>
    el.getClientRects().length && !el.disabled && el.innerText.trim()===t),{},text,selector);
  await button.asElement().evaluate(e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  await button.asElement().click();
  await button.dispose();
  await frame();
};
const waitForRoof = ()=>page.waitForFunction(()=>!!document.querySelector("main details input[type=checkbox]:enabled:first-child") &&
  document.querySelector("main details input[type=checkbox]")?.disabled===false);
const captureView = async()=>{
  // Read the composited canvas. Repeated getImageData calls make Chrome
  // change how it rasterises lines, invalidating a before and after check.
  const pixels = async()=>{
    // The map sticks to the viewport while the legend scrolls into view.
    // Restore the same scroll position for a consistent CSS pixel crop.
    await page.evaluate(()=>window.scrollTo({top:0,behavior:"instant"}));
    await frame();
    const canvas = await page.$("main canvas");
    try { return await sharp(await canvas.screenshot()).removeAlpha().raw().toBuffer(); }
    finally { await canvas.dispose(); }
  };
  const before = await pixels();
  return async()=>{
    const now = await pixels();
    assert.equal(now.length,before.length);
    let count=0;
    for (let i=0;i<now.length;i+=3) {
      if (Math.abs(now[i]-before[i])+Math.abs(now[i+1]-before[i+1])+Math.abs(now[i+2]-before[i+2])>70) count++;
    }
    return count;
  };
};
const setValue = async(label,value)=>{
  await page.$eval('input[aria-label="'+label+'"]',(el,value)=>{
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(value));
    el.dispatchEvent(new Event("input",{bubbles:true}));
  },value);
  await frame();
};
const shot = async name=>{
  await frame();
  const overflow = await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
  assert.ok(overflow<=1,name+" spills horizontally by "+overflow+" px");
  const fullPage = await page.evaluate(()=>!document.querySelector("dialog[open]"));
  await page.screenshot({path:path.join(output,"design-"+name+".png"),fullPage});
  console.log("Checked",name);
};
// Hover and tap must keep the active choice readable after CSS transitions.
const activeChoice = async(label,title)=>{
  const selector = 'main [aria-label="'+label+'"] [aria-pressed="true"]';
  const {text,ratio} = await page.$eval(selector,async button=>{
    await Promise.allSettled(button.getAnimations().map(animation=>animation.finished));
    const {color,backgroundColor} = getComputedStyle(button);
    function luminance(value) {
      const [r,g,b,alpha=1] = value.match(/[\d.]+/g).map(Number);
      const linear = n=>n<=.04045 ? n/12.92 : ((n+.055)/1.055)**2.4;
      const channel = n=>linear(alpha*n/255+1-alpha);
      return [.2126,.7152,.0722].reduce((l,weight,i)=>l+weight*channel([r,g,b][i]),0);
    }
    const a = luminance(color), b = luminance(backgroundColor);
    return {text:button.innerText,ratio:(Math.max(a,b)+.05)/(Math.min(a,b)+.05)};
  });
  assert.equal(text,title);
  assert.ok(ratio>=4.5,title+" contrast is only "+ratio);
};
const get = async(url,status=200)=>{
  const response = await fetch(new URL(url,origin));
  assert.equal(response.status,status,url);
  assert.match(response.headers.get("Cache-Control"),/no-store/);
  return response.json();
};
const design = (key,options="")=>get("/api/v1/properties/"+key+"/design?detail=true"+options);
const api = async()=>get(await page.$eval('main a[href*="/design?"]',a=>a.href));
const checkReport = (...args)=>verifyReport({page,api,design,click,shot,download,output},...args);
const close = (a,b)=>assert.ok(Math.abs(a-b)<.00001,a+" differs from "+b);
const drag = async(a,b)=>{
  await page.mouse.move(...a);
  await page.mouse.down();
  await page.mouse.move(...b,{steps:6});
  await page.mouse.up();
  await frame();
};
const siteCanvas = async()=>{
  const element = await page.$("main canvas");
  await element.evaluate(el=>el.scrollIntoView({block:"center",behavior:"instant"}));
  const {x,y,width,height} = await element.boundingBox();
  return (u,v)=>[x+width*u,y+height*v];
};
try {
  await page.setViewport({width:1440,height:960});
  const first = await design(28374);
  const local = first.utilities.available;
  assert.equal(first.sitePfi,50998367);
  assert.ok(first.terrain.values.some(x=>x===null),"out-of-area gaps should be masked");
  assert.equal(first.terrain.values.length,first.terrain.rows*first.terrain.cols);
  const missing = await design("vicmap-addr-50998360");
  assert.ok(!missing.terrain);
  assert.equal(missing.rain.existing.edgeL,null);
  const slope = await design(29790);
  assert.ok(slope.assessment.site.gradePercent>9);
  assert.match(first.shade.unavailable,/terrain grid/);
  assert.deepEqual(first.shade.samples,[]);
  assert.equal(slope.shade.samples.length,16);
  assert.deepEqual((await design("vicmap-addr-50999467")).shade,slope.shade);
  for (const {cells} of slope.shade.samples) {
    assert.equal(cells.length,slope.terrain.values.length);
    assert.match(cells,/^[SBT-]+$/);
  }
  if (local) {
    assert.equal(first.utilities.records.filter(r=>r.relation==="inside").length,7);
    const drain = d=>d.utilities.records.find(r=>r.layer==="mw_drains_survey_2021" && r.relation==="inside");
    assert.equal(drain(first).inset,true);
    assert.equal(drain(first).insideM.toFixed(2),"24.10");
    assert.equal(drain(missing).inset,false);
    assert.equal(drain(missing).insideM.toFixed(2),"18.29");
    assert.equal(slope.utilities.records.filter(r=>r.relation==="inside").length,0);
  } else assert.deepEqual(first.utilities.records,[]);
  const prefix = "/api/v1/properties/28374/design?";
  for (const points of [[[1,1],[2,2],[1,2],[2,1]],[[1,1],[1,2],[2,1]],[[0,0],[0,0],[0,1]]]) {
    await get(prefix+new URLSearchParams({polygon:JSON.stringify(points)}),400);
  }
  await get(prefix+"snapshot="+"0".repeat(24),422);
  // Hold the initial design reads. Verify loading, a temporary 503 and
  // recovery via Retry using the real server, without leaking old evidence.
  const release = Promise.withResolvers();
  const intercept = async request=>{
    if (!new URL(request.url()).pathname.endsWith("/design")) return request.continue();
    // Development Strict Mode can abort the first request and immediately
    // repeat it. Hold the whole loading state until its screenshot is saved.
    await release.promise;
    await request.respond({status:503,contentType:"text/plain",body:"temporary failure"}).catch(()=>{
      if (!request.failure()) throw Error("Could not exercise the service outage");
    });
  };
  await page.setRequestInterception(true);
  page.on("request",intercept);
  await open(28374);
  await contains("Reading site evidence");
  assert.equal(await page.$("main canvas"),null);
  await shot("loading");
  release.resolve();
  await contains("Check the local service");
  await shot("retry");
  await page.setRequestInterception(false);
  page.off("request",intercept);
  await click("Retry");
  await contains("34 Kipling Avenue",".address-top h1");
  await waitForRoof();
  await click("Services");
  if (local) {
    await contains("7 records inside the lot");
    await contains("24.1 m inside");
    await page.click('input[aria-label="Stormwater"]');
    assert.equal(await page.$eval('input[aria-label="Stormwater"]',el=>el.checked),false);
    await page.click('input[aria-label="Stormwater"]');
  } else await contains("Utility records unavailable");
  if (local) await click("Cutaway");
  await shot("services");
  const rect = await siteCanvas();
  const fingerprint = ()=>page.$eval("main canvas",el=>el.toDataURL().slice(-6000));
  const before = await fingerprint();
  await drag(rect(.4,.4),rect(.54,.57));
  assert.notEqual(await fingerprint(),before,"Orbit must redraw the scene");
  await page.click('button[aria-label="Reset camera"]');
  await click("Ground profile and crossings");
  await setValue("Section position",47);
  await contains("Ground · m AHD");
  await shot("section");
  await click("Ground profile and crossings");
  await click("Try 6 × 4 m");
  await contains("24 m² footprint");
  const example = await api();
  assert.equal(example.snapshot,first.snapshot);
  close(example.proposal.areaM2,24);
  close(example.rain.changeL,240);
  assert.ok(example.sun.shadowM2>=0);
  assert.equal(example.sun.impact,undefined);
  await contains("Existing shade unknown");
  if (local) {
    assert.deepEqual(example.proposal.contacts.map(r=>r.layer).sort(),["mw_drains_survey_2021","vic_easements_approved","yvw_sewer_branches"]);
    await click("Try another 6 × 4 m");
    await contains("No mapped contacts");
    const alternative=await api();
    assert.deepEqual(alternative.proposal.contacts,[]);
    // Returning from the optional map must preserve the current in-memory
    // proposal and undo stack, even if a different saved draft exists.
    if ((await design(28374,"&waterContext=summary")).water?.available) {
      await click("Drainage map");
      await page.waitForSelector("[data-drainage] canvas");
      await click("Site design");
      await contains("No mapped contacts");
      assert.deepEqual((await api()).proposal,alternative.proposal);
    }
    await click("Undo edit");
    await contains("3 mapped contacts");
  }
  await click("Summer");
  await setValue("Proposed height",4);
  const summer = await api();
  assert.equal(summer.sun.heightM,4);
  assert.ok(summer.sun.altitude>example.sun.altitude);
  await click("3D");
  await activeChoice("Map view","3D");
  await shot("proposal");
  await click("Rain");
  await setValue("Empty tank capacity",500);
  const report = await api();
  close(report.rain.proposed.capturedL,500);
  close(report.rain.changeL,-260);
  for (const result of [report.rain.existing,report.rain.proposed]) {
    close(report.rain.grossL,result.groundLossL+result.capturedL+result.edgeL+result.remainingL);
  }
  await contains("-260 L");
  await click("Existing");
  await click("With proposal");
  await activeChoice("Rain map","With proposal");
  await shot("rain");
  await click("One outlet");
  const firstOutlet = await api();
  assert.equal(firstOutlet.rain.outlet.percent,0);
  close(firstOutlet.rain.outlet.releasedL,220);
  await contains("220 L at the outlet.");
  await shot("outlet");
  await click("Fit sketch");
  await shot("outlet-plan");
  const planCanvas = await siteCanvas();
  const [centreX,centreY] = planCanvas(.5,.5);
  // Locate the bright centre of the actual control. On the rectangular
  // example the opposite corner is its reflection across the sketch centre.
  const handle = await page.$eval("main canvas",canvas=>{
    const box = canvas.getBoundingClientRect(), {width,height} = canvas;
    const pixels = canvas.getContext("2d").getImageData(0,0,width,height).data;
    for (let i=0;i<pixels.length;i+=4) {
      if (pixels[i]===133 && pixels[i+1]===227 && pixels[i+2]===248) {
        return [box.left+i/4%width*box.width/width,box.top+Math.floor(i/4/width)*box.height/height];
      }
    }
  });
  assert.ok(handle,"Missing roof outlet on canvas");
  await drag(handle,[2*centreX-handle[0],2*(centreY+6)-handle[1]]);
  const dragged = await api();
  assert.ok(Math.abs(dragged.rain.outlet.percent-50)<2,"The outlet should snap to the opposite corner");
  close(dragged.proposal.areaM2,24);
  await setValue("Around roof edge",50);
  const routed = await api();
  assert.equal(routed.rain.outlet.percent,50);
  assert.ok(routed.rain.outlet.routed);
  close(routed.rain.proposed.runoffL,report.rain.proposed.runoffL);
  close(routed.rain.proposed.edgeL+routed.rain.proposed.remainingL,report.rain.proposed.runoffL);
  if (local) assert.ok(Math.abs(firstOutlet.rain.proposed.edgeL-routed.rain.proposed.edgeL)>20);
  await setValue("Empty tank capacity",0);
  close((await api()).rain.outlet.releasedL,720);
  await setValue("Empty tank capacity",800);
  close((await api()).rain.outlet.releasedL,0);
  await setValue("Empty tank capacity",500);
  await click("3D");
  await click("Use this data via API or MCP","main summary");
  await click("MCP");
  const mcp = JSON.parse(await read("main .ex-access pre"));
  assert.equal(mcp.name,"get_site_design");
  assert.equal(mcp.arguments.polygon.length,4);
  assert.equal(mcp.arguments.storage_l,500);
  assert.equal(mcp.arguments.height_m,4);
  assert.equal(mcp.arguments.outlet_percent,50);
  await click("Connect");
  const command = await read("main .ex-access pre");
  assert.match(command,/GetSiteDesign/);
  assert.match(command,/"storageL":500/);
  await click("HTTP");
  await shot("api");
  await page.reload({waitUntil:"domcontentloaded"});
  await contains("220 L at the outlet.");
  assert.deepEqual((await api()).rain,routed.rain);
  // Simulate an index refresh in this isolated test browser. Never replay a
  // different release until the owner chooses to copy the verified inputs.
  const earlier=await page.evaluate(({uuid,snapshot})=>{
    const current="addr.design.v1."+snapshot+"."+uuid;
    const key="addr.design.v1."+"3".repeat(24)+"."+uuid;
    const raw=localStorage.getItem(current);
    if (!raw) throw Error("Missing current test draft");
    localStorage.setItem(key,raw);
    localStorage.removeItem(current);
    return {key,raw};
  },{uuid:first.uuid,snapshot:first.snapshot});
  await page.reload({waitUntil:"domcontentloaded"});
  await page.waitForSelector("[data-earlier-drafts] summary");
  assert.equal((await api()).proposal,undefined);
  await page.click("[data-earlier-drafts] summary");
  await contains("Copy draft");
  await shot("previous-draft");
  await click("Copy draft");
  await contains("24 m² footprint");
  assert.deepEqual((await api()).rain,routed.rain);
  assert.equal(await page.evaluate(key=>localStorage.getItem(key),earlier.key),earlier.raw);
  await page.reload({waitUntil:"domcontentloaded"});
  await contains("24 m² footprint");
  assert.equal(await page.$("[data-earlier-drafts]"),null);
  await page.evaluate(key=>localStorage.removeItem(key),earlier.key);
  await click("Proposal");
  await contains("24 m² footprint");
  const file = JSON.parse(await download("addr-50998367-sketch.geojson",()=>click("Export sketch")));
  assert.equal(file.geometry.type,"Polygon");
  assert.equal(file.properties.sitePfi,first.sitePfi);
  assert.equal(file.properties.credit,first.assessment.release.credit);
  if (first.planning.available) assert.equal(file.properties.planningCredit,first.planning.credit);
  assert.ok(!("utilities" in file.properties || "contacts" in file.properties));
  assert.equal(file.properties.outletPercent,50);
  close(file.properties.releasedL,220);
  assert.equal(file.geometry.coordinates[0].length,5);
  assert.ok(!JSON.stringify(file).includes("sourceId"));
  await click("Clear");
  assert.equal((await api()).rain.outlet,undefined);
  await click("Undo edit");
  assert.equal((await api()).rain.outlet.percent,50);
  await click("Clear");
  await click("Draw footprint");
  let project = await siteCanvas();
  await page.mouse.click(...project(.09,.63));
  await contains("Choose a corner inside the site.");
  for (const p of [[.46,.49],[.54,.49],[.54,.56],[.46,.56]]) await page.mouse.click(...project(...p));
  await contains("4 corners");
  await click("Finish");
  const drawn = await api();
  assert.ok(drawn.proposal.areaM2>0);
  assert.equal(drawn.rain.outlet,undefined);
  project = await siteCanvas();
  const currentSketch = ()=>page.$eval('main a[href*="/design?"]',a=>JSON.parse(new URL(a.href).searchParams.get("polygon")));
  const original = await currentSketch();
  await drag(project(.5,.525),project(.48,.56));
  assert.notDeepEqual(await currentSketch(),original);
  const moved = await api();
  close(moved.proposal.areaM2,drawn.proposal.areaM2);
  project = await siteCanvas();
  await drag(project(.44,.525),project(.42,.495));
  const edited = await api();
  assert.ok(Math.abs(edited.proposal.areaM2-moved.proposal.areaM2)>1);
  project = await siteCanvas();
  await drag(project(.42,.495),project(.08,.58));
  await contains("Keep the entire footprint inside");
  close((await api()).proposal.areaM2,edited.proposal.areaM2);
  await click("Clear");
  await click("Draw footprint");
  project = await siteCanvas();
  for (const p of [[.46,.49],[.54,.56],[.54,.49],[.46,.56]]) await page.mouse.click(...project(...p));
  await click("Finish");
  await contains("Draw a simple polygon");
  await click("Cancel");
  await click("Try 6 × 4 m");
  await page.type('input[role="combobox"]',"27 Cambridge Road");
  await page.waitForSelector('[role="option"]');
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await contains("27 Cambridge Road",".address-top h1");
  assert.equal(new URL(page.url()).searchParams.get("view"),"design");
  assert.equal((await api()).proposal,undefined);
  await waitForRoof();
  await click("3D");
  await page.click('summary[aria-label="Layers"]');
  await page.waitForFunction(()=>[...document.querySelectorAll("main details label")].some(n=>n.innerText==="Tree crowns" && !n.querySelector("input").disabled));
  await click("Tree crowns","main details label");
  await page.click('summary[aria-label="Layers"]');
  await shot("hill");
  await click("Try 6 × 4 m");
  await contains("New shade");
  await page.select('select[aria-label="Shadow hour"]',"16");
  const winter = (await api()).sun;
  await verifyDesignCells({page,get,click,download});
  close(winter.impact.addedM2+winter.impact.overlapM2,winter.shadowM2);
  assert.ok(winter.impact.addedM2>0 && winter.impact.treeM2>0);
  const compareLight = async sun=>{
    const metrics = await read('main dl[aria-label="Shadow on open ground"]');
    for (const n of [sun.impact.addedM2,sun.impact.overlapM2]) {
      assert.ok(metrics.includes(n.toLocaleString("en-AU",{maximumFractionDigits:1})+" m²"),metrics);
    }
  };
  await compareLight(winter);
  await page.click('summary[aria-label="Layers"]');
  await click("Tree crowns","main details label");
  await page.click('summary[aria-label="Layers"]');
  await compareLight(winter);
  await click("Plan");
  await shot("shade");
  const changes = await captureView();
  for (const label of ["Already shaded","New shade"]) {
    await click(label);
    const hidden = await changes();
    assert.ok(hidden>1200,label+" must change the plan");
    await compareLight(winter);
    await click(label);
    assert.equal(await changes(),0,label+" must restore the same view");
  }
  await checkReport("hill",3,/Purple shows 36 m² of new shade/);
  await click("Summer");
  const hot = (await api()).sun;
  assert.ok(hot.shadowM2<winter.shadowM2);
  close(hot.impact.addedM2+hot.impact.overlapM2,hot.shadowM2);
  await compareLight(hot);
  await page.reload({waitUntil:"domcontentloaded"});
  await contains("New shade");
  assert.equal((await api()).sun.hour,16);
  await compareLight(hot);
  await page.setViewport({width:320,height:688,deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await click("Winter");
  await compareLight(winter);
  await shot("shade-mobile");
  await page.setViewport({width:1440,height:960,deviceScaleFactor:1,isMobile:false,hasTouch:false});
  await contains("New shade");
  await click("Rain");
  await setValue("Rainfall",0);
  close((await api()).rain.grossL,0);
  await page.select('select[aria-label="Site design examples"]',"75914ea4-2c14-4153-b3d2-a95f299d002a");
  await contains("18 Kipling Avenue",".address-top h1");
  await contains("No complete terrain grid");
  assert.ok(await page.evaluate(()=>[...document.querySelectorAll("main button")].some(b=>b.innerText==="3D" && b.disabled)));
  await click("Rain");
  await contains("Only volumes are available");
  await shot("no-terrain");
  await page.setViewport({width:390,height:844,deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await open(28374);
  await contains("24 m² footprint");
  await waitForRoof();
  if (local) await click("Cutaway");
  await shot("mobile");
  await click("Fit sketch");
  await activeChoice("Map view","Plan");
  await shot("mobile-sketch");
  const touchPoint = await siteCanvas();
  const [x,y] = touchPoint(.5,.5);
  const oldSketch = await currentSketch();
  const touch = await page.touchscreen.touchStart(x,y);
  await touch.move(x+8,y-4);
  await touch.move(x+12,y-6);
  await touch.end();
  await frame();
  assert.notDeepEqual(await currentSketch(),oldSketch,"Touch drag should move the sketch");
  close((await api()).proposal.areaM2,24);
  await click("Undo edit");
  assert.deepEqual(await currentSketch(),oldSketch);
  await page.click('button[aria-label="Reset camera"]');
  await click("Rain");
  await shot("mobile-rain");
  await page.setViewport({width:320,height:640,deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await open(28374);
  await contains("24 m² footprint");
  await shot("narrow");
  await open(999999999999);
  await contains("Site design unavailable");
  assert.equal(await page.$("main canvas"),null);
  await shot("unsupported");
  await click("Open 34 Kipling Avenue","main a");
  await contains("34 Kipling Avenue",".address-top h1");
  await page.goBack({waitUntil:"domcontentloaded"});
  await contains("Site design unavailable");
  await page.goForward({waitUntil:"domcontentloaded"});
  await contains("24 m² footprint");
  // A verified district alias and the local search result are one address.
  // The draft follows both paths while the API preserves the requested UUID.
  const twin = first.assessment.site.addresses.find(a=>a.local?.uuid===first.uuid);
  if (twin) {
    await page.goto(origin+"/explore?"+new URLSearchParams({view:"design",address:String(twin.id),addressUuid:twin.uuid}),
      {waitUntil:"domcontentloaded"});
    await contains("24 m² footprint");
    assert.equal((await api()).uuid,twin.uuid);
    await click("Clear");
    await open(28374);
    await contains("34 Kipling Avenue",".address-top h1");
    assert.equal((await api()).proposal,undefined);
    console.log("Checked verified address aliases");
  }
  // Units 4 and 1 at 15 Central Avenue share a pin and an outline. They
  // are distinct address records even on the same browser and release.
  const shared = await design("vicmap-addr-50998220");
  const [unit4,unit1] = shared.assessment.site.addresses;
  assert.equal(unit4.lon,unit1.lon);
  assert.equal(unit4.lat,unit1.lat);
  const visitUnit = async unit=>{
    await page.goto(origin+"/explore?"+new URLSearchParams({view:"design",address:String(unit.id),addressUuid:unit.uuid}),
      {waitUntil:"domcontentloaded"});
    await page.waitForSelector("main canvas");
    const data = await api();
    assert.equal(data.uuid,unit.uuid);
    assert.equal(data.sitePfi,shared.sitePfi);
    return data;
  };
  assert.equal((await visitUnit(unit4)).proposal,undefined);
  await click("Try 6 × 4 m");
  await contains("24 m² footprint");
  assert.equal((await visitUnit(unit1)).proposal,undefined);
  assert.equal((await visitUnit(unit1.local)).proposal,undefined);
  close((await visitUnit(unit4.local)).proposal.areaM2,24);
  close((await visitUnit(unit4)).proposal.areaM2,24);
  console.log("Checked separate drafts for two units and their verified aliases at one location");
  // A draft reopens from the selected property, its district site, and
  // scenarios. The selected address and geometry survive each detour.
  await page.setViewport({width:1440,height:960});
  await page.goto(origin+"/explore?address=28374",{waitUntil:"domcontentloaded"});
  const link = label=>click(label,"main a");
  await link("Site design");
  await contains("34 Kipling Avenue",".address-top h1");
  await click("Try 6 × 4 m");
  await contains("24 m² footprint");
  const saved = await currentSketch();
  for (const route of [["Mapped flood layers","Site design"],["Property","Scenarios","Test a footprint and rain"]]) {
    for (const label of route) await link(label);
    await contains("24 m² footprint");
    assert.equal(new URL(page.url()).searchParams.get("addressUuid"),first.uuid);
    assert.deepEqual(await currentSketch(),saved);
  }
  console.log("Checked proposal geometry across Property, Site explorer and Scenarios");
  await verifyPlanning({checkReport,page,origin,download,frame,read,contains,click,setValue,shot,api,design,waitForRoof,captureView});
  await verifyServices({page,open,frame,read,contains,click,shot,design,captureView});
  await verifySurfaces({checkReport,page,open,frame,read,contains,click,shot,api,get,captureView,setValue,download,drag,siteCanvas,close});
  await verifyObservations({page,open,frame,read,contains,click,shot,api,design,setValue,drag,close});
  await verifyRainfall({page,origin,shot,read,contains,click,download,frame,setValue,api,checkReport,close,captureView,waitForRoof});
  assert.deepEqual(errors,[]);
  console.log("Verified site design, storage, search, editing, reload, recovery and API agreement");
} catch (error) {
  await page.screenshot({path:path.join(output,"design-failed.png"),fullPage:true}).catch(()=>{});
  console.error((await read().catch(()=>"")).slice(0,540),errors);
  throw error;
} finally {
  await browser.close();
}
