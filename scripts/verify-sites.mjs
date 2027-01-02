// Read-only browser acceptance checks for the installed Mooroolbark snapshot.
// Exercises the standard build as well as the optional private local study.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { verifyStreetSearch } from "./verify-street-search.mjs";
import { verifyWeatherHour } from "./verify-weather-hour.mjs";
import { verifyStationWind } from "./verify-station-wind.mjs";
import { verifyHydroMap } from "./verify-hydro-map.mjs";
import { verifyHydro } from "./verify-hydro.mjs";
import { verifyUrbanHeat } from "./verify-urban-heat.mjs";
import { verifyDrainageSites } from "./verify-drainage-sites.mjs";
import { verifyDrainage } from "./verify-drainage.mjs";
import { verifyUtilitySites } from "./verify-utility-sites.mjs";
import { verifySewerSites } from "./verify-sewer-sites.mjs";
import { verifyPhotoSites } from "./verify-photo-sites.mjs";
import { verifyRoofSun } from "./verify-roof-sun.mjs";
import { browserDownloads } from "./browser-downloads.mjs";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";
import { studyExpected } from "./study-expected.mjs";

const base=process.env.APP_URL||"http://127.0.0.1:3008";
const timeout=Number(process.env.ADDR_VERIFY_TIMEOUT_MS)||90000;
const output=process.env.SHOT_DIR||path.join(tmpdir(),"addr-sites");
mkdirSync(output,{recursive:true,mode:0o700});
const browser=await puppeteer.launch({
  executablePath:process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless:true,timeout,protocolTimeout:Math.max(timeout,180000),
  args:graphicsArgs(),
});
const downloads=mkdtempSync(path.join(tmpdir(),"addr-sites-download-"));
const tab=await browser.newPage();
tab.setDefaultTimeout(timeout);
const receive=await browserDownloads(browser,downloads,timeout);
const errors=[];
tab.on("pageerror",error=>errors.push(error.message));
tab.on("console",m=>{
  if (m.type()==="error" && /duplicate|same key|Hydration|React error/.test(m.text())) errors.push(m.text());
});
const get=async endpoint=>{
  const response=await fetch(base+"/api/v1"+endpoint);
  assert.equal(response.status,200,endpoint);
  return response.json();
};
const go=route=>tab.goto(base+route,{waitUntil:"domcontentloaded"});
const wait=selector=>tab.waitForSelector(selector,{visible:true});
const read=selector=>tab.$eval(selector,el=>el.innerText);
const frame=()=>tab.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const click=async selector=>{await wait(selector);await tab.click(selector);await frame();};
const params=()=>new URL(tab.url()).searchParams;
const shown=(selector,text)=>tab.waitForFunction((s,t)=>document.querySelector(s)?.innerText.includes(t),{},selector,text);
const byName=async (selector,title,part=false)=>{
  const el=await tab.waitForFunction((s,t,part)=>Array.from(document.querySelectorAll(s)).find(node=>node.getClientRects().length &&
    (part ? node.innerText.includes(t) : node.innerText.trim()===t)),{},selector,title,part);
  await el.asElement().evaluate(e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  await el.asElement().click();
  await el.dispose();
  await frame();
};
const action=(name,part=false)=>byName("main button",name,part);
const shot=async (name,fullPage=false)=>{
  await frame();
  const spill=await tab.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
  assert(spill<=1,name+" overflows by "+spill);
  await tab.screenshot({path:path.join(output,"sites-"+name+".png"),fullPage});
  console.log("Verified",name);
};
const download=(caption,match)=>receive(match,()=>action(caption,true));
const site="[data-site]";
const plan="[data-shape=planning]";
const studyShape="[data-shape=study]";
const focus="/explore?view=sites&site=vicmap-addr-50998375&focus=site&clips=1";
const cam="32db808e-1bd3-454c-a020-8512ee05b6e5";
const kip="bffe34cd-c9da-4ec6-8ea1-1f095a925d82";
const search='input[role="combobox"]';
const tool=name=>click('button[aria-label="'+name+'"]');
const canvas="main canvas";
const zoom=async()=>tab.$eval(canvas,c=>c.toDataURL().length);
async function checkControlSearch({planning,release}) {
  if (!planning) {
    await go("/explore?view=sites&planningCode=BPA&panel=results");
    await shown("aside [role=alert]","No verified planning index");
    assert(!(await read("aside")).includes("No matching sites"));
    await action("Reset to district");
    await shown("main h1 + p","9,917 sites");
    await action("Filters");
    await shown("aside","Mapped code search is unavailable");
    await shot("code-unavailable");
    return;
  }
  const route="/explore?view=sites&planningCode=SBO&panel=results";
  await go(route);
  await shown("aside","1–20 of 922");
  await action("Filters");
  const input='input[name="minControlPercent"]';
  await wait(input);
  await tab.type(input,"1");
  await shot("code-filters");
  await click('aside form button[type="submit"]');
  await shown("main h1 + p","824 sites");
  assert.equal(params().get("minControlPercent"),"1");
  assert.equal(await tab.$eval('select[aria-label="Map layer"]',n=>n.value),"control");
  await action("Results");
  await shown("aside","1–20 of 824");
  await shot("code-results");
  await tool("Next results");
  await shown("aside","21–40 of 824");
  await byName("aside button","SBO · ",true);
  await shown(site,"Inspect SBO");
  await shown("main","SBO mapped area");
  await shot("code-detail");
  const clipped=await zoom();
  await action("Whole sites");
  await shown("main","Colour shows whole-site coverage");
  await frame();
  assert.notEqual(await zoom(),clipped);
  await action("Clipped areas");
  await shown("main","SBO mapped area");
  await byName(site+" a","Inspect SBO",true);
  await wait('button[aria-label="Show SBO on map"][aria-pressed=true]');
  await shown("main","Find sites with SBO");
  await tab.reload({waitUntil:"domcontentloaded"});
  await wait('button[aria-label="Show SBO on map"][aria-pressed=true]');
  await byName("main a","Find sites with SBO");
  await shown("aside","1–20 of 922");
  await go(route+"&minControlPercent=1&theme=control");
  await shown("aside","1–20 of 824");
  await action("Export");
  await shown("aside","Use this selection in code");
  const csv=await download("Site measurements",/-csv-824\.csv$/);
  assert.equal(csv.trim().split(/\r?\n/).length,825);
  assert(csv.includes('"matched_site_pct"') && csv.includes('"matched_repaired_ids"') && csv.includes(planning.version));
  assert(planning.credit && csv.includes(planning.credit));
  assert.equal(csv.includes("1% AEP, existing condition"),!!release.study);
  const exported=JSON.parse(await download("Site outlines",/-geojson-824\.geojson$/));
  assert.equal(exported.planning.version,planning.version);
  assert.equal(new Set(exported.features.map(f=>f.properties.site_key)).size,824);
  assert(exported.features.some(f=>f.properties.matched_repaired_ids));
  assert(exported.features.some(f=>!f.properties.matched_repaired_ids));
  assert(exported.features.every(({properties:p})=>p.matched_site_pct>=1 && p.matched_code==="SBO" &&
    p.matched_source && p.matched_retrieved && p.matched_release===planning.version && p.matched_credit===planning.credit));
  const layers=JSON.parse(await download("Site evidence layers",/-layers-824\.geojson$/));
  const mapped=layers.features.filter(f=>f.properties.kind==="control");
  assert.equal(mapped.length,824);
  assert.deepEqual(mapped.map(f=>f.properties.site_key),exported.features.map(f=>f.properties.site_key));
  assert.equal(layers.features.some(f=>f.properties.kind==="study"),!!release.study);
  for (const data of [exported,layers]) {
    assert.equal(data.release.study,release.study);
    if (!release.study) {
      assert(!data.release.studyUrl);
      assert(data.features.every(({properties:p})=>p.study_m2==null && p.study_building_m2==null &&
        !p.study_ids && !p.study_names && !p.study_features && !p.study_sha256 && !p.study_url));
    }
  }
  await tool("Remove SBO");
  await shown("main h1 + p","9,917 sites");
  assert(!params().has("minControlPercent"));
  await go("/explore?view=sites&planningCode=TRZ3&minControlPercent=1&panel=results");
  await shown("aside","No matching sites");
  await shot("code-empty");
  await go("/explore?view=sites&planningCode=UNKNOWN&panel=results");
  await wait("aside [role=alert]");
  await action("Reset to district");
  await shown("main h1 + p","9,917 sites");
  for (const width of [390,320]) {
    await tab.setViewport({width,height:800,isMobile:true,hasTouch:true});
    await go(route+"&minControlPercent=1");
    await shown("aside","1–20 of 824");
    await shot("code-"+width,true);
    await action("Filters");
    await wait(input);
    await tab.select("select[name=planningCode]","VHR");
    await shot("code-filter-"+width,true);
    await click('aside form button[type=submit]');
    await shown("aside","1–20 of 31");
  }
  assert.deepEqual(errors,[]);
}

try {
  const reference=await get("/properties/28345/assessment");
  const study=!!reference.release.study;
  // Study readings are private, so their expected values come from a local file.
  const reviewed=study ? studyExpected(reference.release.study) : null;
  const count=study ? reviewed.worked : 16;
  const filter="flood="+(study?"either":"planning")+"&strip=estimated&minGrade=10&canopyBelow=10";
  const expected=await get("/sites?"+filter+"&overview=ids&limit=50");
  assert.equal(expected.results.length,count);
  const keys=expected.results.map(s=>s.key);
  await tab.setViewport({width:1440,height:960});
  await go(focus);
  await wait(plan);
  await shown(site,"215.9 m²");
  await shown("main","9,917 sites");
  await shown("main","10,352 addresses");
  if (study) {
    await wait(studyShape);
    for (const area of reviewed.site) await shown(site,area);
    await byName(site+" label","1% AEP study");
    assert.equal(await tab.$(studyShape),null);
    assert(await tab.$(plan));
    await byName(site+" label","1% AEP study");
  } else {
    assert.equal(await tab.$(studyShape),null);
    await shown(site,"Study overlap is unknown");
    assert.equal(await tab.$('select[aria-label="Map layer"] option[value=study]'),null);
  }
  await tab.waitForFunction(()=>!document.querySelector("main canvas")?.parentElement?.innerText.includes("Drawing clipped"));
  await byName(site+" label","Roof");
  await wait('[data-map-detail=flood] [data-shape=roof]');
  assert(await tab.$(site+' [data-shape=roof]'));
  await byName(site+" label","Roof");
  assert.equal(await tab.$('[data-map-detail=flood] [data-shape=roof]'),null);
  await shot("focus");
  const before=await zoom();
  await tool("Zoom in");
  await frame();
  assert.notEqual(await zoom(),before);
  await tool("Zoom to selected site");
  await action("Terrain");
  await shown(site,"873 sample centres");
  await shown(site,"surrounding terrain is incomplete");
  const ground=JSON.parse(await download("Ground GeoJSON",/^addr-ground-.*\.geojson$/));
  assert.equal(ground.features.length,873);
  assert(ground.features.every(f=>f.properties.buffered===false && f.properties.address_uuid===kip));
  assert.equal(params().get("theme"),"grade");
  await wait('[data-map-detail=terrain] [data-shape=grid]');
  const view=await (await wait(canvas)).boundingBox();
  await tab.mouse.click(view.x+view.width/2,view.y+view.height/2);
  await shown("[data-map-reading]","m AHD");
  const picked=Number((await read("[data-map-reading]")).split(" ")[0]);
  assert(ground.features.some(f=>f.properties.elevation_m_ahd===picked));
  await byName(site+" label","Ground grid");
  assert.equal(await tab.$('[data-map-detail=terrain] [data-shape=grid]'),null);
  await byName(site+" label","Ground grid");
  await shot("lot-only");
  await tab.select('select[aria-label="Example property"]',"50999467");
  await shown(site,"1,342 sample centres");
  await action("Trees & street");
  await shown(site,"35.2 m");
  await shown(site,"median is 4.25 m");
  await shown(site,"36 district sites this wide or wider");
  const wide=await tab.$eval(site+' a[href*="minStripWidth="]',a=>new URL(a.href).searchParams.get("minStripWidth"));
  assert.equal(wide,"26.5");
  await wait("[data-shape=trail], [data-shape=strip]");
  assert.equal(params().get("theme"),"strip");
  const trees='[data-map-detail=street] [data-shape=trees]';
  await wait(trees);
  assert.equal((await tab.$$(trees)).length,14);
  assert.equal((await tab.$$(site+" [data-shape=trees]")).length,14);
  await byName(site+" label","Crowns");
  assert.equal(await tab.$(trees),null);
  await byName(site+" label","Crowns");
  await wait(trees);
  await shot("street");
  await action("Roof");
  await shown(site,"3,215 L");
  await wait('select[aria-label="Roof facet"]');
  const rain=site+" input[type=range]";
  await tab.focus(rain);
  await tab.keyboard.press("Home");
  await shown(site,"0 L");
  await tab.keyboard.press("ArrowRight");
  await shown(site,"322 L");
  await tab.select('select[aria-label="Roof facet"]',"1");
  const facets=await download("Facets CSV",/^addr-roof-.*\.csv$/);
  assert.equal(facets.trim().split(/\r?\n/).length,12);
  assert.equal(params().get("theme"),"footprint");
  const roofGroup="main [data-facet]";
  await wait(roofGroup+'[data-facet="1"]');
  await shot("roof");
  const facetPoint=await tab.$eval(roofGroup,group=>{
    const path=group.querySelector("path");
    const {x,y,width,height}=path.getBBox();
    const box=group.ownerSVGElement.getBoundingClientRect();
    for (let j=y+3;j<y+height;j+=3) {
      for (let i=x+3;i<x+width;i+=3) {
        if (path.isPointInFill({x:i,y:j})) return [box.left+i,box.top+j];
      }
    }
    throw Error("The first facet has no visible area");
  });
  await tab.mouse.click(...facetPoint);
  await wait(roofGroup+'[data-facet="0"]');
  assert.equal(await tab.$eval('select[aria-label="Roof facet"]',el=>el.value),"0");
  await byName(site+" label","Show roof facets on the map");
  assert.equal(await tab.$(roofGroup),null);
  await byName(site+" label","Show roof facets on the map");
  await wait(roofGroup);
  await action("Filters");
  await wait("form select[name=flood]");
  await click("aside form button[type=button]");
  await shown("main h1 + p",count+" sites");
  await wait(site);
  assert.equal(params().get("minGrade"),"10");
  await action("Results");
  await wait('button[aria-label="Next results"]');
  if (count>20) {
    await tool("Next results");
    await shown("aside",`21–${Math.min(40,count)} of ${count}`);
    await tool("Previous results");
    await shown("aside","1–20 of "+count);
  }
  await shot("matches");
  await action("Export");
  await shown("aside","Use this selection in code");
  const csv=await download("Site measurements",/-csv-\d+\.csv$/);
  assert.deepEqual(csv.trim().split(/\r?\n/).slice(1).map(row=>row.split(",")[0].replaceAll('"',"")),keys);
  const geo=JSON.parse(await download("Site outlines",/-geojson-\d+\.geojson$/));
  assert.deepEqual(geo.features.map(f=>f.properties.site_key),keys);
  assert.equal(geo.release.version,expected.release.version);
  const all=JSON.parse(await download("Site evidence layers",/-layers-\d+\.geojson$/));
  assert.deepEqual(all.features.filter(f=>f.properties.kind==="lot").map(f=>f.properties.site_key),keys);
  assert(all.features.some(f=>f.properties.kind==="strip"));
  await click("aside details summary");
  const snippet=JSON.parse(await read("aside pre"));
  assert.equal(snippet.name,"query_sites");
  assert.equal(snippet.arguments.min_grade,10);
  assert.equal(snippet.arguments.snapshot,expected.release.version);
  await tab.reload({waitUntil:"domcontentloaded"});
  await shown("main h1 + p",count+" sites");
  await shown("aside","Site measurements");
  await shot("exports");
  await tab.focus(search);
  await tab.keyboard.sendCharacter("27 Cambridge Road");
  await shown('form[role="search"] [role="option"]',"27");
  await click('form[role="search"] [role="option"]');
  await shown(site,"27 Cambridge Road");
  assert.equal(params().get("site"),cam);
  assert(!params().has("panel"));
  await action("Clear all");
  await shown("main h1 + p","9,917 sites");
  await wait(site);

  // Clip a box in screen space, then compare the exact encoded request.
  await tool("Fit district");
  await tool("Draw a box");
  const bounds=await (await wait(canvas)).boundingBox();
  const point=(x,y)=>[bounds.x+x*bounds.width,bounds.y+y*bounds.height];
  await tab.mouse.move(...point(.34,.32));
  await tab.mouse.down();
  await tab.mouse.move(...point(.63,.53),{steps:5});
  await tab.mouse.up();
  await tab.waitForFunction(()=>new URL(location.href).searchParams.has("bbox"));
  const region=await get("/sites?bbox="+encodeURIComponent(params().get("bbox"))+"&limit=1");
  assert(region.totals.sites>0 && region.totals.within.lotM2<region.totals.lotM2);
  await shown("main h1 + p",region.totals.sites.toLocaleString("en-AU")+" sites");
  await action("Area totals");
  const group='[aria-label="Measurement area"]';
  await wait(group);
  const area=async()=>tab.$eval("aside table tbody td:last-child",e=>e.innerText);
  const expectedValue=m=>m>=100000 ? (m/10000).toLocaleString("en-AU",{maximumFractionDigits:2})+" ha" :
    m.toLocaleString("en-AU",{maximumFractionDigits:1})+" m²";
  assert.equal(await area(),expectedValue(region.totals.within.lotM2));
  await byName(group+" button","Whole sites");
  assert.equal(await area(),expectedValue(region.totals.lotM2));
  await shot("area");
  await tool("Close panel");
  await tool("Clear area");
  await wait(site);
  await tool("Draw a polygon");
  for (const pos of [[.32,.32],[.64,.66],[.64,.32],[.32,.66]]) await tab.mouse.click(...point(...pos));
  await tool("Finish polygon");
  await shown("main","Edges cross");
  await tool("Undo vertex");
  await tool("Finish polygon");
  await tab.waitForFunction(()=>new URL(location.href).searchParams.has("polygon"));
  assert(!params().has("bbox"));
  const polygon=await get("/sites?limit=1&polygon="+encodeURIComponent(params().get("polygon")));
  await shown("main h1 + p",polygon.totals.sites.toLocaleString("en-AU")+" sites");
  await shot("polygon");
  await go("/explore?view=sites&bbox=140,-37,140.1,-36.9");
  await shown("aside","No matching sites");
  await shot("empty");
  await action("Clear selection");
  await wait(site);
  await go("/explore?view=sites&bbox=150,0,1,0");
  await wait("aside [role=alert]");
  await shot("invalid");
  await action("Reset to district");
  await wait(site);

  await go("/explore?view=sites&theme=strip&panel=results&minStripWidth="+wide);
  await shown("main h1 + p","36 sites");
  await shown("aside","wide");
  await shot("wide");
  await tool("Close panel");
  await click('button[aria-label="Remove Strip ≥ 26.5 m"]');
  await shown("main h1 + p","9,917 sites");
  await tab.select('select[aria-label="Map layer"]',"coverage");
  const coverageLegend='[aria-label="District terrain counts"]';
  await shown(coverageLegend,"8,754");
  await byName(coverageLegend+" button","Lot only",true);
  await shown("main h1 + p","469 sites");
  await shown(site,"sample centres");
  await shown(site,"surrounding terrain is incomplete");
  assert.equal(params().get("ground"),"lotOnly");
  await shot("coverage");
  await action("Area totals");
  await shown("aside","469 sites have a lot grid");
  await shown("aside","0 also have surrounding terrain");

  const property="/explore?address=28345&addressUuid="+kip;
  await go(property);
  await shown('[data-property-evidence=flood]',"215.9 m²");
  await tab.$eval('[data-property-evidence=flood]',e=>e.scrollIntoView({block:"center"}));
  await shot("property");
  await go(property+"&view=scenarios&scenario=flood");
  await wait("[data-control]");
  await wait("[data-supported-building]");
  assert.equal(await tab.$("[data-result]"),null);
  await shown("main","Scenario unavailable");
  if (study) {
    await wait("[data-extent]");
    await byName("main label","1% AEP study");
    assert.equal(await tab.$("[data-extent]"),null);
    assert(await tab.$("[data-control]"));
    await tab.reload({waitUntil:"domcontentloaded"});
    await wait("[data-supported-building]");
    assert.equal(await tab.$("[data-extent]"),null);
    await byName("main label","1% AEP study");
    await wait("[data-extent]");
  }
  await shot("maps-without-scenario");

  const heat="/explore?address=30288&view=scenarios&scenario=heat&daylight=addedShade";
  await go(heat);
  await shown("[data-hours=addedShade]","4.32 h");
  await shown("[aria-label='Scenario controls']","564 m² of 732 m²");
  const sun=JSON.parse(await download("Download hours",/^addr-addedShade-.*\.geojson$/));
  assert.equal(sun.features.length,732);
  assert.equal(sun.features.filter(f=>f.properties.hours>=3).length,564);
  assert(sun.features.every(f=>f.properties.crowns==="paired"));
  await shot("summer");
  await action("15 Jul · Winter");
  await shown("[aria-label='Scenario controls']","513 m²");
  await action("Sun hours");
  await wait("[data-hours=directSun]");
  await byName("label","Include tree crowns");
  await tab.reload({waitUntil:"domcontentloaded"});
  await wait("[data-hours=directSun]");
  assert.equal(params().get("season"),"winter");
  assert.equal(params().get("trees"),"false");
  await click("[data-series=heat] summary");
  await click('[data-setting="8"]');
  assert.equal(params().get("hour"),"8");
  assert.equal(params().has("daylight"),false);
  // Keep a real click on the model comparison while the station panel fills.
  // Closed details may still report a bounding box for an option in Chromium.
  const observations=Promise.withResolvers();
  const holdStation=async request=>{
    if(request.url().includes("/station-wind?"))await observations.promise;
    await request.continue().catch(()=>{});
  };
  await tab.setRequestInterception(true);
  tab.on("request",holdStation);
  try {
    await go("/explore?address=28756&view=scenarios&scenario=wind&bearing=45");
    await shown("#station-wind","Reading station observations");
    const summary="[data-series=wind] summary";
    await wait(summary);
    await tab.$eval(summary,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
    await frame();
    const point=await tab.$eval(summary,e=>{
      const {x,y,width,height}=e.getBoundingClientRect();
      return {x:x+width/2,y:y+height/2};
    });
    observations.resolve();
    await wait('#station-wind[aria-busy="false"]');
    await frame();
    assert(await tab.$eval(summary,(e,{x,y})=>e.contains(document.elementFromPoint(x,y)),point),
      "Station readings moved Compare wind directions");
    await tab.mouse.click(point.x,point.y);
    await wait('[data-series=wind][open] [data-setting="45"]');
  } finally {
    observations.resolve();
    tab.off("request",holdStation);
    await tab.setRequestInterception(false);
  }
  const northeast=await tab.$eval('[data-setting="45"]',el=>el.title);
  assert.match(northeast,/35.81% with trees, 77.51% without trees/);
  await tab.$eval("[data-series=wind]",e=>e.scrollIntoView({block:"center"}));
  await shot("directions");
  const pairs=await download("Comparison CSV",/^addr-wind-.*\.csv$/);
  assert.equal(pairs.trim().split(/\r?\n/).length,9);
  assert(pairs.includes(",45,35.81,77.51"));

  // Check the same property on the ordinary navigation map, including
  // the original in-browser MapLibre query and a real feature click.
  const enrichment = Promise.withResolvers();
  const delayMeasurements = async request=>{
    if (request.url().includes("/api/address/enrichment?")) await enrichment.promise;
    await request.continue().catch(()=>{});
  };
  await tab.setRequestInterception(true);
  tab.on("request",delayMeasurements);
  await go("/map?address=28345&addressUuid="+kip+"&lat=-37.78788&lon=145.32488&flood=1");
  const selected=()=>tab.$$eval(".property-flood input",els=>els.map(e=>e.checked));
  await wait(".property-flood input");
  assert.deepEqual(await selected(),study ? [true,true] : [true]);
  await wait(".property-terrain input");
  await wait('.analysis-state[data-coverage="loading"]');
  const target = await tab.$eval(".property-flood input",el=>{
    el.scrollIntoView({block:"center",behavior:"instant"});
    const box = el.getBoundingClientRect();
    return {x:box.left+box.width/2,y:box.top+box.height/2};
  });
  enrichment.resolve();
  await tab.waitForSelector('.analysis-state:not([data-coverage="loading"])');
  await frame();
  tab.off("request",delayMeasurements);
  await tab.setRequestInterception(false);
  assert.ok(await tab.evaluate(({x,y})=>document.elementFromPoint(x,y)===document.querySelector(".property-flood input"),target),
    "Loading the roof measurements moved the planning checkbox");
  await tab.mouse.click(target.x,target.y);
  await frame();
  assert.deepEqual(await selected(),study ? [false,true] : [false]);
  await tab.reload({waitUntil:"domcontentloaded"});
  await wait(".property-flood input");
  assert.deepEqual(await selected(),study ? [false,true] : [false]);
  await click(".property-flood input");
  await tab.waitForFunction(()=>window.__addrMap?.getLayer("selected-property-fill") && !window.__addrMap.isMoving());
  const hitPoint=await tab.waitForFunction(study=>{
    const map=window.__addrMap;
    const extent=map.getCanvas().getBoundingClientRect();
    const fill="selected-property-fill",line="selected-property-lines";
    const filtered=map.queryRenderedFeatures(undefined,{layers:[fill]}).filter(f=>f.properties.role==="flood_plan");
    if (!filtered.length) return false;
    const coordinates=filtered[0].geometry.coordinates.flat(Infinity);
    const points=[];
    for (let i=0;i<coordinates.length;i+=2) points.push(map.project([coordinates[i],coordinates[i+1]]));
    const xs=points.map(p=>p.x),ys=points.map(p=>p.y);
    const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
    for (let y=(y0+y1)/2;y<y1;y+=4) for (let x=x0+10;x<x1-5;x+=5) {
      const hits=map.queryRenderedFeatures([x,y],{layers:[fill,line]});
      if (hits.some(h=>h.layer.id===line)) continue;
      const roles=hits.map(h=>h.properties.role);
      if (roles.includes("flood_plan") && (!study || roles.includes("flood_extent"))) {
        return [extent.left+x,extent.top+y];
      }
    }
    return false;
  },{},study);
  await tab.mouse.click(...await hitPoint.jsonValue());
  await shown(".map-feature-info","m² on this lot");
  const popup=await read(".map-feature-info");
  assert.match(popup,/0\.00 m² on supported buildings/);
  if (study) assert.match(popup,/Melbourne Water/);
  await shot("map-overlay");

  await verifyStreetSearch({tab,get,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyRoofSun({tab,cam,get,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await checkControlSearch(expected);
  await verifySewerSites({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyUtilitySites({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyDrainageSites({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyDrainage({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyWeatherHour({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyStationWind({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyHydroMap({tab,base,get,go,wait,shown,click,read,shot,params,byName,frame});
  await verifyHydro({tab,base,get,go,wait,shown,action,click,read,download,receive,shot,params,byName,frame});
  await verifyUrbanHeat({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await verifyPhotoSites({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame});
  await tab.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
  await go(focus);
  await wait(plan);
  await shot("phone",true);
  await action("Filters");
  await wait("aside form");
  await shot("phone-filters");
  await tool("Close panel");
  await go(heat);
  await wait("[data-hours]");
  await shot("phone-hours",true);
  await tab.setViewport({width:345,height:745,isMobile:true,hasTouch:true});
  await go("/explore?view=sites&flood=planning&review=tiny");
  await wait(site);
  await shot("narrow",true);

  let fail=true;
  await tab.setRequestInterception(true);
  tab.on("request",req=>{
    const url=new URL(req.url());
    if (fail && url.pathname==="/api/v1/sites" && url.searchParams.get("overview")==="map") {
      return req.respond({status:503,contentType:"application/json",body:'{"message":"Test outage"}'});
    }
    return req.continue();
  });
  await go(focus);
  await wait("main [role=alert] button");
  await shot("outage");
  fail=false;
  await action("Try again");
  await wait(site);
  assert.deepEqual(errors,[]);
  console.log("Verified site search, selection, downloads, maps, property evidence, scenarios and failure recovery.");
} catch (error) {
  console.error(tab.url(),errors);
  console.error((await read("main").catch(()=>"")).slice(0,800));
  await tab.screenshot({path:path.join(output,"sites-last.png")}).catch(()=>{});
  throw error;
} finally {
  await browser.close();
  rmSync(downloads,{recursive:true,force:true});
}
