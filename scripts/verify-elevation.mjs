// Real, read-only, installed-register journey through terrain, Studio and Explorer.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { browserDownloads } from "./browser-downloads.mjs";
import { verifySurveyMarks } from "./verify-survey-marks.mjs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const output = process.env.SHOT_DIR || path.join(tmpdir(),"addr-elevation");
const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 120000;
mkdirSync(output,{recursive:true});
const browser=await puppeteer.launch({
  executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless:true,timeout,protocolTimeout:Math.max(timeout,180000),
  args:graphicsArgs("hardware"),
});
const page=await browser.newPage();
page.setDefaultTimeout(timeout);
const errors=[];
page.on("pageerror",e=>{ errors.push(e.message);console.log("error",e.message); });
page.on("console",m=>{ if (m.type()==="error") console.log("console",m.text().slice(0,250)); });
page.on("response",r=>{ if(r.status()>=400) console.log(r.status(),r.url().slice(0,160)); });
const wait=selector=>page.waitForSelector(selector,{visible:true});
const paint=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const click=async selector=>{await wait(selector);await page.click(selector);await paint();};
const textClick=async (selector,name)=>{
  const handle=await page.waitForFunction((s,t)=>Array.from(document.querySelectorAll(s)).find(el=>el.innerText.trim()===t),{},selector,name);
  await handle.asElement().click();
  await handle.dispose();
  await paint();
};
const shot=async name=>{
  await page.mouse.move(2,125);
  await paint();
  await page.screenshot({path:path.join(output,name+".png")});
  console.log(name);
};
const cambridge="/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1";
const sheldon="/map?address=50998190&addressUuid=vicmap-addr-50998190&elevation=1";
const sheldonPin={lng:145.325405757044,lat:-37.7899393918796};
const explore="/explore?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&layer=elevation";
const open=async link=>page.goto(new URL(link,base).href,{waitUntil:"domcontentloaded"});
async function ready(id=29790) {
  await page.waitForFunction(id=>{
    const m=window.__addrMap,s=m?.getLayer("real-roof-3d")?.implementation,dem=m?.getTerrain()?.source;
    return dem?.startsWith("vicmap-ground-") && m.isSourceLoaded(dem) && !m.isMoving() &&
      s?.selected?.address.id===id && !s.computing && s.output===s.installed && !!s.installedGround &&
      s.output.counts.tree && m.queryTerrainElevation(m.getCenter())>60 && document.querySelector(".map-stage").dataset.terrain==="ready";
  },{},id);
  await wait(".ground-marker");
  await paint();
}
async function surface() {
  const result=await page.evaluate(()=>{
    const m=window.__addrMap,s=m.getLayer("real-roof-3d").implementation;
    const {lon,lat}=s.output.origin;
    const world=40075016.686*Math.cos(lat*Math.PI/180);
    const north=Math.asinh(Math.tan(lat*Math.PI/180));
    const ground=(x,y)=>m.queryTerrainElevation([lon+360*x/world,Math.atan(Math.sinh(north+2*Math.PI*y/world))*180/Math.PI]);
    const layers=s.output.batches;
    const treeBases=[];
    for(const layer of layers.filter(b=>b.role==="trunk")) {
      let start=0;
      for(const {end,info} of layer.hits) {
        const pos=layer.positions.slice(start*9,end*9);
        start=end;
        const xs=pos.filter((_,i)=>i%3===0),ys=pos.filter((_,i)=>i%3===1);
        const x=(Math.min(...xs)+Math.max(...xs))/2, y=(Math.min(...ys)+Math.max(...ys))/2;
        if (Math.hypot(x,y)>23) continue;
        treeBases.push(Math.abs(ground(x,y)-info.ground));
      }
    }
    const chosen=layers.find(b=>b.role==="selection");
    const roof=chosen?.positions.filter((_,i)=>i%3===2);
    const datum=chosen?.hits[0].info.ground;
    const estimate=chosen?.hits[0].info.height;
    return { datum,peak:roof && Math.max(...roof)-datum,estimate,trees:treeBases.length,worstTree:Math.max(...treeBases),
      samples:Array.from(document.querySelectorAll(".ground-marker")).map(el=>el.textContent),
      street:m.queryTerrainElevation([145.312455337,-37.790480156]),
      back:m.queryTerrainElevation([145.312691579,-37.790177639]),
      mapped:m.getTerrain()?.exaggeration, count:layers.length };
  });
  console.log("Ground",JSON.stringify(result));
  assert.equal(result.mapped,1);
  assert(Math.abs(result.peak-result.estimate)<.01,"preserve relative roof height");
  assert(result.trees>=1 && result.worstTree<.55,"local trees meet the terrain");
  assert(Math.abs(result.street-104.04)<.4 && Math.abs(result.back-100.19)<.4);
  return result;
}

const downloads=mkdtempSync(path.join(tmpdir(),"addr-profile-"));
async function exportedProfile() {
  const receive=await browserDownloads(browser,downloads,timeout);
  const csv=await receive("addr-29790-profile.csv",()=>textClick(".ex-insights button","Profile CSV"));
  const count=await page.$eval('input[aria-label="Distance along ground profile"]',e=>Number(e.max)+1);
  assert(csv.endsWith("\r\n") && csv.split("\r\n").length===count+2);
  const table=csv.trim().split("\r\n");
  assert.match(table[0],/Ground m AHD/);
  assert(table.length>12);
  assert.match(table[1],/,0,145\.31.*?,104\.04,/);
  assert.match(table.at(-1),/,39\.57,145\.31.*?,100\.19,/);
  const collection=JSON.parse(await receive("addr-29790.geojson",()=>textClick(".ex-downloads button","GeoJSON")));
  assert.equal(collection.type,"FeatureCollection");
  const profiles=collection.features.filter(f=>f.properties.kind==="profile");
  const contours=collection.features.filter(f=>f.properties.kind==="contour");
  assert.equal(profiles.length,2);
  assert(contours.length>=3);
  const heights=profiles.find(f=>f.properties.key==="profile-0").properties.groundMetresAhd;
  assert.equal(heights.length,count);
  heights.forEach((z,i)=>assert(table[i+1].includes(","+z+",")));
  assert(collection.features.every(f=>f.properties.addressUuid==="32db808e-1bd3-454c-a020-8512ee05b6e5"));
  console.log(count,"ground samples in CSV and GeoJSON,",contours.length,"contours");
}
async function planView() {
  await click('button[aria-label="Switch to 2D"]');
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    return !m.getTerrain() && !m.isMoving() && m.getPitch()===0 &&
      m.getLayer("selected-property-fill") && m.isSourceLoaded("selected-property-evidence");
  });
}
async function inspectReading(lon,lat,label,expected,name,{keepOpen=false}={}) {
  const target=await page.evaluate(([lon,lat])=>{
    const map=window.__addrMap, r=map.getCanvas().getBoundingClientRect();
    const p=map.project([lon,lat]);
    return [r.left+p.x,r.top+p.y];
  },[lon,lat]);
  if (page.viewport().hasTouch) await page.touchscreen.tap(...target);
  else await page.mouse.click(...target);
  await wait(".map-ground-reading");
  const reading=await page.$eval(".map-ground-reading",el=>el.textContent);
  assert(reading.startsWith(label),reading);
  assert(Math.abs(Number(reading.match(/([\d.]+) m AHD/)?.[1])-expected)<.25,reading);
  assert(await page.evaluate(()=>{
    const popup=document.querySelector(".map-inspection .maplibregl-popup-content");
    const bounds=popup.getBoundingClientRect();
    const map=window.__addrMap.getCanvas().getBoundingClientRect();
    return bounds.left>=map.left-1 && bounds.right<=map.right+1 && bounds.top>=map.top-1 && bounds.bottom<=map.bottom+1 &&
      Array.from(popup.querySelectorAll("button,a,.map-ground-reading")).every(el=>{
        const b=el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(b.left+b.width/2,b.top+b.height/2));
      });
  }),"Map buttons, pins and labels must not cover the reading or its actions");
  assert.equal(new URL(page.url()).searchParams.get("address"),"29790");
  await shot(name);
  if (!keepOpen) await click(".maplibregl-popup-close-button");
}

async function navigateTerrain() {
  const centre=await page.evaluate(()=>{
    const m=window.__addrMap, c=m.getCenter().toArray();
    m.jumpTo({zoom:15,pitch:38});
    return c;
  });
  await page.waitForFunction(()=>!window.__addrMap.getTerrain() &&
    document.querySelector(".map-stage").dataset.terrain==="zoom");
  await page.evaluate(()=>{ window.__addrMap.jumpTo({zoom:19.1,pitch:49}); });
  await ready();
  const west=await page.evaluate(([x,y])=>{
    const m=window.__addrMap;
    const west=m.getLayer("real-roof-3d").implementation.installedGround.x;
    m.jumpTo({center:[x+.0019,y]});
    return west;
  },centre);
  const waitForWindow=back=>page.waitForFunction((west,back)=>{
    const m=window.__addrMap,s=m.getLayer("real-roof-3d")?.implementation;
    const dem=m.getTerrain()?.source;
    return dem && m.isSourceLoaded(dem) && !m.isMoving() && !s?.computing && s?.installedGround &&
      (s.installedGround.x===west)===back && m.queryTerrainElevation(m.getCenter())>55;
  },{},west,back);
  await waitForWindow(false);
  await page.evaluate(c=>{ window.__addrMap.jumpTo({center:c,pitch:47}); },centre);
  await waitForWindow(true);
  await ready();
  await surface();

  // A pan outside the current ground grid keeps the chosen address.
  // On the old map this reset the middle of Sheldon Avenue to 0 m.
  for(const [lon,lat,height,back] of [[sheldonPin.lng,sheldonPin.lat,106.79,false],[...centre,103.57,true]]) {
    await page.evaluate(center=>{window.__addrMap.easeTo({center,duration:420});},[lon,lat]);
    await page.waitForFunction(([lon,lat,height,back],west)=>{
      const map=window.__addrMap,layer=map.getLayer("real-roof-3d")?.implementation;
      const centre=map.getCenter(),ground=map.queryTerrainElevation(centre);
      return !map.isMoving() && centre.distanceTo({lng:lon,lat})<.25 && Math.abs(ground-height)<.4 &&
        Math.abs(map.getCenterElevation()-ground)<.02 && layer?.selected?.address.id===29790 &&
        layer.installedGround && (layer.installedGround.x===west)===back && !layer.computing && layer.installed?.counts.tree &&
        document.querySelector(".map-stage").dataset.terrain==="ready";
    },{},[lon,lat,height,back],west);
  }
  await ready();
  await surface();
  const strip='input[name="nature_strip"]';
  await click(strip);
  await page.waitForFunction(()=>location.search.includes("street=1"));
  assert.equal(new URL(page.url()).searchParams.get("elevation"),"1");
  await page.reload({waitUntil:"domcontentloaded"});
  await ready();
  assert(await page.$eval(strip,i=>i.checked));
  await shot("elevation-street");
  console.log("Elevation and nature strip survived pan, zoom and reload.");
}

// Make the ordering deterministic even with assets cached from a previous visit.
async function whilePending(urlPattern,inspect) {
  const client=await page.createCDPSession();
  let held=0;
  client.on("Fetch.requestPaused",()=>{held++;});
  await client.send("Network.enable");
  await client.send("Network.setCacheDisabled",{cacheDisabled:true});
  await client.send("Fetch.enable",{patterns:[{urlPattern}]});
  try {
    await inspect();
    assert(held>0,"No "+urlPattern+" requests were paused");
  } finally {
    await client.send("Fetch.disable");
    await client.detach();
  }
}

// Force the map to mount before resolving the UUID. Otherwise a fast local
// lookup can bypass the initial flight from Cambridge Road to Sheldon Avenue.
async function delayedAddress() {
  const pin=sheldonPin;
  const windows=[];
  const collect=request=>{
    const url=new URL(request.url());
    if(url.pathname==="/api/map/elevation" && url.searchParams.has("width"))
      windows.push([Number(url.searchParams.get("lon")),Number(url.searchParams.get("lat"))]);
  };
  page.on("request",collect);
  try {
    await whilePending("*/api/address?*",async()=>{
      await open(sheldon);
      await page.waitForFunction(()=>!!window.__addrMap?.getLayer("selected-property-fill"));
      assert(await page.evaluate(pin=>window.__addrMap.getCenter().distanceTo(pin)>900,pin));
    });
    await ready(50998190);
    const [distance,ground,eye]=await page.evaluate(pin=>{
      const map=window.__addrMap,c=map.getCenter();
      return [c.distanceTo(pin),map.queryTerrainElevation(c),map.getCenterElevation()];
    },pin);
    assert(distance<.2 && Math.abs(ground-106.79)<.4 && Math.abs(eye-ground)<.01);
    assert(windows.length && windows.every(([x,y])=>Math.abs(x-pin.lng)<.00001 && Math.abs(y-pin.lat)<.00001),
      "Unexpected ground request during address flight "+JSON.stringify(windows));
    console.log("Late address lookup loaded terrain at the destination",windows);
  } finally {
    page.off("request",collect);
  }
}

// Hold each input separately. A slow base map must not hide the models.
// A missing DEM must never lift them off the still-level ground.
async function slowTiles(terrain) {
  const urlPattern=terrain ? "*/api/map/elevation?tile=*" : "*/tiles/*.pbf*";
  await whilePending(urlPattern,async()=>{
    await open(cambridge);
    if(terrain){
      await page.waitForFunction(()=>{
        const m=window.__addrMap,s=m?.getLayer("real-roof-3d")?.implementation;
        return m?.getTerrain() && s?.selected?.address.id===29790 && !s.computing && s.installed?.counts.tree;
      });
      await paint();
      assert(await page.evaluate(()=>{
        const m=window.__addrMap,s=m.getLayer("real-roof-3d").implementation;
        return !m.isSourceLoaded(m.getTerrain().source) && !s.installedGround &&
          document.querySelector(".map-stage").dataset.terrain==="loading";
      }));
    }else{
      await ready();
      assert(await page.evaluate(()=>!window.__addrMap.isSourceLoaded("local-vector")));
      await surface();
    }
    await shot(terrain ? "elevation-before-dem" : "elevation-before-streets");
  });
  await ready();
  await page.waitForFunction(()=>window.__addrMap.isSourceLoaded("local-vector"));
  await surface();
}

async function simulateOutage() {
  const client=await page.createCDPSession();
  await client.send("Network.enable");
  await client.send("Network.setCacheDisabled",{cacheDisabled:true});
  const block=urls=>client.send("Network.setBlockedURLs",{urls});
  // Keep the lot response available. A 3D request can fail even when the profile is complete.
  for (const tiles of [false,true]) {
    await block([tiles ? "*/api/map/elevation?tile=*" : "*/api/map/elevation?*"]);
    await open(cambridge);
    await wait('[aria-label="Elevation profile"]');
    await page.waitForFunction(()=>{
      const m=window.__addrMap,s=m?.getLayer("real-roof-3d")?.implementation;
      return document.querySelector(".map-stage")?.dataset.terrain==="unavailable" &&
        m?.getLayer("selected-property-fill") && !m.getTerrain() && s?.selected?.address.id===29790 &&
        !s.computing && !s.installedGround && s.output?.batches.some(b=>b.role==="selection");
    });
    await shot(tiles ? "elevation-tile-error" : "elevation-grid-error");
    if (!tiles) {
      await click(".map-studio");
      await wait('.studio-view[data-ground="level"][aria-busy="false"]');
      await wait('.studio-status button');
      assert.match(await page.$eval(".studio-status",n=>n.innerText),/Incomplete terrain/);
      assert(!await page.$('.studio-camera [aria-label="Slope view"]'));
      await shot("elevation-studio-error");
      await block([]);
      await click(".studio-status button");
      await wait('.studio-view[data-ground="mapped"][aria-busy="false"]');
      await click(".studio-close");
    } else await block([]);
    await click(".terrain-status button");
    await ready();
    await surface();
  }
  await client.detach();
  console.log("Grid and tile outages recovered on the selected address.");
}

try {
  await page.setViewport({width:1440,height:900});
  await open("/?q=27+Cambridge+Rd");
  const option='form[role="search"] [role="option"]';
  await wait(option);
  assert.match(await page.$eval(option,e=>e.innerText),/9\.7% slope/);
  await shot("elevation-lookup");
  await click(option);
  await wait(".property-terrain input");
  await click(".property-terrain input");
  await wait('[aria-label="Elevation profile"]');
  await shot("elevation-first");
  await ready();
  await shot("elevation-map");
  const first=await surface();
  // Reproduce a DEM load racing the initial flight. With the camera aimed
  // at zero the entire lot can project outside a short viewport.
  const stale=await page.evaluate(()=>{
    const m=window.__addrMap, centre=m.getCenter().toArray();
    m.setCenterElevation(0);
    return {centre, elevation:m.getCenterElevation()};
  });
  assert.equal(stale.elevation,0);
  await page.waitForFunction(()=>{
    const m=window.__addrMap, ground=m.queryTerrainElevation(m.getCenter());
    return !m.isMoving() && ground>60 && Math.abs(m.getCenterElevation()-ground)<.01;
  });
  assert.deepEqual(await page.evaluate(()=>window.__addrMap.getCenter().toArray()),stale.centre);
  console.log("Ground-clamped camera recovered the loaded terrain without moving the pin.");
  // Geographic targets for the initial Cambridge view. The tree overlaps the numbered pin.
  await inspectReading(145.3125924,-37.7902987,"Ground below",102.4,"elevation-roof-point");
  await inspectReading(145.3125822,-37.7904720,"Ground at trunk",104.1,"elevation-tree-point");
  await page.evaluate(()=>window.__addrMap.jumpTo({pitch:59,bearing:95}) && undefined);
  await ready();
  await shot("elevation-side");
  await surface();
  await click('[title="Toggle Satellite Imagery"]');
  await ready();
  await shot("elevation-photo");
  await surface();
  await planView();
  await shot("elevation-plan");
  await inspectReading(145.3126489,-37.7901652,"Ground here",100.2,"elevation-lot-point");
  await click('button[aria-label="Switch to 3D"]');
  await ready();
  await click(".map-studio");
  await wait('.studio-view[data-ground="mapped"][aria-busy="false"]');
  await shot("elevation-studio");
  await textClick(".studio-modes button","Clay");
  await click('.studio-camera [aria-label="Rotate right"]');
  await shot("elevation-clay");
  await click('.studio-camera [aria-label="Slope view"]');
  await shot("elevation-slope-view");
  const dimensions=await page.$eval(".studio-inspector dl",node=>node.textContent);
  await textClick("dialog.studio label","Ground contours");
  await textClick("dialog.studio label","Ground contours");
  await textClick("dialog.studio label","Mapped terrain");
  await wait('.studio-view[data-ground="level"]');
  await shot("elevation-level");
  assert.equal(await page.$eval(".studio-inspector dl",node=>node.textContent),dimensions);
  assert(!await page.$('.studio-camera [aria-label="Slope view"]'));
  await textClick("dialog.studio label","Mapped terrain");
  await wait('.studio-view[data-ground="mapped"]');
  await textClick(".studio-modes button","Relief");
  assert(!(await page.evaluate(()=>Array.from(document.querySelectorAll("dialog.studio label"))
    .find(el=>el.innerText.trim()==="Vegetation relief")?.querySelector("input")?.checked)),"Bare ground excludes foliage");
  await shot("elevation-relief");
  await click(".studio-close");
  await textClick(".property-terrain label","Elevation");
  await page.waitForFunction(()=>!window.__addrMap.getTerrain() && !document.querySelector(".ground-marker"));
  assert(!new URL(page.url()).searchParams.has("elevation"));
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    return m.getLayer("selected-property-fill") && m.isSourceLoaded("selected-property-evidence") &&
      !m.queryRenderedFeatures({layers:["selected-property-fill"]})
      .some(f=>f.properties.role==="property");
  });
  await textClick(".property-terrain label","Elevation");
  await ready();
  assert.equal(new URL(page.url()).searchParams.get("elevation"),"1");
  await page.reload({waitUntil:"domcontentloaded"});
  await ready();
  assert.equal((await surface()).datum,first.datum);
  await navigateTerrain();
  await click(".property-terrain a");
  await wait('.ex-insights [aria-label="Elevation profile"]');
  await page.waitForFunction(()=>!document.querySelector(".ex-status"));
  assert.equal(new URL(page.url()).searchParams.get("layer"),"elevation");
  await wait(".ex-plan [data-profile-point]");
  await shot("elevation-explorer");
  await exportedProfile();
  const position=()=>page.$eval("[data-profile-point]",e=>e.getAttribute("cy"));
  const start=await position();
  await page.focus('input[aria-label="Distance along ground profile"]');
  await page.keyboard.press("ArrowRight");
  await paint();
  assert.notEqual(start,await position());
  await textClick(".ex-insights button","Along slope");
  await textClick(".ex-plan button","Plan");
  await shot("elevation-slope");
  await click(".ex-meta button");
  await wait(".ex-result");
  assert.equal(new URL(page.url()).searchParams.get("metric"),"grade");
  await shot("elevation-comparison");
  await delayedAddress();
  assert.match(await page.$eval('[aria-label="Elevation profile"]',e=>e.innerText),/rise/);
  await shot("elevation-sheldon");
  await open("/explore?address=15912&addressUuid=9be74790-58d5-40fb-ba20-75230b9c8a56&layer=elevation");
  await wait(".ex-plan [data-profile-point]");
  await page.waitForFunction(()=>!document.querySelector(".ex-status"));
  const section=await page.$eval('[aria-label="Elevation profile"]',e=>e.innerText);
  assert.match(section,/Across the lot/);
  assert.doesNotMatch(section,/From street/);
  await shot("elevation-ringwood");
  await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
  await open(explore);
  await wait(".ex-plan [data-profile-point]");
  await shot("elevation-phone");
  await page.$eval('.ex-insights',el=>el.scrollIntoView({block:"start"}));
  await shot("elevation-phone-chart");
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await open(cambridge);
  await ready();
  await shot("elevation-phone-map");
  await click(".address-handle");
  await page.$eval('[aria-label="Elevation profile"]',el=>el.scrollIntoView({block:"center"}));
  await shot("elevation-phone-panel");
  assert(await page.evaluate(()=>{
    const review=document.querySelector(".map-review")?.getBoundingClientRect();
    return !review || Array.from(document.querySelectorAll(".ground-marker")).every(node=>{
      const r=node.getBoundingClientRect();
      return review.right<=r.left || review.left>=r.right || review.top>=r.bottom || review.bottom<=r.top;
    });
  }),"Elevation labels clear of the scene review action");
  // Tap the open ground between the north side of the roof and the tree crowns.
  await page.setViewport({width:320,height:665,isMobile:true,hasTouch:true});
  await open(cambridge+"&street=1");
  await ready();
  await planView();
  await inspectReading(145.3125926,-37.7902244,"Ground here",101.1,"elevation-phone-point",{keepOpen:true});
  assert(await page.$eval(".map-feature-info",el=>el.scrollTop===0 && el.scrollHeight<=el.clientHeight+1),
    "The point title, elevation, source and link should all fit on a phone");
  await page.tap(".map-feature-info a");
  await wait('.ex-insights [aria-label="Elevation profile"]');
  assert.equal(new URL(page.url()).searchParams.get("address"),"29790");
  assert.equal(new URL(page.url()).searchParams.get("layer"),"elevation");
  await page.$eval('.ex-insights',el=>el.scrollIntoView({block:"start"}));
  await shot("elevation-phone-detail");
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await open("/explore?address=2027&addressUuid=5d231741-7bdc-40ae-9645-de8db2bb10e8&layer=elevation");
  await page.waitForFunction(()=>document.body.innerText.includes("Elevation unavailable"));
  await shot("elevation-missing");
  await page.setViewport({width:1440,height:900,isMobile:false,hasTouch:false});
  await slowTiles(true);
  await slowTiles(false);
  await simulateOutage();
  if (process.env.ADDR_EXPECT_SURVEY_MARKS==="1") {
    const receive=await browserDownloads(browser,downloads,timeout);
    await verifySurveyMarks({page,open,click,paint,wait,shot,textClick,receive,cambridge,explore});
  }
  assert.deepEqual(errors,[]);
  console.log("Elevation journey passed");
} catch(error) {
  console.log("Trouble",await page.evaluate(()=>{
    const m=window.__addrMap,l=m?.getLayer("real-roof-3d")?.implementation;
    return {url:location.href,src:m?.getTerrain(),z:m?.getZoom(),level:m?.queryTerrainElevation(m.getCenter()),area:l?.selected?.address.id,
      pending:Object.keys(m?.getStyle()?.sources ?? {}).filter(id=>!m.isSourceLoaded(id)),
      ready:m?.isStyleLoaded(),ground:!!l?.installedGround,build:l?.computing,counts:l?.output?.counts,
      map:document.querySelector(".map-stage")?.dataset.terrain,studio:document.querySelector(".studio-view")?.dataset.ground};
  }).catch(()=>null));
  await shot("elevation-error").catch(()=>{});
  throw error;
} finally {
  await browser.close();
  rmSync(downloads,{recursive:true,force:true});
}
