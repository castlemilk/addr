// Exercise real public records and the property and map routes. No external writes.
import assert from "node:assert/strict";
import { mapChecks } from "./property-map-checks.mjs";

const {page,errors,open,wait,scroll,text,click,shot,copiedLink,intercept,receive,checkGap,close}=await mapChecks("drains");
const footscray="address=2001&addressUuid=b865485a-4e90-4bcd-9caf-9494a9d02754";
const wharf="address=4872&addressUuid=8ae67c18-2d4e-4126-8d6b-0cca8645c150";
const bourke="address=5018&addressUuid=006c38b1-3c5f-43ea-95f5-b676f1eaeb8c";
const harbour="address=5012&addressUuid=0eab9a94-4b00-437e-9879-13e09634750c";
const panel="[data-stormwater]",plan="[data-drain-plan]",record="[data-drain-record]",picker="#stormwater-record";
const pipe="pipe-1139553",pit="pit-1363478";
const go=query=>open("/map?"+query+"&stormwater=both");
const params=()=>new URL(page.url()).searchParams;
const count=n=>page.waitForFunction((s,n)=>document.querySelector(s)?.options.length===n+1,{},picker,n);
const ready=()=>page.waitForFunction(()=>{
  const m=window.__addrMap;
  return m?.getLayer("city-pits") && m.getLayer("city-pipes") && m.isSourceLoaded("city-stormwater") && !m.isMoving();
});
const applied=(points,lines)=>page.waitForFunction((n,p)=>{
  const m=window.__addrMap;
  if(!m?.getLayer("city-pits") || !m.isSourceLoaded("city-stormwater") || m.isMoving())return false;
  const hits=id=>new Set(m.queryRenderedFeatures({layers:[id]}).map(f=>f.properties.key)).size;
  return hits("city-pits")===n && hits("city-pipes")===p;
},{},points,lines);
const removed=()=>page.waitForFunction(()=>{
  const m=window.__addrMap;
  return m && !m.getSource("city-stormwater") && !m.getLayer("city-pits") && !m.getLayer("city-pipes");
});
const selection=async key=>{
  await wait('[data-drain-record="'+key+'"]');
  await ready();
  await page.waitForFunction(k=>{
    const m=window.__addrMap;
    const hits=m.queryRenderedFeatures({layers:["city-active-pit","city-active-pipe"]});
    return !m.isMoving() && hits.some(f=>f.properties.key===k) && m.queryRenderedFeatures({layers:["city-nearest"]}).length;
  },{},key);
  assert.equal(params().get("drain"),key);
  assert.equal(await page.$eval(picker,s=>s.value),key);
};
const inView=async()=>{
  await ready();
  const clear=await page.evaluate(()=>{
    const m=window.__addrMap;
    const box=m.getCanvas().getBoundingClientRect();
    const pin=document.querySelector(".map-selected")?.getBoundingClientRect();
    const feature=m.queryRenderedFeatures({layers:["city-nearest"]})[0];
    if(!pin || !feature)return false;
    const p=m.project(feature.geometry.coordinates);
    const visible=(x,y)=>x>box.left && x<box.right && y>box.top && y<box.bottom;
    return visible(pin.x+pin.width/2,pin.y+pin.height/2) && visible(box.x+p.x,box.y+p.y);
  });
  assert(clear,"Both the pin and the nearest point must be visible");
  await checkGap("city-stormwater",14);
};

try {
  await page.setViewport({width:1440,height:944});
  await open("/explore?"+footscray);
  await wait("[data-drain-shape]");
  await scroll("#property-detail");
  assert.equal(await page.$$eval("[data-drain-shape]",a=>a.length),8);
  await text(panel,"Pits (5)");
  await text(panel,"Pipes (3)");
  await text(panel,"Nearest 48.60 m");
  assert.equal(await page.$(".ex-none"),null);
  await shot("overview");
  await click(".ex-access summary");
  await page.select(".ex-access select","layer/stormwater");
  const uuid=new URLSearchParams(footscray).get("addressUuid");
  await text(".ex-access","/api/v1/properties/"+uuid+"/layers/stormwater");
  await click(".ex-access","MCP");
  await text(".ex-access",'"layer": "stormwater"');
  await click(".ex-access","Connect");
  await text(".ex-access","/property.v1.PropertyService/GetPropertyLayer");
  await scroll(plan);
  await click('[data-drain-shape="'+pit+'"]');
  await selection(pit);
  await inView();
  await click(panel,"Fit 60 m");
  await count(8);
  await applied(5,3);
  await scroll(panel);
  await shot("both");

  // Click the actual rendered symbol, independently of the keyboard picker.
  const point=await page.evaluate(key=>{
    const m=window.__addrMap;
    const f=m.queryRenderedFeatures({layers:["city-pits"]}).find(f=>f.properties.key===key);
    const p=m.project(f.geometry.coordinates);
    const canvas=m.getCanvas().getBoundingClientRect();
    return {x:p.x+canvas.x,y:p.y+canvas.y};
  },pit);
  await page.mouse.click(point.x,point.y);
  await selection(pit);
  await page.select(picker,pipe);
  await selection(pipe);
  await inView();
  await text(record,"2.73 m to nearer end");
  await text(record,"0.09 m to nearer end");
  await text(record,"Outside 60 m");
  await scroll(record);
  await shot("selected");
  const saved=await copiedLink();
  assert.equal(saved.searchParams.get("drain"),pipe);
  assert.equal(saved.searchParams.get("addressUuid"),uuid);
  assert.equal(saved.searchParams.get("drainVersion"),params().get("drainVersion"));
  assert.match(params().get("drainVersion"),/^[0-9a-f]{24}$/);
  await open(saved.href);
  await selection(pipe);
  await click(record,"Pit 1153960");
  await selection("pit-1153960");
  await click('[data-drains="pits"]');
  await count(3);
  assert.equal(params().get("stormwater"),"pipes");
  assert(!params().has("drain") && !params().has("drainVersion"));
  await click(panel,"Fit 60 m");
  await applied(0,3);
  const result=JSON.parse(await receive("addr-2001-stormwater-pipes.geojson",()=>click(panel,"GeoJSON (3)")));
  assert.equal(result.features.length,3);
  assert.equal(result.selection,"pipes");
  assert(result.features.every(f=>f.geometry.type==="LineString" && f.properties.stormwater.layer==="drainpipes"
    && f.properties.addressUuid===uuid));
  assert.equal(result.stormwater.sources.length,3);
  assert.match(result.attribution,/City of Melbourne/);
  await click(".map-toolbar","Satellite");
  await applied(0,3);
  await click(".map-toolbar","2D");
  await page.waitForFunction(()=>window.__addrMap?.getPitch()===0);
  await applied(0,3);
  await click(panel,"Hide drains");
  await removed();
  assert(!params().has("stormwater"));

  saved.searchParams.set("drainVersion","old");
  await open(saved.href);
  await text(panel,"The linked record is unavailable");
  assert.equal(await page.$(record),null);
  await go(bourke+"&drain=pipe-1451331");
  await selection("pipe-1451331");
  await inView();
  await text(record,"3.90 km to nearer end");
  await text(record,"Outside 60 m");
  await click('[aria-label="Switch to dark map"]');
  await wait(".address-dark");
  await scroll(record);
  await selection("pipe-1451331");
  await shot("discrepancy");

  await go(harbour);
  await text(panel,"No pits or pipes recorded");
  await ready();
  assert.equal(await page.$(picker),null);
  await shot("empty");
  await go("address=29790&serviceArea=electricity");
  await text(panel,"No checked City of Melbourne");
  await text("[data-service-key]","AusNet");
  await removed();
  await shot("unavailable");
  await page.setViewport({width:320,height:724,isMobile:true,hasTouch:true});
  await open("/explore?"+footscray);
  await wait("[data-drain-shape]");
  await scroll(plan);
  await shot("phone-plan");
  await click('[data-drain-link="both"]');
  await wait(".address-handle");
  await applied(5,3);
  await click(".address-handle");
  await scroll(panel);
  await page.select(picker,pipe);
  await selection(pipe);
  await scroll(record);
  assert.equal(await page.$eval("[data-drain-popup]",n=>n.getClientRects().length),0);
  await shot("phone-inspect");
  await click(".address-handle");
  await text(".address-handle","Pipe 1139553");
  await inView();
  await shot("phone-map");

  await page.setViewport({width:1366,height:860,isMobile:false,hasTouch:false});
  const hold=Promise.withResolvers();
  let state="hold";
  const release=await intercept("stormwater",async url=>{
    if(state==="live" || url.searchParams.get("offset")!=="100")return;
    if(state==="hold"){
      await hold.promise;
      return {status:503,body:{}};
    }
    const data=await (await fetch(url)).json();
    data.stormwater.version="a".repeat(24);
    return {status:200,body:data};
  });
  await open("/explore?"+wharf);
  await text(plan,"Loading stormwater plan");
  await scroll(plan);
  await shot("loading");
  hold.resolve();
  await text(plan,"Stormwater plan unavailable");
  assert.equal(await page.$("[data-drain-shape]"),null);
  await shot("plan-error");
  state="live";
  await click(plan,"Retry");
  await page.waitForFunction(()=>document.querySelectorAll("[data-drain-shape]").length===221);
  await shot("dense");
  state="changed";
  await go(wharf);
  await text(panel,"Stormwater map unavailable");
  await removed();
  assert.equal(await page.$(picker),null);
  assert(!(await page.$eval(panel,n=>n.innerText)).includes("GeoJSON"));
  await scroll(panel);
  await shot("changed");
  state="live";
  await click(panel,"Retry");
  await ready();
  await count(221);
  const all=JSON.parse(await receive("addr-4872-stormwater-both.geojson",()=>click(panel,"GeoJSON (221)")));
  assert.equal(new Set(all.features.map(f=>f.properties.stormwater.key)).size,221);
  assert.equal(all.features.filter(f=>f.geometry.type==="Point").length,109);
  await release();
  assert.deepEqual(errors,[]);
  console.log("Checked linked plans, point picks, measurements, references, layer filtering, all pages and recovery.");
} catch(error) {
  console.log("Last drainage view",page.url(),await page.evaluate(()=>{
    const m=window.__addrMap;
    return {panel:document.querySelector("[data-stormwater]")?.innerText,
      options:document.querySelectorAll("#stormwater-record option").length,zoom:m?.getZoom(),pitch:m?.getPitch(),
      loaded:!!m?.getLayer("city-pits"),issue:document.querySelector("[role=alert]")?.innerText};
  }).catch(()=>null),errors);
  await shot("unexpected").catch(()=>{});
  throw error;
} finally {
  await close();
}
