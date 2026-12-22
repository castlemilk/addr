// Installed Vicmap district. Check identity through plan, map, export and a new lookup.
import assert from "node:assert/strict";
import { mapChecks } from "./property-map-checks.mjs";

const {page,errors,open,scroll,wait,text,click,shot,copiedLink,intercept,receive,close}=await mapChecks("surroundings");
const footscray="address=2001&addressUuid=b865485a-4e90-4bcd-9caf-9494a9d02754";
const overlap="address=3036&addressUuid=510dacb0-7639-4394-9a9c-b134b333696e";
const gap="address=7009&addressUuid=ea52c6b0-8481-4e08-933a-4583ca6e9910";
const bourke="address=5018&addressUuid=006c38b1-3c5f-43ea-95f5-b676f1eaeb8c";
const high="address=9596&addressUuid=b74d00b4-d824-48a5-acb8-c7fe0d503d8f";
const parcel="parcel_view.878818136";
const vic="[data-surroundings]",picker="[data-vicmap-picker]",record="[data-vicmap-record]";
const board="#property-detail",plan="[data-drain-plan]";
const option=g=>'[data-vicmap-group="'+g+'"]';
const params=()=>new URL(page.url()).searchParams;
const reload=()=>page.reload({waitUntil:"domcontentloaded"});
const available=n=>page.waitForFunction(n=>document.querySelector("[data-vicmap-picker]")?.options.length===n+1,{},n);
const graphics=n=>page.waitForFunction(n=>document.querySelectorAll("[data-context-shape]").length===n,{},n);
const ready=()=>page.waitForFunction(()=>{
  const map=window.__addrMap;
  return map?.getLayer("nearby-lines") && map.getLayer("nearby-edges") && !map.isMoving() && map.isSourceLoaded("vicmap-surroundings");
});
const active=async key=>{
  await wait('[data-vicmap-record="'+key+'"]');
  await ready();
  await page.waitForFunction(key=>window.__addrMap.queryRenderedFeatures({layers:["nearby-active"]})
    .some(f=>f.properties.key===key),{},key);
  assert.equal(params().get("vicmapFeature"),key);
};
const absent=()=>page.waitForFunction(()=>{
  const map=window.__addrMap;
  return map && !map.getLayer("nearby-lines") && !map.getSource("vicmap-surroundings");
});
async function search() {
  const box='input[role="combobox"]';
  await page.focus(box);
  await page.$eval(box,e=>e.select());
  await page.keyboard.press("Backspace");
  await page.keyboard.sendCharacter("818 Bourke Street");
  const match=await page.waitForFunction(()=>[...document.querySelectorAll("[role=option]")].find(n=>
    n.innerText.includes("818 BOURKE STREET") && n.innerText.includes("Local record 5018")));
  await match.asElement().click();
  await match.dispose();
  await text(".property-title","BOURKE STREET");
}
async function inspectLine(){
  const target=await page.evaluate(()=>{
    const m=window.__addrMap;
    const b=m.getCanvas().getBoundingClientRect();
    // Find a visible, unobscured transport stroke, clear of the drain hit area.
    const hits=(x,y,layers,r)=>m.queryRenderedFeatures([[x-r,y-r],[x+r,y+r]],{layers});
    for(let y=130;y<b.height-115;y+=6){
      for(let x=80;x<b.width-95;x+=6){
        const line=hits(x,y,["nearby-lines"],1)[0];
        if(!line || hits(x,y,["city-pits","city-pipes"],6).length)continue;
        const key=hits(x,y,["nearby-lines","nearby-edges"],3)[0]?.properties.key;
        if(key===line.properties.key && document.elementFromPoint(x+b.left,y+b.top)===m.getCanvas()){
          return {key,x:x+b.left,y:y+b.top};
        }
      }
    }
  });
  assert(target,"Expected a selectable transport stroke");
  await page.mouse.click(target.x,target.y);
  await active(target.key);
}

try {
  await page.setViewport({width:1440,height:944});
  await open("/explore?"+footscray);
  await available(34);
  await graphics(34);
  await wait('[data-road-label="Footscray Road"]');
  await text(vic,"Parcel 456015688 contains the pin");
  await scroll(board);
  await shot("plan");
  await click(".ex-access summary");
  await page.select(".ex-access select","layer/surroundings");
  await text(".ex-access","/layers/surroundings");
  await click(".ex-access","MCP");
  await text(".ex-access",'"layer": "surroundings"');
  await scroll(vic);
  await click(option("lines"));
  await graphics(14);
  assert.equal(await page.$("[data-road-label]"),null);
  const limited=JSON.parse(await receive("addr-2001-surroundings.geojson",()=>click(vic,"GeoJSON (14)")));
  assert.deepEqual(limited.selection,["parcels","casements"]);
  assert.equal(limited.features.length,14);
  assert.deepEqual(Object.keys(limited.surroundings.nearestTransport),["roadCasement"]);
  assert.equal(limited.surroundings.lines,0);
  assert(limited.features.every(f=>f.geometry.type.endsWith("Polygon") && f.properties.addressUuid===limited.uuid));
  assert.match(limited.attribution,/Vicmap Property/);
  await page.select(picker,parcel);
  await text(record,"UFI 878818136");
  const version=params().get("vicmapVersion");
  assert.match(version,/^[a-f0-9]{24}$/);
  await reload();
  await available(14);
  await text(record,"UFI 878818136");
  assert.equal(params().get("vicmapFeature"),parcel);
  assert(!(await page.$eval(option("lines"),e=>e.checked)));
  await click(option("lines"));
  await graphics(34);
  await scroll(plan);
  await click(plan+" > a");
  await active(parcel);
  await page.waitForFunction(()=>window.__addrMap?.getLayer("city-pipes") && window.__addrMap.isSourceLoaded("city-stormwater"));
  await scroll(vic);
  await shot("combined");
  const link=await copiedLink();
  assert.equal(link.searchParams.get("stormwater"),"both");
  assert.equal(link.searchParams.get("surroundings"),"all");
  assert.equal(link.searchParams.get("vicmapFeature"),parcel);
  assert.equal(link.searchParams.get("vicmapVersion"),version);
  await open(link.href);
  await active(parcel);
  await page.waitForFunction(()=>window.__addrMap?.getLayer("city-pipes") && window.__addrMap.isSourceLoaded("city-stormwater"));
  await inspectLine();
  await text(record,"UFI");
  await click(option("parcels"));
  await available(24);
  await click(vic,"Fit 120 m");
  await ready();
  await page.select(picker,"road_casement_polygon.893351540");
  await active("road_casement_polygon.893351540");
  await scroll(record);
  await shot("casement");
  await page.select("#stormwater-record","pipe-1139553");
  await text("[data-drain-record]","Pipe 1139553");
  await search();
  await available(38);
  await ready();
  assert.equal(params().get("addressUuid"),new URLSearchParams(bourke).get("addressUuid"));
  for(const param of ["vicmapFeature","vicmapVersion","drain","drainVersion"])assert(!params().has(param),param);
  assert.equal(params().get("surroundings"),"casements,lines");
  await text(vic,"Parcel 207602950 contains the pin");
  assert.equal(await page.$(record),null);
  assert.equal(await page.$("[data-drain-record]"),null);
  await scroll(vic);
  await shot("new-pin");
  await click(vic,"Hide all");
  await absent();
  assert(!params().has("surroundings"));
  assert(await page.evaluate(()=>!!window.__addrMap.getLayer("city-pits")));
  await click(vic,"Show all");
  await available(67);
  await ready();
  await click(".map-toolbar","Satellite");
  await ready();
  await click(".map-toolbar","2D");
  await page.waitForFunction(()=>window.__addrMap.getPitch()===0);
  await ready();
  await open("/explore?"+bourke);
  await wait(".ex-plan");
  await click(".ex-tabs","Nearby");
  await graphics(67);
  assert.equal(params().get("nearby"),"1");
  await reload();
  await graphics(67);
  await click(".ex-meta","Back to site plan");
  await wait(".ex-plan");
  assert(!params().has("nearby"));
  await open("/explore?"+overlap+"&nearby=1");
  await text(vic,"Parcel 425493804 contains the pin");
  await text(vic,"Road casement 218511025 contains the pin");
  await wait('[data-nearby-record="tr_road.56721687"]');
  assert.deepEqual(await page.$$eval("[data-nearby-record] span",els=>els.map(e=>e.innerText)),
    ["Road casement","Palmyra Way","Palmyra Way (trail)"]);
  await scroll(board);
  await shot("overlap");
  await open("/map?address=1&surroundings=all");
  await text(vic,"No verified Vicmap");
  await absent();
  await click(vic,"Hide layer");
  assert(!params().has("surroundings"));

  await page.setViewport({width:320,height:724,isMobile:true,hasTouch:true});
  await open("/explore?"+gap+"&nearby=1");
  await available(25);
  await text(vic,"No approved ground parcel");
  await scroll(vic);
  await shot("phone-gap");
  await open("/explore?"+footscray);
  await wait('[data-road-label="Footscray Road"]');
  await graphics(34);
  await scroll(plan);
  await shot("phone-plan");
  await click(plan+" > a");
  await ready();
  await wait(".address-handle");
  await page.waitForFunction(()=>!!window.__addrMap?.getLayer("city-pits"));
  await shot("phone-map");
  await click(".address-handle");
  await scroll(vic);
  await page.select(picker,parcel);
  await active(parcel);
  await scroll(record);
  await shot("phone-record");
  await click(".address-handle");
  await text(".address-handle","Parcel 456015688");

  await page.setViewport({width:1370,height:880,isMobile:false,hasTouch:false});
  link.searchParams.set("vicmapVersion","old");
  await open(link.href);
  await text(vic,"The linked Vicmap record is unavailable");
  assert.equal(await page.$("[data-nearby-record]"),null);
  assert.equal(await page.$(record),null);
  const hold=Promise.withResolvers();
  let state="hold";
  const release=await intercept("surroundings",async url=>{
    if(state==="live" || url.searchParams.get("offset")!=="100")return;
    if(state==="hold"){
      await hold.promise;
      return {status:503,body:{}};
    }
    const body=await (await fetch(url)).json();
    body.surroundings.version="mismatch";
    return {status:200,body};
  });
  await open("/explore?"+high+"&nearby=1");
  await text(vic,"Loading parcels and roads");
  await wait("[data-drain-shape]");
  assert.equal(await page.$("[data-context-shape]"),null);
  await scroll(board);
  await shot("loading");
  hold.resolve();
  await text(vic,"Parcel and road data unavailable");
  await shot("failure");
  assert.equal(await page.$(picker),null);
  state="live";
  await click(vic,"Retry");
  await available(138);
  await graphics(138);
  await shot("restored");
  state="changed";
  await open("/map?"+high+"&surroundings=all");
  await text(vic,"Parcel and road data unavailable");
  await absent();
  assert(!(await page.$eval(vic,n=>n.innerText)).includes("GeoJSON"));
  state="live";
  await click(vic,"Retry");
  await available(138);
  await ready();
  const all=JSON.parse(await receive("addr-9596-surroundings.geojson",()=>click(vic,"GeoJSON (138)")));
  assert.equal(new Set(all.features.map(f=>f.properties.surrounding.layer+"."+f.properties.surrounding.ufi)).size,138);
  await release();
  assert.deepEqual(errors,[]);
  console.log("Checked multi-source plans, links, line picks, a real lookup, missing layers, small screens and complete downloads.");
} catch(error) {
  console.log("Last context view",page.url(),await page.evaluate(()=>({
    text:document.querySelector("[data-surroundings]")?.innerText,selection:document.querySelector("[data-vicmap-picker]")?.value,
    title:document.querySelector(".property-title")?.innerText,error:document.querySelector("[role=alert]")?.innerText,
  })).catch(()=>null),errors);
  await shot("unexpected").catch(()=>{});
  throw error;
} finally {
  await close();
}
