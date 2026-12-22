// Run against an installed public service-area snapshot. No external writes.
import assert from "node:assert/strict";
import { mapChecks } from "./property-map-checks.mjs";

const {page,errors,open,wait,scroll,text,click,shot,copiedLink,intercept,receive,close}=await mapChecks("areas");
const cambridge="address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5";
const overlap="address=13473&addressUuid=14ed15b6-dd55-4082-bcf5-15b83a2d1518";
const gap="address=13342&addressUuid=d87bea1b-524d-4a1c-9688-143554fcdd80";
const panel="[data-service-areas]",key="[data-service-key]";
const choice=role=>'[data-provider="'+role+'"]';
const scale=async (name,wide)=>{
  await click(key,name);
  await page.waitForFunction(wide=>{
    const m=window.__addrMap;
    return !m.isMoving() && (wide ? m.getPitch()===0 && m.getZoom()<16 : m.getPitch()>40 && m.getZoom()>18);
  },{},wide);
};
async function ready(caption,names){
  await text(key,caption);
  await page.waitForFunction(names=>{
    const m=window.__addrMap;
    if(!m?.getLayer("service-area-fill") || !m.isSourceLoaded("service-areas") || m.isMoving())return false;
    const q=new URLSearchParams(location.search);
    const point=m.project([Number(q.get("lon")),Number(q.get("lat"))]);
    const hits=m.queryRenderedFeatures(point,{layers:["service-area-fill"]});
    return JSON.stringify([...new Set(hits.map(f=>f.properties.name))].sort())===JSON.stringify(names);
  },{},names);
  const covered=await page.$eval(key,node=>[...node.querySelectorAll("button")].map(b=>{
    const r=b.getBoundingClientRect();
    return b.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2));
  }));
  assert.deepEqual(covered,[true,true],"Map controls must stay reachable");
}
const removed=()=>page.waitForFunction(()=>{
  const m=window.__addrMap;
  return m && !m.getSource("service-areas") && !m.getLayer("service-area-fill");
});

try {
  await page.setViewport({width:1440,height:930});
  await open("/explore?"+cambridge);
  await scroll(panel);
  assert.equal(await page.$$eval("[data-provider-link]",els=>els.length),4);
  await shot("property");
  await click(".ex-access summary");
  await page.select('.ex-access select',"layer/providers");
  const uuid=new URLSearchParams(cambridge).get("addressUuid");
  await text(".ex-access","/api/v1/properties/"+uuid+"/layers/providers");
  await click(".ex-access","MCP");
  await text(".ex-access","get_property_layer");
  await text(".ex-access",'"layer": "providers"');
  await click(".ex-access","Connect");
  await text(".ex-access","/property.v1.PropertyService/GetPropertyLayer");
  await scroll(panel);
  await click('[data-provider-link="electricity"]');
  await ready("AusNet",["AusNet"]);
  await scroll(panel);
  await shot("cambridge");
  const saved=await copiedLink();
  assert.equal(saved.searchParams.get("serviceArea"),"electricity");
  assert.equal(saved.searchParams.get("addressUuid"),uuid);
  const downloaded=JSON.parse(await receive("addr-29790-service-areas.geojson",()=>click(panel,"All areas as GeoJSON")));
  assert.equal(downloaded.page.total,4);
  assert.equal(downloaded.features.length,4);
  assert.equal(downloaded.serviceAreas.sources.length,2);
  assert.deepEqual(downloaded.features.map(f=>f.properties.serviceArea),downloaded.serviceAreas.areas);
  for(const feature of downloaded.features){
    assert.equal(feature.geometry.type,"MultiPolygon");
    assert.equal(feature.properties.addressUuid,downloaded.uuid);
  }
  for(const [role,name] of [["metro","Melbourne Water"],["rural","Southern Rural Water"],["retail","Yarra Valley Water"]]){
    await click(choice(role));
    await ready(name,[name]);
    assert.equal(new URL(page.url()).searchParams.get("serviceArea"),role);
    assert.equal(await page.$eval(choice(role),b=>b.getAttribute("aria-pressed")),"true");
  }
  await page.reload({waitUntil:"domcontentloaded"});
  await ready("Yarra Valley Water",["Yarra Valley Water"]);
  await click(".map-toolbar","Satellite");
  await ready("Yarra Valley Water",["Yarra Valley Water"]);
  await click(".map-toolbar","2D");
  await page.waitForFunction(()=>window.__addrMap?.getPitch()===0);
  await ready("Yarra Valley Water",["Yarra Valley Water"]);
  await page.waitForFunction(()=>window.__addrMap?.areTilesLoaded());
  await shot("water");
  await click(choice("retail"));
  await removed();
  assert(!new URL(page.url()).searchParams.has("serviceArea"));
  assert.equal(await page.$(key),null);
  await open("/map?"+overlap+"&serviceArea=electricity");
  await ready("Overlapping areas",["AusNet","United Energy"]);
  await scroll(panel);
  await shot("overlap");
  await click('[aria-label="Switch to dark map"]');
  await wait(".address-dark");
  await ready("Overlapping areas",["AusNet","United Energy"]);
  await shot("dark");
  await click('[aria-label="Switch to light map"]');
  await page.setViewport({width:320,height:724,isMobile:true,hasTouch:true});
  await open("/map?"+gap+"&serviceArea=electricity");
  await ready("No match at pin",[]);
  await shot("phone");
  await scale("View area",true);
  await ready("No match at pin",[]);
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    const features=m.queryRenderedFeatures({layers:["service-area-boundary"]});
    const names=new Set(features.map(f=>f.properties.name));
    return names.has("United Energy") && names.has("AusNet");
  });
  await text(key,"AusNet");
  await text(key,"United Energy");
  await shot("phone-window");
  await scale("Back to pin",false);
  await click('[aria-label="Hide service area"]');
  await removed();
  await click(".address-handle");
  await scroll(panel);
  await click(choice("electricity"));
  await text(panel,"Nearby");
  assert.equal((await page.$eval(panel,n=>n.innerText)).match(/Nearby/g)?.length,2);
  await shot("phone-drawer");
  await page.setViewport({width:1366,height:810,isMobile:false,hasTouch:false});
  await open("/map?address=1&serviceArea=electricity");
  await text(panel,"No verified service areas");
  await removed();
  await shot("unavailable");

  // Pause only this browser's layer request and simulate a failure. Retrying
  // must not require looking up the address again.
  let result="hold";
  const hold=Promise.withResolvers();
  const release=await intercept("providers",async()=>{
    if(result==="live")return;
    if(result==="hold"){
      await hold.promise;
      return {status:503,body:{}};
    }
    const body=structuredClone(downloaded);
    if(result==="pin")body.uuid="another-pin";
    if(result==="revision")body.serviceAreas.version="a".repeat(24);
    if(result==="row")body.features[0].properties.addressUuid="another-pin";
    return {status:200,body};
  });
  await open("/map?"+cambridge+"&serviceArea=electricity");
  await text(panel,"Loading area map");
  await scroll(panel);
  await removed();
  await shot("loading");
  hold.resolve();
  await text(panel,"Area map unavailable");
  await removed();
  await shot("error");
  result="live";
  await click(panel,"Retry");
  await ready("AusNet",["AusNet"]);
  for(result of ["pin","revision","row"]){
    await page.reload({waitUntil:"domcontentloaded"});
    await text(panel,"The area map has changed");
    await removed();
    assert(!(await page.$eval(panel,n=>n.innerText)).includes("GeoJSON"));
  }
  await scroll(panel);
  await shot("changed");
  result="live";
  await release();
  await Promise.all([page.waitForNavigation({waitUntil:"domcontentloaded"}),click(panel,"Reload property")]);
  await ready("AusNet",["AusNet"]);
  assert.deepEqual(errors,[]);
  console.log("Checked map, overlays, exports, gaps, overlapping boundaries, reload and recovery");
} catch (error) {
  console.log("Last service area view",page.url(),await page.evaluate(()=>{
    const m=window.__addrMap;
    return {
      area:document.querySelector("[data-service-areas]")?.innerText,
      control:document.querySelector("[data-service-key]")?.innerText,
      layers:m && ["selected-property-lines","service-area-fill","real-roof-3d"].map(id=>!!m.getLayer(id)),
      style:m?.isStyleLoaded(),source:m?.getSource("service-areas") && m.isSourceLoaded("service-areas"),
      zoom:m?.getZoom(),pitch:m?.getPitch(),errors:document.querySelector("[role=alert]")?.innerText,
    };
  }).catch(()=>null),errors);
  await shot("unexpected").catch(()=>{});
  throw error;
} finally {
  await close();
}
