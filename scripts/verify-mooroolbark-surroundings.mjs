// Both registers, whole features across tile edges, map selection and parcel gaps.
import assert from "node:assert/strict";
import {checkSlopeLabels,mapChecks} from "./property-map-checks.mjs";

const {page,errors,base,open,scroll,text,click,shot,receive,copiedLink,checkGap,close}=await mapChecks("district");
const local="32db808e-1bd3-454c-a020-8512ee05b6e5";
const district="vicmap-addr-50999467";
const parcel="parcel_view.819797187";
const panel="[data-surroundings]", picker="[data-vicmap-picker]", plan="[data-drain-plan]";
const selected="[data-vicmap-record]";
const available=n=>page.waitForFunction(n=>document.querySelector("[data-vicmap-picker]")?.options.length===n+1,{},n);
const count=n=>page.waitForFunction(n=>document.querySelectorAll("[data-context-shape]").length===n,{},n);
const query=(id,uuid)=>"address="+id+"&addressUuid="+uuid;
const nearby=(id,uuid)=>open("/explore?"+query(id,uuid)+"&nearby=1");
const show=async name=>{await scroll(plan);await shot(name);};
const params=()=>new URL(page.url()).searchParams;
const quick=id=>'[data-nearby-record="'+id+'"]';
const choices=()=>page.$$eval("[data-nearby-record]",buttons=>buttons.map(b=>{
  if(b.scrollWidth>b.clientWidth+1)throw new Error("Clipped nearby record "+b.innerText);
  return [b.dataset.nearbyRecord,b.querySelector("span").textContent,b.querySelector("strong").textContent];
}));
const casement=["road_casement_polygon.896288156","Road casement","6.95 m"];
const trail=["tr_road.67112028","Unnamed trail","9.69 m"];
const street=["tr_road.51137562","Cambridge Road","35.9 m"];
const cambridgeChoices=[casement,trail,["tr_road.51103946","Unnamed road","22.0 m"],street];
const active=key=>page.waitForFunction(key=>{
  const m=window.__addrMap;
  return m?.getLayer("nearby-active") && !m.isMoving() && m.isSourceLoaded("vicmap-surroundings") &&
    m.queryRenderedFeatures({layers:["nearby-active"]}).some(f=>f.properties.key===key);
},{},key);
const roofReady=()=>page.waitForFunction(()=>{
  const m=window.__addrMap, layer=m?.getLayer("real-roof-3d")?.implementation;
  return layer?.isVisible && layer.selected?.address.uuid==="32db808e-1bd3-454c-a020-8512ee05b6e5" &&
    layer.output?.counts.tree && layer.installed===layer.output && !m.isMoving();
});
const atPin=async(id,uuid,total,lines)=>{
  await nearby(id,uuid);
  await available(total);
  await count(total);
  const actual=await page.$$eval("[data-vicmap-pin] strong",els=>els.map(e=>e.innerText));
  assert.deepEqual(actual,lines);
  assert(!await page.$("[data-drain-shape]"));
};
const none="No approved ground parcel at the pin in this extract";
try{
  // A rotated square around the search radius pushed this viewport below 3D detail zoom.
  await page.setViewport({width:1440,height:925});
  await atPin(29790,local,106,["Parcel 3228117 contains the pin"]);
  await show("cambridge");
  assert.deepEqual(await choices(),cambridgeChoices);
  await page.focus(quick(trail[0]));
  await page.keyboard.press("Enter");
  await text(selected,"9.69 m from pin");
  await scroll("[data-vicmap-plan-distance]");
  assert.equal(params().get("vicmapFeature"),trail[0]);
  assert(await page.$eval(picker,e=>document.activeElement===e));
  assert.deepEqual(await choices(),[]);
  assert.equal(await page.$eval("[data-vicmap-map]",e=>e.getClientRects().length),0);
  await click(panel,"Clear selection");
  await available(106);
  const download=JSON.parse(await receive("addr-29790-surroundings.geojson",()=>click(panel,"GeoJSON (106)")));
  const items=download.features.map(f=>f.properties.surrounding);
  assert.equal(download.uuid,local);
  assert.equal(items.length,106);
  assert.equal(items[0].pfi,"3228117");
  assert.equal(items[1].distanceM,6.95);
  assert.equal(items[0].nearestPoint,undefined);
  assert(items.every(i=>!!i.nearestPoint===(i.relation==="nearby")));
  assert.equal(items.filter(i=>i.layer==="tr_road").length,24);
  assert.equal(items.find(i=>i.name==="Cambridge Road").distanceM,35.888);
  assert(download.features.every(f=>f.properties.addressUuid===local));
  await page.select(picker,parcel);
  await text(selected,"PFI 3228117");
  assert(!await page.$("[data-vicmap-plan-distance]"));
  await show("selected");
  const version=params().get("vicmapVersion");
  await page.reload({waitUntil:"domcontentloaded"});
  await text(selected,"PFI 3228117");
  await click(plan+" > a");
  await active(parcel);
  assert(!await page.evaluate(()=>window.__addrMap.getSource("vicmap-distance")!=null));
  await roofReady();
  assert(await page.evaluate(()=>Math.abs(window.__addrMap.getBearing()+24)<.1));
  await scroll(panel);
  await shot("map");
  const link=await copiedLink();
  assert.equal(link.searchParams.get("addressUuid"),local);
  assert.equal(link.searchParams.get("vicmapFeature"),parcel);
  assert.equal(link.searchParams.get("vicmapVersion"),version);
  assert.equal(link.searchParams.get("stormwater"),null);
  await page.select(picker,"tr_road.51137562");
  await active("tr_road.51137562");
  await text(selected,"Cambridge Road");
  const combined=new URL(page.url());
  assert.equal(combined.searchParams.get("vicmapFeature"),"tr_road.51137562");
  combined.searchParams.set("pinDistance","1");
  combined.searchParams.set("elevation","1");
  await page.waitForFunction(()=>window.__addrMap.getLayer("vicmap-distance-end") &&
    window.__addrMap.isSourceLoaded("vicmap-distance"));
  await checkGap("vicmap-distance",6.5);
  const target=items.find(i=>i.ufi==="51137562").nearestPoint;
  assert.deepEqual(await page.evaluate(()=>window.__addrMap.getSource("vicmap-distance").serialize()
    .data.features[1].geometry.coordinates),[target.lon,target.lat]);
  await click('[data-vicmap-group="lines"]');
  await available(82);
  await page.waitForFunction(()=>!window.__addrMap.getSource("vicmap-distance") &&
    !document.querySelector('[data-vicmap-distance],[data-map-gap="vicmap-distance"]'));
  assert.equal(params().get("vicmapFeature"),null);
  assert.deepEqual(await choices(),[casement]);
  await click(quick(casement[0]));
  await text(selected,"6.95 m from pin");
  await active(casement[0]);
  await click(panel,"Hide all");
  await page.waitForFunction(()=>!window.__addrMap.getSource("vicmap-surroundings"));
  await roofReady();
  await shot("hidden");
  await atPin(50999467,district,106,["Parcel 3228117 contains the pin"]);
  const other=JSON.parse(await receive("addr-50999467-surroundings.geojson",()=>click(panel,"GeoJSON (106)")));
  assert.equal(other.uuid,district);
  assert.equal(other.features[1].properties.surrounding.distanceM,7.975);
  assert.equal(other.surroundings.version,version);
  const url=base+"/api/v1/properties/"+district+"/layers/surroundings";
  const response=await fetch(url);
  assert.equal(response.status,200);
  const first=await response.json();
  const rejected=await fetch(url.replace(district,local)+"?offset=25&layerVersion="+first.layerVersion);
  assert.equal(rejected.status,422);
  await atPin(31398,"00b937c6-33ff-4a35-a803-bb708ac4ae89",107,
    ["Parcel 421866255 contains the pin","Road casement 422043497 contains the pin"]);
  await show("overlap");
  await atPin(28826,"60aa7490-c2a0-4154-ab05-732cedc0a658",126,[none,"Road casement 217575405 contains the pin"]);
  await show("road-only");
  await atPin(217004131,"vicmap-addr-217004131",89,[none]);
  await show("gap");
  await atPin(173026800,"vicmap-addr-173026800",11,["Parcel 173026795 contains the pin"]);
  assert.deepEqual(await choices(),[]);
  await show("parcels-only");
  await page.setViewport({width:320,height:724,isMobile:true,hasTouch:true});
  // Opening a saved road from a phone should frame the measured part of the
  // road and the active slope, without switching off detailed 3D coverage.
  await open(combined);
  await active("tr_road.51137562");
  await roofReady();
  await text(".address-handle","35.9 m from pin, Cambridge Road");
  await page.waitForFunction(()=>{
    const m=window.__addrMap, layer=m?.getLayer("real-roof-3d")?.implementation;
    return layer?.installedGround && !m.isMoving() && m.getZoom()>=17 &&
      document.querySelector(".map-stage")?.dataset.terrain==="ready" && m.queryTerrainElevation(m.getCenter())>60 &&
      m.getLayer("vicmap-distance-end") && m.queryRenderedFeatures({layers:["vicmap-distance-end"]}).length;
  });
  // The grade labels and the edge marker used to hide one another when the
  // map turned. Check the real paths, not just the label centres.
  const bearing=await page.evaluate(()=>window.__addrMap.getBearing());
  for(const angle of [0,90,180,270,315,bearing]){
    await page.evaluate(angle=>{window.__addrMap.setBearing(angle);},angle);
    await checkGap("vicmap-distance",6.5);
    await checkGap("property-pin-distance",7);
    const labels=await checkSlopeLabels(page,angle);
    if(angle===bearing)for(const title of ["A 104.0 m","B 100.2 m","35.9 m"])assert(labels.includes(title),title+" missing");
  }
  await shot("cambridge-detail-small");
  // The folded panel increases canvas height during the camera animation.
  // An immediate close must agree with the shared link, while a later
  // resize must leave the user's own view where they put it.
  const camera=async()=>{
    await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
    await page.waitForFunction(()=>!window.__addrMap.isMoving());
    return page.evaluate(()=>{
      const m=window.__addrMap,{lat,lng}=m.getCenter();
      return [lat,lng,m.getZoom(),m.getBearing()].map(v=>v.toFixed(6));
    });
  };
  const initial=await camera();
  await click(".address-handle");
  await click(panel,"Clear selection");
  await scroll(quick(street[0]));
  await camera();
  assert.deepEqual(await choices(),cambridgeChoices);
  await shot("shortcuts-map-small");
  await page.tap(quick(street[0]));
  await click(".address-handle");
  await text(".address-handle","35.9 m from pin, Cambridge Road");
  assert.deepEqual(await camera(),initial,"Closing during a fit changed the viewpoint");
  await checkGap("vicmap-distance",6.5);
  await checkSlopeLabels(page,bearing);
  await page.evaluate(()=>window.__addrMap.panBy([44,18],{duration:0}));
  const manual=await camera();
  assert.notDeepEqual(manual,initial);
  await click(".address-handle");
  await camera();
  await click(".address-handle");
  assert.deepEqual(await camera(),manual,"Opening the panel discarded a manual pan");
  await click(".address-handle");
  await click(panel,"Fit 120 m");
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    return !m.getSource("vicmap-distance") && !m.isMoving() && m.getZoom()<17;
  });
  assert.equal(params().get("vicmapFeature"),null);
  assert.equal(params().get("addressUuid"),local);
  await atPin(29790,local,106,["Parcel 3228117 contains the pin"]);
  await show("cambridge-small");
  await scroll(quick(street[0]));
  assert.deepEqual(await choices(),cambridgeChoices);
  await shot("shortcuts-plan-small");
  await page.tap(quick(street[0]));
  await text(selected,"35.9 m from pin");
  const openMap="[data-vicmap-map]";
  assert.equal(await page.$eval(openMap,e=>e.href),await page.$eval(plan+" > a",e=>e.href));
  assert(await page.$eval(openMap,e=>{
    const r=e.getBoundingClientRect();
    return r.height>=44 && e.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));
  }),"The map link should be reachable without scrolling back to the plan");
  await shot("road-small");
  await page.tap(openMap);
  await active(street[0]);
  await text(".address-handle","35.9 m from pin, Cambridge Road");
  assert.equal(params().get("vicmapFeature"),street[0]);
  assert.equal(params().get("vicmapVersion"),version);
  await atPin(29459,"3cd39183-3794-4053-a569-f82def028c2c",193,["Parcel 215743644 contains the pin"]);
  await show("dense-small");
  assert.deepEqual(errors,[]);
  console.log("Verified both Cambridge pins, whole layers, record links, 3D, coverage gaps and overlapping parcels.");
} catch(error){
  console.error(page.url(),await page.evaluate(()=>({
    panel:document.querySelector("[data-surroundings]")?.innerText.slice(0,420),
    map:!!window.__addrMap,roof:window.__addrMap?.getLayer("real-roof-3d")?.implementation?.selected?.address.uuid,
  })).catch(()=>null),errors);
  await shot("unexpected").catch(()=>{});
  throw error;
}finally{
  await close();
}
