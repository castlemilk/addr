// Follow an address that belongs to a different catchment than the first
// address on its lot. Exercise the map, the share list and the API replay.
import assert from "node:assert/strict";

export async function verifyDrainage({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame}) {
  const address=id=>"/explore?view=design&tool=water&address="+id+"&addressUuid=vicmap-addr-"+id;
  const path=id=>"/api/v1/properties/vicmap-addr-"+id+"/design?waterContext=map";
  const {water,utilities}=await (await fetch(base+path(425155761))).json();
  const plan='[aria-label="Drainage plan"]';
  const shares="[data-water-part]";
  const assets="[data-water-asset]";
  const examples='select[aria-label="Drainage examples"]';
  const locate=id=>wait(plan+' [data-pin="'+id+'"]');
  const mapReady=async id=>{
    await locate(id);
    await wait("[data-drainage] canvas");
    await frame();
  };
  const goTop=async()=>{await tab.evaluate(()=>window.scrollTo(0,0));await frame();};
  const counts=selector=>tab.$$eval(selector,n=>n.length);
  const zoom=()=>tab.$eval(plan,e=>Number(e.dataset.scale));
  const overlay=name=>click('input[aria-label="'+name+'"]');
  const choose=async id=>{ await tab.select(examples,String(id));await mapReady(id); };
  await tab.setViewport({width:1440,height:970});
  await go(address(425155761));
  if (!water.available) {
    await shown("main","Drainage map unavailable");
    assert.equal(await counts(shares),0);
    assert.doesNotMatch(await read("main"),/Brushy Creek|No features found/);
    await shot("drainage-absent");
    await action("Site design");
    await wait('[aria-label="Design tools"]');
    if (!utilities.available) assert.doesNotMatch(await read("main"),/Drainage map/);
    return;
  }
  await mapReady(425155761);
  assert.equal(await counts(shares),4);
  const names=await tab.$$eval(shares,els=>els.map(n=>n.innerText));
  assert.equal(names.filter(n=>n.includes("At pin")).length,1);
  assert.match(names[2],/Brushy Creek \(Upper\)/);
  for (const [index,c] of water.catchments.entries()) {
    assert.ok(names[index].includes(c.percent.toFixed(2)+"%"));
    assert.ok(await counts(plan+' path[data-pick="'+c.sourceId+'"]'));
  }
  const save=async (id,scope)=>JSON.parse(await download("GeoJSON","addr-"+id+"-"+scope+".geojson"));
  const file=await save(425155761,"catchments");
  assert.deepEqual(file.features.map(f=>f.geometry),water.catchments.map(c=>c.geometry));
  assert.deepEqual(file.features.map(f=>f.properties.site_percent),water.catchments.map(c=>c.percent));
  assert.ok(file.features.every(f=>f.properties.sitePfi===423893630 && f.properties.addressPfi===425155761));
  assert.equal(file.features.filter(f=>f.properties.at_pin)[0].properties.source_id,"1028");
  assert.deepEqual(file.sources.map(s=>s.layer),["mw_drain_catchments"]);
  assert.doesNotMatch(JSON.stringify(file),/utilities|sewer|private study|proposal|observations/i);
  const saved=await zoom();
  await shot("drainage",true);
  const pinX=()=>tab.$eval(plan+" [data-pin] circle",el=>el.cx.baseVal.value);
  const initialX=await pinX();
  assert.ok(await tab.$eval(plan,e=>{e.focus();return document.activeElement===e;}));
  await tab.keyboard.press("ArrowLeft");await frame();
  assert.ok(await pinX()>initialX);
  await tab.keyboard.press("Home");await frame();
  assert.equal(await pinX(),initialX);
  const [x,y]=await tab.$eval(plan,e=>{
    const r=e.getBoundingClientRect();
    return [r.left+.3*r.width,r.top+.41*r.height];
  });
  await tab.mouse.move(x,y);await tab.mouse.down();
  await tab.mouse.move(x-50,y+15,{steps:6});await tab.mouse.up();await frame();
  assert.ok(Math.abs(initialX-(await pinX())-50)<2);
  await click('[aria-label="Reset map"]');
  await click('[aria-label="Zoom in"]');
  assert.ok(await zoom()>saved);
  await click('[aria-label="Reset map"]');
  assert.equal(await zoom(),saved);
  const label=plan+' g[data-pick="837"] circle[data-label]';
  // A badge can sit outside a narrow strip. Its leader must terminate
  // inside the exact clipped part it identifies.
  const placed=await tab.$$eval(plan+" g[data-pick]",items=>items.map(group=>{
    const anchor=group.querySelector("circle");
    const shape=group.ownerSVGElement.querySelector('path[data-pick="'+group.dataset.pick+'"]');
    return shape.isPointInFill(new DOMPoint(anchor.cx.baseVal.value,anchor.cy.baseVal.value));
  }));
  assert.deepEqual(placed,[true,true,true,true]);
  await click(label);
  await wait('[data-water-part="837"][aria-pressed=true]');
  assert.ok(await zoom()>saved);
  await action("Whole site");
  await overlay("Flood planning");
  await wait('[data-overlay="planning"]');
  if (await tab.$('input[aria-label="1% AEP study"]:enabled')) {
    await overlay("1% AEP study");
    await wait('[data-overlay="study"]');
  }
  await shot("drainage-flood");
  await overlay("Catchments");
  assert.equal(await counts(plan+" path[data-pick]"),0);
  assert.ok(await tab.$('button[aria-label="Export catchments as GeoJSON"]:disabled'));
  await click('[data-water-part="971"]');
  await wait(plan+' path[data-pick="971"]');
  await shot("drainage-detail");
  await action("Within 150 m",true);
  assert.equal(await counts(assets),7);
  assert.match(await read(assets),/Brice Avenue R\/B/);
  await overlay("Retarding basins");
  assert.equal(await counts(assets),5);
  assert.equal(await counts('[data-layer="mw_retarding_basins"]'),0);
  const matching=await save(425155761,"nearby");
  assert.equal(matching.features.length,5);
  assert.doesNotMatch(JSON.stringify(matching),/mw_retarding_basins|sewer|proposal|observations/);
  for (const feature of matching.features) {
    const p=feature.properties;
    const row=water.nearby.find(a=>a.sourceId===p.source_id && a.layer===p.layer);
    assert.equal(p.distance_m,row.distanceM);
    assert.equal(p.distance_method,"GRS80 midpoint");
    assert.deepEqual(row.distanceLine.coordinates,[
      [p.site_nearest_lon,p.site_nearest_lat],[p.feature_nearest_lon,p.feature_nearest_lat],
    ]);
    assert.deepEqual(feature.geometry,row.paths[0]);
    assert.ok(p.url && p.credit && p.source_sha256.length===64 && p.reuse && p.source_date);
  }
  await overlay("Retarding basins");
  await click(assets);
  await wait(assets+'[aria-pressed=true]');
  await shot("drainage-basin",true);
  await action("Measure gap");
  const gap=plan+" [data-water-distance]";
  await wait(gap+" text");
  assert.equal(await tab.$eval(gap,e=>Number(e.dataset.waterDistance)),water.nearby[0].distanceM);
  assert.equal(await tab.$eval(gap+" text",e=>e.textContent),water.nearby[0].distanceM.toFixed(2)+" m");
  await shot("drainage-gap");
  await action("Full view");
  await click("details.ex-access summary");
  await shown("details.ex-access code","waterContext=map");
  await action("MCP");
  const snippet=JSON.parse(await read("details.ex-access code"));
  assert.equal(snippet.name,"get_site_design");
  assert.equal(snippet.arguments.water_context,"map");
  assert.equal(snippet.arguments.key,"vicmap-addr-425155761");
  await tab.select('[aria-label="Property data"]',"catchments");
  await shown("details.ex-access code",'"water_context": "summary"');
  await choose(423893630);
  assert.match(await read(shares),/At pin/);
  assert.match(await read(shares),/Mooroolbark Drain/);
  await tab.reload({waitUntil:"domcontentloaded"});
  await mapReady(423893630);
  await shot("drainage-linked");
  await choose(51341830);
  assert.equal(await counts(shares),5);
  await shot("drainage-five");
  await choose(50998763);
  await shown("aside","<0.01%");
  assert.match(await read("aside"),/>99.99%/);
  await shot("drainage-tiny");
  await choose(50999467);
  assert.equal(await counts(shares),1);
  assert.match(await read(shares),/Five Ways Drain/);
  assert.match(await read(shares),/100%/);
  await action("Within 150 m",true);
  await shown("aside","No features found");
  assert.ok(await tab.$('button[aria-label="Export checked water layers as GeoJSON"]:disabled'));
  await shot("drainage-empty");
  // A normal address search in this tool must update the map as well as the heading.
  await tab.type('input[role="combobox"]',"255 Cambridge Road");
  const result=await tab.waitForFunction(()=>Array.from(document.querySelectorAll('[role="option"]'))
    .find(el=>/255 CAMBRIDGE ROAD/i.test(el.innerText)));
  await result.asElement().click();
  await result.dispose();
  await mapReady(51341104);
  await action("Within 150 m",true);
  await wait(plan+' [data-layer="mw_waterways"]');
  assert.equal(await counts(assets),14);
  const full=await save(51341104,"nearby");
  assert.equal(full.features.length,14);
  assert.equal(new Set(full.features.map(f=>f.properties.layer)).size,4);
  await goTop();
  await shot("drainage-waterway",true);
  for (const name of ["Waterways","Retarding basins","Wetlands and lakes","Waterway structures"]) await overlay(name);
  await shown("aside","All matching features are hidden");
  assert.equal(await counts(assets),0);

  await go(address(51235764));
  await mapReady(51235764);
  await action("Within 150 m",true);
  const split=await save(51235764,"nearby");
  const channel=split.features.find(f=>f.id==="mw_waterways/3441");
  assert.equal(channel.geometry.type,"MultiLineString");
  assert.equal(channel.geometry.coordinates.length,2);
  assert.notDeepEqual(channel.geometry.coordinates[0].at(-1),channel.geometry.coordinates[1][0]);

  // The original service selection must survive a failed map fetch and retry.
  await go(address(425155761).replace("tool=water","tool=services&service=mw_drains_survey_2021%2F5232819"));
  const record='[data-service-record="mw_drains_survey_2021/5232819"]';
  await wait(record);
  await tab.setRequestInterception(true);
  let delayed;
  const intercept=req=>{
    if (!delayed && req.url().includes("waterContext=map")) {delayed=req;return;}
    return req.continue();
  };
  tab.on("request",intercept);
  try {
    await action("Drainage map");
    await shown("main","Reading drainage catchments");
    await shot("drainage-loading");
    if (!delayed) await tab.waitForRequest(req=>req.url().includes("waterContext=map"));
    assert.ok(delayed);
    await delayed.respond({status:503,contentType:"application/json",body:'{"message":"Test outage"}'});
    await shown("main [role=alert]","Drainage map unavailable");
    await shot("drainage-retry");
    await action("Retry");
    await mapReady(425155761);
  } finally {
    tab.off("request",intercept);
    await tab.setRequestInterception(false);
  }
  await action("Site design");
  await wait(record);
  assert.equal(params().get("tool"),"services");
  assert.equal(params().get("service"),"mw_drains_survey_2021/5232819");
  await go("/explore?view=sites&site=vicmap-addr-50998375&focus=site&detail=flood");
  await byName("aside a","Drainage map");
  await mapReady(50998375);
  for (const width of [390,320]) {
    await tab.setViewport({width,height:width===390?844:690,isMobile:true,hasTouch:true});
    await go(address(425155761));
    await mapReady(425155761);
    await shot("drainage-"+width,true);
    await action("Within 150 m",true);
    await click(assets);
    await goTop();
    await shot("drainage-asset-"+width,true);
  }
  console.log("Verified all catchment shares, address pins, local water layers, mobile and failure recovery");
}
