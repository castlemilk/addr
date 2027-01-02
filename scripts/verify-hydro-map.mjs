import assert from "node:assert/strict";
import {checkSlopeLabels,copyPropertyLink} from "./property-map-checks.mjs";

// Check rendered coordinates, clicks and keyboard activation on the actual
// MapLibre map. A wetland can have no building model at all.
export async function verifyHydroMap({tab,base,get,go,wait,shown,click,read,shot,params,byName,frame}) {
  const home="/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5";
  const taylor="/map?address=51696510&addressUuid=vicmap-addr-51696510";
  const control=".property-hydro";
  const toggle=control+" input";
  const row=control+" .property-hydro-row input";
  const points="[data-hydro-point]";
  const first='[data-hydro-point="77486038"]';
  const info=".map-feature-info";
  const count=selector=>tab.$$eval(selector,els=>els.length);
  const move=async text=>byName(".map-toolbar button",text);
  const settle=async()=>{
    await tab.waitForFunction(()=>{
      const m=window.__addrMap;
      return m?.getLayer("hydro-water") && m.isSourceLoaded("vicmap-hydro") && !m.isMoving();
    });
    await frame();
  };
  const selectPoint=async()=>{
    await shown(info,"UFI 77486038");
    await shown(info,"34.78 m");
    assert.equal(params().get("address"),"29790");
    const href=new URL(await tab.$eval(info+" a",a=>a.href));
    assert.equal(href.searchParams.get("hydroUfi"),"77486038");
    assert.equal(href.searchParams.get("tool"),"hydro");
    await click(".maplibregl-popup-close-button");
  };
  await tab.setViewport({width:1440,height:942,isMobile:false,hasTouch:false});
  const folded=async expected=>{
    await shown(".address-handle small",expected);
    assert(await tab.$eval(".address-handle small",el=>el.scrollWidth<=el.clientWidth+1));
  };
  // Shared links can name a different property release or a water file
  // that isn't installed here. Neither should crop an independent slope.
  const unavailable=async()=>{
    await tab.setViewport({width:320,height:795});
    await go(home+"&pinDistance=1&elevation=1&hydroLayers=hydrants&hydroUfi=77486038&hydroVersion="+"e".repeat(24));
    await folded("Water layer unavailable");
    await tab.waitForFunction(()=>{
      const m=window.__addrMap;
      return m?.getLayer("real-roof-3d")?.implementation?.installedGround && !m.isMoving() &&
        document.querySelector(".map-stage")?.dataset.terrain==="ready" && m.queryTerrainElevation(m.getCenter())>60 &&
        document.querySelector('[data-map-gap="property-pin-distance"]');
    });
    await frame();
    await checkSlopeLabels(tab,await tab.evaluate(()=>window.__addrMap.getBearing()));
    assert.equal(await count(points),0);
    assert.equal(await count('[data-map-gap="vicmap-hydro"]'),0);
    await shot("water-map-slope-unavailable");
  };
  const response=await fetch(base+"/api/v1/properties/29790/design?waterContext=hydro");
  let reads=0;
  const onRequest=r=>{if (r.url().includes("waterContext=hydro")) reads++;};
  tab.on("request",onRequest);
  await go(home);
  await wait(toggle);
  assert.equal(reads,0);
  assert.equal(await count(points),0);
  await click(toggle);
  if (!response.ok) {
    assert.equal(response.status,422);
    assert.notEqual(process.env.ADDR_EXPECT_HYDRO,"1");
    await wait(control+" [role=alert]");
    assert.equal(await count(points),0);
    await shot("water-map-unavailable");
    tab.off("request",onRequest);
    await unavailable();
    await tab.setViewport({width:1440,height:942});
    return;
  }
  const {water,hydroVersion}=await response.json();
  const gap='[data-map-gap="vicmap-hydro"]';
  const picker=control+' select[aria-label="Inspect water feature"]';
  const record=control+" [data-hydro-record]";
  const checkGap=async asset=>{
    const ufi=String(asset.vicmap.ufi);
    await shown(record,"UFI "+ufi);
    await settle();
    assert.equal(params().get("hydroUfi"),ufi);
    assert.equal(params().get("hydroVersion"),hydroVersion);
    assert.equal(await tab.$eval(picker,e=>e.value),ufi);
    const error=await tab.$eval(gap+" path:last-child",(path,ends)=>{
      const m=window.__addrMap, box=m.getCanvas().getBoundingClientRect();
      const matrix=path.getScreenCTM();
      return Math.max(...ends.map((xy,i)=>{
        const p=m.project(xy),q=path.getPointAtLength(i ? path.getTotalLength() : 0).matrixTransform(matrix);
        if(p.x<5 || p.y<5 || p.x>box.width-5 || p.y>box.height-5)return 1e6;
        return Math.hypot(q.x-box.left-p.x,q.y-box.top-p.y);
      }));
    },asset.distanceLine.coordinates);
    assert(error<.5,"Hydro endpoint drifted or outside frame, "+error+" px");
  };
  await wait(first);
  await settle();
  assert.equal(await count(points),10);
  assert.equal(reads,1);
  async function alignment() {
    const xy=water.nearby.find(a=>a.vicmap.ufi===77486038).paths[0].coordinates;
    const error=await tab.$eval(first,(el,xy)=>{
      const m=window.__addrMap;
      const {x,y}=m.project(xy), origin=m.getCanvas().getBoundingClientRect(), b=el.getBoundingClientRect();
      return Math.hypot(b.x+b.width/2-origin.x-x,b.y+b.height/2-origin.y-y);
    },xy);
    assert.ok(error<1.5,"Hydrant offset "+error+" px");
  }
  await tab.waitForFunction(()=>window.__addrMap?.getLayer("real-roof-3d")?.implementation?.models?.layers.length>0);
  await settle();
  await alignment();
  await click(first);
  await shown(info,"Hydrant");
  await shot("water-map-3d-point");
  await selectPoint();
  await tab.focus(first);
  await tab.keyboard.press("Enter");
  await selectPoint();
  const houseNumber=".map-selected-number";
  await shown(houseNumber,"27");
  const hydrant=water.nearby.find(a=>a.vicmap.ufi===77486038);
  assert.notDeepEqual(hydrant.distanceLine.coordinates[0],[145.3125228881836,-37.79043960571289]);
  await click(first);
  await byName(info+" button","Measure from site");
  await checkGap(hydrant);
  await shown("[data-hydro-distance]","34.78 m");
  assert.equal(await count(first+"[aria-current]"),1);
  assert.equal(await read(houseNumber),"27");
  await shot("water-map-site-gap");
  await click(row);
  assert.equal(params().get("hydroUfi"),null);
  assert.equal(await count(gap),0);
  assert.equal(await count(points),0);
  assert.equal(params().get("hydroVersion"),hydroVersion);
  assert.equal(await read(houseNumber),"27");
  await click(row);
  await wait(first);
  assert.equal(reads,1,"Visibility switches must reuse the loaded water map");
  tab.off("request",onRequest);
  await byName(control+" button","Fit features");
  await settle();
  await alignment();
  assert.ok(await tab.evaluate(()=>window.__addrMap.getPitch()>0));
  await shot("water-map-fit");
  await move("2D");
  await tab.waitForFunction(()=>window.__addrMap.getPitch()===0);
  await settle();
  await alignment();
  await move("Satellite");
  await settle();
  assert.equal(await count(points),10);
  await alignment();
  await shot("water-map-satellite");
  await tab.select(picker,String(hydrant.vicmap.ufi));
  await checkGap(hydrant);
  await click(control+" .property-explore a");
  await shown("button[data-water-asset][aria-pressed=true]","UFI 77486038");
  await byName("main a","Show on map",true);
  await checkGap(hydrant);
  await tab.reload({waitUntil:"domcontentloaded"});
  await checkGap(hydrant);
  const saved=await copyPropertyLink(tab);
  assert.equal(saved.searchParams.get("hydroUfi"),"77486038");
  assert.equal(saved.searchParams.get("hydroVersion"),hydroVersion);
  await go(saved.pathname+saved.search);
  await checkGap(hydrant);
  const other=water.nearby.find(r=>r.layer==="hydrants" && r.distanceM>100);
  await tab.select(picker,String(other.vicmap.ufi));
  await checkGap(other);
  await byName(control+" button","Clear record");
  assert.equal(params().get("hydroUfi"),null);
  assert.equal(await count(gap),0);

  // Keep the layer visible on a new property, without carrying a previous
  // site's selected record or distance onto the new lot.
  await tab.select(picker,"77486038");
  await checkGap(hydrant);
  const search='input[role="combobox"]';
  await tab.focus(search);
  await tab.$eval(search,e=>e.select());
  await tab.keyboard.press("Backspace");
  await tab.keyboard.sendCharacter("32 Sheldon Ave");
  await tab.waitForFunction(()=>Array.from(document.querySelectorAll('form[role="search"] [role="option"]'))
    .some(o=>o.textContent.toUpperCase().includes("32 SHELDON AVENUE")));
  await tab.keyboard.press("Enter");
  await tab.waitForFunction(()=>document.querySelector(".address-top h1, .property-title h1")?.textContent.toUpperCase()==="32 SHELDON AVENUE");
  await settle();
  assert.equal(params().get("addressUuid"),"vicmap-addr-50998190");
  assert.equal(params().get("hydroUfi"),null);
  assert.equal(await count(gap),0);
  assert.equal(await count(record),0);

  await go(taylor+"&hydroLayers=waterbodies&maxHydroDistanceM=0");
  await shown(control,"6,338.74 m²");
  await settle();
  assert.equal(await count(points),0);
  await byName(control+" button","Fit features");
  await settle();
  const district=await get("/properties/vicmap-addr-51696510/design?waterContext=hydro");
  const shapes=await tab.evaluate(async()=>(await window.__addrMap.getSource("vicmap-hydro").getData()).features);
  assert.equal(shapes.length,2);
  for (const feature of shapes) {
    const raw=district.water.nearby.find(f=>f.sourceId===feature.properties.sourceId);
    assert.equal(raw.layer,"waterbodies");
    assert.deepEqual(feature.geometry,raw.paths[0]);
  }
  const target=await tab.waitForFunction(()=>{
    const m=window.__addrMap,canvas=m.getCanvas(),r=canvas.getBoundingClientRect();
    for (let y=90;y<r.height-80;y+=12) for (let x=65;x<r.width-65;x+=12) {
      const [water]=m.queryRenderedFeatures([x,y],{layers:["hydro-water"]});
      if (water && document.elementFromPoint(x+r.x,y+r.y)===canvas) {
        return [x+r.x,y+r.y,water.properties.sourceId];
      }
    }
  });
  const [x,y,id]=await target.jsonValue();
  const expected=district.water.nearby.find(r=>r.sourceId===id);
  await tab.mouse.click(x,y);
  await shown(info,"UFI "+expected.vicmap.ufi);
  assert.equal(params().get("address"),"51696510");
  await shot("water-map-wetland");
  await click(info+" a");
  await shown("button[data-water-asset][aria-pressed=true]","UFI "+expected.vicmap.ufi);
  await byName("main a","Show on map",true);
  await shown(control,"6,338.74 m²");
  assert.equal(params().get("maxHydroDistanceM"),"0");
  assert.equal(params().get("addressUuid"),"vicmap-addr-51696510");
  assert.equal(params().get("hydroUfi"),String(expected.vicmap.ufi));
  await shown(record,"Touches or overlaps site");
  assert.equal(await count(gap),0);
  await tab.reload({waitUntil:"domcontentloaded"});
  await shown(control,"2 shown");
  await shown(record,"UFI "+expected.vicmap.ufi);
  await settle();
  await click('button[aria-label="Switch to dark map"]');
  await settle();
  await shot("water-map-dark");
  await byName(control+" button","Show all");
  await shown(control,"9 shown");
  await settle();
  await tab.waitForFunction(async()=>(await window.__addrMap.getSource("vicmap-hydro").getData()).features.length===9);
  await click(toggle);
  assert.equal(params().get("hydroLayers"),null);
  assert.equal(params().get("hydroUfi"),null);
  await tab.waitForFunction(()=>!window.__addrMap.getSource("vicmap-hydro") && !window.__addrMap.getLayer("hydro-water"));
  await tab.setViewport({width:320,height:795});
  await go(home+"&hydroLayers=hydrants&hydroUfi=77486038&maxHydroDistanceM=30");
  await folded("Water record unavailable");
  await click(".address-handle");
  await shown(control,"This record is unavailable");
  assert.equal(await count(gap),0);
  assert.equal(await count(record),0);
  await byName(control+" button","Clear record");
  assert.equal(params().get("hydroUfi"),null);
  await click(".address-handle");
  await folded("No water records in range");
  await unavailable();
  await click(".address-handle");
  await wait(control+" [role=alert]");
  await byName(control+" button","Use installed map");
  await wait(first);
  assert.equal(params().get("hydroUfi"),null);
  await click(".address-handle");
  await folded("10 water features shown");
  await click(".address-handle");
  await click(row);
  await click(".address-handle");
  await folded("Water features hidden");
  await click(".address-handle");
  await click(row);
  await click(".address-handle");
  await folded("10 water features shown");
  await tab.setViewport({width:390,height:844});
  await click(".address-handle");
  await shown(control,"34.78 m");
  await tab.$eval(control,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  await shot("water-map-phone");
  await tab.select(picker,"77486038");
  await click(".address-handle");
  await shown(".address-handle","Hydrant, 34.78 m from site");
  await checkGap(hydrant);
  await shot("water-map-phone-gap");
  assert.ok((await read(control)).includes("Hydrants"));
  if(process.env.ADDR_EXPECT_MOOROOLBARK_CONTEXT==="1"){
    // A delayed road response used to move the map a second time. Run the
    // same link in both response orders and require the same final camera.
    const {surroundings}=await get("/properties/29790/layers/surroundings?limit=1");
    const path=home+"&hydroLayers=hydrants&hydroUfi=77486038&hydroVersion="+hydroVersion+
      "&surroundings=all&vicmapFeature=tr_road.51137562&vicmapVersion="+surroundings.version+"&pinDistance=1&elevation=1";
    await tab.setViewport({width:320,height:795,isMobile:true,hasTouch:true});
    const delayed=async (pattern,other)=>{
      const cdp=await tab.createCDPSession();
      let held;
      cdp.on("Fetch.requestPaused",async({requestId})=>{
        if(!held)held=requestId;
        else await cdp.send("Fetch.continueRequest",{requestId});
      });
      await cdp.send("Fetch.enable",{patterns:[{urlPattern:"*/api/v1/properties/*"+pattern+"*"}]});
      try{
        await go(path);
        await tab.waitForFunction(id=>{
          const m=window.__addrMap;
          return m?.getLayer("real-roof-3d")?.implementation?.installedGround && !m.isMoving() &&
            document.querySelector('[data-map-gap="'+id+'"]');
        },{},other);
        assert(held,"Expected to hold "+pattern);
        await cdp.send("Fetch.continueRequest",{requestId:held});
      }finally{
        await cdp.send("Fetch.disable");
        await cdp.detach();
      }
      await tab.waitForFunction(()=>document.querySelectorAll("[data-map-gap]").length===3);
      await checkGap(hydrant);
      await tab.waitForFunction(()=>window.__addrMap?.getLayer("real-roof-3d")?.implementation?.selected?.address?.id===29790 &&
        [...document.querySelectorAll(".ground-marker")]
        .filter(n=>getComputedStyle(n).visibility==="visible").length===2);
      return tab.evaluate(()=>{
        const m=window.__addrMap,{lat,lng}=m.getCenter();
        return [lat,lng,m.getZoom(),m.getBearing()].map(v=>v.toFixed(6));
      });
    };
    const waterLast=await delayed("waterContext=hydro","vicmap-distance");
    assert.deepEqual(await delayed("/layers/surroundings","vicmap-hydro"),waterLast);
    const readings=await tab.$$eval(".address-handle .handle-gap",els=>els.map(el=>el.innerText));
    assert.deepEqual(readings,["35.9 m from pin","34.78 m from site"]);
    assert(await tab.$eval(".address-handle small",el=>el.scrollWidth<=el.clientWidth+1));
    await checkSlopeLabels(tab,waterLast.at(-1));
    await shot("water-map-combined");
    // At this width the street distance label fits again. Check it
    // doesn't squeeze out the uphill caption beside the water endpoint.
    await tab.setViewport({width:390,height:844});
    await go(path);
    await checkGap(hydrant);
    await tab.waitForFunction(()=>{
      const m=window.__addrMap;
      return document.querySelectorAll("[data-map-gap]").length===3 &&
        m?.getLayer("real-roof-3d")?.implementation?.installedGround && !m.isMoving() &&
        document.querySelector(".map-stage")?.dataset.terrain==="ready" && m.queryTerrainElevation(m.getCenter())>60;
    });
    await frame();
    const labels=await checkSlopeLabels(tab,await tab.evaluate(()=>window.__addrMap.getBearing()));
    assert(labels.includes("35.9 m"));
    await shot("water-map-combined-390");
  }
  await tab.setViewport({width:1440,height:942});
}
