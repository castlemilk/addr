import assert from "node:assert/strict";

// Run as part of the terrain journey with the optional public Position file.
export async function verifySurveyMarks({page,open,click,paint,wait,shot,textClick,receive,cambridge,explore}) {
  const region='[aria-label="Survey control"]';
  const control=region+" input";
  const near='[data-mark-choice="52349974"]';
  const further='[data-mark-choice="52351907"]';
  const marker='[data-mark-ufi="52351907"]';
  const record='[data-mark-record="52351907"]';
  const count=()=>page.$$eval("[data-mark-ufi]",nodes=>nodes.length);
  const param=key=>new URL(page.url()).searchParams.get(key);
  const text=s=>page.$eval(s,e=>e.innerText);
  const scroll=s=>page.$eval(s,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  const idle=async()=>{
    await page.waitForFunction(()=>{
      const m=window.__addrMap;
      const source=m?.getTerrain()?.source;
      return source && !m.isMoving() && m.isSourceLoaded(source) && m.queryTerrainElevation(m.getCenter())>60 &&
        document.querySelector(".map-stage")?.dataset.terrain==="ready";
    });
    await paint();
  };
  const checkCamera=async({lon,lat})=>{
    await idle();
    const result=await page.$eval(marker,(el,{lon,lat})=>{
      const stage=document.querySelector(".map-stage").getBoundingClientRect();
      const r=el.getBoundingClientRect();
      const point=document.querySelector(".map-mark-info");
      const p=window.__addrMap.project([lon,lat]);
      const projection=Math.hypot(r.left-stage.left+r.width/2-p.x,r.top-stage.top+r.height/2-p.y);
      // A pitched camera can put a point above the screen centre as terrain arrives.
      const x=p.x/stage.width, y=p.y/stage.height;
      const popup=point.closest(".map-inspection").getBoundingClientRect();
      const overlays=[...document.querySelectorAll(".map-toolbar button,.model-dock button")];
      const blocked=overlays.filter(button=>{
        const b=button.getBoundingClientRect();
        return b.width && b.left<popup.right && b.right>popup.left && b.top<popup.bottom && b.bottom>popup.top;
      });
      return {x,y,projection,blocked:blocked.length,clipped:point.scrollHeight-point.clientHeight};
    },{lon,lat});
    assert(result.projection<1.5,"Marker disagrees with its surveyed location "+JSON.stringify(result));
    assert(Math.abs(result.x-.5)<.1 && Math.abs(result.y-.5)<.1,
      "The linked mark must be in the central part of the map "+JSON.stringify(result));
    assert.equal(result.blocked,0,"The popup must leave the map controls accessible");
    assert(result.clipped<=1,"The compact height reading must fit");
  };
  const inspect=async()=>{
    await page.waitForFunction(()=>document.querySelector(".map-mark-info")?.textContent.includes("52351907"));
    await wait(record);
    assert.equal(param("markUfi"),"52351907");
    assert.match(await text(record),/Spirit levelling/);
    assert.match(await text(record),/Levelled/);
    assert.match(await text(".map-mark-info"),/Levelled/);
    assert.match(await text(record),/111\.37 m AHD/);
    assert.match(await text(record),/Offset unknown/);
    await idle();
    assert.equal(await page.$eval(marker,el=>el.getAttribute("aria-current")),"true");
  };
  await page.setViewport({width:1440,height:960,isMobile:false,hasTouch:false});
  const withHydro=process.env.ADDR_EXPECT_HYDRO==="1";
  await open(cambridge+"&unrelated=discard&treeSurvey=1"+(withHydro?"&hydroLayers=hydrants":""));
  await wait(control);
  if (withHydro) await wait('[data-hydro-point="77486038"]');
  assert.equal(await count(),0);
  await click(control);
  await wait(near);
  await wait(marker);
  assert.equal(await count(),2);
  assert.equal(param("surveyMarks"),"1");
  await scroll(region);
  await textClick(region+" button","Fit all");
  await idle();
  const exported=JSON.parse(await receive("addr-29790-survey-marks.json",()=>textClick(region+" button","Save marks")));
  assert.equal(exported.marks.length,2);
  const b=exported.marks[1];
  assert.equal(b.ufi,52351907);
  assert.equal(b.heightAhdM,111.62);
  assert.deepEqual(exported.marks.map(m=>[m.smesSymbol,m.heightClass]),[["SST","estimated"],["SCT","levelled"]]);
  assert.equal(b.terrainAhdM,111.37);
  assert(!("groundToMarkM" in b));
  const error=await page.$eval(marker,(el,{lon,lat})=>{
    const m=window.__addrMap;
    const p=m.project([lon,lat]), c=m.getCanvas().getBoundingClientRect(), r=el.getBoundingClientRect();
    return Math.hypot(p.x-r.left+c.left-r.width/2,p.y-r.top+c.top-r.height/2);
  },b);
  assert(error<1.5,"Survey marker screen error "+error);
  await page.focus(marker);
  await page.keyboard.press("Enter");
  await inspect();
  await checkCamera(b);
  await click(record+" summary");
  await scroll(region);
  await shot("survey-mark");
  // Avoid touching the system clipboard. Only public display settings travel with the link.
  await page.evaluate(()=>Object.defineProperty(navigator,"clipboard",{configurable:true,value:{
    writeText:async text=>{window.copiedMarks=text;},
  }}));
  await click('[aria-label="Copy property link"]');
  await page.waitForFunction(()=>!!window.copiedMarks);
  const link=new URL(await page.evaluate(()=>window.copiedMarks));
  assert(!link.searchParams.has("unrelated"));
  for (const key of ["treeSurvey","elevation","surveyMarks"]) assert.equal(link.searchParams.get(key),"1");
  assert.equal(link.searchParams.get("markUfi"),"52351907");
  assert.equal(link.searchParams.get("hydroLayers"),withHydro?"hydrants":null);
  await page.evaluate(()=>sessionStorage.clear());
  await open(link.href);
  await inspect();
  if (withHydro) await wait('[data-hydro-point="77486038"]');
  await page.reload({waitUntil:"domcontentloaded"});
  await inspect();
  await checkCamera(b);
  await click(control);
  assert.equal(await count(),0);
  assert.equal(param("markUfi"),null);
  assert.equal(param("surveyMarks"),null);
  assert.equal(await page.$(".map-feature-info"),null);
  await open(cambridge+"&surveyMarks=1&markUfi=52392202");
  await wait(region+" [role=status]");
  assert.match(await text(region),/linked mark is unavailable/);
  assert.equal(await page.$(".map-mark-info"),null);
  assert.equal(await page.$eval(near,e=>e.getAttribute("aria-pressed")),"true");
  await open("/map?address=51696510&addressUuid=vicmap-addr-51696510&surveyMarks=1");
  await wait(region+" [role=status]");
  assert.match(await text(region),/No qualifying marks/);
  assert.equal(await count(),0);

  // Two independent marks at Maroondah Highway are less than half a metre apart.
  await open("/map?address=425118297&addressUuid=vicmap-addr-425118297&surveyMarks=1");
  for (const ufi of ["52392202","52446185"]) {
    await click('[data-mark-choice="'+ufi+'"]');
    await page.waitForFunction(ufi=>document.querySelector(".map-feature-info")?.innerText.includes(ufi),{},ufi);
    assert.equal(param("markUfi"),ufi);
    assert.match(await text(".map-mark-info"),/Estimated · 23/);
  }
  // A shared lot has no elevation profile. The mark itself still has full terrain support.
  await open("/explore?address=51341104&addressUuid=vicmap-addr-51341104&layer=elevation");
  await textClick(".ex-insights summary","Survey marks · 1 within 250 m");
  await wait('[data-mark-record="52351966"]');
  assert.match(await text(".ex-insights"),/Lot profile unavailable/);
  assert.match(await text(".ex-insights"),/111\.77 m AHD/);
  assert.doesNotMatch(await text(".ex-insights"),/Profile CSV/);
  // The lot may be much larger than the distance between the two points.
  // Check the pin, the chosen mark and the gap stay inside the drawing, clear of controls.
  const checkPlan=async(ufi,distance)=>{
    await wait('[data-plan-mark="'+ufi+'"]');
    await paint();
    assert.equal(param("markUfi"),String(ufi));
    const frame=await page.$eval(".ex-plan",el=>{
      const rect=e=>e.getBoundingClientRect();
      const box=rect(el);
      const controls=[...el.querySelectorAll(".ex-tools,.ex-scale,.ex-zoom,.ex-north,.ex-tag,.ex-credit")].map(rect);
      const pts=[...el.querySelectorAll("[data-plan-pin],[data-plan-mark],[data-plan-distance]")].map(rect);
      return {count:pts.length,visible:pts.every(a=>a.width>0 && a.left>box.left && a.right<box.right && a.top>box.top && a.bottom<box.bottom &&
        !controls.some(b=>b.bottom>a.top && b.top<a.bottom && b.left<a.right && b.right>a.left)),
        distance:el.querySelector("[data-plan-distance]")?.textContent};
    });
    assert.deepEqual(frame,{count:3,visible:true,distance});
  };
  await checkPlan(52351966,"42.4 m");
  await click('.ex-plan [aria-label="Fit site"]');
  await wait('.ex-plan [aria-label="Fit pin and mark"]');
  await wait(".ex-plan canvas[data-streets]");
  assert.equal(await page.$("[data-plan-distance]"),null);
  await click('.ex-plan [aria-label="Fit pin and mark"]');
  await checkPlan(52351966,"42.4 m");
  await page.reload({waitUntil:"domcontentloaded"});
  await checkPlan(52351966,"42.4 m");
  await wait('[data-mark-record="52351966"]');
  await shot("survey-no-lot-profile");
  await click('.ex-insights a[href*="markUfi=52351966"]');
  await wait('[data-mark-record="52351966"]');
  await page.waitForFunction(()=>document.querySelector(".map-mark-info")?.innerText.includes("Level-adjusted"));
  await click('[data-mark-record="52351966"] summary');
  await scroll(region);
  assert.match(await text(region),/0\.017 m/);
  assert.match(await text(region),/ASCT/);
  assert.match(await text(region),/111\.77 m AHD/);
  await shot("survey-level-adjusted");
  await textClick(region+" a","Show on plan");
  await checkPlan(52351966,"42.4 m");
  await textClick(".ex-insights summary","Survey marks · 1 within 250 m");
  await page.waitForFunction(()=>!location.search.includes("markUfi") && !document.querySelector("[data-plan-mark]"));
  await page.setViewport({width:320,height:724,isMobile:true,hasTouch:true});
  // Closest pair, long label near the zoom buttons, and furthest pair with unsupported ground.
  for(const [id,ufi,metres] of [[54577597,52472367,"8.6 m"],[51237813,52446185,"62.3 m"],[423771089,52338630,"250.0 m"]]){
    await open("/explore?address="+id+"&addressUuid=vicmap-addr-"+id+"&layer=elevation&markUfi="+ufi);
    await checkPlan(ufi,metres);
    if(ufi===52338630) assert.match(await text('[data-mark-record="52338630"]'),/Estimated ground\s*Unavailable/);
  }
  await open(explore);
  await textClick(".ex-insights summary","Survey marks · 2 within 250 m");
  await checkPlan(52349974,"52.1 m");
  await click(further);
  await wait(record);
  await checkPlan(52351907,"211.4 m");
  await wait(".ex-plan canvas[data-streets]");
  await textClick(".ex-insights button","View plan");
  assert(await page.$eval(".ex-plan",el=>el.getBoundingClientRect().top>=0 && el.getBoundingClientRect().bottom<=innerHeight));
  await shot("survey-mark-mobile-plan");
  await textClick(".ex-plan button","Aerial");
  await page.waitForFunction(()=>document.querySelector(".ex-credit")?.textContent.includes("Partial aerial"));
  await checkPlan(52351907,"211.4 m");
  await textClick(".ex-plan button","Plan");
  await wait(".ex-plan canvas[data-streets]");
  await scroll(record);
  await shot("survey-mark-phone");
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await textClick(".ex-insights a","Show on map");
  await wait(marker);
  await wait(".map-mark-info");
  await checkCamera(b);
  assert.match(await text(".map-mark-info"),/111\.62 m AHD/);
  await shot("survey-mark-mobile-pin");
  await page.tap(".address-handle");
  await inspect();
  assert(await page.$eval(".map-mark-info",el=>!el.getClientRects().length));
  const visible=await page.$eval(record,el=>{
    const r=el.getBoundingClientRect();
    return r.top>=document.querySelector(".address-handle").getBoundingClientRect().bottom && r.bottom<=innerHeight;
  });
  assert(visible,"Show the chosen height in the expanded property panel");
  await shot("survey-mark-mobile-map");
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.setViewport({width:320,height:568,isMobile:true,hasTouch:true});
  await open(cambridge+"&treeSurvey=1&surveyMarks=1&markUfi=52351907");
  await wait(".map-mark-info");
  await checkCamera(b);
  await shot("survey-mark-small");
  console.log("Verified survey height separation, keyboard picking, close records, empty window, JSON, reload and touch.");
}
