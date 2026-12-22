import assert from "node:assert/strict";

export async function verifyStreetSearch({tab,get,go,wait,shown,action,click,read,download,shot,params,byName,frame}) {
  const entry="/explore?view=sites&panel=filters";
  const filters="streetName=CAMBRIDGE+ROAD&minGrade=10&canopyBelow=15";
  const expected=await get("/sites?"+filters+"&overview=ids&limit=20");
  assert.equal(expected.totals.sites,15);
  const textarea="aside textarea";
  async function fill(selector,text) {
    await wait(selector);
    await tab.$eval(selector,(field,value)=>{
      Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field),"value").set.call(field,value);
      field.dispatchEvent(new Event("input",{bubbles:true}));
    },text);
    await frame();
  }
  const fields=()=>tab.$eval("aside form",form=>Object.fromEntries(new FormData(form)));
  await go(entry);
  await wait(textarea);
  await shot("question-start");
  await action("Use example");
  const blocked=()=>tab.$eval("aside form [type=submit]",button=>button.disabled);
  assert.equal(await blocked(),true);
  await action("Review filters");
  assert.equal(await blocked(),false);
  await shown("aside","Review the new values");
  const form=await fields();
  assert.equal(form.streetName,"Cambridge Road");
  assert.equal(form.canopyBelow,"15");
  assert.equal(form.minGrade,"10");
  assert.equal(params().get("streetName"),null);
  await shown("main h1 + p","9,917 sites");
  await shot("question-preview");
  await fill(textarea,"Find sites on Cambridge Road with no flood risk");
  await action("Review filters");
  await shown("aside [role=alert]","no flood risk");
  assert.deepEqual(await fields(),form);
  assert.equal(params().get("streetName"),null);
  await shot("question-refused");
  assert.equal(await blocked(),true);
  await action("Clear question");
  assert.equal(await blocked(),false);
  assert.deepEqual(await fields(),form);
  await fill(textarea,"Which sites on Cambridge Rd have slope at least 10% and tree canopy under 12%?");
  await tab.focus(textarea);
  await tab.keyboard.press("Enter");
  await shown("aside","Review the new values");
  assert.equal((await fields()).canopyBelow,"12");
  await fill("aside [name=canopyBelow]","15");
  await action("Apply filters");
  await shown("aside","1–15 of 15 sites");
  for (const [name,value] of new URLSearchParams(filters)) assert.equal(params().get(name),value);
  assert(!tab.url().includes("Which"));
  await shot("question-results");
  await tab.reload({waitUntil:"domcontentloaded"});
  await shown("aside","1–15 of 15 sites");
  await action("Export");
  await shown("aside","Use this selection in code");
  const geo=JSON.parse(await download("Site outlines",/-geojson-15\.geojson$/));
  assert.equal(geo.selection.streetName,"CAMBRIDGE ROAD");
  assert.deepEqual(geo.features.map(f=>f.properties.site_key),expected.results.map(s=>s.key));
  assert(geo.features.every(f=>f.properties.linked_streets.includes("CAMBRIDGE ROAD")));
  await byName("aside summary","MCP tool call");
  const tool=JSON.parse(await read("aside pre"));
  assert.equal(tool.arguments.street_name,"CAMBRIDGE ROAD");
  assert.equal(tool.arguments.min_grade,10);
  assert.equal(tool.arguments.canopy_below,15);
  const link=await tab.$eval('aside a[href*="/api/v1/sites"]',e=>new URL(e.href).search);
  assert.deepEqual((await get("/sites"+link)).results.map(row=>row.key),expected.results.map(s=>s.key));
  await action("Results");
  await shown("aside","1–15 of 15 sites");
  const page="[data-compare-sun]";
  const requests=[];
  let fail=true;
  const intercept=req=>{
    const u=new URL(req.url());
    if (u.pathname.endsWith("/model") && u.searchParams.has("includeSun")) {
      requests.push(u.pathname);
      if (requests.length===2 && fail) {
        fail=false;
        return req.respond({status:503,contentType:"application/json",body:'{"message":"Test outage"}'});
      }
    }
    return req.continue();
  };
  await tab.setRequestInterception(true);
  tab.on("request",intercept);
  try {
    await action("Compare roof sun",true);
    await shown(page+" [role=alert]","paused");
    assert.equal(requests.length,2);
    await shot("street-sun-retry");
    await byName(page+" button","Retry");
    await wait('[data-compare-sun="complete"]');
    await shown(page,"5 of 15 sites have an estimate");
    assert.equal(requests.length,16);
    assert.equal(requests[1],requests[2]);
    assert.equal(new Set(requests).size,15);
    const markers=await tab.$$eval("[data-sun-site]",rows=>rows.map(a=>Number(a.dataset.sunSite)));
    assert.deepEqual(markers.toSorted((a,b)=>a-b),expected.matchedIds);
    assert.equal(markers[0],53123881);
    const readout='[data-sun-site="53123881"]';
    const roof=await get("/properties/vicmap-addr-53123881/model?includeSun=true");
    const july=roof.sunlight.facets.reduce((a,f)=>a+f.winter.areaM2.slice(8).reduce((x,y)=>x+y),0);
    await shown(readout,july.toFixed(1)+" m²");
    await shown('[data-sun-site="53758012"]',"Shared roof");
    assert.equal(await tab.$('[data-sun-site="53758012"] strong'),null);
    await shot("street-sun");
    await action("15 Jan");
    await shown(readout,"643.3 m²");
    await byName(page+" label","Include tree crowns");
    assert.equal(requests.length,16);
    const contents=await download("Comparison CSV",/^addr-sunlight-page-\d+\.csv$/);
    assert.equal(contents.trim().split(/\r?\n/).length,16);
    assert(contents.includes('"15 January","excluded",4,'));
    assert(contents.includes("No selected roof"));
    assert(contents.includes("supported terrain and scan buffer"));
    assert(contents.includes(expected.release.version));
    assert(contents.includes('"site_key","site_address_pfis"'));
    for (const row of expected.results) assert(contents.includes('"'+row.key+'"'));
    const roofLink=await tab.$eval(readout,a=>a.href);
    const p=new URL(roofLink).searchParams;
    assert.equal(p.get("roofStudy"),"sun");
    assert.equal(p.get("roofTrees"),"off");
    assert.equal(p.get("roofSeason"),"summer");
    const originalWidth=tab.viewport().width;
    await tab.setViewport({width:320,height:760});
    await tab.$eval(page,e=>e.scrollIntoView({block:"start"}));
    await shot("street-sun-320");
    await tab.setViewport({width:originalWidth,height:960});
    await action("Site results");
    assert.equal(await tab.$(page),null);
  } finally {
    tab.off("request",intercept);
    await tab.setRequestInterception(false);
  }
  for (const width of [390,320]) {
    await tab.setViewport({width,height:780,isMobile:true,hasTouch:true});
    await go(entry);
    await wait(textarea);
    await fill(textarea,"Kipling Avenue with flood planning controls");
    await action("Review filters");
    await shown("aside","Review the new values");
    await shot("question-"+width,true);
    await action("Apply filters");
    await shown("aside","1–20 of 40 sites");
    await shot("question-results-"+width);
  }
  await tab.setViewport({width:1440,height:960,isMobile:false,hasTouch:false});
  await go(entry+"&streetName=Cambridge+Road");
  await wait('aside input[name=streetName]');
  await fill('aside input[name=streetName]',"Invented Street");
  await action("Apply filters");
  assert.equal(params().get("streetName"),"Cambridge Road");
  assert.equal(await tab.$eval('aside input[name=streetName]',field=>field.validity.customError),true);
  await go("/explore?view=sites&streetName=Cambridge+Road&minGrade=999&panel=results");
  await shown("aside","No matching sites");
  await go("/explore?view=sites&streetName=Cambridge+Road&panel=results");
  await shown("aside","1–20 of 262 sites");
  await click('button[aria-label="Next results"]');
  await shown("aside","21–40 of 262 sites");
  await action("Compare roof sun",true);
  await action("Stop comparison");
  await click('button[aria-label="Previous results"]');
  await shown("aside","1–20 of 262 sites");
  assert.equal(await tab.$(page),null);
  console.log("Verified editable street queries, refusal, all result IDs, exports, sunlight by page, retry, mobile and stop.");
}
