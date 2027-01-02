import assert from "node:assert/strict";

export async function verifyStationWind({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame}) {
  const route="/explore?view=scenarios&scenario=wind&address=28756&bearing=45";
  const panel="#station-wind",result="[data-result=wind]";
  const from=direction=>`[data-wind-from="${direction}"]`;
  const station=id=>`[data-station="${id}99999"]`;
  const select=async(index,value)=>{
    const selector=panel+" label:nth-child("+index+") select";
    await wait(selector);
    await tab.select(selector,String(value));
    await frame();
  };
  const around=async(selector,name)=>{
    await tab.$eval(selector,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
    await shot(name);
  };
  const coverage=await fetch(base+"/api/v1/properties/28756/station-wind?hour=15");
  await tab.setViewport({width:1440,height:960,isMobile:false,hasTouch:false});
  await go(route+"#station-wind");
  await shown(result,"35.8%");
  if (!coverage.ok) {
    assert.equal(coverage.status,422);
    assert.notEqual(process.env.ADDR_EXPECT_WIND,"1");
    await shown(panel,"Retry observations");
    await click("[data-series=wind] summary");
    await click('[data-setting="0"]');
    await shown(result,"30.1%");
    return;
  }
  const {version}=await coverage.json();
  await shown(panel,"1,787 of 1,827 hours");
  await wait(station(958670)+"[aria-pressed=true]");
  await tab.waitForFunction(s=>{const y=document.querySelector(s).getBoundingClientRect().top;return y>=0 && y<=160;},{},panel);
  await shown(from(45),"6.2%");
  await shown(panel,"NE sector · 110 observations");
  await shown(from(45),"35.8%");
  await shown(from(0),"24.5%");
  await around(panel,"station-wind");
  await click('[data-rose="225"]');
  await shown(result,"10.2%");
  assert.equal(params().get("bearing"),"225");
  await tab.focus(station(958740));
  await tab.keyboard.press("Tab");
  assert.equal(await tab.evaluate(()=>document.activeElement.getAttribute("data-rose")),"0");
  await tab.keyboard.press("Enter");
  await shown(result,"30.1%");
  const bearing='[aria-label="Wind from"]';
  await tab.focus(bearing);
  await tab.keyboard.press("ArrowRight");
  await shown(panel,"Map at 1°");
  assert.equal(await tab.$('[data-wind-from][aria-pressed=true]'),null);
  assert(await tab.$('[data-rose="0"][aria-pressed=true]'));
  await click(from(45));
  await shown(result,"35.8%");
  await click('[aria-label="Scenario controls"] input[type="checkbox"]');
  await shown(from(45),"77.5%");
  await shown(result,"77.5%");
  await click(panel+" summary");
  await shown(panel,"718 of 1,717 hours");
  await shown(panel,"16 opposite");
  await click(station(948720));
  await shown(panel,"1,801 of 1,827 hours");
  await shown(panel,"512.9 m");
  await shown(panel,"561 m");
  await select(4,30);
  await shown(panel,"26 of 1,827 hours");
  await select(2,"summer");
  await select(3,2024);
  await shown(panel,"5 of 91 hours");
  await click(station(958740));
  await shown(panel,"24 of 91 hours");
  await around(panel,"station-hot");
  assert.equal(params().get("trees"),"false");
  await tab.reload({waitUntil:"domcontentloaded"});
  await shown(panel,"24 of 91 hours");
  await shown(from(45),"77.5%");
  await shown(from(45),"25%");
  const exported=await download("Station CSV",/^addr-station-wind-.*\.csv$/);
  assert.equal(exported.trim().split(/\r?\n/).length,25);
  assert(exported.includes(version) && exported.includes("percent_including_calm") && exported.includes("77.51"));
  await click(".ex-access summary");
  await tab.select('.ex-access [aria-label="Property data"]',"stationWind");
  await shown(".ex-access code","/station-wind?");
  const request=new URL(await read(".ex-access code"));
  assert.equal(request.searchParams.get("version"),version);
  const sample=await (await fetch(request)).json();
  assert.equal(sample.stations[2].count,24);
  await byName(".ex-access button","MCP");
  await shown(".ex-access code","get_station_wind");
  const call=JSON.parse(await read(".ex-access code"));
  assert.deepEqual(call.arguments,{key:sample.uuid,season:"summer",year:2024,hour:15,min_air_c:30,version});
  await select(1,0);
  await shown(panel,"No qualifying winds");
  assert.equal(await tab.$(from(45)),null);
  await around(panel,"station-empty");
  await action("Reset station filters");
  await shown(panel,"1,787 of 1,827 hours");
  await select(2,"summer");
  await select(1,9);
  await shown(panel,"417 of 452 hours");
  await shown(from(45),"17.5%");
  await tab.focus('input[role="combobox"]');
  await tab.keyboard.sendCharacter("27 Cambridge Road");
  await byName('form[role="search"] [role="option"]',"27 CAMBRIDGE ROAD",true);
  await shown(".address-top h1","27 Cambridge Road");
  await wait(station(948720)+"[aria-pressed=true]");
  await shown(from(45),"5%");
  assert.equal(params().get("windHour"),"9");
  assert.equal(params().get("address"),"29790");
  assert.equal(params().get("trees"),"false");
  await go(route+"&windHour=29");
  await shown(panel,"These station settings are unavailable");
  await shown(result,"35.8%");
  await action("Reset station filters");
  await shown(panel,"1,787 of 1,827 hours");

  let release;
  const gate=new Promise(resolve=>{release=resolve;});
  const fail=async req=>{
    if (req.url().includes("/station-wind?")) {
      await gate;
      return req.respond({status:503,contentType:"application/json",body:"{}"}).catch(()=>{});
    }
    return req.continue().catch(()=>{});
  };
  await tab.setRequestInterception(true);
  tab.on("request",fail);
  try {
    await select(1,9);
    await shown(panel,"Reading station observations");
    assert.equal(await tab.$(from(45)),null);
    await around(panel,"station-loading");
    release();
    await shown(panel,"Retry observations");
    await shown(result,"35.8%");
    await around(panel,"station-error");
  } finally {
    release();
    tab.off("request",fail);
    await tab.setRequestInterception(false);
  }
  await action("Retry observations");
  await wait(from(45));
  for (const width of [390,320]) {
    await tab.setViewport({width,height:844,isMobile:true,hasTouch:true});
    await go(route+"&windSeason=summer&windHour=9");
    await shown(from(45),"17.5%");
    await tab.tap(from(225));
    await shown(result,"10.2%");
    await tab.tap(station(958740));
    await shown(panel,"418 of 452 hours");
    await shot("station-mobile-"+width,true);
  }
}
