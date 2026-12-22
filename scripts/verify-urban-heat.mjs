import assert from "node:assert/strict";

// Run inside verify-sites or against a new browser context. The standard site
// release also supports these public layers. Missing installation is optional.
export async function verifyUrbanHeat({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame}) {
  const route="/explore?view=sites&theme=heat";
  const address=id=>route+"&focus=site&site=vicmap-addr-"+id;
  const block=id=>'[data-heat-site="'+id+'"]';
  const source=await fetch(base+"/api/v1/sites?heatScope=all&limit=1");
  await tab.setViewport({width:1440,height:940,isMobile:false,hasTouch:false});
  await go(address(50999467));
  if (!source.ok) {
    assert.equal(source.status,422);
    assert.notEqual(process.env.ADDR_EXPECT_HEAT,"1");
    await shown("main","Neighbourhood heat unavailable");
    await action("View lot canopy");
    await shown("aside","27 Cambridge Road");
    return;
  }
  const {heatIndex:index}=await source.json();
  await shown(block(50999467),"+7.76°C");
  await shown(block(50999467),"+7.00°C");
  await shown(block(50999467),"27.2% estimated canopy");
  await shown(block(50999467),"17.2%");
  await shown(block(50999467),"41.5%");
  await shown(block(50999467),"20653860000");
  await frame();
  const canvas="main canvas";
  const paint=()=>tab.$eval(canvas,c=>c.toDataURL("image/png").slice(-40000));
  const initial=await paint();
  await shot("heat-address");
  await action("Tree cover");
  await tab.waitForFunction((s,start)=>document.querySelector(s).toDataURL("image/png").slice(-40000)!==start,{},canvas,initial);
  assert.equal(params().get("heatMetric"),"trees");
  await tab.reload({waitUntil:"domcontentloaded"});
  await shown(block(50999467),"20653860000");
  await wait('button[aria-pressed=true]');
  assert.equal(await tab.$eval('[aria-label="2018 block map"] button[aria-pressed=true]',b=>b.textContent),"Tree cover");
  await byName("aside summary","Tree cover by height");
  await shown("aside","15 m+");
  await shot("block-trees");
  await action("Sites in block 20653860000");
  await shown("aside","Neighbourhood heat");
  assert.equal(params().get("heatBlock"),"20653860000");
  const matching=await (await fetch(base+"/api/v1/sites?heatBlock=20653860000&limit=1")).json();
  await shown("main h1 + p",matching.totals.sites+" sites ·");
  await action("Filters");
  await wait("aside textarea");
  await tab.type("aside textarea","Block heat ≥ 8°C and block trees below 15% and lot canopy below 10%");
  await action("Review filters");
  await shown("aside","Review the new values");
  for(const [key,expected] of [["minHeatC","8"],["blockTreesBelow","15"],["canopyBelow","10"],["heatBlock",""]]) {
    assert.equal(await tab.$eval("aside input[name="+key+"]",e=>e.value),expected);
  }
  await click('aside form button[type="submit"]');
  await shown("main h1 + p","730 sites ·");
  await shown("aside","1–20 of 730");
  await click('button[aria-label="Next results"]');
  await shown("aside","21–40 of 730");
  await shot("heat-results");
  await action("Export");
  await shown("aside","heat_");
  await click("aside details summary");
  const args=JSON.parse(await read("aside pre")).arguments;
  assert.equal(args.heat_version,index.version);
  assert.equal(args.min_heat_c,8);
  assert.equal(args.block_trees_below,15);
  const csv=await download("Site measurements",/-csv-730\.csv$/);
  assert(csv.includes("heat_block_code") && csv.includes(index.version));
  assert.equal(csv.trim().split(/\r?\n/).length,731);
  const geo=JSON.parse(await download("Site outlines",/-geojson-730\.geojson$/));
  assert.equal(geo.heatIndex.version,index.version);
  const selected=await (await fetch(base+"/api/v1/sites?overview=ids&minHeatC=8&blockTreesBelow=15&canopyBelow=10&limit=1")).json();
  assert.deepEqual(geo.features.map(f=>f.properties.heat_pin_pfi),selected.matchedIds);
  for(const {properties:p} of geo.features) {
    assert(p.heat_block_excess_c>=8 && p.heat_block_trees_pct<15 && p.canopy_pct!=null && p.canopy_pct<10);
  }
  await go(address(51236926));
  await shown(block(51236926),"20656980000");
  await tab.select('select[aria-label="Linked address"]',"221726561");
  await shown(block(221726561),"20657010000");
  await shown(block(221726561),"+7.49°C");
  await go(route+"&minHeatC=50&panel=results");
  await shown("aside","No matching sites");
  await shot("heat-empty");
  await action("Clear selection");
  await shown("main h1 + p","9,917 sites");
  await go(route+"&heatBlock=00000000000&panel=results");
  await shown("aside","Choose a mesh block code");
  await shot("heat-unknown-block");
  await action("Reset to district");
  await shown("main h1 + p","9,917 sites");

  await tab.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
  await go(address(51340551));
  await shown(block(51340551),"33.9%");
  await shown(block(51340551),"No mapped block at this pin");
  await shown(block(51340551),"Shade unavailable");
  await shot("heat-gap-mobile",true);
  await go("/explore?address=29790&layer=trees");
  await click('a[data-heat-link]');
  await shown(block(50999467),"20653860000");
  await byName("aside a","Explore tree shade hours");
  await wait("[data-heat-context]");
  await shown("[data-heat-context]","+7.76°C");
  await wait('[data-hours="addedShade"]');
  assert.equal(params().get("daylight"),"addedShade");
  await shot("heat-to-shade",true);
  await click('a[data-heat-link]');
  await shown(block(50999467),"20653860000");
  await tab.setViewport({width:320,height:700,isMobile:true,hasTouch:true});
  await shot("heat-narrow",true);
  await tab.setViewport({width:1380,height:945,isMobile:false,hasTouch:false});
  console.log("Verified block shading, site and street pins, area gaps, filters and 730-site heat exports");
}
