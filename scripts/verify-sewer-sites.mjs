// A fresh visit must respect local availability. Compare the selected map,
// inspection links and exports with the same generated district service.
import assert from "node:assert/strict";
import { mapMarker } from "./site-map-check.mjs";

export async function verifySewerSites({tab,base,go,wait,shown,action,click,read,download,shot,params,byName,frame}) {
  const layer='select[aria-label="Map layer"]';
  const label="main h1 + p";
  const review='select[aria-label="Sewer results filter"]';
  const links='aside a[aria-label^="Inspect sewer record at "]';
  const filter='select[name="sewerReview"]';
  const query="/explore?view=sites&theme=sewer&panel=results&sewerReview=";
  const result=await fetch(base+"/api/v1/sites?sewerReview=flagged&overview=ids&limit=20");
  await tab.setViewport({width:1366,height:914,isMobile:false,hasTouch:false});
  await go("/explore?view=sites");
  await shown(label,"9,917 sites");
  if (!result.ok || process.env.ADDR_EXPECT_STANDARD==="1") {
    assert.equal(result.status,422);
    assert.equal(await tab.$(layer+' option[value="sewer"]'),null);
    await action("Filters");
    await wait("aside form");
    assert.equal(await tab.$(filter),null);
    await go(query+"inside");
    await shown("aside [role=alert]","Local sewer checks are unavailable");
    assert.equal(await tab.$(links),null);
    assert.doesNotMatch(await read("main"),/SEWERBRANCHES|Yarra Valley Water/);
    await shot("sewer-absent");
    await action("Reset to district");
    await shown(label,"9,917 sites");
    assert.equal(params().get("sewerReview"),null);
    return;
  }
  const expected=await result.json();
  const check=async (filter,count)=>{
    await shown(label,count+" sites");
    await wait(review);
    assert.equal(params().get("sewerReview"),filter);
    assert.equal(await tab.$eval(layer,e=>e.value),"sewer");
    assert.equal(await tab.$eval(review,e=>e.value),filter);
    assert.equal(await tab.$$eval(links,a=>a.length),Math.min(20,Number(count.replace(",",""))));
  };
  await tab.select(layer,"sewer");
  await check("flagged","1,067");
  await wait('[aria-label="Fit sewer results"]');
  await frame();
  const colours=await tab.$eval("main canvas",canvas=>{
    const pixels=canvas.getContext("2d").getImageData(0,0,canvas.width,canvas.height).data;
    const count=[0,0];
    for(let i=0;i<pixels.length;i+=4){
      const value=(pixels[i]<<16)+(pixels[i+1]<<8)+pixels[i+2];
      if(value===0xb85619) count[0]++;
      if(value===0x137990) count[1]++;
    }
    return count;
  });
  assert(colours.every(n=>n>50),"Missing interior or nearby map colours "+colours);
  const targets=await tab.$$eval(links,a=>a.map(item=>item.href));
  for(const [i,href] of targets.entries()){
    const addr=expected.results[i].addresses[0];
    const hit=expected.sewerMatches[addr.id];
    const dest=new URL(href).searchParams;
    assert.equal(dest.get("service"),hit.firstLayer+"/"+hit.firstSourceId);
    assert.equal(dest.get("address"),String(addr.id));
    assert.equal(dest.get("sewerReview"),"flagged");
  }
  await shot("sewer-map");
  await click('[aria-label="Next results"]');
  await shown("aside","21–40 of 1,067 sites");
  await check("flagged","1,067");
  await tab.select(review,"outside");
  await check("outside","373");
  await shown("aside","1–20 of 373 sites");
  await tab.select(review,"incomplete");
  await check("incomplete","819");
  await shown("aside","Missing evidence");
  await action("Filters");
  await wait(filter);
  await tab.select(filter,"inside");
  await tab.$eval('input[name="streetName"]',el=>{el.value="Cambridge Road";});
  await click('aside form button[type="submit"]');
  await check("inside","3");
  await shown("aside","131 Cambridge Road");
  await shot("sewer-street");
  // The eight pieces of 255 Cambridge Road span more than a kilometre.
  // Independent projection of its registered point and a linked address.
  // Neither the box centre nor the geometric centroid identifies an address.
  const street=await fetch(base+"/api/v1/sites?sewerReview=inside&streetName=CAMBRIDGE%20ROAD&overview=map").then(r=>r.json());
  assert.equal(street.outlines.length,3);
  const multi=street.results.find(r=>r.addresses[0].id===51341104);
  const other=multi.addresses.find(a=>a.id===221545647);
  const point=mapMarker(tab,frame,street);
  const pin=await point(multi.addresses[0],0xb85619);
  await tab.mouse.click(...pin);
  await shown("[data-site] h2","255 Cambridge Road");
  await tab.mouse.move(20,20);
  await point(multi.addresses[0],0x14353c);
  await shot("sewer-shared");
  await tab.select('select[aria-label="Linked address"]',String(other.id));
  await shown("[data-site] h2","29 Dryden Concourse");
  // The address selector focuses the entire shared site. Restore the
  // original three-site extent before comparing screen coordinates.
  await click('[aria-label="Fit sewer results"]');
  await point(other,0x14353c);
  await shot("sewer-linked");
  await action("Results");
  await tab.reload({waitUntil:"domcontentloaded"});
  await check("inside","3");
  await byName("aside button","131 Cambridge Road",true);
  await shown("[data-site]","Sewer flags");
  await click('aside [data-site] a[href*="service="]');
  await shown('main [aria-label="Sewer level check"]',"at both possible ends");
  assert.equal(params().get("service"),"yvw_sewer_branches/SEWERBRANCHES.125857160");
  await byName("a","Sewer results");
  await check("inside","3");
  await action("Export");
  await shown("aside","sewer_");
  await shown("aside","prior written consent");
  await shot("sewer-export");
  const csv=await download("Site measurements",/-csv-3\.csv$/);
  assert.match(csv,/sewer_inside/);
  assert.match(csv,/SEWERBRANCHES\.125857160/);
  const geo=JSON.parse(await download("Site outlines",/-geojson-3\.geojson$/));
  assert.equal(geo.selection.sewerReview,"inside");
  assert.equal(geo.selection.sewerVersion,expected.sewerArchive.version);
  assert.equal(geo.features.length,3);
  for(const {properties:p} of geo.features){
    assert.ok(p.sewer_inside>0);
    assert.equal(p.sewer_version,expected.sewerArchive.version);
    assert.equal(p.sewer_sha256,expected.sewerArchive.sha256);
  }
  assert.doesNotMatch(csv+JSON.stringify(geo),/DEPTH_TO_|INVERT_LEVEL|COVER_LEVEL|SURF_LEV_AT_BR/);
  await go(query+"inside&minGrade=500");
  await shown("aside","No matching sites");
  assert.equal(await tab.$(links),null);
  await shot("sewer-empty");
  await action("Clear selection");
  await shown(label,"9,917 sites");
  assert.equal(params().get("sewerReview"),null);
  await tab.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
  await go(query+"outside&streetName=Shakespeare%20Avenue");
  await check("outside","10");
  await shot("sewer-390",true);
  await click(links+'[aria-label$="29 Shakespeare Avenue"]');
  await shown("main","2 nearby");
  await shown('main [aria-label="Sewer level check"]',"At least one cover differs");
  assert.equal(params().get("service"),"yvw_sewer_pipes/SEWERPIPES.74821754");
  await tab.setViewport({width:320,height:740,isMobile:true,hasTouch:true});
  await go(query+"incomplete&streetName=Kipling%20Avenue");
  await check("incomplete","39");
  await shot("sewer-320",true);
  await click(links);
  await shown('main [aria-label="Sewer level check"]',"Historical ground is incomplete");
  assert.equal(await tab.$eval('main [aria-label="Sewer level check"]',e=>e.dataset.review),"false");
  await tab.setViewport({width:1366,height:914,isMobile:false,hasTouch:false});
  console.log("Verified district sewer filters, direct inspection, reload, paging, source and downloads");
}
