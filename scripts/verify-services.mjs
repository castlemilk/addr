// Use the same browser and API as the design workflow, including builds
// where neither optional snapshot is installed.
import assert from "node:assert/strict";

export async function verifyServices({page,open,frame,read,contains,click,shot,design,captureView}) {
  const starboard = "vicmap-addr-424921909";
  const community = 'main section[aria-label="Community mapping"]';
  const credit = 'main a[href="https://www.openstreetmap.org/copyright"]';
  const inspector = 'select[aria-label="Inspect utility record"]';
  const source = 'select[aria-label="Inspect layer source"]';
  const selectedHeader=async key=>assert.deepEqual(
    await page.$$eval("[data-service-record]",heads=>heads.map(h=>h.dataset.serviceRecord)),[key]);
  const title = "Sources and reuse · 17 layers";
  const levels = 'main [aria-label="Sewer level check"]';
  const flagged = 'main [aria-label="Sewer records to review"]';
  const select = async(selector,id)=>{
    assert.deepEqual(await page.select(selector,id),[id]);
    await frame();
  };
  const toggle = async selector=>{
    await page.$eval(selector,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
    await page.click(selector);
    await frame();
  };
  const checked = ()=>page.$$eval(community+" input:checked",inputs=>inputs.length);
  const {utilities} = await design(starboard);
  await page.setViewport({width:1440,height:960});
  await open(28374);
  await contains("34 Kipling Avenue",".address-top h1");
  await click("Services");
  if (!utilities.available) {
    for (const key of ["records","observations","sources"]) assert.deepEqual(utilities[key],[]);
    await contains("Utility records unavailable");
    assert.equal(await page.$([community,inspector,source,credit,levels,flagged].join(",")),null);
    assert(!utilities.levelMethod);
    assert.doesNotMatch(await read(),/74727626|OpenStreetMap contributors|Prior written consent/);
    console.log("Verified missing local services without community features or record metadata");
    return;
  }

  await contains("7 records inside the lot");
  const available = layer=>utilities.sources.some(s=>s.layer===layer && s.available);
  await select(inspector,"yvw_sewer_pipes/SEWERPIPES.74727626");
  await contains("VITREOUS CLAY (SPIGOT/SOCKET)");
  const attributes = await read('dl[aria-label="Source fields"]');
  assert.match(attributes,/Nominal size code\s+375/);
  assert.match(attributes,/Quality code\s+D/);
  assert.doesNotMatch(attributes,/DEPTH|INVERT|375 mm/i);
  await selectedHeader("yvw_sewer_pipes/SEWERPIPES.74727626");
  await contains("Both pipe ends agree",levels);
  assert.equal(await page.$(flagged),null);
  await toggle(levels+" summary");
  await contains("0.01 m",levels);
  assert.match(await read(levels),/Units and vertical datum are unverified/);
  assert(!/\b(91\.79|92\.09|2\.81|3\.08)\b/.test(await read(levels)));
  await shot("level-pipe");
  await toggle(levels+" summary");
  await click(title,"main summary");
  assert.equal(await page.$eval(source,el=>el.value),"yvw_sewer_pipes");
  await contains("Prior written consent");
  await contains("EPSG:7855");
  await shot("pipe-attributes");
  await select(source,"mw_drains_survey_2021");
  await contains("Last source edit 2021-10-11");
  await contains("EPSG:28355");
  await select(source,"yvw_recycled_service_lines");
  await contains("Search limit 2 m");
  assert.equal(await page.$eval(inspector,el=>el.value),"yvw_sewer_pipes/SEWERPIPES.74727626");
  if (utilities.sources.some(s=>s.community && s.available)) {
    await contains("No features within 30 m",community);
    await select('select[aria-label="Site design examples"]',starboard);
  } else await open(starboard);
  await contains("1 Starboard Close",".address-top h1");
  await click("Services");
  await contains("1 record inside the lot");
  assert.equal(await checked(),0);
  assert.equal(await page.$(credit),null);
  if (utilities.sources.some(s=>s.community && !s.available)) await contains("Unavailable layers",community);
  if (utilities.observations.length) {
    await click("Plan");
    const changed = await captureView();
    await toggle(community+" input");
    assert.equal(await checked(),1);
    assert.ok(await page.$(credit));
    assert.ok(await changed()>70,"Enabling a community layer must change the plan");
    await toggle(community+" input");
    assert.equal(await checked(),0);
    assert.equal(await page.$(credit),null);
    for (const row of utilities.observations) {
      await select(inspector,row.layer+"/"+row.sourceId);
      await contains("Unverified community feature");
      await contains("1 record inside the lot");
    }
    assert.equal(await checked(),utilities.observations.length);
    await click(title,"main summary");
    await contains("ODbL 1.0");
    await shot("community-plan");
    await click("3D");
    await contains("Building outline unavailable");
    await shot("community-model");
    await click("Cutaway");
    await shot("community-cut");
    await click("Proposal");
    assert.equal(await page.$(credit),null);
    await click("Services");
    assert.equal(await checked(),utilities.observations.length);
    await page.reload({waitUntil:"domcontentloaded"});
    await contains("1 record inside the lot");
    assert.equal(await checked(),0);
    assert.equal(await page.$(credit),null);
    if (available("osm_drains")) {
      await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
      await contains("1 Starboard Close",".address-top h1");
      await page.waitForSelector('button[aria-label="Inspect drains"]',{visible:true});
      await page.tap('button[aria-label="Inspect drains"]');
      await contains("way/1366114273");
      await contains("13.3 m away");
      assert.equal(await checked(),1);
      await click("Show on map");
      await page.waitForFunction(()=>{
        const canvas = document.querySelector("main canvas"), rect = canvas.getBoundingClientRect();
        return document.activeElement===canvas && rect.top>=0 && rect.bottom<=innerHeight;
      });
      await shot("community-390");
    }
  }
  if (available("osm_drain_covers")) {
    await page.setViewport({width:320,height:725,isMobile:true,hasTouch:true});
    await open("vicmap-addr-203620396");
    await contains("383 Hull Road",".address-top h1");
    await contains("0 records inside the lot");
    await page.tap('button[aria-label="Inspect drain covers"]');
    await contains("node/11266822295");
    await contains("23.8 m away");
    await shot("community-cover-320");
  }
  for (const [address,id,why,width] of [
    ["420854224","127004710","invert plus depth differs",1366],
    ["50998938","125857160","at both possible ends",390],
    ["50998890","126401352","negative entry",320],
  ]) {
    await page.setViewport({width,height:width>700 ? 900 : 834,isMobile:width<=700,hasTouch:width<=700});
    await open("vicmap-addr-"+address+"&tool=services");
    if (address==="420854224") await contains("448A Hull Road",".address-top h1");
    await contains("1 sewer record to review",flagged);
    await contains("1 inside",flagged);
    await click("Inspect",flagged+" button");
    const key="yvw_sewer_branches/SEWERBRANCHES."+id;
    await contains(why,levels);
    await selectedHeader(key);
    assert.equal(await page.$eval(inspector,e=>e===document.activeElement),true);
    assert(await page.$eval(levels,e=>{const r=e.getBoundingClientRect();return r.top>=0 && r.bottom<=innerHeight;}));
    assert.equal(await page.$eval(inspector,e=>e.value),key);
    assert.equal(new URL(page.url()).searchParams.get("service"),key);
    assert.equal(await page.$eval(levels,e=>e.dataset.review),"true");
    await page.reload({waitUntil:"domcontentloaded"});
    await contains(why,levels);
    await selectedHeader(key);
    assert.equal(await page.$eval(inspector,e=>e.value),key);
    await toggle(levels+" summary");
    await shot("level-"+width);
    if(width===320) {
      await select(inspector,"yvw_sewer_pipes/SEWERPIPES.74745710");
      await contains("could not be matched",levels);
      assert.equal(await page.$eval(levels,e=>e.dataset.review),"false");
      await shot("level-incomplete");
    }
  }
  await open("vicmap-addr-50998767&tool=services");
  await contains("29 Shakespeare Avenue",".address-top h1");
  await contains("2 sewer records to review",flagged);
  await contains("2 nearby",flagged);
  assert.doesNotMatch(await read(flagged),/inside|edge/);
  const sewer='main input[aria-label="Sewer"]';
  await toggle(sewer);
  assert.equal(await page.$eval(sewer,e=>e.checked),false);
  const pipe="yvw_sewer_pipes/SEWERPIPES.74821754",cover="yvw_sewer_access/SEWERACCESSPOINTS.47926434";
  for (const [i,key] of [pipe,cover,pipe].entries()) {
    await click(i===0 ? "Inspect" : "Next record",flagged+" button");
    await contains(key===cover ? "The cover differs" : "At least one cover differs",levels);
    assert.equal(await page.$eval(sewer,e=>e.checked),true);
    await selectedHeader(key);
    assert.equal(new URL(page.url()).searchParams.get("service"),key);
    if (i===1) await shot("level-multiple");
  }
  await open("vicmap-addr-50998938&tool=services&service=yvw_sewer_branches%2FSEWERBRANCHES.127004710");
  await contains("unavailable for the selected site");
  assert.equal(await page.$(levels),null);
  await click("Inspect",flagged+" button");
  await contains("at both possible ends",levels);
  await open("28434&tool=services");
  const incomplete=(await design(28434)).utilities.records.find(r=>r.levelCheck?.terrainStatus==="unavailable");
  assert(incomplete);
  await contains("18 Kipling Avenue",".address-top h1");
  await select(inspector,incomplete.layer+"/"+incomplete.sourceId);
  await contains("Historical ground is incomplete",levels);
  await shot("level-no-ground");
  console.log("Verified source checks, missing evidence, selected record links, independent community layers and reload");
}
