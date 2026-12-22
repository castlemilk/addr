// Follow each public example to Explorer and MapLibre and compare it with
// the API for the original address UUID. Run with both Vicmap extracts.
import assert from "node:assert/strict";
import { mapChecks } from "./property-map-checks.mjs";

const {page,errors,base,open,wait,scroll,text,click,shot,close}=await mapChecks("examples");
const cases={
  parcels:"32db808e-1bd3-454c-a020-8512ee05b6e5",
  pins:"60aa7490-c2a0-4154-ab05-732cedc0a658",
  drains:"b865485a-4e90-4bcd-9caf-9494a9d02754",
};
const choice=kind=>'[data-nearby-choice="'+kind+'"]';
const active=kind=>wait('#nearby[data-example-kind="'+kind+'"] '+choice(kind)+'[aria-pressed="true"]');
const reload=()=>page.reload({waitUntil:"domcontentloaded"});
const desktop=()=>page.setViewport({width:1440,height:935});
const checkMarkers=async(kind,count)=>{
  await scroll("#nearby figure");
  const result=await page.evaluate(async()=>{
    await document.fonts.ready;
    return Array.from(document.querySelectorAll("[data-example-marker]"),el=>{
      const {x,y,width,height}=el.getBoundingClientRect();
      return {kind:el.dataset.exampleMarker,visible:document.elementFromPoint(x+width/2,y+height/2)===el};
    });
  });
  assert.equal(result.length,count,kind);
  assert.deepEqual(result.filter(r=>!r.visible),[],kind+" has obscured markers");
};
async function visit(view,record){
  await Promise.all([
    page.waitForNavigation({waitUntil:"domcontentloaded"}),
    click('[data-nearby-link="'+view+'"]'),
  ]);
  const url=new URL(page.url());
  assert.equal(url.pathname,view==="plan" ? "/explore" : "/map");
  assert.equal(url.searchParams.get("addressUuid"),record.address.uuid);
  assert.equal(url.searchParams.get("address"),String(record.address.id));
}
async function follow(kind,uuid){
  const res=await fetch(new URL("/api/v1/properties/"+uuid,base));
  assert.equal(res.status,200);
  const record=await res.json();
  const {surroundings:s,stormwater:d,pinCheck:c}=record;
  assert.equal(record.address.uuid,uuid);
  const total=s.parcels+s.casements+s.lines;
  const link="/?example="+kind+"#nearby";
  await open(link);
  await active(kind);
  await text("#nearby",record.address.name.split(",")[0].toLowerCase().replace(/\b\w/g,v=>v.toUpperCase()));
  const values=await page.$$eval("#nearby dd",els=>els.map(e=>e.innerText));
  if(kind==="drains"){
    assert.deepEqual(values,[d.nearestPitM,d.nearestPipeM].map(m=>m.toFixed(2)+" m"));
    await text("#nearby",d.pits+" pits and "+d.pipes+" drainpipes");
  }else if(kind==="pins"){
    assert.equal(c.relation,"outside");
    const comparison=c.vicmapAlternative.nearby;
    await text("#nearby","share "+comparison.shared.length+" records");
    await text("#nearby","Vicmap pin finds "+(comparison.shared.length+comparison.vicmapOnly.length));
    assert.deepEqual(values,[c.edgeDistanceM,c.vicmapAlternative.separationM].map(m=>m.toFixed(1)+" m"));
  }else{
    assert.equal(c.relation,"inside");
    assert.equal(values[0],String(s.parcels));
    await text("#nearby",c.edgeDistanceM.toFixed(2)+" m inside");
  }
  const markers=1+(d?.pits ?? 0)+Number(!!c?.vicmapAlternative);
  await checkMarkers(kind,markers);
  await shot(kind);
  await visit("plan",record);
  await wait("[data-drain-plan]");
  await page.waitForFunction(n=>document.querySelector("[data-vicmap-picker]")?.options.length===n+1 &&
    document.querySelectorAll("[data-context-shape]").length===n,{},total);
  if(c)await wait("[data-site-outline]");
  if(c?.vicmapAlternative)await wait("[data-comparison-pin]");
  if(d)await page.waitForFunction(n=>document.querySelectorAll("[data-drain-shape]").length===n,{},d.pits+d.pipes);
  await scroll("[data-drain-plan]");
  await shot(kind+"-plan");
  await page.goBack({waitUntil:"domcontentloaded"});
  await active(kind);
  await visit("map",record);
  await page.waitForFunction((n,drains)=>{
    const map=window.__addrMap;
    const source=drains ? "city-stormwater" : "property-pin-distance";
    const layer=drains ? "city-pits" : "pin-distance-points";
    return map?.getLayer("nearby-lines") && map.getLayer(layer) &&
      map.isSourceLoaded("vicmap-surroundings") && map.isSourceLoaded(source) &&
      map.getSource("vicmap-surroundings").serialize().data.features.length===n &&
      map.queryRenderedFeatures({layers:[layer]}).length && !map.isMoving();
  },{},total,!!d);
  const {pitch,features}=await page.evaluate(drains=>{
    const map=window.__addrMap;
    const data=map.getSource(drains ? "city-stormwater" : "property-pin-distance").serialize().data;
    return {pitch:map.getPitch(),features:data.features};
  },!!d);
  assert(pitch>0,"Expected a 3D view for "+kind);
  if(d){
    const n=(kind,type)=>features.filter(f=>f.properties.kind===kind && f.geometry.type===type).length;
    assert.equal(n("pits","Point"),d.pits);
    assert.equal(n("pipes","LineString"),d.pipes);
    assert.equal(n("search","LineString"),1);
  }else{
    const point=name=>features.find(f=>f.properties.kind===name)?.geometry.coordinates;
    const location=a=>[a.lon,a.lat];
    assert.deepEqual(point("address"),location(record.address));
    assert.deepEqual(point("edge"),location(c.nearestEdge));
    if(c.vicmapAlternative)assert.deepEqual(point("vicmap"),location(c.vicmapAlternative.address));
  }
  await shot(kind+"-map");
  return markers;
}

try {
  await desktop();
  await page.goto(base,{waitUntil:"networkidle2"});
  await wait('form[role="search"] input');
  if(process.argv.includes("--no-layers")){
    assert(!await page.$('#nearby, a[href="#nearby"]'));
    await wait("#layers");
    await shot("no-layers");
    await open("/?example=drains#nearby");
    await text("#nearby [role=status]","Stormwater example is unavailable");
    assert(!await page.$("[data-nearby-link]"));
    await scroll("#nearby");
    await shot("missing-link");
  }else{
    // The native GET works before hydration, including a shared address query.
    await page.setJavaScriptEnabled(false);
    await open("/?q=Cambridge#nearby");
    await active("parcels");
    await Promise.all([page.waitForNavigation({waitUntil:"domcontentloaded"}),click(choice("drains"))]);
    await active("drains");
    const shared=new URL(page.url());
    assert.equal(shared.hash,"#nearby");
    assert.equal(shared.searchParams.get("q"),"Cambridge");
    assert.equal(shared.searchParams.get("example"),"drains");
    await shot("native");
    await page.setJavaScriptEnabled(true);
    await open("/");
    await click('nav button[aria-controls="features"]');
    await click('nav a[href="#nearby"]');
    await active("parcels");
    await page.focus(choice("pins"));
    await page.keyboard.press("Space");
    await active("pins");
    assert.equal(new URL(page.url()).searchParams.get("example"),"pins");
    await reload();
    await active("pins");
    const markers={};
    for(const [kind,uuid] of Object.entries(cases))markers[kind]=await follow(kind,uuid);
    await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
    await page.goto(new URL("/?example=unknown#nearby",base).href,{waitUntil:"networkidle2"});
    await active("parcels");
    for(const width of [390,320]){
      await page.setViewport({width,height:width===320 ? 712 : 844,isMobile:true,hasTouch:true});
      for(const kind of Object.keys(cases)){
        await scroll(choice(kind));
        await page.tap(choice(kind));
        await active(kind);
        await checkMarkers(kind,markers[kind]);
        await shot(kind+"-"+width);
      }
    }
  }
  assert.deepEqual(errors,[]);
}finally{
  await close();
}
