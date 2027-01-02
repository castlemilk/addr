// Use actual register identities. Comparing two pins must not reassign
// nearby features, parcel evidence, an aerial scene or a roof to another ID.
import assert from "node:assert/strict";
import { mapChecks } from "./property-map-checks.mjs";

const {page,base,open,wait,errors,scroll,shot,text,click,copiedLink,receive,checkGap,close}=await mapChecks("pins");
const cambridge="address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5";
const uuid="60aa7490-c2a0-4154-ab05-732cedc0a658";
const conflict="address=28826&addressUuid="+uuid;
const plan="[data-drain-plan]",site="[data-plan-site]",check="[data-pin-check]";
const toggle='input[name="pin_distance"]',outline="[data-site-outline]",alternative="[data-vicmap-alternative]";
const params=()=>new URL(page.url()).searchParams;
const nearby=key=>open("/explore?"+key+"&nearby=1");
const count=n=>page.waitForFunction(n=>document.querySelector("[data-vicmap-picker]")?.options.length===n+1,{},n);
const search='form[role="search"] input[role="combobox"]';
async function choices(query,inside,outside){
  await page.focus(search);
  await page.$eval(search,e=>e.select());
  await page.keyboard.sendCharacter(query);
  await page.keyboard.press("Enter");
  await text('form[role="search"] [role="status"]',"Several records");
  await text('[data-pin-position="inside"]',inside);
  await text('[data-pin-position="outside"]',outside);
  assert.equal((await page.$$(`form[role="search"] [role="option"] [data-pin-position]`)).length,2);
}
const ready=()=>page.waitForFunction(()=>{
  const map=window.__addrMap;
  return map?.getLayer("pin-distance-points") && document.querySelector('[data-map-gap="property-pin-distance"]') && !map.isMoving() && map.isSourceLoaded("property-pin-distance") &&
    map.queryRenderedFeatures({layers:["pin-distance-points"]}).some(f=>f.properties.kind==="edge");
});
const clear=()=>page.waitForFunction(()=>window.__addrMap && !window.__addrMap.getSource("property-pin-distance") &&
  !document.querySelector('[data-pin-label],[data-map-gap="property-pin-distance"]'));
const checkMap=async()=>{
  await ready();
  await checkGap("property-pin-distance",7);
  const actual=await page.evaluate(()=>{
    const map=window.__addrMap;
    const data=map.getSource("property-pin-distance").serialize().data;
    const points=data.features.filter(f=>f.geometry.type==="Point");
    const bounds=map.getCanvas().getBoundingClientRect();
    return {
      positions:Object.fromEntries(points.map(f=>[f.properties.kind,f.geometry.coordinates])),
      visible:points.every(f=>{
        const {x,y}=map.project(f.geometry.coordinates);
        return x>10 && x<bounds.width-10 && y>10 && y<bounds.height-10;
      }),
      context:document.querySelector("[data-vicmap-pin]")?.innerText,
    };
  });
  assert.deepEqual(actual.positions.vicmap,[145.306000235292,-37.7888989442505]);
  assert(Math.abs(actual.positions.edge[1]+37.78876181)<1e-7);
  assert(Math.abs(actual.positions.address[1]+37.7863922119)<1e-7);
  assert(actual.visible,JSON.stringify(actual));
  assert.match(actual.context,/217575405/);
  assert.equal(params().get("addressUuid"),uuid);
};
const summary="[data-pin-search]",picker="[data-vicmap-picker]",joint="[data-pin-record-link]";
const shared="tr_road.58433344",selected='[data-vicmap-record="'+shared+'"]';
const panel="[data-surroundings]",scope=key=>'[data-vicmap-scope="'+key+'"]';
const peer="vicmap-addr-54164070",opposite="[data-vicmap-peer]";
const onScreen=key=>page.waitForFunction(key=>{
  const m=window.__addrMap;
  if(!m?.getLayer("nearby-active") || m.isMoving() || !m.isSourceLoaded("vicmap-surroundings"))return false;
  const {clientWidth:w,clientHeight:h}=m.getCanvas();
  return m.queryRenderedFeatures([[12,62],[w-12,h-80]],{layers:["nearby-active"]}).some(f=>f.properties.key===key);
},{},key);
const sharedKeys=["road_casement_polygon.819951113","road_casement_polygon.819948677",shared,"road_casement_polygon.819948706"];
const exportedKeys=data=>data.features.map(f=>f.properties.surrounding.layer+"."+f.properties.surrounding.ufi);
// On a phone the two pins can share pixels. A label below both of them
// used to obscure almost half of the selected parcel's distance line.
async function checkSmallCaption(){
  const bearing=await page.evaluate(()=>window.__addrMap.getBearing());
  for(const angle of [0,90,180,270,315,bearing]){
    const clear=await page.evaluate(async angle=>{
      const m=window.__addrMap;
      m.setBearing(angle);
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const viewport=m.getCanvas().getBoundingClientRect();
      const label=document.querySelector('[data-pin-label="vicmap"]').getBoundingClientRect();
      const [a,b]=m.getSource("vicmap-distance").serialize().data.features[0].geometry.coordinates.map(p=>m.project(p));
      return label.width>0 && Array.from({length:101},(_,i)=>i/100).every(t=>{
        const x=viewport.left+(1-t)*a.x+t*b.x,y=viewport.top+(1-t)*a.y+t*b.y;
        return x<label.left-3 || x>label.right+3 || y<label.top-3 || y>label.bottom+3;
      });
    },angle);
    assert(clear,"Pin caption overlaps measured line at "+angle+" degrees");
    await checkGap("vicmap-distance",6.5);
  }
}

async function checkAnnotation(collection){
  const {distanceM,nearestPoint}=collection.features[0].properties.surrounding;
  await wait("[data-vicmap-distance]");
  await text("[data-vicmap-distance]",distanceM.toFixed(1)+" m");
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    return m?.getLayer("vicmap-distance-end") && !m.isMoving() && m.isSourceLoaded("vicmap-distance") &&
      m.queryRenderedFeatures({layers:["vicmap-distance-end"]}).length>0;
  });
  await checkGap("vicmap-distance",6.5);
  const line=await page.evaluate(()=>window.__addrMap.getSource("vicmap-distance").serialize().data.features);
  assert.deepEqual(line[0].geometry.coordinates[1],[nearestPoint.lon,nearestPoint.lat]);
  assert.deepEqual(line[1].geometry.coordinates,[nearestPoint.lon,nearestPoint.lat]);
}
async function checkVisible(view,n,keys) {
  if(n)await count(n);
  if(view==="map")await page.waitForFunction(n=>{
    const m=window.__addrMap,src=m?.getSource("vicmap-surroundings");
    return src && m.isSourceLoaded("vicmap-surroundings") && src.serialize().data.features.length===n;
  },{},n);
  else await page.waitForFunction(n=>document.querySelectorAll("[data-context-shape]").length===n,{},n);
  const observed=await page.evaluate(view=>view==="map" ?
    window.__addrMap.getSource("vicmap-surroundings").serialize().data.features.map(f=>f.properties.key) :
    Array.from(document.querySelectorAll("[data-context-shape]"),e=>e.dataset.contextShape),view);
  assert.equal(new Set(observed).size,n);
  if(keys)assert.deepEqual(observed.slice().sort(),keys.slice().sort());
  const shortcuts=await page.$$eval("[data-nearby-record]",rows=>rows.map(e=>e.dataset.nearbyRecord));
  for(const key of shortcuts)assert(observed.includes(key),"Shortcut escaped the active search "+key);
  return observed;
}

async function checkScope(view,single) {
  await click(scope("shared"));
  await checkVisible(view,4,sharedKeys);
  assert(!await page.$("[data-vicmap-record]"));
  assert(!params().has("vicmapFeature"));
  const saved=view==="map" ? await copiedLink() : new URL(await page.$eval(plan+" > a",e=>e.href));
  const version=params().get("vicmapVersion");
  assert(version);
  assert.equal(saved.searchParams.get("vicmapScope"),"shared");
  assert.equal(saved.searchParams.get("vicmapPeer"),peer);
  assert.equal(saved.searchParams.get("vicmapVersion"),version);
  await page.reload({waitUntil:"domcontentloaded"});
  await checkVisible(view,4,sharedKeys);
  await wait(scope("shared")+'[aria-pressed="true"]');
  await scroll(scope("shared"));
  await shot(view+"-filtered");
  const data=JSON.parse(await receive("addr-28826-surroundings-shared.geojson",()=>click(panel,"GeoJSON (4)")));
  assert.deepEqual(exportedKeys(data).sort(),sharedKeys.slice().sort());
  assert.equal(data.uuid,uuid);
  assert.equal(data.comparisonUuid,peer);
  assert.equal(data.scope,"shared");
  assert.equal(data.surroundings.version,version);
  assert.deepEqual([data.surroundings.parcels,data.surroundings.casements,data.surroundings.lines],[0,3,1]);
  for(const row of Object.values(data.surroundings.nearestTransport)){
    assert(sharedKeys.includes(row.layer+"."+row.ufi));
  }
  const group=key=>'[data-vicmap-group="'+key+'"]';
  await click(group("casements"));
  await checkVisible(view,1,[shared]);
  await click(group("lines"));
  await text(panel,"No shared records in these layers");
  await checkVisible(view,0,[]);
  await text(opposite,"89 records");
  assert(!await page.$(picker));
  await click(scope("localOnly"));
  await checkVisible(view,101);
  await click(group("casements"));
  await count(109);
  await click(group("lines"));
  const local=await checkVisible(view,122);
  assert(local.includes(single) && !local.some(k=>sharedKeys.includes(k)));
  await page.select(picker,single);
  await text("[data-vicmap-record]","Only in the local pin search");
  await click(scope("all"));
  await count(126);
  await text("[data-vicmap-record]","Only in the local pin search");
  assert(!params().has("vicmapScope") && !params().has("vicmapPeer"));
  await click(scope("shared"));
  await checkVisible(view,4,sharedKeys);
  const stale=new URL(page.url());
  stale.searchParams.set(view==="map" ? "vicmapPeer" : "vicmapVersion","changed");
  await open(stale);
  await wait("[data-vicmap-changed]");
  assert(!await page.$(picker));
  assert(!await page.$("[data-context-shape]"));
  assert(!await page.evaluate(()=>window.__addrMap?.getSource("vicmap-surroundings")!=null));
  assert(!await page.$eval(panel,e=>e.innerText.includes("GeoJSON")));
  await scroll("[data-vicmap-changed]");
  await shot(view+"-unavailable");
  await click("[data-vicmap-changed] button");
  await checkVisible(view,126);
  for(const name of ["vicmapScope","vicmapPeer","vicmapVersion","vicmapFeature"])assert(!params().has(name));
  await click(scope("shared"));
  await count(4);
}

async function inspectOverlap(view){
  await text(check,"7.87 m inside");
  await text(summary,"4 records in both searches");
  await click(summary+" summary");
  await text(summary,"Local pin 126 · Vicmap pin 104");
  assert.deepEqual(await page.$$eval(summary+" tr",rows=>rows.slice(1).map(r=>Array.from(r.querySelectorAll("td"),c=>Number(c.textContent)))),
    [[101,0,89],[8,3,3],[13,1,8],[122,4,100]]);
  assert.deepEqual(await page.$$eval(picker+" optgroup",groups=>groups.map(g=>g.children.length)),[4,122]);
  await scroll(check);
  await shot(view+"-breakdown");
  const single=await page.$eval(picker+" optgroup:last-child option",o=>o.value);
  await page.select(picker,single);
  await text("[data-vicmap-record]","Only in the local pin search");
  assert(!await page.$(joint));
  await checkScope(view,single);
  await text(opposite,"100 records");
  await page.select(picker,shared);
  if(view==="map")await onScreen(shared);
  await text(selected,"28.8 m from pin");
  await wait(joint);
  await scroll(selected);
  await shot(view+"-shared-local");
  const link=new URL(await page.$eval(joint,n=>n.href));
  assert.equal(link.pathname,view==="map" ? "/map" : "/explore");
  assert.equal(link.searchParams.get("vicmapFeature"),shared);
  assert.equal(link.searchParams.get("vicmapVersion"),params().get("vicmapVersion"));
  assert.equal(link.searchParams.get("addressUuid"),peer);
  assert(!link.searchParams.has("vicmapScope") && !link.searchParams.has("vicmapPeer"));
  await click(joint);
  await count(104);
  await text(selected,"21.8 m from pin");
  await text(joint,"View this record from the local pin");
  assert.equal(params().get("addressUuid"),peer);
  if(view==="map")await onScreen(shared);
  await scroll(selected);
  await shot(view+"-shared-vicmap");
  await page.reload({waitUntil:"domcontentloaded"});
  await count(104);
  await text(selected,"21.8 m from pin");
  await click(joint);
  await count(126);
  await text(selected,"28.8 m from pin");
  assert.equal(params().get("addressUuid"),uuid);
  await click(opposite);
  const vicmapKeys=await checkVisible(view,100);
  assert.equal(params().get("addressUuid"),peer);
  assert.equal(params().get("vicmapPeer"),uuid);
  assert.equal(params().get("vicmapScope"),"vicmapOnly");
  assert(!params().has("vicmapFeature"));
  assert(!sharedKeys.some(k=>vicmapKeys.includes(k)));
  await wait(scope("vicmapOnly")+'[aria-pressed="true"]');
  await text(opposite,"122 records");
  await scroll(scope("vicmapOnly"));
  await shot(view+"-vicmap-only");
  await page.select(picker,vicmapKeys[0]);
  await text("[data-vicmap-record]","Only in the Vicmap pin search");
  assert(!await page.$(joint));
  await click(scope("shared"));
  await checkVisible(view,4,sharedKeys);
  assert(!await page.$("[data-vicmap-record]"));
  await click(opposite);
  const localKeys=await checkVisible(view,122);
  assert.equal(params().get("addressUuid"),uuid);
  assert.equal(params().get("vicmapPeer"),peer);
  assert.equal(params().get("vicmapScope"),"localOnly");
  assert.equal(new Set([...vicmapKeys,...sharedKeys,...localKeys]).size,226);
}

try{
  await page.setViewport({width:1440,height:976});
  await page.goto(base,{waitUntil:"networkidle2"});
  await choices("Unit 18 66-74 Brice Ave","1.43 m","0.51 m");
  await shot("search-units");
  await choices("2 Newman Road","7.87 m","263.2 m");
  await shot("search");
  assert.equal(new URL(page.url()).pathname,"/");
  await click('[data-pin-position="outside"]');
  await text(check,"263.2 m outside");
  assert.equal(params().get("addressUuid"),uuid);
  await click(toggle);
  await ready();
  const linkAtPin=await copiedLink();
  assert.equal(linkAtPin.searchParams.get("pinDistance"),"1");
  await page.focus(search);
  await page.keyboard.sendCharacter("27 Cambridge Road");
  await page.keyboard.press("Enter");
  await page.waitForFunction(()=>document.querySelector(".address-top h1, .property-title h1")?.textContent.includes("27 Cambridge Road"));
  await clear();
  assert(!params().has("pinDistance"));
  assert(!await page.$(check));
  await nearby(cambridge);
  await count(106);
  await text(site,"6.95 m inside");
  assert(!await page.$(check));
  assert(!await page.$(outline));
  await click(site+" input");
  await wait(outline);
  await scroll(plan);
  await shot("cambridge");
  assert.equal(params().get("siteOutline"),"1");
  await page.reload({waitUntil:"domcontentloaded"});
  await wait(outline);
  await count(106);
  await click(plan+" > a");
  await ready();
  assert.equal(params().get("pinDistance"),"1");
  assert(!await page.$('[data-pin-label="vicmap"]'));
  await scroll(toggle);
  await shot("inside-map");
  await click(toggle);
  await clear();
  assert(!params().has("pinDistance"));
  await nearby(conflict);
  await text(check,"263.2 m outside");
  await text(check,"278.7 m away");
  await text("[data-vicmap-pin]","217575405");
  await count(126);
  await wait(outline);
  await wait("[data-comparison-pin]");
  await scroll(plan);
  await shot("comparison");
  const radius=()=>page.$eval("[data-search-radius]",e=>Number(e.getAttribute("r")));
  const fitted=await radius();
  await click(site+" input");
  await page.waitForFunction(()=>!document.querySelector("[data-site-outline]"));
  assert(!await page.$("[data-comparison-pin]"));
  assert((await radius())>fitted);
  await count(126);
  await click(site+" input");
  await wait(outline);
  await click(plan+" > a");
  await count(126);
  await checkMap();
  await scroll(check);
  await shot("outside-map");
  const link=await copiedLink();
  assert.equal(link.searchParams.get("addressUuid"),uuid);
  assert.equal(link.searchParams.get("pinDistance"),"1");
  await open(link);
  await count(126);
  await checkMap();
  await click(toggle);
  await clear();
  await click(toggle);
  await checkMap();
  await click(alternative);
  await text("[data-vicmap-pin]","Parcel 203465100");
  await count(104);
  await clear();
  assert.equal(params().get("addressUuid"),"vicmap-addr-54164070");
  assert(!params().has("pinDistance"));
  assert(!await page.$(check));
  await page.waitForFunction(()=>{
    const map=window.__addrMap,roof=map?.getLayer("real-roof-3d")?.implementation;
    return roof?.selected?.address.uuid==="vicmap-addr-54164070" && roof.installed && roof.output===roof.installed && !map.isMoving();
  });
  await shot("vicmap-roof");
  await nearby(conflict);
  await count(126);
  await inspectOverlap("explore");
  await open("/map?"+conflict+"&surroundings=all&pinDistance=1");
  await count(126);
  await inspectOverlap("map");
  await nearby("address=28663");
  await count(63);
  await click(summary+" summary");
  await text(summary,"Local pin 63 · Vicmap pin 63");
  await text(summary,"62 records in both searches");
  await scroll(check);
  await shot("equal-totals");
  await click(scope("localOnly"));
  const only="parcel_view.846314686";
  await checkVisible("explore",1,[only]);
  await wait('[data-vicmap-record="'+only+'"]');
  await text("[data-vicmap-plan-distance]","119.1 m");
  await scroll(scope("localOnly"));
  await shot("different-parcel");
  const parcel=JSON.parse(await receive("addr-28663-surroundings-localOnly.geojson",()=>click(panel,"GeoJSON (1)")));
  assert.deepEqual(exportedKeys(parcel),[only]);
  assert.equal(parcel.comparisonUuid,"vicmap-addr-428363789");
  assert.equal(parcel.scope,"localOnly");
  await click(plan+" > a");
  await checkVisible("map",1,[only]);
  await wait('[data-vicmap-record="'+only+'"]');
  await page.reload({waitUntil:"domcontentloaded"});
  await checkVisible("map",1,[only]);
  await wait('[data-vicmap-record="'+only+'"]');
  await onScreen(only);
  await checkAnnotation(parcel);
  const localLink=new URL(page.url());
  await text('[data-pin-label="vicmap"]',"Pins overlap");
  await scroll(scope("localOnly"));
  await shot("different-parcel-map");
  const alternate="parcel_view.846316162";
  await click(opposite);
  await checkVisible("map",1,[alternate]);
  await wait('[data-vicmap-record="'+alternate+'"]');
  await onScreen(alternate);
  const address="vicmap-addr-428363789";
  const other=JSON.parse(await receive("addr-428363789-surroundings-vicmapOnly.geojson",()=>click(panel,"GeoJSON (1)")));
  assert.deepEqual(exportedKeys(other),[alternate]);
  assert.equal(other.comparisonUuid,parcel.uuid);
  assert.equal(other.uuid,address);
  assert.equal(other.scope,"vicmapOnly");
  for(const subset of [other,parcel]) {
    assert.deepEqual(subset.surroundings.atPin,[]);
    assert.deepEqual(subset.surroundings.nearestTransport,{});
    assert.deepEqual([subset.surroundings.parcels,subset.surroundings.casements,subset.surroundings.lines],[1,0,0]);
  }
  const back=await copiedLink();
  assert.equal(back.searchParams.get("vicmapPeer"),parcel.uuid);
  await open(back);
  await checkVisible("map",1,[alternate]);
  await onScreen(alternate);
  await checkAnnotation(other);
  await scroll(scope("vicmapOnly"));
  await shot("different-parcel-vicmap");
  await click(scope("all"));
  await count(63);
  // The pin is in a shared parcel. Only the full export should include it.
  const all=JSON.parse(await receive("addr-428363789-surroundings.geojson",()=>click(panel,"GeoJSON (63)")));
  assert.equal(all.features.length,63);
  const containing=all.surroundings.atPin.find(a=>a.layer==="parcel_view");
  assert.equal(containing.ufi,"819795235");
  assert(exportedKeys(all).includes("parcel_view."+containing.ufi));
  await page.select(picker,"parcel_view."+containing.ufi);
  await text("[data-vicmap-record]","Contains pin");
  await page.waitForFunction(()=>!window.__addrMap.getSource("vicmap-distance") &&
    !document.querySelector("[data-vicmap-distance]"));

  await page.setViewport({width:320,height:724,isMobile:true,hasTouch:true});
  const handle=".address-handle";
  await open(localLink);
  await text(handle,"119.1 m from pin, Parcel 209878251");
  await onScreen(only);
  await checkSmallCaption();
  await shot("local-only-small");
  await click(handle);
  await scroll(opposite);
  await click(opposite);
  await text(handle,"119.8 m from pin, Parcel 172867066");
  await onScreen(alternate);
  await shot("vicmap-only-small");
  assert(await page.$eval(handle+" small",e=>e.scrollWidth<=e.clientWidth+1));
  await click(handle);
  await scroll(scope("vicmapOnly"));
  await click(panel,"Clear selection");
  await click(handle);
  await text(handle,"Vicmap only, 1 record");
  await page.waitForFunction(()=>!window.__addrMap.getSource("vicmap-distance"));
  await shot("filter-caption-small");
  await page.goto(base,{waitUntil:"networkidle2"});
  await choices("18/66-74 Brice Ave","1.43 m","0.51 m");
  await shot("search-small");
  await nearby(conflict);
  await count(126);
  await wait("[data-comparison-pin]");
  await scroll(plan);
  await shot("comparison-small");
  assert(await page.evaluate(()=>{
    const marker=document.querySelector("[data-comparison-pin] text").getBoundingClientRect();
    const open=document.querySelector("[data-drain-plan] > a").getBoundingClientRect();
    return marker.bottom+5<open.top || marker.right+5<open.left;
  }),"The open map link must not cover the comparison label.");
  await scroll(check);
  await shot("warning-small");
  await click(summary+" summary");
  await scroll(summary);
  await shot("breakdown-small");
  await click(scope("shared"));
  await checkVisible("explore",4,sharedKeys);
  await scroll(scope("shared"));
  await shot("filtered-small");
  assert(await page.$eval(scope("shared"),b=>b.parentElement.scrollWidth<=b.parentElement.clientWidth+1));
  await click(scope("all"));
  await count(126);
  assert(await page.$eval(summary,e=>e.scrollWidth<=e.clientWidth+1));
  await click(summary+" summary");
  await click(alternative);
  await count(104);
  await text(site,"7.87 m inside");
  await wait(outline);
  assert.equal(params().get("addressUuid"),"vicmap-addr-54164070");
  assert(!await page.$(check));
  await page.goBack({waitUntil:"domcontentloaded"});
  await count(126);
  await wait(check);
  await nearby("address=26296");
  await count(89);
  await text(site,"overlap at this scale");
  await text(check,"0.51 m outside");
  await scroll(plan);
  await shot("unit-small");
  await nearby("address=31398&siteOutline=1");
  await count(107);
  assert(!await page.$(site));
  assert(!await page.$(check));
  assert(!await page.$(outline));
  assert.deepEqual(errors,[]);
  console.log("Verified pin distances, equal totals with different records, saved filters, exports, recovery, mobile layout and separate roof selection.");
} catch(error){
  console.error(page.url(),errors);
  await shot("unexpected").catch(()=>{});
  throw error;
}finally{
  await close();
}
