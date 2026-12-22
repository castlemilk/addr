// Run with the public inner Melbourne layers installed. No changes to source data.
import assert from "node:assert/strict";
import { mapChecks } from "./property-map-checks.mjs";

const {page,errors,base,open,wait,scroll,text,click,shot,intercept,receive,close}=await mapChecks("layer-pages");
const access=".ex-access";
const picker=access+' select[aria-label="Property data"]';
const pages=".ex-layer-pages";
const select='select[aria-label="Layer page"]';
const next=pages+' button[aria-label="Next page"]';
const prev=pages+' button[aria-label="Previous page"]';
const many="8ae67c18-2d4e-4126-8d6b-0cca8645c150";
const empty="0eab9a94-4b00-437e-9879-13e09634750c";
const cambridge="32db808e-1bd3-454c-a020-8512ee05b6e5";
const read=selector=>page.$eval(selector,e=>e.textContent);
const snippet=()=>read(access+" code");
const choose=layer=>page.select(picker,"layer/"+layer);
const start=async(id,uuid)=>{
  await open("/explore?address="+id+"&addressUuid="+uuid);
  await scroll(access+">summary");
  await click(access+">summary");
  await wait(picker);
  await choose("stormwater");
};
const exported=async(uuid,layer)=>JSON.parse(await receive("addr-"+uuid+"-"+layer+".geojson",
  ()=>click(pages,"Download full GeoJSON")));
const capture=async title=>{await scroll(pages);await shot(title);};
const layerUrl=base+"/api/v1/properties/"+many+"/layers/stormwater";
const fetchPage=async url=>{
  const response=await fetch(url);
  assert.equal(response.status,200);
  return response.json();
};

try {
  await page.setViewport({width:1440,height:990});
  await start(4872,many);
  await text(pages,"1–25 of 221 features");
  assert.equal(await snippet(),layerUrl);
  assert(await page.$eval(prev,el=>el.disabled));
  const first=await fetchPage(layerUrl);
  const layerVersion=first.layerVersion;
  assert.match(layerVersion,/^[0-9a-f]{24}$/);
  await capture("first");
  await click(next);
  await text(pages,"26–50 of 221 features");
  const second=await snippet();
  assert.equal(second,layerUrl+"?offset=25&layerVersion="+layerVersion);
  assert.equal(await page.$eval(access+" a",a=>a.href),second);
  const secondPage=await fetchPage(second);
  assert.equal(secondPage.page.offset,25);
  await click(pages,"Preview properties");
  await page.select(".ex-layer-properties select","24");
  assert.deepEqual(JSON.parse(await read(".ex-layer-properties pre")),secondPage.features.at(-1).properties);
  await click(access,"Connect");
  const command=await snippet();
  const body=JSON.parse(command.match(/--data '(.+)'/)[1]);
  assert.deepEqual(body,{key:many,layer:"stormwater",offset:25,layerVersion});
  const procedure=command.match(/curl -fsS '(.+)'/)[1];
  assert.equal(new URL(procedure).origin,new URL(base).origin);
  const response=await fetch(procedure,{method:"POST",headers:{"Content-Type":"application/json","Connect-Protocol-Version":"1"},body:JSON.stringify(body)});
  assert.equal(response.status,200);
  assert.deepEqual((await response.json()).features,secondPage.features);
  await click(access,"MCP");
  assert.deepEqual(JSON.parse(await snippet()),{name:"get_property_layer",arguments:{key:many,layer:"stormwater",offset:25,layer_version:layerVersion}});
  await capture("preview");
  await click(pages,"Hide properties");
  await page.select(select,"200");
  await text(pages,"201–221 of 221 features");
  assert(await page.$eval(next,el=>el.disabled));
  assert.equal(JSON.parse(await snippet()).arguments.offset,200);
  const file=await exported(many,"stormwater");
  assert.equal(file.page,undefined);
  assert.equal(file.layerVersion,layerVersion);
  assert.deepEqual(file.stormwater,first.stormwater);
  assert.equal(file.attribution,first.attribution);
  const expected=[];
  for(let i=0;i<221;i+=25)expected.push(...(await fetchPage(layerUrl+"?offset="+i)).features);
  assert.deepEqual(file.features,expected);
  await click(prev);
  await text(pages,"176–200 of 221 features");
  await choose("surroundings");
  await text(pages,"1–25 of 36 features");
  assert.deepEqual(JSON.parse(await snippet()).arguments,{key:many,layer:"surroundings"});
  await click(access,"HTTP");
  await choose("stormwater");
  await text(pages,"1–25 of 221 features");
  console.log("Matched all 221 features to nine independent pages");
  await page.setViewport({width:320,height:720,isMobile:true,hasTouch:true});
  await start(4872,many);
  await text(pages,"1–25 of 221 features");
  await click(next);
  await text(pages,"26–50 of 221 features");
  await capture("phone");
  await click(access+">summary");
  await wait(".ex-access:not([open])");
  await click(access+">summary");
  await text(pages,"1–25 of 221 features");
  assert.equal(await snippet(),layerUrl);

  const hold=Promise.withResolvers();
  let state="change";
  const release=await intercept("stormwater",async url=>{
    const offset=url.searchParams.get("offset");
    if(state==="change" && offset==="100") {
      const body=await fetchPage(url);
      return {status:200,body:{...body,layerVersion:"c".repeat(24)}};
    }
    if(state==="stale" && offset==="25")return {status:422,body:{message:"This property layer changed."}};
    if(state==="hold" && offset==="25") {
      await hold.promise;
      return false; // The layer change aborts this request.
    }
  });
  await click(pages,"Download full GeoJSON");
  await text(pages+'[role="alert"]',"layer changed");
  await capture("interrupted");
  state="stale";
  await click(next);
  await text(pages,"Start over");
  assert.equal(await page.$(select),null);
  await click(pages,"Start over");
  await text(pages,"1–25 of 221 features");
  state="hold";
  const aborted=[];
  page.on("requestfailed",req=>{
    if(req.url()===second)aborted.push(req.failure()?.errorText);
  });
  await click(next);
  await text(pages,"Loading layer");
  await capture("loading");
  await choose("surroundings");
  hold.resolve();
  await text(pages,"1–25 of 36 features");
  assert.equal(await snippet(),layerUrl.replace("stormwater","surroundings"));
  await release();
  assert(aborted.some(message=>message?.includes("ABORTED")),aborted.join(", "));
  await start(5012,empty);
  await text(pages,"0 features");
  assert.equal(await page.$(".ex-layer-nav"),null);
  const result=await exported(empty,"stormwater");
  assert.deepEqual(result.features,[]);
  assert.equal(result.stormwater.pits,0);
  await capture("empty");
  await start(29790,cambridge);
  await text(pages,"No checked City of Melbourne");
  assert(!await page.$(pages+" b"));
  assert(!await page.$(pages+" svg"));
  await capture("unknown");
  await choose("street");
  await text(pages,"3 features");
  const street=await exported(cambridge,"street");
  assert(street.street.surfaces.length>0 && street.street.surfaces.every(s=>street.features.some(f=>f.properties.key===s.key)));
  assert.deepEqual(errors,[]);
  console.log("Verified versioned pages, preview, HTTP, Connect, MCP, full exports, failure recovery and phone layout.");
} catch (error) {
  console.error("Layer controls",await page.$eval(access,el=>el.innerText.slice(0,360)).catch(()=>"Unavailable"));
  throw error;
} finally {
  await close();
}
