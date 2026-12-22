// Shared browser setup for the optional local property layers.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { browserDownloads } from "./browser-downloads.mjs";
import { graphicsArgs } from "./browser-graphics.mjs";

// Exercise the public share button without replacing the system clipboard.
export async function copyPropertyLink(page) {
  await page.evaluate(()=>Object.defineProperty(navigator,"clipboard",{configurable:true,value:{
    writeText:async s=>{window.copiedLink=s;},
  }}));
  const button='[aria-label="Copy property link"]';
  await page.waitForSelector(button,{visible:true});
  await page.click(button);
  await page.waitForFunction(()=>!!window.copiedLink);
  return new URL(await page.evaluate(()=>window.copiedLink));
}

// Check the projected anchors, marker bounds and the visible distance paths.
export async function checkSlopeLabels(page,angle) {
  const result=await page.evaluate(()=>{
    const m=window.__addrMap, canvas=m.getCanvas().getBoundingClientRect();
    const nodes=[...document.querySelectorAll(".ground-marker,.map-pin-distance:not([hidden]),.map-selected,.map-selected-number,.map-water-end,.map-water-point[aria-current]")];
    const visible=nodes.filter(n=>getComputedStyle(n).visibility==="visible");
    const boxes=visible.map(node=>node.getBoundingClientRect());
    const clear=boxes.every((b,i)=>b.width>0 && b.left>=canvas.left && b.right<=canvas.right &&
      b.top>=canvas.top && b.bottom<=canvas.bottom &&
      boxes.slice(0,i).every(r=>r.right<=b.left || b.right<=r.left || r.bottom<=b.top || b.bottom<=r.top));
    const ground=visible.filter(n=>n.matches(".ground-marker"));
    const section=m.getSource("selected-property-evidence").serialize().data.features.find(f=>f.properties.id==="profile-0");
    const offsets=ground.map((node,i)=>{
      const pos=m.project(section.geometry.coordinates[i]);
      const anchor=node.closest(".ground-anchor").getBoundingClientRect();
      return Math.hypot(anchor.left-canvas.left-pos.x,anchor.top-canvas.top-pos.y);
    });
    const traces=[...document.querySelectorAll("[data-map-gap] path:last-child")].map(path=>{
      if(!path.getAttribute("d"))return [];
      const ctm=path.getScreenCTM(),length=path.getTotalLength();
      return Array.from({length:101},(_,i)=>path.getPointAtLength(length*i/100).matrixTransform(ctm));
    }).flat();
    const legible=ground.every(node=>{
      const r=node.getBoundingClientRect();
      return traces.every(({x,y})=>x<r.left-2.5 || x>r.right+2.5 || y<r.top-2.5 || y>r.bottom+2.5);
    });
    return {clear,offsets,legible,labels:visible.map(node=>node.textContent)};
  });
  assert(result.clear && result.legible && result.offsets.length===2 && Math.max(...result.offsets)<.5,
    "Slope labels at "+angle+"° "+JSON.stringify(result));
  return result.labels;
}

export async function mapChecks(name) {
  const base=process.env.APP_URL || "http://127.0.0.1:3008";
  const timeout=Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 90000;
  const output=process.env.SHOT_DIR || path.join(tmpdir(),"addr-"+name);
  mkdirSync(output,{recursive:true});
  const browser=await puppeteer.launch({
    executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless:true,timeout,protocolTimeout:Math.max(timeout,180000),args:graphicsArgs("hardware"),
  });
  const page=await browser.newPage();
  page.setDefaultTimeout(timeout);
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  const downloads=mkdtempSync(path.join(tmpdir(),"addr-"+name+"-"));
  const open=link=>page.goto(new URL(link,base).href,{waitUntil:"domcontentloaded"});
  const wait=selector=>page.waitForSelector(selector,{visible:true});
  const scroll=async selector=>{await wait(selector);await page.$eval(selector,el=>el.scrollIntoView({block:"center",behavior:"instant"}));};
  const text=(selector,value)=>page.waitForFunction((s,t)=>{
    const element=document.querySelector(s);
    return (element?.innerText ?? element?.textContent)?.includes(t);
  },{},selector,value);
  const click=async (selector,caption)=>{
    if(!caption){await wait(selector);await page.click(selector);return;}
    const handle=await page.waitForFunction((s,c)=>Array.from(document.querySelectorAll(s+" button")).find(b=>
      b.innerText.trim()===c && b.getClientRects().length && !b.disabled),{},selector,caption);
    await handle.asElement().click();
    await handle.dispose();
  };
  const shot=async label=>{
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),"Unexpected overflow in "+label);
    await page.screenshot({path:path.join(output,name+"-"+label+".png")});
    console.log("Checked",name,label);
  };
  const copiedLink=()=>copyPropertyLink(page);
  // Intercept just the layer under test in this page. Other requests,
  // including worker scripts and map tiles, keep going to their sources.
  const intercept=async(layer,callback)=>{
    const cdp=await page.createCDPSession();
    const mock=({requestId},responseCode,body)=>cdp.send("Fetch.fulfillRequest",{
      requestId,responseCode,body:Buffer.from(JSON.stringify(body)).toString("base64"),
      responseHeaders:[{name:"Content-Type",value:"application/json"},{name:"Cache-Control",value:"no-store"}],
    });
    cdp.on("Fetch.requestPaused",async req=>{
      const response=await callback(new URL(req.request.url));
      // A test can hold a page until the browser cancels it on a layer change.
      if(response===false)return;
      if(!response)return cdp.send("Fetch.continueRequest",{requestId:req.requestId});
      return mock(req,response.status,response.body);
    });
    await cdp.send("Fetch.enable",{patterns:[{urlPattern:new URL("/api/v1/properties/*/layers/"+layer+"*",base).href}]});
    return async()=>{
      await cdp.send("Fetch.disable");
      await cdp.detach();
    };
  };
  // Measure the connector as rendered, including its CSS positioning and
  // projection above terrain. Leave the radius of the end marker uncovered.
  const checkGap=async(source,radius)=>{
    const result=await page.evaluate(async (source,radius)=>{
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const map=window.__addrMap;
      const nodes=document.querySelectorAll('[data-map-gap="'+source+'"]');
      const line=nodes[0]?.querySelector("path:last-child");
      if(nodes.length!==1 || !line || getComputedStyle(line).pointerEvents!=="none")return {nodes:nodes.length};
      const gap=map.getSource(source).serialize().data.features.find(f=>f.properties.kind==="gap");
      const [a,b]=gap.geometry.coordinates.map(p=>map.project(p));
      const canvas=map.getCanvas().getBoundingClientRect();
      const pathLength=line.getTotalLength();
      const distance=Math.hypot(b.x-a.x,b.y-a.y);
      if(distance<=radius+8)return {error:pathLength,distance};
      const at=n=>line.getPointAtLength(n).matrixTransform(line.getScreenCTM());
      const from=at(0),to=at(pathLength);
      const start=Math.hypot(from.x-canvas.left-a.x,from.y-canvas.top-a.y);
      const end=Math.hypot(to.x-canvas.left-b.x,to.y-canvas.top-b.y);
      return {error:Math.max(start,Math.abs(end-radius),Math.abs(distance-pathLength-radius)),start,end,distance,pathLength};
    },source,radius);
    assert(result.error<.1,source+" overlay misaligned "+JSON.stringify(result));
  };
  const receive=await browserDownloads(browser,downloads,timeout);
  const close=async()=>{
    await browser.close();
    rmSync(downloads,{recursive:true,force:true});
  };
  return {page,errors,base,open,wait,scroll,checkGap,text,click,shot,copiedLink,intercept,receive,close};
}
