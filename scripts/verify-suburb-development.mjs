// Compare a constrained site search with the human-facing site & feasibility
// views. The illustrative budget exists only in an isolated Chrome profile.
import assert from "node:assert/strict";
import { mkdir,mkdtemp } from "node:fs/promises";
import path from "node:path";
import { tmpdir } from "node:os";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";

const app=new URL(process.env.APP_URL||"http://127.0.0.1:3008");
const out=process.env.SHOT_DIR||await mkdtemp(path.join(tmpdir(),"addr-development-"));
await mkdir(out,{recursive:true});
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  args:graphicsArgs(),headless:true,timeout:90000,protocolTimeout:180000});
const page=await browser.newPage();
page.setDefaultTimeout(25000);
const errors=[],privateData=[];
const distinctive="765432";
page.on("pageerror",error=>errors.push(error.message));
page.on("request",r=>{if (new URL(r.url()).searchParams.get("budget") || r.url().includes(distinctive)) privateData.push(r.url());});
const visible=(text,s="body")=>page.waitForFunction((s,text)=>document.querySelector(s)?.innerText.includes(text),{},s,text);
const choose=async(selector,label)=>{
  const el=await page.waitForFunction((s,t)=>[...document.querySelectorAll(s)].find(item=>item.getClientRects().length && !item.disabled && item.innerText.includes(t)),{},selector,label);
  await el.asElement().evaluate(e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  await el.asElement().click();
};
const shot=async(name,selector)=>{
  await page.addStyleTag({content:"nextjs-portal{display:none}"});
  if (selector) await page.$eval(selector,e=>e.scrollIntoView({block:"center",behavior:"instant"}));
  await page.evaluate(()=>document.fonts.ready);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.screenshot({path:path.join(out,"development-"+name+".png")});
};
const setValue=async(selector,value,index=0)=>{
  await page.$$eval(selector,(elements,value,index)=>{
    const el=elements[index];
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,value);
    el.dispatchEvent(new Event("input",{bubbles:true}));
  },String(value),index);
};
const project='[aria-label="Project feasibility"]';
try {
  await page.setViewport({width:1366,height:940});
  await page.goto(app.origin+"/explore?view=sites&panel=filters&salCode=21755",{waitUntil:"domcontentloaded"});
  await choose("aside summary","Land, buildings");
  const filters={minLotM2:1200,maxLotM2:1500,minFrontageM:30,minDepthM:35,maxGrade:10,maxCoveragePercent:20,
    minRemainingM2:1000,minCombinedM2:3000,streetName:"Cambridge Road"};
  for (const [k,value] of Object.entries(filters)) await setValue("aside form input[name="+k+"]",value);
  await page.select("aside select[name=zoneCode]","GRZ1");
  await page.select("aside select[name=planningCode]","DDO8");
  await shot("filters","aside form input[name=maxGrade]");
  await choose("aside button","Apply filters");
  await visible("1 site","aside");
  await visible("27 Cambridge Road","aside");
  const url=new URL(page.url());
  for (const [key,value] of Object.entries(filters)) assert.equal(url.searchParams.get(key)?.toLowerCase(),String(value).toLowerCase());
  await choose("aside button","Save search");
  await choose("aside button","27 Cambridge Road");
  await choose("[data-site] summary","Development screen");
  await visible("29 Cambridge Road","[data-site]");
  await visible("18.26%","[data-site]");
  await shot("pair","[data-site] details[open]");
  await choose("[data-site] a","Site design");
  await visible("27 Cambridge Road",".address-top h1");
  await choose("main button","Try 6 × 4 m");
  await visible("24 m² footprint",project);
  const values=[2,2,distinctive,2500,35000,10,700000];
  for (const [i,n] of values.entries()) await setValue(project+" input",n,i);
  await visible("$932,432",project);
  await visible("$466,216",project);
  await visible("$467,568",project);
  await shot("economics",project);
  await page.reload({waitUntil:"domcontentloaded"});
  await visible("$932,432",project);
  await page.setViewport({width:390,height:844});
  await shot("mobile",project);
  assert.ok(!page.url().includes(distinctive));
  assert.ok(await page.$$eval("main a", (links,amount)=>links.every(a=>!a.href.includes(amount)),distinctive));
  await setValue(project+" input",1.5,1);
  await visible("positive whole numbers",project);
  await choose(project+" button","Clear assumptions");
  await page.reload({waitUntil:"domcontentloaded"});
  await visible("24 m² footprint",project);
  assert.equal(await page.$$eval(project+" input",fields=>fields[2].value),"");
  await page.goto(app.origin+"/reports",{waitUntil:"domcontentloaded"});
  await visible("Mooroolbark sites");
  await choose('a[href*="view=sites"]',"Mooroolbark sites");
  await visible("1 site","main");
  assert.equal(new URL(page.url()).searchParams.get("minCombinedM2"),"3000");
  assert.deepEqual(privateData,[]);
  assert.deepEqual(errors,[]);
  console.log("Verified filtered sites, pair, saved search, proposed footprint, budget arithmetic, reload, clear and privacy.",out);
} catch (error) {
  console.error(page.url(),errors,(await page.evaluate(()=>document.body.innerText)).slice(-930));
  await page.screenshot({path:path.join(out,"development-failed.png")});
  throw error;
} finally {await browser.close();}
