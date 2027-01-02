// Opens every screen in scripts/mock/screens in Chrome at laptop and phone width, on the running mock environment.
// For each it waits for the words it should show, presses what the list says to press, and fails on an error in the
// page, a page wider than the window, or a request that tried to leave this computer. It saves a picture of each, one of the window
// after its presses, and on a phone one of the window at the foot of the page, where the menu bar could cover something.
//   node scripts/mock/browser.mjs [--only words] [--size laptop|phone] [--states full,empty,…]
import assert from "node:assert/strict";
import { existsSync,mkdirSync,writeFileSync } from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "../browser-graphics.mjs";
import { looks } from "./lib/looks.mjs";
import { join } from "./lib/pictures.mjs";
import { cookie,screens } from "./check.mjs";
import { home } from "./copy.mjs";
import { app } from "./env.mjs";

const args=process.argv.slice(2),option=name=>{const at=args.indexOf("--"+name);return at<0 ? undefined : args[at+1];};
const sizes={laptop:{width:1440,height:900,deviceScaleFactor:1},phone:{width:390,height:844,deviceScaleFactor:2,isMobile:true,hasTouch:true}};
const chrome=process.env.CHROME_PATH || ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome","/usr/bin/google-chrome","/usr/bin/chromium"].find(existsSync);
assert(chrome,"Chrome isn’t where it usually is. Set CHROME_PATH to it.");
const out=process.env.OUT_DIR || path.join(home,"pictures");
const only=option("only")?.toLowerCase(),states=option("states")?.split(","),wide=option("size");
const list=(await screens()).filter(s=>(!only || s.name.toLowerCase().includes(only)) && (!states || states.includes(s.state)));
const jobs=Object.entries(sizes).filter(([name])=>!wide || name===wide).flatMap(([size,view])=>list.map(screen=>({size,view,screen})));
/** The longest picture Chrome takes in one go, in its own pixels. Further down it repeats the top of the page and says nothing. */
const TALLEST=8000;
/** The whole page. A long one is taken in pieces and joined, and a piece that starts like the page does is a fault. */
async function picture(page,file,{width,deviceScaleFactor:ratio}) {
  const tall=await page.evaluate(()=>document.documentElement.scrollHeight),step=Math.floor(TALLEST/ratio);
  if (tall<=step) {await page.screenshot({path:file,fullPage:true});return [];}
  const pieces=[];
  for (let y=0;y<tall;y+=step) pieces.push(Buffer.from(await page.screenshot({clip:{x:0,y,width,height:Math.min(step,tall-y)},captureBeyondViewport:true})));
  const {height,repeats}=await join(pieces,file);
  return [...(repeats ? ["has a picture that repeats the top of the page"] : []),...(Math.abs(height-tall*ratio)>ratio*2 ? ["has a picture "+height+" px tall for a page of "+tall*ratio] : [])];
}
const plain=text=>text.replace(/\s+/g," ").toLowerCase();

const browser=await puppeteer.launch({executablePath:chrome,headless:true,args:graphicsArgs(),protocolTimeout:120000});
async function open({size,view,screen:{phone,...screen}}) {
  // A phone keeps some of it behind a panel or a menu, so its list can say other words and presses.
  if (size==="phone") screen={...screen,...phone};
  // A window of its own, so nothing one screen saves is there for the next.
  const context=await browser.createBrowserContext(),page=await context.newPage(),faults=[];
  let result;
  try {
    await page.setViewport(view);
    const signed=await cookie(screen);
    if (signed.cookie) {const [name,value]=signed.cookie.split("=");await context.setCookie({name,value,domain:"127.0.0.1",path:"/"});}
    if (screen.store) await page.evaluateOnNewDocument(kept=>{for (const [key,value] of Object.entries(kept)) if (localStorage.getItem(key)===null) localStorage.setItem(key,JSON.stringify(value));},screen.store);
    page.on("pageerror",error=>faults.push("error in the page: "+String(error.message).slice(0,200)));
    page.on("dialog",dialog=>dialog.dismiss());
    page.on("request",request=>{const url=new URL(request.url());if (/^http/.test(url.protocol) && !["127.0.0.1","localhost"].includes(url.hostname)) faults.push("asked for "+url.hostname);});
    page.on("response",response=>{if (response.status()>=500 && !(screen.reads ?? []).some(read=>read.status===response.status())) faults.push(new URL(response.url()).pathname+" answered "+response.status());});
    const reply=await page.goto(app+screen.path,{waitUntil:"domcontentloaded",timeout:60000});
    if (reply?.status()!==(screen.status ?? 200)) faults.push("answered "+reply?.status());
    const shows=async word=>page.waitForFunction(text=>{
      const fields=[...document.querySelectorAll("input,textarea,select,[aria-label],[title],[placeholder]")].map(e=>[e.value,e.getAttribute("aria-label"),e.title,e.placeholder].join(" ")).join(" ");
      return (document.body.innerText+" "+fields).replace(/\s+/g," ").toLowerCase().includes(text);
    },{timeout:20000,polling:200},plain(word)).then(()=>true,()=>false);
    for (const word of screen.seen ?? []) if (!await shows(word)) faults.push("doesn’t show “"+word+"”");
    await page.evaluate(()=>document.fonts.ready.then(()=>null));
    // A phone zooms out to fit what is too wide, and its window grows with it, so the page is measured against the width asked for.
    const spill=await page.evaluate(width=>{
      if (!document.querySelector("meta[name=viewport]")) return 0;
      const bar=document.body.appendChild(document.createElement("div"));
      bar.style.cssText="position:fixed;left:0;right:0;height:0;visibility:hidden";
      const wide=Math.round(Math.max(bar.getBoundingClientRect().width,innerWidth,document.documentElement.scrollWidth));
      bar.remove();
      return wide-width;
    },view.width);
    if (spill>1) faults.push("is "+spill+" px wider than the window");
    // Some of a long page is only drawn once it is near. Go down it and back before the picture.
    await page.evaluate(async ()=>{
      const wait=ms=>new Promise(done=>setTimeout(done,ms));
      for (let y=0;y<document.documentElement.scrollHeight && y<60000;y+=innerHeight) {scrollTo({top:y,behavior:"instant"});await wait(40);}
      await wait(200);scrollTo({top:0,behavior:"instant"});await wait(60);
    });
    const file=[screen.area,screen.name.toLowerCase().replace(/[^a-z0-9]+/g,"-").replace(/^-|-$/g,"").slice(0,80),size].join("-")+".png";
    // The street in the footer is drawn once it is near. A page that has one has to show it.
    const blank=await page.evaluate(async ()=>{
      const street=document.querySelector("footer canvas");
      if (!street?.getClientRects().length) return false;
      street.scrollIntoView({block:"end",behavior:"instant"});
      const drawn=()=>street.width>2 && street.height>40 && street.getContext("2d").getImageData(street.width>>1,street.height-30,1,1).data[3]>0;
      for (let i=0;i<100 && !drawn();i++) await new Promise(done=>setTimeout(done,100));
      const none=!drawn();
      scrollTo({top:0,behavior:"instant"});
      return none;
    });
    if (blank) faults.push("leaves the street in the footer blank");
    faults.push(...await picture(page,path.join(out,file),view).catch(error=>["has no whole picture: "+String(error.message).slice(0,120)]));
    const more=[],alsoAs=async part=>{const name=file.replace(/\.png$/,"-"+part+".png");await page.screenshot({path:path.join(out,name)}).then(()=>more.push(name),error=>faults.push("has no picture "+part+": "+String(error.message).slice(0,120)));};
    if (size==="phone" && await page.evaluate(()=>{scrollTo({top:document.documentElement.scrollHeight,behavior:"instant"});return scrollY>0;})) {
      await new Promise(done=>setTimeout(done,150));await alsoAs("foot");
      await page.evaluate(()=>scrollTo({top:0,behavior:"instant"}));
    }
    for (const {press,seen} of screen.act ?? []) {
      const target=/\[|^[.#]/.test(press) ? await page.waitForSelector(press,{timeout:8000}).catch(()=>null) : (await page.evaluateHandle(words=>{
        const clean=t=>(t ?? "").replace(/\s+/g," ").trim().toLowerCase(),all=[...document.querySelectorAll("button,a,summary,label,[role=button],[role=tab],[role=radio]")].filter(e=>e.getClientRects().length);
        return all.find(e=>clean(e.innerText)===words || clean(e.getAttribute("aria-label"))===words) ?? all.find(e=>clean(e.innerText).includes(words));
      },plain(press))).asElement();
      if (!target) {faults.push("has nothing to press called “"+press+"”");continue;}
      await target.evaluate(e=>e.scrollIntoView({block:"center",behavior:"instant"}));
      await target.click().catch(()=>target.evaluate(e=>e.click()));
      if (seen && !await shows(seen)) faults.push("doesn’t show “"+seen+"” after “"+press+"”");
    }
    if (screen.act?.length) await alsoAs("pressed");
    result={name:screen.name,path:screen.path,size,file,...(more.length && {more}),faults:[...new Set(faults)]};
  } catch (error) { result={name:screen.name,path:screen.path,size,faults:[...faults,String(error.message).slice(0,200)]}; }
  finally { await context.close().catch(()=>{}); }
  console.log((result.faults.length ? "✗ " : "✓ ")+size+"  "+screen.name+result.faults.map(f=>"\n    "+f).join(""));
  return result;
}
mkdirSync(out,{recursive:true});
let results;
try { results=await looks(jobs,open); }
finally { await browser.close(); }
writeFileSync(path.join(out,"results.json"),JSON.stringify(results,null,1));
const bad=results.filter(r=>r.faults.length).length,slow=results.filter(r=>r.first && !r.faults.length).length;
console.log("\n"+(results.length-bad)+" of "+results.length+" are right"+(slow ? ", "+slow+" of them on the second look" : "")+". The pictures are in "+out);
if (bad) process.exitCode=1;
