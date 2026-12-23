// Exercise the built Next app on loopback. Never sign in to, seed or write
// through an existing server. Every run owns a new, disposable member store.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { access, mkdir, mkdtemp, rm } from "node:fs/promises";
import { DatabaseSync } from "node:sqlite";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as wait } from "node:timers/promises";
import puppeteer from "puppeteer-core";
import sharp from "sharp";
import { verifyUpdates } from "./verify-updates.mjs";
import { graphicsArgs } from "./browser-graphics.mjs";

const cwd=resolve(process.env.ADDR_COMMUNITY_APP || ".");
await access(join(cwd,".next/BUILD_ID")).catch(()=>{throw Error("Build the local app with pnpm build first.");});
const out=process.env.SHOT_DIR || await mkdtemp(join(tmpdir(),"addr-discussion-screens-"));
await mkdir(out,{recursive:true});
const socket=createServer();
socket.listen(0,"127.0.0.1");
await once(socket,"listening");
const {port}=socket.address();
const base="http://127.0.0.1:"+port;
await new Promise(done=>socket.close(done));
const directory=await mkdtemp(join(tmpdir(),"addr-discussion-"));
const server=spawn(process.execPath,["node_modules/next/dist/bin/next","start","-H","127.0.0.1","-p",String(port)],{
  cwd,env:{...process.env,NEXT_TELEMETRY_DISABLED:"1",ADDR_COMMUNITY_DIR:directory,ADDR_UPDATES_DIR:directory,ADDR_COMMUNITY_ORIGIN:base},
  stdio:["ignore","pipe","pipe"]
});
let logs="";
for (const stream of [server.stdout,server.stderr]) stream.on("data",chunk=>{logs=(logs+chunk).slice(-4000);});
const address="32db808e-1bd3-454c-a020-8512ee05b6e5";
const street="21755:CAMBRIDGE ROAD";
const location=key=>"/community?"+new URLSearchParams({place:key});
const password=randomUUID();
const errors=[];
let browser;

async function boot() {
  for (let i=0;i<120 && server.exitCode===null;i++) {
    const response=await fetch(base+"/api/community?place="+address,{redirect:"error"}).catch(()=>null);
    if (response) {
      assert.equal(response.status,200,"Install the suburb release with the Mooroolbark register.");
      assert.deepEqual((await response.json()).results,[]);
      await access(join(directory,"community.sqlite"));
      assert.equal(server.exitCode,null);
      return;
    }
    await wait(250);
  }
  throw Error("Community server failed to start");
}

async function visit(width) {
  const context=await browser.createBrowserContext();
  const page=await context.newPage();
  page.setDefaultTimeout(18000);
  page.on("pageerror",e=>errors.push(e.message));
  const size=w=>page.setViewport({width:w,height:w>=1000?920:844,deviceScaleFactor:1});
  await size(width);
  const ready=s=>page.waitForSelector(s,{visible:true});
  const gone=s=>page.waitForSelector(s,{hidden:true});
  const click=async s=>(await ready(s)).click();
  const visible=(s,t)=>page.waitForFunction((s,t)=>[...document.querySelectorAll(s)].some(el=>el.innerText.includes(t)),{},s,t);
  const choose=async (s,t)=>{
    const button=await page.waitForFunction((s,t)=>[...document.querySelectorAll(s)].find(el=>
      el.innerText.trim()===t && !el.disabled && el.getClientRects().length),{},s,t);
    await button.asElement().click();
  };
  const go=async path=>{
    const response=await page.goto(base+path,{waitUntil:"domcontentloaded"});
    assert.equal(response?.status(),200);
  };
  const shot=async name=>{
    await page.evaluate(()=>document.fonts.ready);
    const excess=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
    assert.ok(excess<=1,name+" overflows by "+excess);
    await page.screenshot({path:join(out,name+".png")});
  };
  const option=name=>click('dialog button[aria-label="'+name+'"]');
  const credentials=async (name,secret=password)=>{
    await ready('dialog input[name="username"]');
    await page.type('dialog input[name="username"]',name);
    await page.type('dialog input[name="password"]',secret);
  };
  const joinAs=async (name,animal,sky,wear)=>{
    await credentials(name);
    await option(animal);
    await option(sky);
    await choose(".co-wear button",wear);
    await shot(name+"-profile");
    await choose("dialog button","Create profile");
    await ready('.co-account svg[data-avatar="'+name+'"]');
  };
  const comment=async (selector,text)=>{
    await choose(selector+" button","Reply");
    await ready(".co-reply-form textarea");
    await page.type(".co-reply-form textarea",text);
    await choose(".co-reply-form button","Post reply");
    await visible(".co-reply .co-body",text);
    await gone(".co-reply-form");
  };
  return {page,go,ready,gone,choose,click,visible,size,shot,option,credentials,joinAs,comment};
}

// Measure the background directly under the letters. A solid CSS background
// colour alone misses the trees and buildings behind a long heading.
async function checkHeadingContrast(page) {
  const title=await page.waitForSelector(".co-hero h1",{visible:true});
  const ink=await title.evaluate(async el=>{
    await document.fonts.ready;
    return getComputedStyle(el).color.match(/\d+/g).slice(0,3).map(Number);
  });
  await page.waitForSelector(".co-hero button[aria-expanded]",{visible:true});
  const clear=await title.evaluate(el=>{
    const button=el.closest(".co-hero").querySelector("button[aria-expanded]").getBoundingClientRect();
    const text=document.createRange();
    text.selectNodeContents(el);
    return [...text.getClientRects()].every(line=>line.right<=button.left || line.top>=button.bottom);
  });
  assert.ok(clear,`Title overlaps the illustration button at ${page.viewport().width}px`);
  const pixels=async()=>sharp(await title.screenshot()).removeAlpha().raw().toBuffer();
  const shown=await pixels();
  const hide=await page.addStyleTag({content:".co .co-hero h1 { color:transparent!important }"});
  const bg=await pixels().finally(()=>hide.evaluate(el=>el.remove()));
  assert.equal(shown.length,bg.length);
  const linear=v=>v<=10?v/3294.6:((v/255+.055)/1.055)**2.4;
  const light=(bytes,i)=>.2126*linear(bytes[i])+.7152*linear(bytes[i+1])+.0722*linear(bytes[i+2]);
  const text=light(ink,0)+.05;
  let sampled=0,dim=0;
  for (let i=0;i<shown.length;i+=3) {
    // Skip antialiased edges and pixels outside the glyphs.
    if (Math.abs(shown[i]-ink[0])+Math.abs(shown[i+1]-ink[1])+Math.abs(shown[i+2]-ink[2])>10 ||
        shown[i]===bg[i] && shown[i+1]===bg[i+1] && shown[i+2]===bg[i+2]) continue;
    const ratio=(light(bg,i)+.05)/text;
    sampled++;
    if (Math.max(ratio,1/ratio)<3) dim++;
  }
  assert.ok(sampled>100 && dim<=sampled*.01,`Low title contrast at ${page.viewport().width}px for ${dim}/${sampled} pixels`);
}

async function checkLandscapes() {
  const {page,go,size,shot,click,visible,ready}=await visit(1440);
  const expand=async (sal,name)=>{
    await click(".co-hero button[aria-expanded]");
    await page.waitForSelector(".su-print",{visible:true});
    assert.ok((await page.$eval(".su-print img",img=>img.alt)).endsWith(name));
    await page.waitForFunction(sal=>{
      const img=document.querySelector(".su-print img");
      return img?.naturalWidth>0 && img.currentSrc.endsWith("/"+sal+".webp") &&
        img.clientWidth<=innerWidth && document.documentElement.scrollWidth<=innerWidth;
    },{},sal);
    await visible(".su-print figcaption","AI illustration");
    if (sal==="51248") {
      await visible(".su-print figcaption","former colour");
      assert.equal(await page.$eval(".su-print figcaption a",a=>new URL(a.href).hostname),"www.esperance.wa.gov.au");
    } else assert.equal(await page.$(".su-print figcaption a"),null);
    await shot("full-print-"+sal);
    await click(".co-hero button[aria-expanded]");
    await page.waitForSelector(".su-print",{hidden:true});
  };
  const decoded=async path=>{
    // A fresh checkout has only the early prints. National batch files all
    // have a native 3:1 frame, checked here after the browser decodes them.
    const file=join(cwd,"public",path);
    const {width,height}=existsSync(file) ? await sharp(file).metadata() : {width:1536,height:512};
    await page.waitForFunction((path,width,height)=>{
      const img=document.querySelector(".co-hero img");
      return img?.naturalWidth===width && img.naturalHeight===height &&
        img.alt==="" && new URL(img.currentSrc).pathname===path;
    },{},path,width,height);
  };
  const docklands="/addr/community/landscapes/20766.webp";
  const homeLookup='#community [role="combobox"]';
  const communityOption=key=>'#community [role="option"][href="'+location(key)+'"]';
  await go("/?community=Richmond#community");
  await ready(communityOption("22170"));
  await ready(communityOption("13375"));
  await page.waitForNetworkIdle();
  await page.focus(homeLookup);
  await page.keyboard.press("Enter");
  await visible("#community [role=status]","Choose a locality");
  assert.equal(await page.$eval('#search [role="combobox"]',input=>input.value),"");
  await click('#community button[aria-label="Clear community search"]');
  await page.type(homeLookup,"Docklands");
  await click(communityOption("20766"));
  await decoded(docklands);
  await page.reload();
  await decoded(docklands);
  await go("/");
  await click('header a[href="/community"]');
  await decoded("/addr/community/landscapes/AU.webp");
  await click(".co-locate");
  await page.waitForFunction(()=>{
    const images=[...document.querySelectorAll("dialog .co-place-thumb img")];
    return images.length===9 && images.every(img=>img.naturalWidth>0 && img.naturalWidth<500);
  });
  await click('dialog a[href*="place=VIC"]');
  await decoded("/addr/community/landscapes/VIC.webp");
  const search='dialog input[aria-label="Search locations"]';
  for (const [sal,name,slug] of [["22086","Point Cook","point-cook"],["51699","Zuytdorp","zuytdorp"]]) {
    await click(".co-locate");
    await ready(search);
    await page.type(search,name);
    const selector='dialog a[href*="place='+sal+'"]';
    await ready(selector);
    await page.waitForFunction((selector,sal)=>{
      const thumb=document.querySelector(selector+' [data-scene="'+sal+'"] img');
      return thumb?.naturalWidth>0 && thumb.naturalWidth<500;
    },{},selector,sal);
    await shot(slug+"-search");
    await click(selector);
    await visible("h1",name);
    const expected="/addr/community/landscapes/"+sal+".webp";
    await decoded(expected);
    await page.reload();
    await decoded(expected);
    await shot(slug);
    if (sal==="51699") await expand(sal,name);
  }
  await size(390);
  await go(location("51248"));
  await decoded("/addr/community/landscapes/51248.webp");
  await expand("51248","Pink Lake");
  for (const [sal,width] of [["12338",541],["12281",680],["51599",681],["51571",320]]) {
    await size(width);
    await go(location(sal));
    await decoded("/addr/community/landscapes/"+sal+".webp");
    await shot("long-title-"+width);
    await checkHeadingContrast(page);
  }
  await size(1440);
  await go(location("20766"));
  await decoded(docklands);
  await shot("docklands");
  await size(390);
  await click('.co-feed-tabs a[href*="view=updates"]');
  await ready('.co-feed-tabs a[aria-current="page"][href*="view=updates"]');
  await decoded(docklands);
  await click('.co-feed-tabs a[href*="view=topics"]');
  const topics='.co-feed-tabs a[aria-current="page"][href*="view=topics"]';
  await ready(topics);
  await visible("h1","Docklands");
  await decoded(docklands);
  await page.reload();
  await ready(topics);
  await decoded(docklands);
  await shot("docklands-mobile");
  await page.setCacheEnabled(false);
  await page.setRequestInterception(true);
  page.on("request",request=>{
    const url=new URL(request.url());
    const source=url.pathname==="/_next/image" ? new URL(url.searchParams.get("url") || "/",url) : url;
    return source.pathname===docklands || source.pathname==="/addr/community/landscapes/51698.webp"
      ? request.abort() : request.continue();
  });
  await go(location("5d231741-7bdc-40ae-9645-de8db2bb10e8"));
  await visible("h1","Unit 1309");
  await decoded("/addr/community/neighbourhood.webp");
  await shot("landscape-fallback");
  await click(".co-locate");
  await ready(search);
  await page.type(search,"Zanthus");
  const zanthus='dialog a[href*="place=51698"]';
  await ready(zanthus+" svg.lucide-map-pin");
  await shot("preview-fallback");
  await click(zanthus);
  await visible("h1","Zanthus");
  await page.waitForFunction(()=>{
    const img=document.querySelector('.co-hero [data-scene="51698"] img');
    return img?.naturalWidth>0 && img.naturalWidth===3*img.naturalHeight;
  });
  await visible(".co-starter h2","which roads are public in Zanthus");
  await shot("zanthus-mobile");
  await expand("51698","Zanthus");
  await page.browserContext().close();
}

async function checkRecovery(guest,updates=false) {
  const {page,go,shot,choose,visible}=guest;
  await page.setRequestInterception(true);
  let delay=true;
  const blocked=Promise.withResolvers();
  page.on("request",request=>{
    if (delay && new URL(request.url()).pathname==="/api/community") {
      delay=false;
      blocked.resolve(request);
    } else void request.continue();
  });
  await go(location(address)+(updates ? "&view=updates" : ""));
  // The request is held. Check the rendered panel directly, even when
  // Chromium isn't producing animation frames for this browser context.
  const loading=await page.waitForSelector(".co .su-loading");
  assert(await loading.isVisible());
  assert.equal(await loading.evaluate(el=>el.innerText.trim()),updates ? "Opening updates…" : "Opening discussions…");
  await shot(updates?"updates-loading":"loading");
  const request=await blocked.promise;
  await request.respond({status:503,contentType:"application/json",body:JSON.stringify({message:"Temporary outage"})});
  await visible(".su-fail","Temporary outage");
  await shot(updates?"updates-unavailable":"unavailable");
  await choose(".su-fail button","Try again");
  await visible(".co-empty",updates ? "No sources connected" : "Start the first discussion");
  if (!updates) await shot("empty");
  await page.setRequestInterception(false);
  page.removeAllListeners("request");
}

async function startThread(author) {
  const {page,ready,click,choose,joinAs,visible,shot}=author;
  await choose(".co-buttons button","New post");
  await joinAs("Lyrebird","Koala","Eucalyptus","Glasses");
  await ready('dialog[aria-label="New post"]');
  const scopes=await page.$$eval(".co-post-context select:first-of-type",nodes=>Array.from(nodes[0].options,v=>v.value));
  assert.deepEqual(scopes,[address,street,"21755","VIC","AU"]);
  await page.select(".co-post-context label:last-child select","Question");
  await page.type("dialog [name=title]","How is the slope measured?");
  await page.type("dialog [name=body]","Is the grade taken across the whole site? <em>Map</em> https://example.invalid/grade.");
  await shot("new-post");

  // Lose a response after the server commits. A retry should use the same
  // draft identifier, without creating a second copy of the discussion.
  let dropped=false;
  await page.setRequestInterception(true);
  page.on("request",async request=>{
    if (!dropped && request.method()==="POST" && new URL(request.url()).pathname==="/api/community") {
      dropped=true;
      const result=await fetch(request.url(),{method:"POST",headers:request.headers(),body:request.postData()});
      if (!result.ok) errors.push("First post failed with "+result.status);
      return request.abort("failed");
    }
    await request.continue();
  });
  await choose("dialog button","Publish post");
  await ready("dialog .co-error");
  assert.match(await page.$eval("dialog [name=body]",el=>el.value),/whole site/);
  await shot("preserved-draft");
  await page.setRequestInterception(false);
  page.removeAllListeners("request");
  await choose("dialog button","Publish post");
  await visible(".co-original h1","How is the slope measured?");
  await visible(".co-original .co-body","<em>Map</em>");
  assert.equal(await page.$(".co-original em"),null);
  assert.equal(await page.$eval(".co-original .co-body a",el=>el.href),"https://example.invalid/grade");
  assert.equal(await page.$$eval(".co-trail a",els=>els.length),5);
  await click('.co-original [aria-label="Message options"]');
  await choose(".co-more button","Edit");
  await ready("dialog [name=title]");
  await page.$eval("dialog [name=title]",el=>el.select());
  await page.keyboard.type("How is the slope of this block measured?");
  await choose("dialog button","Save changes");
  await visible(".co-original h1","slope of this block");
  const id=Number(new URL(page.url()).searchParams.get("thread"));
  assert.equal(id,1);
  return "/community?thread="+id;
}

async function conversation(a,b,path) {
  await b.go(path);
  await b.click('.co-original [aria-label="Upvote"]');
  await b.joinAs("SnowGum","Platypus","Wattle","Scarf");
  await b.ready('.co-original [aria-label="Upvote"][aria-pressed="true"]');
  await b.comment(".co-original","I would compare the front and back boundaries.");
  await b.shot("first-reply-phone");
  await a.page.reload({waitUntil:"domcontentloaded"});
  await a.ready('.co-original [aria-label="Score"]');
  assert.equal(await a.page.$eval('.co-original [aria-label="Score"]',e=>e.innerText),"1");
  await a.ready('#reply-2 svg[aria-label="Platypus on Wattle, scarf"]');
  await a.comment("#reply-2","Thanks. I’ll check the contours as well.");
  await a.visible("#reply-3 .co-parent","@SnowGum");
  await a.click('button[aria-label="Collapse replies"]');
  await a.gone("#reply-3");
  await a.click('button[aria-label="Expand replies"]');
  await a.ready("#reply-3");
  await a.shot("discussion");
  await a.click(".co-account");
  await a.option("Fairy-wren");
  await a.option("Blue gum");
  await a.choose(".co-wear button","Bow tie");
  await a.choose("dialog button","Save avatar");
  await a.ready('#reply-3 svg[aria-label="Fairy-wren on Blue gum, bow tie"]');
  // Same document, newer reply. No reload from the test.
  await b.page.goto(base+path+"#reply-3");
  await b.ready('#reply-3[data-focus="true"]');
  assert.equal(await b.page.$$eval('.co-thread svg[data-avatar="Lyrebird"][aria-label="Fairy-wren on Blue gum, bow tie"]',
    els=>els.length),2);
  await b.size(320);
  await b.shot("reply-link-small");
  await b.click('.co-tools a[href="/community?view=replies"]');
  await b.visible("h1","Replies to me");
  await b.visible(".co-summary","I’ll check the contours");
  await b.choose(".co-title button","Mark all read");
  await b.gone(".co-tools nav strong");
  await b.choose(".co-summary a","View reply");
  await b.ready('#reply-3[data-focus="true"]');
  assert.equal(new URL(b.page.url()).hash,"#reply-3");
  await b.click('#reply-3 [aria-label="Message options"]');
  await b.choose("#reply-3 .co-more button","Report");
  await b.page.select("dialog select","Other");
  await b.choose("dialog button","Report reply");
  await b.gone("dialog");
  await b.click('#reply-3 [aria-label="Message options"]');
  await b.visible("#reply-3 .co-more","Reported");
  await b.page.keyboard.press("Escape");
  await b.click('#reply-2 [aria-label="Message options"]');
  await b.choose("#reply-2 .co-more button","Delete");
  await b.choose("dialog button","Delete reply");
  await b.visible("#reply-2","Deleted by the author");
  await b.visible("#reply-3","I’ll check the contours");
  assert.equal(await b.page.$("#reply-2 .co-author"),null);
  await b.shot("removed-parent");
}

async function communities(a,b) {
  const {go,ready,choose,visible,page,click,shot}=a;
  await go(location("vicmap-addr-50999467"));
  await visible(".co-summary","slope of this block");
  assert.equal(await page.$$eval(".co-summary",els=>els.length),1);
  await ready('.co-summary svg[aria-label="Fairy-wren on Blue gum, bow tie"]');
  await click('.co-trail a[href="/community?place=21755"]');
  await visible(".co-title h1","Mooroolbark");
  await choose(".co-tabs button","This suburb only");
  await visible(".co-empty","Start the first discussion");
  await choose(".co-buttons button","New post");
  await ready(".co-post-context select");
  assert.equal(await page.$eval(".co-post-context select",el=>el.value),"21755");
  await page.type("dialog [name=title]","Which streets have good shade on the walk to school?");
  await page.select(".co-post-context label:last-child select","Environment");
  await choose("dialog button","Publish post");
  await visible(".co-original h1","good shade");
  await choose(".co-main a","Back to discussions");
  await visible(".co-title h1","Mooroolbark");
  await visible(".co-summary","slope of this block");
  await page.select('[aria-label="Sort posts"]',"Top");
  await page.waitForFunction(()=>document.querySelector(".co-summary h2")?.innerText.includes("slope"));
  await shot("suburb");
  const listing=page.url();
  await choose(".co-summary h2 a","How is the slope of this block measured?");
  await visible(".co-original h1","slope of this block");
  assert.equal(new URL(page.url()).search,"?thread=1");
  await choose(".co-main a","Back to discussions");
  await visible(".co-title h1","Mooroolbark");
  assert.equal(page.url(),listing);
  assert.equal(await page.$eval('[aria-label="Sort posts"]',el=>el.value),"Top");
  await choose(".co-tabs button","This suburb only");
  await page.waitForFunction(()=>document.querySelectorAll(".co-summary").length===1);
  await visible(".co-summary","good shade");
  await choose(".co-tabs button","All posts");
  await visible(".co-summary","slope");
  await click('[aria-label="Search and filter posts"]');
  await page.select('[aria-label="Filter by topic"]',"Environment");
  await page.waitForFunction(()=>document.querySelectorAll(".co-summary").length===1);
  await page.type('.co-filters input',"missing");
  await visible(".co-empty","No matching posts");
  await choose(".co-empty button","Clear filters");
  await visible(".co-summary","slope");
  await click(".co-directory > button");
  await ready('dialog[aria-label="Browse streets"]');
  await click('dialog [aria-label="Next page"]');
  await visible(".su-pages","21–40");
  await page.type("dialog input","Cambridge");
  await choose("dialog a","Cambridge Road");
  await visible("h1","Cambridge Road");
  await visible(".co-summary","slope");
  await click(".co-locate");
  await ready('dialog input[aria-label="Search locations"]');
  await page.type("dialog input","27 Cambridge Road Mooroolbark");
  await click('dialog a[href="/community?place='+address+'"]');
  await visible("h1","27 Cambridge Road");
  await choose(".co-buttons button","Follow");
  await ready('.co-buttons [aria-pressed="true"]');
  await click('.co-tools a[href="/community?view=following"]');
  await visible("h1","Following");
  await visible(".co-summary","slope");
  assert.equal(await page.$$eval(".co-summary",els=>els.length),1);
  await click(".co-account");
  await choose("dialog button","Sign out");
  await visible(".co-title h1","Australia");
  await go("/community?view=mine");
  await visible("h1","Sign in to view your threads");
  await choose(".co-empty button","Sign in");
  await a.credentials("lyrebird");
  await choose("dialog button","Sign in");
  await visible("h1","My threads");
  await visible(".co-summary","good shade");
  await ready('.co-account [data-avatar="Lyrebird"]');
  await b.go(location(street));
  await b.click(".co-account");
  await b.choose("dialog button","Sign out");
  await b.ready(".co-guest");
  await b.choose(".co-buttons button","Follow");
  await b.choose(".co-account-switch button","Sign in");
  await b.credentials("snowgum");
  await b.choose(".co-form-end button","Sign in");
  await b.ready('.co-buttons [aria-pressed="true"]');
  await b.go("/community?view=following");
  await b.visible(".co-interest","Cambridge Road");
  await b.visible(".co-summary","slope");
  await b.shot("following-phone");
}

async function levels(a) {
  const {page,go,visible,choose,ready,click,shot}=a;
  const areas=["AU","VIC","21755",street,address];
  for (const [place,title] of [[street,"Footpaths along Cambridge Road"],
    ["VIC","Comparing suburbs across Victoria"],["AU","Which Australian cities have more tree cover?"]]) {
    await go(location(address));
    await choose(".co-buttons button","New post");
    await ready("dialog select");
    await page.select(".co-post-context label:first-child select",place);
    await page.type("dialog [name=title]",title);
    await choose("dialog button","Publish post");
    await visible(".co-original h1",title);
    assert.equal(await page.$eval(".co-trail a:last-child",el=>new URL(el.href).searchParams.get("place")||"AU"),place);
  }
  for (const [i,key] of areas.entries()) {
    await go(location(key));
    await ready(".co-summary");
    assert.equal(await page.$$eval(".co-summary",els=>els.length),areas.length-i);
    if (key===address) break;
    if (key==="AU") {
      await shot("national");
      await page.evaluate(()=>window.scrollTo({top:500,behavior:"instant"}));
      const before=await page.evaluate(()=>scrollY);
      assert.ok(before>0);
      await choose(".co-summary h2 a","How is the slope of this block measured?");
      await visible(".co-original h1","slope of this block");
      await choose(".co-main a","Back to discussions");
      await visible(".co-title h1","Australia");
      await page.waitForFunction(top=>Math.abs(scrollY-top)<8,{},before);
    }
    await click(".co-tabs button:last-child");
    await page.waitForFunction(()=>document.querySelectorAll(".co-summary").length===1);
    const direct=await page.$eval(".co-post-place a",el=>new URL(el.href).searchParams.get("place")||"AU");
    assert.equal(direct,key);
  }
  await go(location("21354:CAMBRIDGE ROAD"));
  await visible(".co-trail","Kilsyth");
  await visible(".co-empty","Start the first discussion");
  await click(".co-locate");
  await ready("dialog input");
  await page.type("dialog input","Richmond");
  await ready('dialog a[href="/community?place=22170"]');
  await ready('dialog a[href="/community?place=13375"]');
  await click('dialog button[aria-label="Clear search locations"]');
  await page.type("dialog input","1309 241 Harbour Esplanade");
  const unit='dialog a[href="/community?place=5d231741-7bdc-40ae-9645-de8db2bb10e8"]';
  await visible(unit,"Unit 1309");
  await click(unit);
  await visible(".co-title h1","Unit 1309");
  await visible(".co-trail","Docklands");
  await visible(".co-empty","Start the first discussion");
  await shot("unit");
}

async function longThread(a,path) {
  // More than two pages, with a chain spanning both boundaries. Seeding in
  // the temporary DB keeps the real posting and sign-in limits in force.
  const {page,go,ready,size,shot,click,choose}=a;
  await click(".co-account");
  await choose("dialog button","Sign out");
  await ready(".co-guest");
  await size(320);
  await choose(".co-guest button","Join");
  const handle="WattleWalksWestMelbourne";
  assert.equal(handle.length,24);
  await a.joinAs(handle,"Wombat","Lilac","Sunglasses");
  const db=new DatabaseSync(join(directory,"community.sqlite"));
  const user=db.prepare("SELECT id FROM members WHERE name=?").get(handle);
  const insert=db.prepare("INSERT INTO posts(member,nonce,thread,parent,body,created) VALUES(?,?,1,?,?,?)");
  let parent=1;
  db.exec("BEGIN IMMEDIATE");
  try {
    for (let n=1;n<=205;n++) {
      parent=Number(insert.run(user.id,randomUUID(),parent,"Follow-up question "+n,Date.now()).lastInsertRowid);
    }
    db.exec("COMMIT");
  } finally {db.close();}
  const last="#reply-"+parent;
  await go(path+last);
  await ready(last+'[data-focus="true"]');
  await shot("deep-link");
  await page.waitForFunction(selector=>document.querySelector(selector)?.dataset.focus==="false",{},last);
  await click(last+' [aria-label="Upvote"]');
  await ready(last+' [aria-label="Upvote"][aria-pressed="true"]');
  assert.equal(await page.$$eval(".co-reply",els=>els.length),207);
  assert.ok(await page.$eval(last,el=>el.getBoundingClientRect().top<innerHeight));
  await choose(last+" button","Reply");
  await ready(last+" textarea");
  await page.type(last+" textarea","This reply is still a draft.");
  await shot("deep-compose");
  await choose("#reply-"+(parent-1)+" button","Reply");
  await ready("#reply-"+(parent-1)+" textarea");
  await choose(last+" button","Reply");
  await ready(last+" textarea");
  assert.equal(await page.$eval(last+" textarea",el=>el.value),"This reply is still a draft.");
  await choose(last+" button","Cancel");
  await choose(last+" button","Reply");
  await ready(last+" textarea");
  assert.equal(await page.$eval(last+" textarea",el=>el.value),"");
  await choose(last+" button","Cancel");
  await click(last+" .co-parent");
  await ready("#reply-"+(parent-1)+'[data-focus="true"]');
  await go(path);
  await ready(".co-reply");
  assert.equal(await page.$$eval(".co-reply",els=>els.length),100);
  await choose(".co-thread button","Load more replies");
  await page.waitForFunction(()=>document.querySelectorAll(".co-reply").length===200);
  await choose(".co-thread button","Load more replies");
  await ready(last);
}

try {
  await boot();
  browser=await puppeteer.launch({headless:true,protocolTimeout:120000,args:graphicsArgs(),
    executablePath:process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"});
  await checkLandscapes();
  console.log("Verified search thumbnails, suburb art on all three feeds, reload and fallback on a unit page.");
  const author=await visit(1366);
  const reader=await visit(390);
  await checkRecovery(author);
  const path=await startThread(author);
  console.log("Checked outage recovery, anonymous entry, place selector, post retry and editing.");
  await conversation(author,reader,path);
  console.log("Checked two profiles, voting, replies, avatar changes, permalinks, inbox, reporting and deletion.");
  await communities(author,reader);
  await levels(author);
  console.log("Verified publishing at all five levels, interstate locations, duplicate street names and an individual Docklands unit.");
  const guest=await visit(390);
  await checkRecovery(guest,true);
  await verifyUpdates({directory,guest,author,reader,base,street,address,password});
  await longThread(author,path);
  assert.deepEqual(errors,[]);
  console.log("Checked exact and descendant feeds, search, sort, follow, return visits, private views and a 207-reply thread.",out);
} catch (error) {
  console.error(logs);
  if (browser) {
    for (const [i,page] of (await browser.pages()).entries()) {
      if (!page.url().startsWith(base)) continue;
      console.error(i,page.url(),(await page.evaluate(()=>document.body.innerText)).slice(0,900));
      await page.screenshot({path:join(out,"failure-"+i+".png")}).catch(()=>{});
    }
  }
  throw error;
} finally {
  await browser?.close();
  if (server.exitCode===null && server.signalCode===null) {
    const closed=once(server,"exit");
    server.kill();
    await closed;
  }
  await rm(directory,{recursive:true,force:true});
}
