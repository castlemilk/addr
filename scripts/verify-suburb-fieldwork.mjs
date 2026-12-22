// This journey writes only to a new temporary SQLite store on loopback.
// Refuse all API write targets except our own child process.
import assert from "node:assert/strict";
import { execFileSync,spawn } from "node:child_process";
import { once } from "node:events";
import { mkdir,mkdtemp,rm } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import puppeteer from "puppeteer-core";
import { graphicsArgs } from "./browser-graphics.mjs";

const app=new URL(process.env.APP_URL||"http://127.0.0.1:3008");
assert.ok(["127.0.0.1","localhost"].includes(app.hostname));
const root=await mkdtemp(join(tmpdir(),"addr-review-"));
const out=process.env.SHOT_DIR||await mkdtemp(join(tmpdir(),"addr-quality-"));
await mkdir(out,{recursive:true});
let service,browser,page;
try {
  const bin=join(root,"server");
  execFileSync("go",["build","-trimpath","-o",bin,"./cmd/annotation-server"]);
  const listener=createServer();
  listener.listen(0,"127.0.0.1");
  await once(listener,"listening");
  const address="127.0.0.1:"+listener.address().port;
  listener.close();
  await once(listener,"close");
  const api="http://"+address;
  service=spawn(bin,["--dev","--listen",address,"--sqlite",join(root,"store.sqlite")],{env:{},stdio:["ignore","ignore","pipe"]});
  const running=await Promise.race([once(service.stderr,"data").then(([line])=>String(line)),
    once(service,"exit").then(()=>"process exited"),delay(5000,"timeout",{ref:false})]);
  assert.ok(running.includes("listening on "+address) && running.includes("local-dev=true"),running);
  const sample=async(method,doc)=>{
    const r=await fetch(api+"/api/v1/rpc/"+method,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...doc,expectedRevision:0})});
    assert.equal(r.status,200,await r.text());
  };
  await sample("SaveProject",{project:{id:"synthetic",name:"Fixture"}});
  await sample("SaveItem",{item:{id:"sample",projectId:"synthetic",title:"Mooroolbark test record",adapter:"map",
    status:"unreviewed",source:{center:[145.3,-37.8]}}});
  browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    args:graphicsArgs(),headless:true,timeout:90000});
  page=await browser.newPage();
  page.setDefaultTimeout(20000);
  await page.setRequestInterception(true);
  page.on("request",r=>{
    if (r.method()==="POST" && new URL(r.url()).origin!==api) return void r.abort();
    void r.continue();
  });
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.evaluateOnNewDocument(url=>localStorage.setItem("fieldwork.api.url",url),api);
  const visible=text=>page.waitForFunction(t=>document.body.innerText.includes(t),{},text);
  const click=async(selector,text)=>{
    const el=await page.waitForFunction((s,t)=>[...document.querySelectorAll(s)].find(e=>e.innerText.includes(t)&&!e.disabled),{},selector,text);
    await el.asElement().click();
  };
  const act=text=>click("dialog button",text);
  const shot=async name=>{
    await page.addStyleTag({content:"nextjs-portal {display:none}"});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.screenshot({path:join(out,name+".png")});
  };
  const open=async()=>{
    await page.waitForSelector(".sq-filter input");
    await page.type(".sq-filter input","21755");
    await click(".sq-rows button","Mooroolbark");
    await page.waitForSelector("dialog[open]");
  };
  await page.setViewport({width:1366,height:960});
  await page.goto(app.origin+"/annotations?properties=1&suburbs=1",{waitUntil:"domcontentloaded"});
  await page.waitForSelector(".sq-map canvas");
  await page.waitForFunction(()=>!document.querySelector(".sq .su-progress"));
  await shot("review");
  await open();
  await act("Save for review");
  await visible("Enter the date");
  await page.select("dialog select","correct");
  await page.$eval("dialog input:not([type=date])",e=>e.select());
  await page.keyboard.type("98");
  await page.$eval("dialog input[type=date]",e=>{
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(e,"2025-01-01");
    e.dispatchEvent(new Event("input",{bubbles:true}));
  });
  const secret="SYNTHETIC-WORKSPACE-ONLY";
  await page.type("dialog textarea",secret);
  await act("Link a Fieldwork item");
  await click(".pr-link-picker button","Link");
  await act("Save for review");
  await visible("Saved revision 1");
  await act("Approve");
  await visible("Saved revision 2");
  await page.reload({waitUntil:"domcontentloaded"});
  await open();
  await visible("Approved · r2");
  await visible("Mooroolbark test record");
  await page.setViewport({width:390,height:844});
  await shot("review-mobile");
  await page.$eval("dialog input:not([type=date])",e=>e.select());
  await page.keyboard.type("97");
  await act("Save for review");
  await visible("Saved revision 3");
  await page.click("dialog details summary");
  await act("Restore r2 as draft");
  await act("Save for review");
  await visible("Saved revision 4");
  assert.equal(await page.$eval("dialog input:not([type=date])",e=>e.value),"98");
  await page.click("[aria-label='Close observation']");
  await visible("In review");
  for (const path of ["/api/suburbs/quality?q=21755&measure=planning","/api/v1/suburbs/21755","/suburbs/vic/mooroolbark"]) {
    const response=await fetch(app.origin+path);
    assert.equal(response.status,200,path);
    const body=await response.text();
    assert.ok(!body.includes(secret) && !body.includes("Mooroolbark test record"));
    if (path.includes("quality")) assert.equal(JSON.parse(body).rows[0].source.original,"100");
  }
  assert.deepEqual(errors,[]);
  console.log("Verified evidence attachment, private approvals, reload, revision restore and public isolation.",out);
} catch (error) {
  if (page) console.error((await page.evaluate(()=>document.body.innerText)).slice(-840));
  throw error;
} finally {
  await browser?.close();
  if (service && service.exitCode===null && service.kill()) await once(service,"exit");
  await rm(root,{recursive:true,force:true});
}
