// Started by TestTeamBrowser with its disposable, signed Go service.
// Only the sign-in SDK is a fixture. No saved accounts, network sign-ins,
// workspace credentials or existing databases participate in this journey.
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { build } from "vite";

const origin = process.argv[2];
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const shots = process.env.SHOT_DIR;
if (shots) await mkdir(shots, {recursive:true});

const result = await build({
  configFile:"apps/annotation-web/vite.config.ts", logLevel:"error",
  build:{write:false, minify:false},
  plugins:[{
    name:"synthetic-accounts", enforce:"pre",
    resolveId(id) { if (["firebase/app","firebase/auth"].includes(id)) return "\0fixture:"+id; },
    load(id) {
      if (id==="\0fixture:firebase/app") return "export const getApps=()=>[], initializeApp=()=>({})";
      if (id==="\0fixture:firebase/auth") return `
        const uid=window.testMember;
        export const initializeAuth=()=>({authStateReady:async()=>{},currentUser:{uid,getIdToken:async()=>uid}});
        export const onAuthStateChanged=()=>{}, indexedDBLocalPersistence={},browserLocalPersistence={},browserPopupRedirectResolver={};`;
    },
  }],
});
const files = new Map(result.output.map(file=>["/"+file.fileName,file.code ?? file.source]));
const record = {
  address:{id:7,uuid:"test-plot",name:"7 Fixture Road",state:"VIC",suburb:"Mooroolbark",postcode:"3138",lat:-37.79,lon:145.31},
  version:"c".repeat(32),page:{offset:0,total:1},dimensions:[{id:"street",name:"Streetscape",total:1}],
  readings:[{dimension:"street",key:"observed.street.kerb",label:"Kerb height",kind:"number",minimum:0,
    subject:"Nature strip",unit:"mm",version:"b".repeat(32),source:"Field observation"}],
};
const errors = [];
const browser = await puppeteer.launch({executablePath:process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  args:["--disable-background-networking"],headless:true});
const team = "Eastern Survey";
const roster = {editor:"Rae",reviewer:"Jules",viewer:"Lee"};
async function session(role) {
  const page=await (await browser.createBrowserContext()).newPage();
  const uid="fixture-"+role;
  await page.setViewport({width:1360,height:888});
  page.setDefaultTimeout(11000);
  page.on("pageerror",e=>errors.push(String(e)));
  await page.evaluateOnNewDocument(id=>{window.testMember=id;},uid);
  await page.setRequestInterception(true);
  page.on("request",req=>{
    const url=new URL(req.url());
    if (url.protocol==="data:" || url.protocol==="blob:") return req.continue();
    if (url.origin!==origin) return req.abort();
    const key=url.pathname;
    if (key.startsWith("/annotation.v1.AnnotationService/")) return req.continue();
    if (key==="/api/auth/config") return req.respond({contentType:"application/json",
      body:JSON.stringify({enabled:true,sharedWorkspaces:true,firebase:{}})});
    const file=files.get(key==="/" ? "/index.html" : key);
    if (!file) return req.respond({status:404,body:""});
    return req.respond({contentType:key.endsWith(".js")?"text/javascript":key.endsWith(".css")?"text/css":"text/html",body:file});
  });
  async function has(selector,needle="") {
    await page.waitForFunction((s,word)=>Array.from(document.querySelectorAll(s)).some(e=>e.textContent.includes(word)),
      {timeout:9500},selector,needle);
  }
  const click=async (word,selector="button")=>{
    const node=await page.waitForFunction((s,text)=>Array.from(document.querySelectorAll(s)).find(e=>
      e.textContent.trim()===text && !e.matches(":disabled") && e.getClientRects().length),{},selector,word);
    await node.asElement().click();
  };
  const fill=async (s,text)=>{
    await page.$eval(s,el=>{el.focus();el.select();});
    await page.keyboard.type(text);
    assert.equal(await page.$eval(s,el=>el.value),text);
  };
  const shot=async label=>{
    if (shots) await page.screenshot({path:path.join(shots,label+".png")});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
      Array.from(document.querySelectorAll(".ft-body")).every(n=>n.scrollWidth<=n.clientWidth+1)), label+" overflows");
  };
  async function dialog() {
    await page.click(".fa-rail .fa-card");
    await has(".ft-account",uid);
  }
  async function enter() {
    await dialog();
    await click("Refresh access");
    await has("nav strong",team);
    await page.click(".ft-body nav button:last-child");
    await has(".fa-card",team);
    await page.goto(origin+"/?properties=1",{waitUntil:"domcontentloaded"});
  }
  async function open() {
    await has(".pr-home");
    await page.evaluate(data=>{
      const list=new DataTransfer();
      list.items.add(new File([JSON.stringify(data)],"observations.json",{type:"application/json"}));
      const input=document.querySelector('input[type="file"]');
      input.files=list.files;
      input.dispatchEvent(new Event("change",{bubbles:true}));
    },record);
    await has(".pr-editor");
    assert.equal(await page.$(".pr-error"),null);
  }
  await page.goto(origin+"/?properties=1",{waitUntil:"domcontentloaded"});
  await has(".pr-home");
  return {page,uid,dialog,enter,open,has,click,fill,shot};
}

try {
  const owner=await session("owner");
  const members={};
  for (const role of Object.keys(roster)) members[role]=await session(role);
  const {editor,reviewer,viewer}=members;
  await owner.dialog();
  await owner.page.click(".ft-create summary");
  await owner.fill(".ft-create label:first-child input",team);
  await owner.fill(".ft-create label:last-child input","Jo");
  await owner.click("Create and open");
  await owner.has(".fa-card",team);
  await owner.dialog();
  await owner.page.click(".ft-new summary");
  for (const [role,name] of Object.entries(roster)) {
    await owner.fill(".ft-new fieldset > label input",members[role].uid);
    await owner.fill(".ft-new .ft-pair input",name);
    await owner.page.select(".ft-new select",role);
    await owner.click("Grant access");
    await owner.has(".ft-history","Changes to access ("+(2+Object.keys(roster).indexOf(role))+")");
    await members[role].enter();
  }
  await owner.page.click(".ft-new summary");
  await owner.page.click(".ft-history summary");
  await owner.shot("team-access");
  await owner.page.setViewport({width:390,height:844});
  await owner.has(".ft-people");
  await owner.page.$eval(".ft-body",e=>{e.scrollTop=0;});
  await owner.shot("team-access-phone");

  await editor.open();
  await editor.click("Plan check");
  const assigned='[aria-label="Assigned member"]';
  await editor.has(assigned+' option[value="Jules"]');
  assert.deepEqual((await editor.page.$$eval(assigned+" option", options=>options.map(o=>o.value))).sort(),["","Jo","Jules","Rae"]);
  await editor.page.select(assigned,"Rae");
  await editor.fill(".pr-assign textarea","Measure at the driveway");
  await editor.click("Save plan");
  await editor.has(".pr-save","Record observation");
  await editor.click("Record observation");
  await editor.fill('[aria-label="Observed value"]',"170");
  await editor.fill('[aria-label="Evidence"]',"Synthetic ruler measurement");
  await editor.page.select(assigned,"Jules");
  await editor.click("Save for review");
  await editor.has(".pr-buttons","Edit");
  assert.doesNotMatch(await editor.page.$eval(".pr-save",e=>e.innerText),/Approve|Reject|Reopen/);
  await editor.shot("team-editor");
  console.log("PASS editor assignment and measurement without reviewer actions");
  await reviewer.open();
  await reviewer.has(".pr-buttons","Approve");
  await reviewer.has(".pr-editor","Jules");
  await reviewer.fill('[aria-label="Review notes"]',"Read back against the submitted evidence");
  await reviewer.click("Approve");
  await reviewer.has(".pr-save","Reopen review");
  await reviewer.shot("team-reviewed");
  await viewer.open();
  await viewer.has(".pr-buttons","Viewer");
  await viewer.has(".pr-editor","170");
  assert.equal(await viewer.page.$(".pr-buttons button:enabled"),null);
  await viewer.page.reload();
  await viewer.has(".pr-queue","7 Fixture Road");
  await viewer.shot("team-readonly");
  console.log("PASS shared approval, reviewer attribution and read-only access after reload");

  // The form is already open on a separate tab when the owner revokes access.
  await editor.click("Edit");
  await editor.fill('[aria-label="Observed value"]',"175");
  await owner.page.select('[aria-label="Role for Rae"]',"removed");
  await owner.click("Confirm removal");
  await owner.has(".ft-history","Changes to access (5)");
  await editor.click("Save for review");
  await editor.has(".pr-error","Team access changed");
  await editor.shot("team-revoked-draft");
  editor.page.on("dialog",d=>d.accept());
  await editor.page.reload();
  await editor.has(".ft-denied");
  await editor.click("Open my workspace");
  await editor.has(".pr-home");
  assert.equal(await editor.page.$(".pr-queue-row, .pr-resume"),null);
  await editor.has(".fa-card","My own space");
  await editor.open();
  assert.equal(await editor.page.$(".pr-recovery"),null);
  await editor.has(".pr-save","Plan check");
  await reviewer.page.reload();
  await reviewer.open();
  await reviewer.has(".pr-editor","170");
  await reviewer.has(".pr-save","Reopen review");
  assert.deepEqual(errors,[]);
  console.log("PASS removal while editing, no personal draft or record leakage, approved revision survives");
} catch (error) {
  for (const page of await browser.pages()) {
    if (shots) await page.screenshot({path:path.join(shots,"failure-"+(await page.evaluate(()=>window.testMember))+".png")});
    console.error(await page.evaluate(()=>[window.testMember,document.body.innerText.slice(-520)]));
  }
  console.error(errors);
  throw error;
} finally {
  await browser.close();
}
