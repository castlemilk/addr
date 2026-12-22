import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { createHash } from "node:crypto";

const {operations} = createRequire(import.meta.url)("../src/gen/property/v1/catalog.json");
const {procedure} = operations.find(o=>o.operationId==="design");

// Connect JSON can omit default scalars and null wrappers. The saved record
// still needs to distinguish zero measurements from unavailable evidence.
function compare(saved,actual,tag="result",connect=false) {
  if (saved && typeof saved==="object") {
    assert.ok(actual,tag);
    for (const [key,value] of Object.entries(saved)) compare(value,actual[key],tag+"."+key,connect);
  } else if (connect && actual===undefined) {
    assert.ok(saved===null || saved===0 || saved===false || saved==="",tag);
  } else if (typeof saved==="number") {
    assert.ok(typeof actual==="number" && Math.abs(saved-actual)<1e-5,tag+" differs: "+saved+" vs "+actual);
  } else assert.equal(actual,saved,tag);
}

export async function verifyReport({page,api,design,click,shot,download,output},label,planCount,expected) {
  const app = new URL(page.url()).origin;
  const send = request=>fetch(new URL(procedure,app),{method:"POST",
    headers:{"Content-Type":"application/json","Connect-Protocol-Version":"1"},body:JSON.stringify(request)});
  const dialog = 'dialog[aria-label="Site report"][open]';
  const initial = await api();
  await click("Report");
  await page.waitForSelector(dialog,{visible:true});
  assert.match(await page.$eval(dialog,d=>d.innerText),expected);
  assert.ok(await page.$eval(dialog,d=>d.scrollWidth<=d.clientWidth+1));
  const original = await page.$eval(dialog+" #addr-site-data",e=>e.textContent);
  await shot("report-preview-"+label);
  const html = await download("addr-"+initial.sitePfi+"-report.html",()=>click("Save HTML"));
  await page.keyboard.press("Escape");
  await page.waitForSelector(dialog,{hidden:true});
  assert.deepEqual(await api(),initial);
  assert.doesNotMatch(html,/<script|<link\s|<iframe|\bon(?:load|error)=|\bsourceId\b|\bcontacts\b|\bagentReviews\b|SEWERPIPES\.|\bpaths\b|\blocalStorage\b/i);
  const offline = await page.browser().newPage();
  const requests = [],errors = [];
  offline.on("request",r=>{ if (!r.url().startsWith("data:")) requests.push(r.url()); });
  offline.on("pageerror",e=>errors.push(e.message));
  try {
    await offline.setOfflineMode(true);
    await offline.setViewport({width:1010,height:980});
    await offline.setContent(html,{waitUntil:"load"});
    const proof = await offline.evaluate(()=>({
      embedded:document.getElementById("addr-site-data").textContent,
      policy:document.querySelector('meta[http-equiv="Content-Security-Policy"]').content,
      plans:[...document.images].map(image=>image.complete && image.naturalWidth>=800 && image.src.startsWith("data:image/png")),
      text:document.body.innerText,
    }));
    assert.match(proof.policy,/default-src 'none'/);
    assert.equal(proof.embedded,original);
    assert.deepEqual(proof.plans,Array(planCount).fill(true));
    assert.match(proof.text,expected);
    const record = JSON.parse(proof.embedded);
    assert.equal(record.format,"addr.site-report.v1");
    assert.ok(record.credits && record.created);
    const {assessment:{release,site},shade} = await design(initial.uuid);
    assert.equal(record.local,initial.utilities.available || !!release.study);
    assert.equal(record.sitePfi,initial.sitePfi);
    assert.equal(record.request.key,initial.uuid);
    assert.equal(record.request.snapshot,initial.snapshot);
    assert.equal(record.elevation,release.elevation);
    assert.equal(record.request.planningVersion,initial.planning.version);
    const {gradePercent,...results} = record.results;
    assert.equal(gradePercent,site.gradePercent);
    compare(results,initial);
    const response = await send(record.request);
    assert.equal(response.status,200);
    const fresh = await response.json();
    assert.equal(fresh.snapshot,record.request.snapshot);
    compare(results,fresh,"Connect",true);
    if (initial.sun.impact) {
      const sample = shade.samples.find(s=>s.hour===initial.sun.hour && s.season===initial.sun.season);
      const digest = createHash("sha256").update(sample.cells).digest("hex");
      assert.equal(record.shade.maskSha256,digest);
      assert.equal(record.shade.uuid,shade.uuid);
      assert.deepEqual(record.shade.evidence,shade.evidence);
    } else assert.equal(record.shade?.maskSha256,undefined);
    if (label==="hill") {
      const stale = await send({...record.request,snapshot:"0".repeat(24)});
      assert.equal(stale.status,400);
      assert.equal((await stale.json()).code,"failed_precondition");
      assert.equal(record.sketch.geometry.type,"Polygon");
      assert.ok(record.results.sun.impact.addedM2>0 && record.results.sun.impact.overlapM2>0);
    }
    if (label==="garden") {
      assert.deepEqual(record.sketch.features.map(f=>f.properties.kind),["roof","surface","openGround"]);
      assert.equal(record.request.surfaceRetentionMm,40);
      assert.equal(record.request.storageL,500);
    }
    const basename = path.join(output,"report-"+label);
    await offline.screenshot({path:basename+".png",fullPage:true});
    await offline.pdf({path:basename+".pdf",printBackground:true,format:"A4",margin:{top:"13mm",right:"13mm",bottom:"13mm",left:"13mm"}});
    await offline.setViewport({width:320,height:712,isMobile:true,hasTouch:true});
    // Switching to touch emulation reloads about:blank. Start afresh with the saved bytes.
    await offline.setContent(html,{waitUntil:"load"});
    await offline.click("details summary");
    assert.ok(await offline.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1 && document.querySelector("details").open));
    assert.deepEqual(requests,[]);
    assert.deepEqual(errors,[]);
    console.log("Checked offline report and Connect replay",label,record.sitePfi,planCount,"maps");
  } finally { await offline.close(); }
}
