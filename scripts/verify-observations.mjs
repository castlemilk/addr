import assert from "node:assert/strict";

// Independently project the saved WGS84 point onto the supplied source
// segments. Never contact Fieldwork or change a real annotation in this test.
function distance(point,paths,{metresLon,metresLat}) {
  const gaps = [];
  for (const path of paths) {
    const xy = path.map(([x,y])=>[(x-point[0])*metresLon,(y-point[1])*metresLat]);
    for (const [i,[x,y]] of xy.entries()) {
      gaps.push(Math.hypot(x,y));
      if (!i) continue;
      const [u,v] = xy[i-1];
      const along = (x-u)*x+(y-v)*y;
      const length = Math.hypot(x-u,y-v);
      if (along>0 && along<length**2) gaps.push(Math.abs(x*v-y*u)/length);
    }
  }
  return Math.min(...gaps);
}

export async function verifyObservations({page,open,frame,read,contains,click,shot,api,design,setValue,drag,close}) {
  const desktop = {width:1440,height:960,isMobile:false,hasTouch:false};
  await page.setViewport(desktop);
  await open(28374);
  await contains("34 Kipling Avenue",".address-top h1");
  const first = await design(28374);
  const attempts = [];
  const monitor = req=>{
    if (/\/api\/v1\/(items|projects|assets)|\/annotation\.|fieldwork-annotations\./.test(req.url()) ||
        (req.postData()??"").includes("Isolated site test")) attempts.push(req.method()+" "+req.url());
  };
  page.on("request",monitor);
  const saved = ()=>page.evaluate(()=>Object.keys(localStorage).filter(k=>k.startsWith("addr.observation."))
    .map(k=>JSON.parse(localStorage.getItem(k))));
  assert.deepEqual(await saved(),[]);
  const edit = async(existing=false)=>{
    await click(existing?"View site observation":"Check on site");
    await page.waitForSelector('dialog[open] .fw-drawing-surface image');
    await page.waitForFunction(()=>!document.querySelector('dialog .fw-canvas-message'));
    await frame();
    assert.ok(await page.$eval("dialog",el=>el.scrollWidth<=el.clientWidth+1));
  };
  const position = async(x,y)=>page.$eval("dialog .fw-drawing-surface image",(image,x,y)=>{
    const p = new DOMPoint(x*image.width.baseVal.value,y*image.height.baseVal.value).matrixTransform(image.getScreenCTM());
    return [p.x,p.y];
  },x,y);
  const dialogButton = text=>click(text,"dialog button");
  const note = () => page.$eval("dialog textarea",t=>t.value);
  const coordinate = async(label,n)=>{
    await page.$$eval("dialog fieldset label",(labels,label,value)=>{
      const input = labels.find(el=>el.innerText.trim()===label).querySelector("input");
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(input,String(value));
      input.dispatchEvent(new Event("input",{bubbles:true}));
    },label,n);
    await frame();
  };
  const remove = async()=>{
    page.once("dialog",async prompt=>prompt.accept());
    await dialogButton("Remove observation");
    await page.waitForSelector("dialog[open]",{hidden:true});
    assert.deepEqual(await saved(),[]);
  };
  const write = async text=>{
    await page.type("dialog textarea",text);
    await dialogButton("Save observation");
    await page.waitForSelector("dialog[open]",{hidden:true});
    const notes = await saved();
    assert.equal(notes.length,1);
    assert.equal(notes[0].note,text);
    assert.deepEqual(Object.keys(notes[0]).sort(),["basis","distanceM","note","point","savedAt"]);
    return notes[0];
  };

  await click("Services");
  if (first.utilities.available) {
    const drain = first.utilities.records.find(x=>x.group==="drain" && x.relation==="inside");
    const key = drain.layer+"/"+drain.sourceId;
    const selectDrain = async()=>{
      const selector = 'select[aria-label="Inspect utility record"]';
      await page.waitForSelector(selector);
      assert.deepEqual(await page.select(selector,key),[key]);
      await frame();
    };
    await selectDrain();
    const before = await api();
    await edit();
    assert.ok((await read("dialog")).includes(drain.sourceId));
    assert.ok(await page.$$eval("dialog button",buttons=>buttons.some(b=>b.disabled && b.innerText==="Save observation")));
    await shot("observation-empty");
    const start = await position(.45,.48);
    await page.mouse.click(...start);
    await contains("from the mapped line","dialog");
    const placed = await read("dialog");
    await drag(start,await position(.54,.58));
    assert.notEqual(await read("dialog"),placed);
    assert.equal(await page.$$eval("dialog .fw-drawing-surface line",lines=>lines.length),2);
    await shot("observation-drain");
    const simulateQuota = await page.evaluateHandle(()=>{
      const original = Storage.prototype.setItem;
      Storage.prototype.setItem = function(k,v) {
        if (k.startsWith("addr.observation.")) throw new DOMException("Quota","QuotaExceededError");
        original.call(this,k,v);
      };
      return ()=>{Storage.prototype.setItem=original;};
    });
    await dialogButton("Save observation");
    await contains("could not store","dialog");
    assert.deepEqual(await saved(),[]);
    await shot("observation-quota");
    await simulateQuota.evaluate(restore=>restore());
    await simulateQuota.dispose();
    const result = await write("Isolated site test · crossing");
    const paths = drain.paths.map(p=>p.type==="Point"?[p.coordinates]:p.coordinates);
    close(result.distanceM,distance(result.point,paths,first.assessment.release));
    assert.equal(result.basis,first.utilities.sources.find(s=>s.layer===drain.layer).sha256);
    await page.reload({waitUntil:"domcontentloaded"});
    await click("Services");
    await selectDrain();
    await edit(true);
    assert.equal(await note(),result.note);
    await remove();
    assert.deepEqual(await api(),before);
  } else {
    assert.doesNotMatch(await read(),/Check on site|View site observation/);
  }

  await click("Try 6 × 4 m");
  await contains("24 m² footprint");
  await click("Rain");
  await click("One outlet");
  const current = await api();
  const {lon,lat} = current.rain.outlet;
  await page.setViewport({width:390,height:844,isMobile:true,hasTouch:true});
  await contains("at the outlet.");
  await edit();
  await page.touchscreen.tap(...await position(.53,.57));
  await contains("from the proposed outlet","dialog");
  await coordinate("Latitude",0);
  await contains("inside the displayed plan","dialog");
  assert.ok(await page.$$eval("dialog button",buttons=>buttons.some(b=>b.disabled && b.innerText==="Save observation")));
  await coordinate("Latitude",lat);
  await coordinate("Longitude",lon);
  await contains("0.0 m","dialog");
  await coordinate("Latitude",lat+4/first.assessment.release.metresLat);
  await coordinate("Longitude",lon+3/first.assessment.release.metresLon);
  await contains("5.0 m","dialog");
  await shot("observation-outlet-390");
  const outlet = await write("Isolated site test · proposed outlet");
  close(outlet.distanceM,distance(outlet.point,[[[lon,lat]]],first.assessment.release));
  close(outlet.distanceM,5);
  assert.deepEqual((await api()).rain,current.rain);
  await setValue("Around roof edge",50);
  await page.setViewport({width:320,height:725,isMobile:true,hasTouch:true});
  await page.reload({waitUntil:"domcontentloaded"});
  await edit(true);
  await contains("proposed outlet changed","dialog");
  assert.equal(await note(),outlet.note);
  assert.deepEqual(await saved(),[outlet]);
  await shot("observation-changed-320");
  await remove();
  assert.equal((await api()).rain.outlet.percent,50);
  await click("Proposal");
  await click("Clear");
  page.off("request",monitor);
  assert.deepEqual(attempts,[]);
  console.log("Verified local observations, coordinate distances, mobile placement and unchanged site data");
}
