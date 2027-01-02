// Real WebGL regression for the navigation overlay. Uses the published local
// register and the same address as the property journey. No review writes.
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { graphicsArgs, mapReady } from "./browser-graphics.mjs";

const base = process.env.APP_URL || "http://127.0.0.1:3008";
const timeout = Number(process.env.ADDR_VERIFY_TIMEOUT_MS) || 120000;
const output = process.env.SHOT_DIR || path.join(tmpdir(), "addr-map-layers");
mkdirSync(output, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true, protocolTimeout: Math.max(timeout, 180000),
  args: ["--no-sandbox", ...graphicsArgs()],
});
const page = await browser.newPage();
page.setDefaultTimeout(timeout);
const errors = [];
let requests = 0;
page.on("pageerror", e => errors.push(e.message));
page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
page.on("request", r => { if (r.url().includes("/api/map/estimates?")) requests++; });
const shot = name => page.screenshot({ path: path.join(output, name + ".png") });
const button = name => 'button[aria-label="' + name + '"]';
const dock = kind => '.model-dock button[data-kind="' + kind + '"]';
const row = kind => '.model-list [data-kind="' + kind + '"] input';
const layers = async () => {
  await page.click(button("Layers"));
  await page.waitForSelector(".model-settings", { visible: true });
};
const close = async () => {
  await page.keyboard.press("Escape");
  await page.waitForSelector(".model-settings", { visible: false, hidden: true });
};
async function ready(photo = false) {
  await page.waitForFunction(photo => {
    const m = window.__addrMap, s = m?.getLayer("real-roof-3d")?.implementation;
    return s?.isVisible && !m.isMoving() && s.selected && s.data?.captures.length &&
      !s.computing && !s.failed && s.output?.counts.tree && s.installed === s.output &&
      document.querySelector(".model-dock")?.getAttribute("aria-busy") === "false" &&
      (!photo || s.models.layers.some(l => l.batch.role === "selection" && l.mesh.material.map));
  }, {}, photo);
  await page.waitForFunction(mapReady, {}, {satellite:photo});
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

// Compare the actual renderer transform at ground height against MapLibre's
// independent geographic projection, and invert the roof UVs to source metres.
async function alignment() {
  const result = await page.evaluate(() => {
    const map = window.__addrMap, s = map.getLayer("real-roof-3d").implementation;
    const { clientWidth: width, clientHeight: height } = map.getCanvas();
    const p = s.camera.projectionMatrix.elements, { lon, lat } = s.output.origin;
    const radians = Math.PI / 180, world = 40075016.686 * Math.cos(lat * radians);
    const north = Math.asinh(Math.tan(lat * radians));
    let maxPixels = 0, maxMetres = 0, photos = 0, samples = 0;
    for (const { batch: { positions, uv, photo } } of s.models.layers) {
      for (let i = 0; i < positions.length; i += 3) {
        const x = positions[i], y = positions[i+1];
        if (photo) {
          const u = uv[2*i/3] * photo.width, v = uv[2*i/3+1] * photo.height;
          const [[a,b],[c,d],[e,f]] = photo.pixelToMeters;
          maxMetres = Math.max(maxMetres, Math.hypot(x-a*u-c*v-e,y-b*u-d*v-f));
          photos++;
        }
        if (i % 123) continue;
        const w = x*p[3]+y*p[7]+p[15];
        const px = (1+(x*p[0]+y*p[4]+p[12])/w)*width/2;
        const py = (1-(x*p[1]+y*p[5]+p[13])/w)*height/2;
        if (px < 0 || py < 0 || px > width || py > height) continue;
        const q = map.project([lon+360*x/world, Math.atan(Math.sinh(north+2*Math.PI*y/world))/radians]);
        maxPixels = Math.max(maxPixels,Math.hypot(q.x-px,q.y-py));
        samples++;
      }
    }
    return { angle: map.getBearing(), samples, maxPixels, photos, maxMetres };
  });
  console.log("Projected alignment", result);
  assert(result.samples > 100 && result.photos > 100);
  assert(result.maxPixels < .05 && result.maxMetres < .001);
}

async function visible(kinds) {
  await page.waitForFunction(kinds => {
    const map = window.__addrMap, s = map.getLayer("real-roof-3d").implementation;
    return !s.computing && s.tiles.visible === kinds.includes("building") &&
      ["tree-3d-vector","building-3d-vector"].every(id => !map.getLayer(id) || map.getLayoutProperty(id,"visibility") === "none") &&
      s.models.layers.every(l => [l.mesh,l.lines,l.depth].every(m => !m || m.visible === kinds.includes(l.batch.kind)));
  }, {timeout:Math.min(30000,timeout)}, kinds);
}

// Find an unobscured place inside the projected mesh, avoiding address markers
// and the edge of a silhouette. A real pointer event must pick the same object.
async function inspect(target, title, districtOnly = false) {
  const point = await page.evaluate(async (target,districtOnly) => {
    const m = window.__addrMap, s = m.getLayer("real-roof-3d").implementation;
    const canvas = m.getCanvas(), rect = canvas.getBoundingClientRect();
    const p = s.camera.projectionMatrix.elements, candidates = [];
    const crowns = target === "tree" ? (await m.getSource("selected-property-evidence").getData()).features
      .map(f=>f.properties).filter(p=>p.role==="canopy") : [];
    for (const { mesh, batch: b } of s.models.layers) {
      if (!mesh.visible || b.kind !== (["selected","neighbour"].includes(target) ? "building" : target)) continue;
      let start = 0;
      for (const { end, info } of b.hits) {
        const first = start;
        start = end;
        if (target === "tree" && !crowns.some(p=>p.scene===info.scene && p.id===info.id)) continue;
        if (districtOnly && !info.pin?.uuid?.startsWith("vicmap-addr-")) continue;
        if (info.footprintOnly || (target === "selected" && !info.selected) ||
            (target === "neighbour" && (!info.address || info.selected))) continue;
        for (let i = first; i < end; i++) {
          let x = 0, y = 0;
          const verts = [];
          for (let k = 0; k < 3; k++) {
            const j = 3*(b.indices?.[i*3+k] ?? i*3+k);
            const a = b.positions[j], c = b.positions[j+1], d = b.positions[j+2];
            const project = n => p[n]*a+p[4+n]*c+p[8+n]*d+p[12+n];
            const u = (1+project(0)/project(3))*rect.width/2, v = (1-project(1)/project(3))*rect.height/2;
            verts.push([u,v]);
            x += u/3;
            y += v/3;
          }
          if (x < 80 || y < 95 || x > rect.width-80 || y > rect.height-105) continue;
          const [[u,v],[a,c],[d,e]] = verts;
          candidates.push({ x,y,info,area:Math.abs((u-a)*(v-e)-(v-c)*(u-d)) });
        }
      }
    }
    for (const { x,y,info } of candidates.sort((a,b)=>b.area-a.area).slice(0,80)) {
      if (document.elementFromPoint(x+rect.left,y+rect.top) !== canvas) continue;
      if ([[0,0],[2,2],[-2,-2]].every(([a,b])=>{
        const hit = s.pick(x+a,y+b);
        return hit?.kind === info.kind && hit.id === info.id && hit.address === info.address &&
          hit.survey?.ufi === info.survey?.ufi;
      })) {
        const hit = s.pick(x,y);
        const crown = crowns.find(p=>p.scene===hit.scene && p.id===hit.id);
        return { x:x+rect.left, y:y+rect.top, position:hit.point.toArray(), crown, pin:hit.pin, survey:hit.survey };
      }
    }
  }, target, districtOnly);
  assert(point, "pickable " + target);
  await page.mouse.click(point.x,point.y);
  await page.waitForSelector(".map-feature-info", {visible:true});
  const copy = await page.$eval(".map-feature-info", el => el.innerText);
  assert(copy.startsWith(title),copy);
  if (target === "tree_survey") {
    assert(copy.includes(point.survey.height.toFixed(2)+" m above ground"),copy);
    assert(copy.includes(point.survey.ufi) && copy.includes("2019 position"),copy);
    assert(!copy.includes("m² in plan") && !copy.includes("Ground at trunk"),copy);
    await shot("historical-height");
  }
  if (target === "selected") assert.match(copy,/Inspect in 3D Studio/);
  if (target === "neighbour") assert.match(copy,/Select this address/);
  if (target === "tree") {
    assert(copy.includes(Math.round(100*point.crown.share)+"% of this outline overlaps the lot."));
    assert(copy.includes("The crown centre is "+(point.crown.centred?"inside":"outside")+" the lot."));
    assert.match(copy,/View crowns in 3D Studio/);
    const href=await page.$eval(".map-feature-info a",el=>el.href);
    assert.equal(new URL(href).searchParams.get("object"),point.crown.id);
    await page.evaluate(()=>void window.__addrMap.jumpTo({bearing:20,pitch:45}));
    await ready();
    const distance = await page.evaluate(([x,y,z])=>{
      const m=window.__addrMap, s=m.getLayer("real-roof-3d").implementation, r=m.getCanvas().getBoundingClientRect();
      const p=s.camera.projectionMatrix.elements;
      const clip = i=>x*p[i]+y*p[4+i]+z*p[8+i]+p[12+i];
      const u=r.left+(1+clip(0)/clip(3))*r.width/2, v=r.top+(1-clip(1)/clip(3))*r.height/2;
      const tip=document.querySelector(".maplibregl-popup-tip").getBoundingClientRect();
      return Math.hypot(u-tip.x-tip.width/2,v-tip.y-tip.height/2);
    },point.position);
    // The tip centre is offset 10 px from the hit plus half its own height.
    assert(distance<22,`Popup lost the crown by ${distance} px`);
    await shot("crown");
    await page.click(".map-feature-info button");
    const studio = "dialog.studio[open]";
    const site = studio + " .studio-site-layers";
    await page.waitForSelector(studio + ' .studio-view[aria-busy="false"]');
    await page.waitForSelector(site);
    const tree = site + ' input[aria-label="Trees"]';
    const panel = site + ' input[aria-label="Solar arrays"]';
    assert(await page.$eval(tree, el=>el.checked));
    assert(!await page.$eval(panel, el=>el.checked));
    const survey = site + ' input[aria-label="Historical tree heights"]';
    if (await page.$(survey)) {
      assert(!await page.$eval(survey,el=>el.checked));
      await page.click(survey);
      await page.waitForFunction(s=>document.querySelector(s)?.innerText.includes("2019 tree positions"),{},site);
      await shot("site-survey");
      await page.click(survey);
    }
    await page.click(panel);
    await page.click(tree);
    assert(await page.$eval(panel, el=>el.checked));
    assert(!await page.$eval(tree, el=>el.checked));
    await shot("site");
    await page.click(studio + " .studio-close");
    await page.waitForSelector(studio,{hidden:true});
    await page.evaluate(()=>void window.__addrMap.jumpTo({bearing:-32,pitch:55}));
    await ready();
    assert(await page.$eval(dock("tree"),el=>el.getAttribute("aria-pressed")==="true"));
  } else if (districtOnly) {
    assert(copy.includes(point.pin.name));
    await shot("district-roof");
    await page.click(".map-feature-info button");
    await page.waitForFunction(pin=>{
      const url=new URL(location.href);
      return url.searchParams.get("addressUuid")===pin.uuid &&
        document.querySelector(".address-top h1, .property-title h1")?.title===pin.name;
    },{},point.pin);
    assert(!await page.$(".analysis-action"));
    console.log("Selected district roof",point.pin.name,point.pin.uuid);
  } else await page.click(".maplibregl-popup-close-button");
  await page.waitForSelector(".map-feature-info", {hidden:true});
  console.log("Picked",target);
}

try {
  // Enable touch up front. Changing the emulation mode later reloads the page.
  await page.setViewport({ width: 1440, height: 900, hasTouch: true });
  await page.goto(new URL("/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&lat=-37.79043960571289&lon=145.3125228881836", base), { waitUntil: "domcontentloaded" });
  await ready();
  const initial = await page.evaluate(() => {
    const s = window.__addrMap.getLayer("real-roof-3d").implementation;
    return { counts:s.output.counts, source:s.selected.source, version:s.version,
      survey:s.data.captures.length, worker:!!s.worker, plan:s.selected.surface.measurements.plan };
  });
  console.log("Initial", initial);
  assert(initial.worker && initial.survey && initial.counts.building > 10 && initial.counts.tree > 10);
  assert(initial.counts.car && initial.counts.solar_panel);
  assert.equal(initial.source, "Saved correction");
  await alignment();
  const fetched = requests;
  await shot("registered");
  const defaults = await page.evaluate(() => window.__addrMap.getLayer("real-roof-3d").implementation.display.kinds);
  const structures = ["tree","building"];
  for (const [kind,expected] of [
    ["tree",defaults.filter(k=>k!=="tree")], ["building",defaults.filter(k=>!structures.includes(k))],
    ["objects",[]], ["tree",["tree"]], ["building",structures], ["objects",defaults],
  ]) {
    await page.click(dock(kind));
    await visible(expected);
    console.log("Dock",kind,expected.join(","));
    if (!expected.length) await shot("hidden");
  }
  await layers();
  // Only installations with the optional local survey expose this switch.
  const comparison = await page.evaluate(()=>window.__addrMap.getLayer("real-roof-3d").implementation
    .data.objects.filter(o=>o.vicmap).length);
  if (comparison) {
    const compare = '::-p-aria(Use 2017–18 LiDAR tree heights[role="checkbox"])';
    for (const enabled of [true,false]) {
      await page.click(compare);
      await page.waitForFunction(enabled=>{
        const s = window.__addrMap.getLayer("real-roof-3d").implementation;
        if (s.display.historicalHeights !== enabled) return false;
        return s.models.layers.filter(l=>l.batch.kind==="tree").every(({mesh,batch})=>{
          const positions=mesh.geometry.attributes.position.array;
          let start=0;
          for (const {end,info} of batch.hits) {
            const scale=enabled && info.vicmap ? info.vicmap.height/info.height : 1;
            for (let i=3*start;i<3*end;i++) {
              const j=3*(batch.indices?.[i]??i), p=batch.positions;
              if (positions[j]!==p[j] || positions[j+1]!==p[j+1] || Math.abs(positions[j+2]-p[j+2]*scale)>.0001) return false;
            }
            start=end;
          }
          return true;
        });
      },{},enabled);
    }
    console.log("Compared and restored historical heights",comparison);
  }
  for (const kind of Object.keys(initial.counts)) {
    for (const checked of [!defaults.includes(kind), defaults.includes(kind)]) {
      await page.$eval(row(kind), el=>el.click());
      await page.waitForFunction((k,checked) => {
        const s = window.__addrMap.getLayer("real-roof-3d").implementation;
        const input = document.querySelector('.model-list [data-kind="' + k + '"] input');
        const layers = s.models.layers.filter(l=>l.batch.kind===k);
        return input.checked===checked && layers.length && layers.every(l=>l.mesh.visible===checked);
      }, {timeout:Math.min(30000,timeout)}, kind,checked);
    }
    console.log("Switched",kind);
  }
  await close();
  await visible(defaults);
  assert.equal(await page.evaluate(()=>window.__addrMap.getLayer("real-roof-3d").implementation.version),initial.version);
  assert.equal(requests,fetched,"switching layers does not request new geometry");
  await page.evaluate(()=>{
    const m=window.__addrMap, {lon,lat}=m.getLayer("real-roof-3d").implementation.selected.building.centroid;
    m.jumpTo({center:[lon,lat],bearing:-32,pitch:55,zoom:19.65});
  });
  await ready();
  await alignment();
  if (initial.counts.tree_survey) {
    assert(!defaults.includes("tree_survey"));
    await page.click(dock("tree_survey"));
    await visible([...defaults,"tree_survey"]);
    await page.waitForFunction(()=>new URL(location.href).searchParams.get("treeSurvey")==="1");
    await inspect("tree_survey","Historical tree height");
    await page.click(dock("tree_survey"));
    await visible(defaults);
    await page.waitForFunction(()=>!new URL(location.href).searchParams.has("treeSurvey"));
  }
  for (const [kind,title] of [["tree","Tree crown"],["neighbour","Roof"],["selected","Roof"],["solar_panel","Solar array"],["car","Vehicle"]])
    await inspect(kind,title);
  await layers();
  await page.select(".model-source select","aerial");
  await close();
  await page.waitForFunction(()=>window.__addrMap.getLayer("real-roof-3d").implementation.selected?.source==="Aerial outline");
  await ready();
  const plan=await page.evaluate(()=>window.__addrMap.getLayer("real-roof-3d").implementation.selected.surface.measurements.plan);
  assert.notEqual(plan,initial.plan);
  assert((await page.$eval(".property-estimates",el=>el.innerText)).includes(plan.toFixed(1)));
  await page.click('button[title="Toggle Satellite Imagery"]');
  await ready(true);
  await alignment();
  await shot("aerial");
  // Hide a custom selection as a group, then recover it across both
  // unmounting the quick controls in 2D and a reload in 3D.
  const custom = [...defaults.filter(k=>k!=="car"), "driveway"];
  await layers();
  for (const k of ["car","driveway"]) await page.$eval(row(k), el=>el.click());
  await close();
  await visible(custom);
  await page.click(dock("objects"));
  await visible(structures);
  await page.click(button("Switch to 2D"));
  await page.waitForFunction(()=>{
    const m=window.__addrMap;
    return !m.isMoving() && m.getPitch()===0 && m.getLayer("real-roof-3d")?.implementation.isVisible===false &&
      !document.querySelector(".model-dock") && m.getLayer("selected-property-lines");
  });
  await page.click(button("Switch to 3D"));
  await ready(true);
  await visible(structures);
  await page.click(dock("objects"));
  await visible(custom);
  await page.setViewport({width:390,height:844,hasTouch:true});
  await ready(true);
  await alignment();
  if (initial.counts.tree_survey) {
    await page.tap(dock("tree_survey"));
    await visible([...custom,"tree_survey"]);
    await shot("phone-survey");
    assert(await page.$eval(".model-dock",el=>el.getBoundingClientRect().right<=innerWidth));
    await page.tap(dock("tree_survey"));
    await visible(custom);
  }
  await page.tap(dock("tree"));
  await visible(custom.filter(k=>k!=="tree"));
  await page.tap(button("Layers"));
  await page.waitForSelector(".model-list",{visible:true});
  await shot("phone");
  assert(await page.$eval(".map-layer-menu", el=>el.clientWidth >= el.scrollWidth));
  await close();
  await page.tap(dock("objects"));
  await visible(["building"]);
  await page.reload({waitUntil:"domcontentloaded"});
  await ready();
  await visible(["building"]);
  await page.tap(dock("objects"));
  await visible(custom.filter(k=>k!=="tree"));
  console.log("Custom layer selection survived a 2D detour and reload.");
  await page.tap(dock("tree"));
  await visible(custom);
  await page.evaluate(()=>void window.__addrMap.jumpTo({zoom:16}));
  await page.waitForFunction(()=>{
    const m=window.__addrMap, s=m.getLayer("real-roof-3d")?.implementation;
    return !m.isMoving() && !s?.data && s?.isVisible && !s.computing && !s.output?.counts.tree &&
      m.getLayoutProperty("tree-3d-vector","visibility")==="visible";
  });
  await page.evaluate(()=>void window.__addrMap.jumpTo({center:[145.1,-37.8],zoom:18}));
  await page.waitForFunction(()=>{
    const m=window.__addrMap,s=m.getLayer("real-roof-3d")?.implementation;
    return s?.data?.captures.length===0 && !s.computing && !s.output?.counts.tree;
  });
  console.log("Overview and empty coverage fallbacks passed.");
  await page.setViewport({width:1440,height:900,hasTouch:true});
  const uuid="vicmap-addr-50998190";
  await page.goto(new URL("/map?address=50998190&addressUuid="+uuid+"&street=1",base),{waitUntil:"domcontentloaded"});
  await ready();
  await page.waitForSelector('.custom-address-marker[data-number="30"]:not([inert])');
  await page.evaluate(()=>void window.__addrMap.jumpTo({center:[145.3125228881836,-37.79043960571289]}));
  const cambridge='.custom-address-marker[data-uuid="32db808e-1bd3-454c-a020-8512ee05b6e5"]:not([inert])';
  await page.waitForSelector(cambridge,{visible:true});
  assert.equal(new URL(page.url()).searchParams.get("addressUuid"),uuid);
  assert.match(await page.$eval(".address-top h1, .property-title h1",el=>el.innerText),/32 SHELDON/);
  await page.click('button[aria-label="Centre on selected property"]');
  await page.waitForSelector('.custom-address-marker[data-number="30"]:not([inert])',{visible:true});
  await ready();
  await inspect("neighbour","Roof",true);
  assert.deepEqual(errors,[]);
} catch(error) {
  console.error(errors.slice(0,8));
  console.error(await page.evaluate(()=>{
    const m=window.__addrMap,s=m?.getLayer("real-roof-3d")?.implementation;
    return {busy:document.querySelector(".model-dock")?.getAttribute("aria-busy"),visible:s?.display.kinds,
      version:s?.version, failed:s?.failed, zoom:m?.getZoom(),source:s?.selected?.source,
      pending:Object.keys(m?.getStyle()?.sources ?? {}).filter(id=>!m.isSourceLoaded(id)),
      shown:[...new Set(s?.models.layers.filter(l=>l.mesh.visible).map(l=>l.batch.kind))]};
  }).catch(()=>null));
  await shot("failure").catch(()=>{});
  throw error;
} finally {
  await browser.close();
}
