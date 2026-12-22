import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";

const bundle=buildSync({entryPoints:["src/lib/survey-marks.ts"], platform:"node",
  bundle:true,packages:"external",format:"cjs",write:false});
const mod={exports:{}};
new Function("module","exports","require",bundle.outputFiles[0].text)(mod,mod.exports,createRequire(import.meta.url));
const {surveyMarksAt}=mod.exports;
const folder=mkdtempSync(path.join(tmpdir(),"addr-marks-"));
try {
  const pin={lon:145.31,lat:-37.79};
  const fake={ufi:9,markId:97,name:"Example",number:"123456789",lon:pin.lon,lat:pin.lat,
    eastingM:351400,northingM:5816042,positionDate:"2020-01-01",horizontalUncertaintyM:.02,
    heightAhdM:108.85,heightTechnique:"UNKNOWN",groundToMarkM:0};
  const install=(marks,schema=1)=>{
    const page={fetched:"2026-12-14T00:00:00Z",sha256:"f".repeat(64),count:2};
    const data=JSON.stringify({schema, bounds:[145.3,-37.8,145.32,-37.78],pages:[page],marks});
    writeFileSync(path.join(folder,"marks.json"),data);
    writeFileSync(path.join(folder,"marks.sha256"),createHash("sha256").update(data).digest("hex"));
  };
  const here=()=>surveyMarksAt(pin,"missing",folder);
  assert.equal(await here(),undefined,"missing snapshot");
  const next={...fake,ufi:7,markId:98,number:"123456798",groundToMarkM:undefined};
  install([fake,next]);
  const selected=await here();
  assert.deepEqual(selected.marks.map(x=>[x.ufi,x.distanceM]),[[7,0],[9,0]]);
  assert(!("groundToMarkM" in selected.marks[0]));
  assert.equal(selected.marks[1].groundToMarkM,0);
  assert(selected.marks.every(x=>!("terrainAhdM" in x)));
  assert.deepEqual((await surveyMarksAt({...pin,lat:-37.795},undefined,folder)).marks,[],"covered empty window");
  assert.equal(await surveyMarksAt({...pin,lat:-37.799},undefined,folder),undefined,"partial window");
  assert.ok(selected.marks.every(m=>!("smesSymbol" in m) && !("heightClass" in m)));
  for (const [smesSymbol,expected] of [["SCT","levelled"],["ASCT","level-adjusted"],["SST","estimated"]]) {
    install([{...fake,smesSymbol}],2);
    const [mark]=(await here()).marks;
    assert.equal(mark.smesSymbol,smesSymbol);
    assert.equal(mark.heightClass,expected);
  }
  for (const smesSymbol of [undefined,"ST","constructor",false,["ASCT"]]) {
    install([{...fake,smesSymbol}],2);
    assert.equal(await here(),undefined);
  }
  install([{...fake,smesSymbol:"SST",heightClass:"level-adjusted"}],2);
  assert.equal(await here(),undefined,"never trust a precomputed height classification");
  writeFileSync(path.join(folder,"marks.json"),"{}");
  assert.equal(await here(),undefined,"never serve cached evidence after corruption");
  for (const invalid of [[fake,fake],[{...fake,terrainAhdM:0}],[{...fake,horizontalUncertaintyM:2}],[{...fake,heightAhdM:null}]]) {
    install(invalid);
    assert.equal(await here(),undefined);
  }
} finally {
  rmSync(folder,{recursive:true,force:true});
}

if (process.argv.includes("--district")) {
  const db=new DatabaseSync("data/property-register/mooroolbark/current.sqlite",{readOnly:true});
  const pins=db.prepare("SELECT pfi,lon,lat FROM official JOIN record ON pfi=address_id WHERE active AND numbered AND inside_boundary").all();
  db.close();
  // Check the public reader, including its coverage and release gates.
  const sites={}, controls={};
  const ground=new DatabaseSync("data/property-register/elevation.sqlite",{readOnly:true});
  const version=JSON.parse(ground.prepare("SELECT value FROM metadata WHERE key='version'").get().value);
  ground.close();
  for (let i=0;i<pins.length;i+=24) {
    await Promise.all(pins.slice(i,i+24).map(async pin=>{
      const result=await surveyMarksAt(pin);
      assert(result && result.radiusM===250,"Missing survey window for "+pin.pfi);
      if (result.marks.length) assert.equal(result.terrainVersion,version,"Point coverage must not depend on a lot profile");
      sites[pin.pfi]=result.marks.map(m=>[m.ufi,m.distanceM]);
      const unseen=result.marks.filter(m=>!Object.hasOwn(controls,m.ufi));
      if (unseen.length) {
        for (const m of unseen) controls[m.ufi]=null;
        const sampled=await surveyMarksAt(pin,version);
        assert.deepEqual(sampled,result,"Matching terrain release must give identical heights");
        const stale=await surveyMarksAt(pin,"unavailable");
        assert.equal(stale.terrainVersion,undefined);
        assert.deepEqual(stale.marks,result.marks.map(m=>{
          const copy={...m};
          delete copy.terrainAhdM;
          return copy;
        }));
        for (const {ufi,terrainAhdM,smesSymbol,heightClass} of sampled.marks)
          controls[ufi]={terrainAhdM:terrainAhdM ?? null,smesSymbol,heightClass};
      }
    }));
  }
  process.stdout.write(JSON.stringify({sites,controls}));
} else {
  console.log("Survey marks passed distinct IDs, partial coverage, unknown offsets and corrupt or missing evidence.");
}
