// Run without address data in CI. --register additionally exercises independent
// release changes on the installed demonstration data, all in a temporary tree.
import assert from "node:assert/strict";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { load } from "./property-layer-fixtures.mjs";

const repository=process.cwd();
const dir=mkdtempSync(path.join(tmpdir(),"addr-examples-"));
try {
  process.chdir(dir);
  const {nearbyExamples}=load(path.join(repository,"src/lib/nearby-examples.ts"));
  const check=async(...expected)=>{
    const examples=await nearbyExamples();
    assert.deepEqual(examples.map(e=>e.kind),expected);
    for(const e of examples){
      const plan=new URL(e.plan,"http://localhost");
      const map=new URL(e.map,"http://localhost");
      assert.equal(plan.pathname,"/explore");
      assert.equal(plan.searchParams.get("nearby"),"1");
      assert.equal(map.pathname,"/map");
      assert.equal(map.searchParams.get("surroundings"),"all");
      for(const key of ["address","addressUuid"]){
        assert(plan.searchParams.has(key));
        assert.equal(plan.searchParams.get(key),map.searchParams.get(key));
      }
      assert(e.labels.length && e.paths.lots && e.paths.lines);
      for(const d of Object.values(e.paths))assert(!/NaN|Infinity|undefined/.test(d));
      if(e.kind==="drains"){
        assert.equal(map.searchParams.get("stormwater"),"both");
        assert(e.paths.pipes && e.pits.length && !e.paths.site);
      } else {
        assert.equal(map.searchParams.get("pinDistance"),"1");
        assert.equal(plan.searchParams.get("siteOutline"),"1");
        assert(e.paths.site && e.nearest && !e.pits.length);
        assert.equal(!!e.other,e.kind==="pins");
      }
    }
  };
  await check();
  if(process.argv.includes("--register")){
    const link=name=>{
      mkdirSync(path.dirname(name),{recursive:true});
      symlinkSync(path.join(repository,name),name);
    };
    const district="data/vicmap/surroundings/mooroolbark";
    const city="data/vicmap/surroundings";
    const drains="data/infrastructure/melbourne/stormwater";
    const restore=folder=>copyFileSync(path.join(repository,folder,"nearby.sha256"),folder+"/nearby.sha256");
    const damage=folder=>writeFileSync(folder+"/nearby.sha256","0".repeat(64));
    const install=folder=>{link(folder+"/nearby.json");restore(folder);};
    link("data/australia_geo.db");
    link("data/property-register/current.sqlite");
    await check();
    install(district);
    await check(); // Missing tiles
    link(district+"/tiles");
    await check("parcels");
    link("data/property-register/mooroolbark/current.sqlite");
    await check("parcels","pins");
    install(drains);
    await check("parcels","pins"); // Missing City parcels
    install(city);
    await check("parcels","pins","drains");
    damage(district);
    await check("drains");
    restore(district);
    damage(drains);
    await check("parcels","pins");
    restore(drains);
    await check("parcels","pins","drains");
  }
  console.log("Landing examples follow available address records and checked local layers");
} finally {
  process.chdir(repository);
  rmSync(dir,{recursive:true,force:true});
}
