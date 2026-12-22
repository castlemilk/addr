// Exercise the same map reader and both GIS exports used for an individual
// property. scripts.ml.verify_hydro checks these against the raw WFS pages.
import assert from "node:assert/strict";
import { closeSync, openSync, writeSync } from "node:fs";
import { createRequire } from "node:module";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";

const built=buildSync({
  stdin:{contents:["hydro","water-export"].map(name=>'export * from "./src/lib/design/'+name+'"').join("\n"),
    resolveDir:process.cwd()},
  platform:"node",format:"cjs",bundle:true,write:false,
});
const out={exports:{}};
new Function("module","exports","require",built.outputFiles[0].text)(out,out.exports,createRequire(import.meta.url));
const {readHydro,hydroMap,drainageFile,hydroOverlapFile}=out.exports;
const db=new DatabaseSync("data/property-register/analysis.sqlite",{readOnly:true});
const fd=openSync(process.argv[2],"wx",0o600);
let sites=0, pairs=0, aliases=0;
try {
  const release=JSON.parse(db.prepare("SELECT value FROM metadata WHERE key='release'").get().value);
  const archive=await readHydro(release,true);
  const version=archive.info.version;
  for (const {id,info,lot} of db.prepare("SELECT id,info,lot FROM site ORDER BY id").iterate()) {
    const site={...JSON.parse(info),layers:[],lot:JSON.parse(lot)};
    const [first,...linked]=site.addresses;
    const water=await hydroMap(site,first.uuid,archive);
    assert.equal(first.id,id);
    assert.equal(water.addressId,id);
    assert.equal(water.radiusM,150);
    assert.ok(!water.partial && water.available);
    const design={assessment:{release},sitePfi:id,snapshot:release.version,hydroVersion:version};
    const features=drainageFile(design,water,true,[])?.features??[];
    const overlap=hydroOverlapFile(design,water,version);
    assert.equal(features.length,water.nearby.length);
    const nearby=features.map(({geometry,properties:p},i)=>{
      const row=water.nearby[i];
      const {ufi,pfi,created,qualityId,code}=row.vicmap;
      assert.equal(p.sitePfi,id);
      assert.equal(p.addressPfi,id);
      assert.equal(p.hydro_version,version);
      assert.equal(p.source_id,row.sourceId);
      assert.equal(p.layer,row.layer);
      assert.equal(p.distance_m,row.distanceM);
      assert.equal(p.distance_method,"GRS80 midpoint");
      assert.equal(p.area_scale,"site register");
      assert.equal(!!row.distanceLine,row.distanceM>0);
      if (row.distanceLine) {
        assert.equal(row.distanceLine.type,"LineString");
        assert.deepEqual(row.distanceLine.coordinates,[
          [p.site_nearest_lon,p.site_nearest_lat],[p.feature_nearest_lon,p.feature_nearest_lat],
        ]);
      } else assert.ok(!Object.keys(p).some(k=>k.includes("_nearest_")));
      assert.equal(p.site_overlap_m2,row.sitePart?.areaM2);
      assert.equal(p.site_overlap_pct,row.sitePart?.percent);
      assert.deepEqual([p.ufi,p.pfi,p.create_date_ufi,p.feature_quality_id,p.feature_type_code],[ufi,pfi,created,qualityId,code]);
      assert.match(p.reuse,/CC BY 4.0/);
      assert.match(p.source_sha256,/^[0-9a-f]{64}$/);
      return [row.sourceId,row.layer,row.distanceM,row.sitePart,geometry,row.vicmap,row.distanceLine?.coordinates];
    });
    assert.equal(Boolean(overlap),water.hydroArea.features>0);
    if (overlap) {
      const p=overlap.properties;
      assert.equal(p.hydro_version,version);
      assert.equal(p.area_m2,water.hydroArea.areaM2);
      assert.equal(p.site_percent,water.hydroArea.percent);
      assert.equal(p.source_count,water.hydroArea.features);
      assert.deepEqual(p.source_ids.split(" | "),water.nearby.filter(r=>r.sitePart?.features).map(r=>r.sourceId));
    }
    for (const pin of linked) {
      const other=await hydroMap(site,pin.uuid,archive);
      assert.deepEqual(other,{...water,addressId:pin.id});
      assert.equal(hydroOverlapFile(design,other,version)?.properties.addressPfi,overlap && pin.id);
      aliases++;
    }
    writeSync(fd,JSON.stringify({id,nearby,area:water.hydroArea,outline:overlap?.geometry})+"\n");
    sites++;
    pairs+=features.length;
  }
} finally {
  closeSync(fd);
  db.close();
}
console.log({sites,pairs,aliases});
