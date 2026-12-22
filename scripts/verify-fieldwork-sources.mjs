// Cross-check the installed analysis files against the public reader. Do not
// import the field builder: this catches dropped records even when IDs are unique.
import assert from "node:assert/strict";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";

const origin = new URL(process.env.APP_URL || "http://127.0.0.1:3094").origin;
assert.match(origin,/^http:\/\/(127\.0\.0\.1|localhost):\d+$/,"Use a local addr build.");
const root = path.resolve("data/reviews/eyes/address-enrichment/addresses");
const files = (await readdir(root)).filter(f=>/^\d+\.json$/.test(f)).sort();
let matched=0, properties=0, structures=0, repeated=0, extras=0;
const errors = [];
for (const file of files) {
  const data = JSON.parse(await readFile(path.join(root,file),"utf8"));
  if (data.allocation?.status!=="matched") continue;
  matched++;
  if (!data.structures?.length) continue;
  try {
    const id = file.slice(0,-5);
    assert.equal(String(data.address_id),id);
    const url = origin+"/api/v1/properties/"+id+"/record?dimension=imagery&limit=4096";
    const response = await fetch(url,{signal:AbortSignal.timeout(60000),redirect:"error"});
    assert(response.ok,"Record HTTP "+response.status);
    const {address,page,readings} = await response.json();
    assert.equal(address.id,data.address_id);
    assert.equal(address.name,data.full_address);
    assert.equal(page.total,readings.length);
    const rows = readings.filter(r=>r.key.startsWith("saved.structure."));
    assert.equal(rows.length,data.structures.length,"Structure count changed");
    for (const attr of ["key","version","label"]) {
      assert.equal(new Set(rows.map(r=>r[attr])).size,rows.length,"Duplicate structure "+attr);
    }
    const expected = data.structures.map(s=>[s.sub_kind.replaceAll("-"," "),String(s.area_m2 ?? "Possible"),s.area_m2==null?"":"m²"]);
    const kinds = new Set(expected.map(r=>r[0]));
    const actual = rows.map(r=>{
      assert.match(r.key,/^saved\.structure\.[a-f0-9]{20}(?:\.\d+)?$/);
      const label = r.label.toLowerCase();
      return [kinds.has(label) ? label : label.replace(/ \d+$/,""),r.original,r.unit];
    });
    assert.deepEqual(actual.sort(),expected.sort(),"A saved type, area or unit changed");
    structures+=rows.length;
    if (rows.length>kinds.size) {repeated++;extras+=rows.length-kinds.size;}
    properties++;
    if (properties%50===0) console.log("Checked",properties,"addresses and",structures,"structures");
  } catch (error) {
    errors.push([file,error.message.split("\n")[0]]);
  }
}
console.log({files:files.length,matched,properties,structures,repeated,extras,errors:errors.length});
if (errors.length) console.error(errors.slice(0,10));
assert(properties>0,"No matched address analyses with structures were found.");
assert.equal(errors.length,0,"Saved analyses did not agree with the property reader.");
