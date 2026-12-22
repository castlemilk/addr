// Only for the independent geometry check. Send registered triangles and the
// bare ground grid to the local verifier over stdout, with no source imagery,
// neighbouring addresses, labels or provider geometry.
import assert from "node:assert/strict";
import { buildSync } from "esbuild";
import { createRequire } from "node:module";

const modules = ["address-details","explorer/property","scenarios/study","scenarios/simulate","scenarios/packet","studio-site"];
const built = buildSync({
  stdin:{contents:modules.map(name=>'export * from "./src/lib/'+name+'"').join("\n"),resolveDir:process.cwd()},
  bundle:true,platform:"node",format:"cjs",write:false,
});
const out = {exports:{}};
new Function("module","exports","require",built.outputFiles[0].text)(out,out.exports,createRequire(import.meta.url));
const {addressByKey,propertyContext,prepare,registration,sunPosition} = out.exports;
const key=process.argv[2]??"29790";
const {address,district} = addressByKey(/^\d+$/.test(key) ? Number(key) : key);
assert.ok(address,"Choose a registered roof for the reference calculation");
const context = await propertyContext(address,AbortSignal.timeout(60000),district);
if (process.argv[3]==="--canopy") {
  const {pack}=out.exports;
  const {field,screenIssue}=pack(prepare(context,true));
  assert.ok(field && !screenIssue);
  const positions=Object.fromEntries(["summer","winter"].map(season=>
    [season,Array.from({length:10},(_,i)=>sunPosition(field.frame.origin,season,8+i))]));
  process.stdout.write(JSON.stringify({field,positions}));
} else {
  const meshes = [];
  const {field,screenIssue} = prepare(context,true,meshes);
  assert.ok(field && !screenIssue);
  const {origin} = field.frame;
  const placement = registration(context.selected.building.centroid,origin.lon,origin.lat);
  const positions = Object.fromEntries(["summer","winter"].map(season=>
    [season,Array.from({length:541},(_,i)=>sunPosition(origin,season,8+i/60))]));
  const {frame,margin,stride,ground} = field;
  process.stdout.write(JSON.stringify({placement,positions,frame,margin,stride,ground:Array.from(ground),meshes}));
}
