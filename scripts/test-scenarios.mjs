// Deterministic reference cases. No local geo database, server or network required.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";

const require=createRequire(import.meta.url);
const out={exports:{}};
const src=buildSync({stdin:{contents:'export * from "./src/lib/scenarios/grid"; export * from "./src/lib/scenarios/simulate"; export * from "./src/lib/scenarios/cartography"; export * from "./src/lib/scenarios/packet"; export * from "./src/lib/property-api/contract";',resolveDir:process.cwd()},
  bundle:true,platform:"node",packages:"external",format:"cjs",write:false});
new Function("module","exports","require",src.outputFiles[0].text)(out,out.exports,require);
const {groundField,simulate,paint,sunPosition,compareSettings,pack,unpack,evaluate,request,settings,openapi}=out.exports;

const origin={lat:-37.79,lon:145.31};
const box=(x,y,u,v)=>[[x,y],[u,y],[u,v],[x,v]];
const lot=[box(-5,-5,5,5)];
const plain=()=>groundField(origin,lot,()=>100);
const roof=(x,y,u,v,z)=>[x,y,z,u,y,z,u,v,z,u,v,z,x,v,z,x,y,z];
const flood=rise=>({scenario:"flood",rise});
const heat={scenario:"heat",hour:13,season:"summer",trees:true};
const wind={scenario:"wind",bearing:0,trees:true};
const withoutTrees=input=>({...input,trees:false});
const holes=groundField(origin,[...lot,box(-1,-1,1,1)],()=>100);
assert.equal(simulate(holes,flood(.25),100).wetM2,96);
assert.equal(groundField(origin,lot,x=>x>12 ? null : 100),null);
assert.equal(groundField(origin,[box(0,0,1000,1)],()=>100),null);
assert.equal(groundField(origin,[box(0,0,1,1)],()=>100),null);
assert.equal(simulate(plain(),flood(0),100).wetM2,0);
assert.equal(simulate(plain(),flood(.25),100).maxDepth,.25);
const edge=simulate(plain(),flood(.003),100);
assert.equal(edge.levelAhd,100.003);
assert.equal(edge.maxDepth,.003);
assert.equal(edge.wetM2,edge.grid.values.filter(v=>v>0).length);
assert.equal(out.exports.label(edge,edge.grid.values[0]),"<0.01 m deep");
assert.equal(out.exports.cartography(edge).paths[0].d,"");
const grade=groundField(origin,lot,x=>100+x*.1);
const half=simulate(grade,flood(.5),99.5);
assert.equal(half.wetM2,50);
assert.deepEqual(half.grid.values.slice(0,10),[.45,.35,.25,.15,.05,0,0,0,0,0]);
const bowl=groundField(origin,lot,(x,y)=>Math.max(Math.abs(x),Math.abs(y))===7.5 ? 101 : 100);
assert.equal(simulate(bowl,flood(.5),100).wetM2,0);
assert.equal(simulate(bowl,flood(1.1),100).wetM2,100);
// No diagonal, wrapped-row or through-the-corner connectivity.
const diagonal=groundField(origin,lot,(x,y)=>x===y || Math.max(Math.abs(x),Math.abs(y))<6 ? 100 : 101);
assert.equal(simulate(diagonal,flood(.5),100).wetM2,0);
const wall=groundField(origin,lot,(x,y)=>Math.max(Math.abs(x),Math.abs(y))===7.5 && x!==.5 ? 101 : 100);
assert.equal(simulate(wall,flood(.5),100).wetM2,100);
const sun=sunPosition(origin,"summer",13);
assert(sun.altitude>72 && sun.altitude<75 && sun.azimuth>18 && sun.azimuth<25);
assert(sunPosition(origin,"winter",12).altitude<32);
assert(sunPosition(origin,"summer",9).azimuth<120);
assert(sunPosition(origin,"summer",16).azimuth>260);
const daylight=simulate(plain(),heat,100);
assert.equal(daylight.shadeM2,0);
assert(Math.abs(daylight.meanDirectPercent-100*Math.sin(sun.altitude*Math.PI/180))<.01);
const poleward=groundField(origin,lot,(_,y)=>100+y*.25);
assert(simulate(poleward,heat,100).meanDirectPercent<daylight.meanDirectPercent);
assert.equal(simulate(plain(),wind,100).openPercent,100);
assert(simulate(poleward,wind,100).openPercent<100);
const walled=plain();
paint(walled,roof(-35,6,35,9,12),100);
assert.equal(simulate(walled,wind,100).openPercent,0);
assert.equal(simulate(walled,{...wind,bearing:180},100).openPercent,100);
const courtyard=plain();
paint(courtyard,roof(-5,-5,0,5,6),100);
assert.equal(simulate(courtyard,heat,100).sampleAreaM2,50);
assert.equal(simulate(courtyard,wind,100).sampleAreaM2,50);
assert.equal(simulate(courtyard,flood(.5),100).wetM2,100);
const grove=plain();
paint(grove,[...roof(-10,-10,10,10,3),...roof(-10,-10,10,10,10)],100,true);
const shade=simulate(grove,heat,100);
assert.equal(shade.treeShadeM2,100);
assert.equal(shade.shadeM2,100);
assert.equal(simulate(grove,withoutTrees(heat),100).shadeM2,0);
const screen=simulate(grove,wind,100);
assert(screen.openPercent>0 && screen.openPercent<100,"there must be room under high crowns");
assert.equal(simulate(grove,withoutTrees(wind),100).openPercent,100);
assert(Math.abs(100-screen.openPercent-screen.treeScreenPoints)<.01);
paint(grove,roof(-5,-5,5,5,6),100);
assert.equal(simulate(grove,heat,100),null);
console.log("Scenario tests passed for gaps, holes, hills, surface connections, occlusion, sun angles, roof masks and crown clearance.");

const source={field:grade,uuid:"sample",lowAhd:99.5,relief:1,evidence:{},planning:null};
const copy=unpack(JSON.parse(JSON.stringify(pack(source))));
assert.deepEqual(copy,source);
assert.deepEqual(unpack(pack({uuid:"sample"})),{uuid:"sample"});
const trees=plain();
paint(trees,roof(-2,-2,2,2,8),100);
paint(trees,[...roof(2,-5,6,5,1),...roof(2,-5,6,5,9)],100,true);
const treeSource={...source,field:trees};
const restored=unpack(JSON.parse(JSON.stringify(pack(treeSource))));
for (const input of [heat,wind,flood(.3)]) {
  assert.deepEqual(evaluate(treeSource,input),evaluate(restored,input));
  const curve=compareSettings(restored,input.scenario);
  for (const {at,percent} of curve.points) {
    const result=simulate(trees,{...input,[curve.axis]:at},treeSource.lowAhd);
    assert.equal(percent,result[curve.measure]);
  }
}
const sequence=compareSettings(source,"flood").points.map(p=>p.percent);
assert.deepEqual(sequence,sequence.toSorted((a,b)=>a-b));
assert.equal(sequence[0],0);
assert.equal(sequence.at(-1),100);
const screenGap={...source,screenIssue:"No photos."};
assert.equal(evaluate(screenGap,wind).result,null);
assert(evaluate(screenGap,flood(.5)).result);
assert.equal(evaluate({uuid:"sample",unavailable:"Missing"},heat).unavailable,"Missing");

const api=(path,query="")=>request(path.split("/"),new URLSearchParams(query));
for (const [path,q] of [["search","q=x&q=y"],["search","q=a&lat=-37"],["search","q=a&limit=13"],
  ["compare","metric=constructor"],["compare","metric=grade&overlap=none"],["compare","metric=solar&group=site"],
  ["compare","metric=planningOverlap&overlap=bad"],["compare","metric=grade&order=ascending"],["compare","metric=grade&min=3&max=1"],
  ["properties/1/layers/toString",""],["properties/1/layers/trees","limit=0"],["properties/1/layers/trees","offset=1.25"],
  ["properties/1/scenarios/heat","trees=0"],["properties/1/scenarios/flood","hour=9"],["properties/1/scenarios/flood","rise=NaN"],
  ["properties/1/scenarios/heat","hour=23"],["properties/1/scenarios/wind","bearing=360"],["properties/1/model","url=http://localhost"],
  ["properties/0",""],["properties/vicmap-addr-01",""],["properties/a",""],["properties/27 Cambridge Road",""]]) {
  assert.throws(()=>api(path,q),e=>e.status===400 && e.code==="invalid_request");
}
assert.throws(()=>api("properties/123/edit"),e=>e.status===404);
const issued=api("properties/vicmap-addr-123/scenarios/wind","bearing=0&trees=false&series=true");
assert.equal(issued.values.series,true);
assert.equal(api("compare","metric=planningOverlap&group=site&overlap=any").values.group,"site");
assert.deepEqual(settings(issued.name,issued.values),{scenario:"wind",bearing:0,trees:false});
const all=openapi();
assert.equal(all.paths["/properties/{key}/scenarios/wind"].get.parameters.find(p=>p.name==="trees").schema.default,true);
assert.equal(all.paths["/properties/{key}/layers/{layer}"].get.parameters.find(p=>p.name==="limit").schema.maximum,100);
console.log("HTTP contract, browser packet and multi-setting comparison checks passed.");
