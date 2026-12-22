// Synthetic frames. These tests never edit an installed scene or contact a provider.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { buildSync } from "esbuild";
import sharp from "sharp";

const built=buildSync({stdin:{
  contents:'export * from "./src/lib/history/measure"; export * from "./src/lib/history/read"; export {pointInRoof} from "./src/lib/roof-annotations";',
  resolveDir:process.cwd()},bundle:true,platform:"node",format:"cjs",packages:"external",write:false});
const out={exports:{}};
new Function("module","exports","require",built.outputFiles[0].text)(out,out.exports,createRequire(import.meta.url));
const {readHistory,measure,compare,screenLot,selectDates,lotFrame,photoCoverage,pointInRoof}=out.exports;
const rect=(x,y,w,h)=>[[x,y],[x+w,y],[x+w,y+h],[x,y+h]];
const lot=[rect(0,0,20,20)];
const frame={width:20,height:20,scale:1,west:0,north:20,step:1};
// Compare the scanline path with per-centre polygon tests, including
// holes, points on horizontal and diagonal edges and partly off-image lots.
let seed=29790;
const random=()=>((seed=(1664525*seed+1013904223)>>>0)/2**32);
const shapes=[
  [rect(-4.5,-3.5,21,24),rect(4.5,3.5,8,11)],
  [[[0,0],[20,20],[4,20],[4,12],[0,12]]],
  [[[.5,.5],[9.5,13.5],[18.5,.5],[.5,.5]]],
  [[[.5,.5],[18.5,.500000001],[18.5,12],[.5,12]]],
  [rect(-5,-5,32,32),rect(.5,.5,4,7),rect(11.5,6.5,3,5)],
];
for (let k=0;k<140;k++) {
  const count=3+k%10;
  const polygon=Array.from({length:count},(_,i)=>{
    const t=2*Math.PI*i/count,r=6+random()*12;
    const point=[10+r*Math.sin(t),10+r*Math.cos(t)];
    return k%2 ? point : point.map(v=>Math.floor(v)+.5);
  });
  shapes.push([polygon]);
}
const quality=Uint8Array.from({length:400},()=>Math.floor(random()*3));
for (const shape of shapes) {
  const region=lotFrame(frame,shape);
  const {lot:[outer,...holes],bounds:b}=region;
  const expected=[],actual=[];
  for (let y=b.top;y<b.bottom;y++) for (let x=b.left;x<b.right;x++) {
    if (!pointInRoof([x+.5,y+.5],outer,holes,1e-7)) continue;
    const j=x<0 || x>=20 || y<0 || y>=20 ? -1 : y*20+x;
    expected.push([(y-b.top)*b.width+x-b.left,j,quality[j]??0]);
  }
  photoCoverage(frame,region,quality,(i,j,v)=>actual.push([i,j,v]));
  assert.deepEqual(actual,expected,JSON.stringify(shape));
}
const address={uuid:"test",lon:145,lat:-38};
const subject={address,items:[
  {group:"lot",rings:lot},{group:"trees",kind:"tree",rings:[rect(5,0,8,20)]},
  {group:"roofs",kind:"primary",rings:[rect(0,0,8,20)]},
  {group:"ground",kind:"driveway",rings:[rect(12,0,4,20)]},
]};
const first={acquired:"2023-12-20",residualPx:.5},second={acquired:"2025-11-06",residualPx:.5};
const older={info:first,rgb:Buffer.alloc(1200,105),valid:Buffer.alloc(400,255)};
const later={info:second,rgb:Buffer.alloc(1200,125),valid:Buffer.alloc(400,255)};
const check=(outline=lot)=>measure(subject,frame,outline,[older,later]).history;
assert.deepEqual(check().areas.map(a=>a.sampledM2),[400,160,100,60,80]);
assert.equal(check([lot[0],rect(5,5,3,3)]).areas[0].sampledM2,391);
assert.equal(check([rect(-10,0,20,20)]).coveragePercent,50);
const screen=()=>screenLot(frame,lotFrame(frame,lot),compare(frame,older,later));
assert.equal(check().spots.length,0); // uniform exposure change
assert.equal(screen().candidate,false);
later.valid.fill(0,0,100);
assert.equal(check().coveragePercent,75);
later.rgb.fill(15,100*3,200*3);
assert.equal(check().areas[0].litM2,200);
const patch=(from,to)=>{for (let y=10;y<=11;y++) later.rgb.fill(205,(20*y+from)*3,(20*y+to)*3);};
patch(0,8); // after allowing a one-pixel shift, seven centres remain
assert.deepEqual(check().spots.map(s=>[s.kind,s.areaM2]),[["roof",7]]);
assert.equal(screen().candidate,true);
assert.equal(screen().coverage.coveragePercent,check().coveragePercent);
patch(8,13);
assert.deepEqual(check().spots.map(s=>[s.kind,s.areaM2]),[["roof",8],["canopy",4]]);
patch(13,16);
assert.equal(check().spots.length,2); // fewer than four retained paving pixels
later.rgb.fill(125);
later.valid.fill(255);
for(let y=0;y<20;y++){
  older.rgb.fill(190,(20*y+5)*3,(20*y+9)*3);
  later.rgb.fill(210,(20*y+6)*3,(20*y+10)*3);
}
assert.equal(check().spots.length,0); // shifted by one pixel
assert.equal(screen().candidate,false);
later.valid.fill(0);
assert.equal(measure(subject,frame,lot,[older,later]),undefined);
later.valid.fill(255);
const black={...older,rgb:Buffer.alloc(1200)};
assert.equal(measure(subject,frame,lot,[black,later]).history.areas[0].flaggedM2,undefined);
const digest=b=>createHash("sha256").update(b).digest("hex");
const tmp=mkdtempSync(path.join(tmpdir(),"addr-alignment-"));
const cwd=process.cwd();
try {
  process.chdir(tmp);
  const scene="sample",stack="1234567890ab1234",method="local-phase-correlation-v1";
  const folder=path.join("data","roof-review-loop","multidate","stacks",stack);
  const root=path.join("data","scenes",scene);
  for(const name of [folder,root]) mkdirSync(name,{recursive:true});
  const image=async(data,channels)=>sharp(data,{raw:{width:20,height:20,channels}}).png().toBuffer();
  const reference=await image(older.rgb,3);
  const hash=digest(reference);
  const baseline={id:scene,image_sha256:hash,centroid:address,pixel_to_meters:[[1,0],[0,-1],[0,20]],image_width:20,image_height:20};
  const file=path.join(root,"latest.json");
  writeFileSync(file,JSON.stringify(baseline));
  writeFileSync(path.join(root,hash+".png"),reference);
  const captures=[older,later].map((v,i)=>({status:"accepted",index:i,attribution:"test",
    date:v.info.acquired,pixel_sha256:digest(v.rgb),acquisition_id:"scene"+i,
    registration:{accepted:true,method,coverage:1,windows_accepted:12,holdout_residual_px:.5}}));
  const report={stack_id:stack,status:"available",scene_id:scene,source_image_sha256:hash,
    method,image_width:20,image_height:20,captures,assets:{}};
  for(const [i,v] of [older,later].entries()){
    const picture=await image(v.rgb,3),mask=await image(v.valid,1);
    for(const [name,bytes] of [["aligned-"+i+".png",picture],["valid-"+i+".png",mask]]){
      writeFileSync(path.join(folder,name),bytes);
      report.assets[name]={path:name,sha256:digest(bytes)};
    }
  }
  const [a,b]=captures;
  for(const bad of [{index:a.index},{status:"rejected"},{attribution:" "},{resolution_m:0},{accuracy_m:-1},
    {registration:{...b.registration,windows_accepted:5}},{registration:{...b.registration,coverage:.34}},
    {registration:{...b.registration,holdout_residual_px:-.03}},{acquisition_id:a.acquisition_id},{date:a.date},
    {date:"2025-02-30"},{date:""},{pixel_sha256:a.pixel_sha256},
    {registration:{...b.registration,holdout_residual_px:2.1}}]) {
    assert.equal(selectDates([a,{...b,...bad}]),undefined);
  }
  assert.deepEqual(selectDates([b,a]),[a,b]);
  const read=()=>readHistory(subject,new AbortController().signal);
  const save=()=>writeFileSync(path.join(folder,"report.json"),JSON.stringify(report));
  save();
  const {history,panel}=await read();
  assert.equal(history.coveragePercent,100,history.unavailable);
  assert.equal(panel.images.length,2);
  assert.match(history.version,/^[a-f0-9]{64}$/);
  assert((await readHistory({...subject,items:[]},new AbortController().signal)).history.unavailable);
  await assert.rejects(readHistory(subject,AbortSignal.abort()),{name:"AbortError"});
  const damaged=path.join(folder,"..","1234567890ab1233");
  mkdirSync(damaged);
  writeFileSync(path.join(damaged,"report.json"),"truncated");
  assert.equal((await read()).history.version,history.version);
  report.status="processing";
  save();
  assert((await read()).history.unavailable);
  report.status="available";
  save();
  writeFileSync(file,JSON.stringify({...baseline,image_sha256:"b".repeat(64)}));
  assert((await read()).history.unavailable);
  writeFileSync(file,JSON.stringify(baseline));
  for (const fill of [0,32]) {
    const bytes=await image(Buffer.alloc(400,fill),1);
    writeFileSync(path.join(folder,"valid-0.png"),bytes);
    report.assets["valid-0.png"].sha256=digest(bytes);
    save();
    assert((await read()).history.unavailable);
  }
  writeFileSync(path.join(folder,"valid-0.png"),"corrupt");
  assert((await read()).history.unavailable);
} finally {
  process.chdir(cwd);
  rmSync(tmp,{recursive:true,force:true});
}
console.log("Verified date identity, registration, overlap masks, lighting, shifted edges, patch areas and stale imagery.");
