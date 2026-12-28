// The scene list and its shared files: one damaged file hides only its own scene, and two people's work on one scene can be put together.
import assert from "node:assert/strict";
import { mkdtemp,mkdir,rm,writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { buildSync } from "esbuild";

const bundle=contents=>"data:text/javascript;base64,"+Buffer.from(buildSync({stdin:{contents,resolveDir:process.cwd()},alias:{"@":"./src"},
  platform:"node",format:"esm",bundle:true,write:false,external:["next","next/*"],banner:{js:'import {createRequire} from "node:module";const require=createRequire(process.env.ADDR_TEST_ROOT+"/");'}}).outputFiles[0].contents).toString("base64");
process.env.ADDR_TEST_ROOT=process.cwd();

const {mergeSceneReview}=await import(bundle('export * from "./src/lib/scene-review-merge";'));
const o=(id,kind="tree",more={})=>({id,kind,label:id,status:"candidate",...more});
const review=(objects,more={})=>({revision:1,model_signature:"m",objects,groups:[],reviewed_classes:[],...more});
const base=review([o("a"),o("b"),o("c","car")]);
const theirs=review([o("a","tree",{label:"Renamed"}),o("b"),o("c","car")],{revision:2,reviewed_classes:["car"]});
const mine=review([o("a"),o("b","tree",{status:"confirmed"}),o("c","car"),o("new","pool")],{groups:[{id:"g",label:"Shed"}]});
let {review:merged,clashes}=mergeSceneReview(base,mine,theirs);
assert.deepEqual([merged.revision,merged.objects.map(x=>x.label+":"+x.status),clashes],[2,["Renamed:candidate","b:confirmed","c:candidate","new:candidate"],[]],"both people’s work is there, ready to save on the newest revision");
assert.deepEqual([merged.groups.length,merged.reviewed_classes],[1,["car"]]);
({review:merged,clashes}=mergeSceneReview(base,review([o("a","tree",{label:"Mine"}),o("b"),o("c","car",{status:"rejected"})]),theirs));
assert.deepEqual([merged.objects[0].label,clashes,merged.reviewed_classes],["Mine",["Mine"],[]],"one both changed keeps the draft and is named, and a layer isn’t finished once it’s changed again");
assert.deepEqual(mergeSceneReview(base,review([o("a"),o("c","car")]),base).review.objects.map(x=>x.id),["a","c"],"an object the draft took out stays out");

// The store reads the folder it's loaded in, so it's bundled here and loaded in the temporary one.
const store=bundle('export {sceneList,loadScene} from "./src/lib/scene-store";');
const root=process.cwd(),folder=await mkdtemp(path.join(tmpdir(),"addr-scenes-"));
try {
  process.chdir(folder);
  const model=id=>({id,title:id,address_id:null,model_signature:"a".repeat(64),image_sha256:"b".repeat(64),objects:[],groups:[]});
  for (const id of ["one","two","three","empty"]) {
    await mkdir("data/scenes/"+id,{recursive:true});
    if (id!=="empty") await writeFile("data/scenes/"+id+"/latest.json",JSON.stringify(model(id)));
  }
  await writeFile("data/scenes/two/review.json",'{"revision":');
  const {sceneList,loadScene}=await import(store);
  for (const reuseUnchanged of [false,true]) {
    const unreadable=[],list=await sceneList(undefined,{reuseUnchanged,unreadable});
    assert.deepEqual([list.map(s=>s.id).sort(),unreadable],[["one","three"],["two"]],"the rest still list, and the damaged one is named");
  }
  await assert.rejects(sceneList(),/could not be read/,"a caller that didn’t ask for the names still hears about it");
  await writeFile("data/scenes/three/latest.json","{");
  const unreadable=[];
  assert.deepEqual([(await sceneList(undefined,{unreadable})).map(s=>s.id),unreadable.sort()],[["one"],["three","two"]]);
  await assert.rejects(loadScene("three"),e=>e.status===503 && /preserved/.test(e.message) && !/JSON/.test(e.message));
} finally { process.chdir(root);await rm(folder,{recursive:true,force:true}); }
console.log("PASS scene list: damaged files named and left alone, two sessions’ work merged");
