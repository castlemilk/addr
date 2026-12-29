// Work someone hasn't finished, or removed by mistake, has to be there when they come back for it.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { build } from "esbuild";

const storage=()=>{
  const map=new Map();
  return {map,full:false,getItem(k){return map.get(k)??null;},setItem(k,v){if (this.full) throw Error("full");map.set(k,String(v));},removeItem(k){map.delete(k);}};
};
globalThis.sessionStorage=storage();
globalThis.localStorage=storage();
globalThis.window={dispatchEvent(){},addEventListener(){},removeEventListener(){}};
const react={useState:value=>[value,()=>{}],useEffect:run=>{run();},useSyncExternalStore:(_,read)=>read()};
async function load(contents) {
  const {outputFiles:[file]}=await build({stdin:{contents,resolveDir:process.cwd(),loader:"ts"},bundle:true,write:false,format:"cjs",platform:"node",jsx:"automatic",
    external:["react","react/jsx-runtime","lucide-react"],logLevel:"error"});
  const bundle={exports:{}},real=createRequire(import.meta.url);
  new Function("module","exports","require",file.text)(bundle,bundle.exports,name=>name==="react" ? react : real(name));
  return bundle.exports;
}
const {unfinishedPost,keepPost,forgetPosts}=await load('export * from "./src/lib/community/unfinished"');
const {remember,useVisit:visit,useRecent:recentPlaces,forgetRecent}=await load('export * from "./src/lib/recent-places"');
const {useShortlist:savedList}=await load('export { useShortlist } from "./src/components/suburbs/Saved"');

// Unfinished posts
const post=(title,rest)=>({title,body:"Half a thought",topic:"Question",sources:[],replies:[],place:"21755",nonce:"n-"+title,...rest});
assert.equal(unfinishedPost("kit",""),undefined);
assert(keepPost("kit","",post("Which side?")));
assert(keepPost("kit","Quieter streets",post("Quieter streets, please")));
assert.deepEqual(unfinishedPost("kit",""),post("Which side?"),"comes back with its nonce, so publishing twice makes one post");
assert.equal(unfinishedPost("kit","Quieter streets").title,"Quieter streets, please","a suggestion and a blank post don't replace each other");
assert.equal(unfinishedPost("sam",""),undefined,"never shown to another member");
keepPost("kit","");
assert.equal(unfinishedPost("kit",""),undefined);
assert(unfinishedPost("kit","Quieter streets"));
forgetPosts();
assert.equal(sessionStorage.map.size,0);
for (const raw of ["{",'{"by":"kit","posts":{"":{"title":1}}}','{"by":"kit","posts":null}']) {
  sessionStorage.setItem("addr:private:post:1",raw);
  assert.equal(unfinishedPost("kit",""),undefined);
}
assert.equal(unfinishedPost("kit","constructor"),undefined);
sessionStorage.full=true;
assert.equal(keepPost("kit","",post("a")),false,"says so when the browser can't keep it");

// The saved list
const key="addr:private:shortlist:1",suburb=id=>({kind:"suburb",id,label:"Suburb "+id}),reviewed={...suburb("20002"),review:{at:5,versions:{a:"b"}}};
const list=()=>JSON.parse(localStorage.getItem(key)),copies=()=>[...localStorage.map].filter(([k])=>k.startsWith(key+":damaged:")).map(([,v])=>v);
localStorage.setItem(key,JSON.stringify([suburb("20001"),reviewed,suburb("20003")]));
savedList().toggle(reviewed);
assert.deepEqual(list().map(i=>i.id),["20001","20003"]);
savedList().restore(reviewed,1);
assert.deepEqual(list(),[suburb("20001"),reviewed,suburb("20003")],"back in its place, with its review");
savedList().restore(reviewed,1);
assert.equal(list().length,3,"never twice");
assert.equal(savedList().damaged,false);
assert.deepEqual(copies(),[]);

for (const raw of ['[{"kind":"suburb","id":"200','{"a":1}',JSON.stringify([suburb("20001"),{kind:"council",id:"x",label:"From a newer addr"}])]) {
  localStorage.map.clear();
  localStorage.setItem(key,raw);
  assert.equal(savedList().damaged,true);
  assert.equal(localStorage.getItem(key),raw,"looking changes nothing");
  savedList().toggle(suburb("20009"));
  assert.deepEqual(copies(),[raw],"the damaged list is kept before it's saved over");
  assert(list().some(i=>i.id==="20009"));
  savedList().toggle(suburb("20008"));
  assert.equal(copies().length,1,"copied once");
}
localStorage.map.clear();
localStorage.setItem(key,"[{");
localStorage.full=true;
savedList().toggle(suburb("20009"));
assert.equal(localStorage.getItem(key),"[{","with no room for the copy, the list isn't saved over");
// The last places opened
localStorage.full=false;
localStorage.map.clear();
const visited="addr:private:recent:1",place=(kind,id,path,title="Place "+id)=>({kind,id,title,detail:"VIC",path});
assert.deepEqual(recentPlaces(),[],"nothing until a place is opened");
remember(place("suburb","1","/suburbs/vic/one"));
remember(place("address","a","/map?address=1"));
remember(place("council","vic/two","/council/vic/two"));
assert.deepEqual(recentPlaces().map(p=>p.id),["vic/two","a","1"],"the newest comes first");
visit(place("address","a","/reports/a"));
assert.deepEqual(recentPlaces().map(p=>p.path),["/reports/a","/council/vic/two","/suburbs/vic/one"],"one place stands there once, at the page it was last open on");
visit(undefined);
for (let n=2;n<12;n++) remember(place("suburb",String(n),"/suburbs/vic/s"+n));
assert.equal(recentPlaces().length,8,"and the list stays short");
for (const bad of [place("suburb","x","https://elsewhere.example/suburbs/"),place("suburb","x","//elsewhere.example"),place("elsewhere","x","/suburbs/vic/x"),place("suburb","x","/suburbs/vic/x","")]) {
  remember(bad);
  assert(!recentPlaces().some(p=>p.id==="x"),"only addr's own pages");
}
localStorage.setItem(visited,JSON.stringify([place("suburb","x","javascript:alert(1)"),null,place("suburb","9","/suburbs/vic/s9")]));
assert.deepEqual(recentPlaces().map(p=>p.id),["9"],"and none that was put there some other way");
localStorage.setItem(visited,"[{");
assert.deepEqual(recentPlaces().map(p=>p.id),["9"].slice(1),"a damaged list is an empty one");
localStorage.map.clear();
remember(place("suburb","1","/suburbs/vic/one"));
forgetRecent();
assert.deepEqual([recentPlaces(),localStorage.getItem(visited)],[[],null],"Clear leaves nothing behind");
localStorage.full=true;
remember(place("suburb","1","/suburbs/vic/one"));

console.log("Verified unfinished posts, undo, damaged saved lists and the last places opened.");
