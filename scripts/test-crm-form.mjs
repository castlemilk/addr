// The CRM panel's form: words typed in it outlive a re-read, and a save never quietly replaces someone else's.
import assert from "node:assert/strict";
import { buildSync } from "esbuild";

const bundle=buildSync({entryPoints:["src/lib/crm-form.ts"],platform:"node",format:"esm",bundle:true,write:false});
const {rebase,metaForm,clashText,savedAt,unsaved}=await import("data:text/javascript;base64,"+Buffer.from(bundle.outputFiles[0].contents).toString("base64"));

const base=metaForm({status:"lead",tags:["corner","solar"],ownerName:"Ann Mock",notes:"Side gate sticks."});
assert.deepEqual(base,{status:"lead",tags:"corner, solar",ownerName:"Ann Mock",ownerPhone:"",ownerEmail:"",notes:"Side gate sticks."});
assert.deepEqual(metaForm(undefined),{status:"",tags:"",ownerName:"",ownerPhone:"",ownerEmail:"",notes:""});

// Adding a place reads the record again. Nothing typed goes.
const typed={...base,notes:"Call after 5."};
assert.deepEqual(rebase(base,typed,base),{form:typed,base,clashes:[]});

// Someone else changed other fields. Both people's work is kept.
const theirs={...base,ownerName:"Bo Sample",tags:"corner"};
assert.deepEqual(rebase(base,typed,theirs),{form:{...theirs,notes:"Call after 5."},base:theirs,clashes:[]});

// Both changed the notes. The typed words stay, and a second read still counts it as a clash.
const both={...theirs,notes:"Gate fixed."},first=rebase(base,typed,both);
assert.deepEqual(first.clashes,["notes"]);
assert.equal(first.form.notes,"Call after 5.");
assert.equal(first.form.ownerName,"Bo Sample");
assert.deepEqual(rebase(first.base,first.form,both).clashes,["notes"]);
assert.equal(clashText(first.clashes,both,"bo"),"Not saved. bo changed this since you opened it. Notes: now “Gate fixed.”. Your words are still here. Save again to replace that.");
assert.match(clashText(["notes","tags"],{...both,tags:""}),/Tags: now empty.*replace those\.$/);

// Clearing a field is a change too, and two people typing the same words isn't a clash.
assert.equal(rebase(base,{...base,notes:""},base).form.notes,"");
assert.deepEqual(rebase(base,{...base,notes:"Same"},{...base,notes:"Same"}).clashes,[]);

// Closing the panel names what it would lose, and asks nothing when there's nothing to lose.
const blank={name:"",notes:""};
assert.equal(unsaved(base,base,blank,blank),"");
assert.equal(unsaved(base,{...base,notes:"x",ownerPhone:"1"},blank,blank),"owner phone and notes");
assert.equal(unsaved(base,{...base,tags:""},{...blank,name:"Gate"},blank),"tags and the place you were adding or editing");
assert.equal(unsaved(base,base,{name:"Gate",notes:""},{name:"Gate",notes:""}),"","an edit that changed nothing");

assert.equal(savedAt("2026-12-28T00:33:57Z").replace(/\s/g," "),"28 Dec 2026, 11:33 am");
assert.equal(savedAt("2026-07-01T14:30:00Z").replace(/\s/g," "),"2 July 2026, 12:30 am");
assert.equal(savedAt("soon"),"soon");
console.log("CRM form: typed words kept, other people's changes named before they're replaced");
