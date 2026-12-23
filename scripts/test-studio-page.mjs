// Renders the 3D Studio's panel with a made-up roof. Checks that every tool keeps its place, that a roof
// with no known shape says so, and that lines on the photograph differ by more than colour. The 3D scene
// needs WebGL, so this says nothing about how it looks.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

const show=await page("src/components/Deep3DStudio.tsx");
const centroid={lat:-37.1,lon:145.1},ring=[[-9,-6],[9,-6],[9,6],[-9,6]];
const roof=(more={})=>({centroid,widthMeters:18,depthMeters:12,ringMeters:ring,eaveHeight:2.7,ridgeHeight:4.9,roofType:"hipped",...more});
const lot=[[145.0998,-37.1002],[145.1002,-37.1002],[145.1002,-37.0998],[145.0998,-37.0998],[145.0998,-37.1002]];
const outlines={type:"FeatureCollection",features:[{type:"Feature",properties:{role:"property"},geometry:{type:"Polygon",coordinates:[lot]}}]};
const elevation={version:"test",low:101,high:103.5,grade:5.2,bearing:180,mean:102,profiles:[],contours:[]};
const site={...centroid,title:"1 EXAMPLE STREET, FILLTOWN VIC 3999",building:roof(),source:"Saved correction",outlines,elevation};
const render=(more={})=>show({site:{...site,...more},initialVintage:"google-latest",onClose(){}},()=>undefined);

const full=render();
const at=text=>{const i=full.indexOf(text);assert(i>0,"Keeps "+text);return i;};
assert(at("Footprint") < at("How it’s drawn") && at("How it’s drawn") < at("What’s on it") && at("What’s on it") < at("Try a different roof"));
for (const text of ["Aerial","Clay","Wireframe","Overlay","Relief","Vertical scale","Project photo onto roof","Building model","Roof and wall edges","Lot boundary","Vegetation relief","Mapped terrain","Estimate surface depth","Sun and shadows","Sun elevation","Reset lighting","Eave height","Ridge height","Restore extracted model","Photo check","Zoom out","Rotate left","Auto-orbit","Top view","Reset camera","Download GLB","Snapshot","Esri Wayback"]) at(text);
assert(full.includes("216 m²") && full.includes("Heights and pitch are estimates."));
assert(!full.includes("% slope") && !full.includes("Slope view"),"Slope waits for the terrain");
assert(render({building:null}).includes("Building estimates require a matching roof model."));
const photo=render({inspectPhoto:true});
assert(photo.includes("Roof edges") && photo.includes("Hide lines") && !photo.includes("What’s on it"));
assert(show({site:null,initialVintage:"google-latest",onClose(){}},()=>undefined).includes("Looking for a matching building footprint"));

// The outline is thick and solid, roof edges thin and solid, the other outline dashed. The key draws the same.
const scene=readFileSync("src/components/studio/viewport.ts","utf8"),css=readFileSync("src/components/studio/studio.css","utf8");
assert(/eaveLine[^;]+0xffd21f, linewidth: 3 /.test(scene) && /foldLine[^;]+0xffffff, linewidth: 1\.6/.test(scene) && /otherLine[^;]+\.\.\.dashed, color: 0x8fd0ff/.test(scene));
assert(css.includes("3px dashed var(--addr-photo-later)") && !/#[0-9a-f]{6}/i.test(css));
console.log("Verified the Studio panel: figures, how it's drawn, what's on it, then the experiments.");
