// Rebuild the local WebPs from approved BrandBrain originals. This command
// never contacts a provider or writes into an existing output directory.
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import sharp from "sharp";
import { nativeCodes } from "./community-landscape-batch.mjs";
import { webBanner } from "./community-landscape-webp.mjs";

const [source,destination,...names]=process.argv.slice(2);
if (!source || !destination) {
  throw Error("Usage: node scripts/community-landscapes.mjs <originals> <new output directory> [scene ...]");
}

const manifest=new URL("../src/lib/community/landscape-crops.json",import.meta.url);
const {banners,details}=JSON.parse(await readFile(manifest,"utf8"));
const native=nativeCodes(JSON.parse(await readFile(new URL("landscape-native.json",manifest),"utf8")));
for (const sal of native) {
  if (Object.hasOwn(banners,sal)) throw Error("Duplicate native banner "+sal);
  banners[sal]=0;
}
const plans=new Map();
function add(name,key,left,y,width,height,quality) {
  if (!/^[a-zA-Z0-9-]+$/.test(name) || !Object.hasOwn(banners,key) || plans.has(name)) throw Error("Invalid scene "+name);
  if (![left,y,width,height].every(Number.isInteger) || left<0 || y<0 || width<=0 || height<=0 ||
      left+width>1536 || y+height>1024) throw Error("Invalid crop for "+name);
  plans.set(name,{key,region:{left,top:y,width,height},quality});
}

for (const [key,frame] of Object.entries(banners)) {
  const box=Array.isArray(frame) ? frame : [0,frame,1536,512];
  if (box.length!==4 || box[2]!==3*box[3]) throw Error("Expected a 3:1 banner for "+key);
  add(key,key,...box,86);
}
for (const [name,box] of Object.entries(details)) add(name,...box,84);

const selected=new Set(names.length ? names : plans.keys());
for (const name of selected) if (!plans.has(name)) throw Error("Unknown scene "+name);
const originals=new Map();
for (const name of selected) {
  const {key}=plans.get(name);
  if (originals.has(key)) continue;
  const file=join(source,key+".webp");
  const image=sharp(file);
  const {format,width,height,pages}=await image.metadata();
  if (format!=="webp" || width!==1536 || (height!==1024 && !(height===512 && banners[key]===0)) || pages>1) {
    throw Error("Unexpected source format or dimensions in "+file);
  }
  originals.set(key,{file,height});
}

await mkdir(destination);
let bytes=0;
for (const name of selected) {
  const {key,region,quality}=plans.get(name);
  const {file,height}=originals.get(key);
  if (height===512 && key===name) {
    const output=await webBanner(await readFile(file),key);
    await writeFile(join(destination,name+".webp"),output,{flag:"wx"});
    bytes+=output.length;
    continue;
  }
  const result=await sharp(file).extract(region)
    .webp({quality,smartSubsample:true,effort:5}).toFile(join(destination,name+".webp"));
  bytes+=result.size;
}
console.log("Exported "+selected.size+" landscapes from "+originals.size+" originals ("+bytes+" bytes).");
