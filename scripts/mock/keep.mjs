// Makes what `task mock:browser` left small enough to send from a rig: the results, each wrong picture as it is, and every picture at
// two thirds of its size in bundles of a few MB. A rig gives each file two minutes, and one bundle of everything didn't make it.
//   node scripts/mock/keep.mjs <name> <folder with results.json> <folder to keep them in> [name of a set already kept, to leave out]
import { execFileSync } from "node:child_process";
import { copyFileSync,existsSync,mkdirSync,mkdtempSync,readFileSync,rmSync,statSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import sharp from "sharp";

const BUNDLE=6e6;
/** A JPEG holds 65,535 pixels down, and the longest page is taller on a phone. */
const TALLEST=60000;
/** The page, and the window after its presses and at its foot. */
const files=({file,more=[]})=>[file,...more];
const [name,from,keep,kept]=process.argv.slice(2),read=file=>JSON.parse(readFileSync(file,"utf8"));
const results=read(path.join(from,"results.json")),before=new Set(kept ? read(path.join(keep,kept+"-results.json")).flatMap(files) : []);
const small=mkdtempSync(path.join(tmpdir(),"addr-pictures-")),wrong=path.join(keep,name+"-wrong");
mkdirSync(keep,{recursive:true});
copyFileSync(path.join(from,"results.json"),path.join(keep,name+"-results.json"));
const bundles=[];
let size=0,pictures=0;
try {
  for (const {file,faults} of results.flatMap(r=>files(r).map(file=>({file,faults:r.faults})))) {
    const source=file && path.join(from,file);
    if (!source || !existsSync(source)) continue;
    const to=file.replace(/png$/,"jpg"),picture=(width,quality)=>sharp(source,{limitInputPixels:false}).resize({width,height:TALLEST,fit:"inside",withoutEnlargement:true}).jpeg({quality,mozjpeg:true});
    // One picture never stops the rest.
    try {
      const {width}=await sharp(source,{limitInputPixels:false}).metadata();
      if (faults.length) {mkdirSync(wrong,{recursive:true});await picture(width,78).toFile(path.join(wrong,to));}
      if (before.has(file)) continue;
      await picture(Math.round(width*2/3),50).toFile(path.join(small,to));
    } catch (error) { console.log("No picture kept for "+file+": "+error.message);continue; }
    const bytes=statSync(path.join(small,to)).size;
    if (!bundles.length || size+bytes>BUNDLE) {bundles.push([]);size=0;}
    bundles.at(-1).push(to);size+=bytes;pictures++;
  }
  bundles.forEach((files,i)=>execFileSync("tar",["-cf",path.join(keep,name+"-pictures-"+String(i+1).padStart(2,"0")+".tar"),"-C",small,...files]));
} finally { rmSync(small,{recursive:true,force:true}); }
const bad=results.filter(r=>r.faults.length).length;
console.log("Kept "+results.length+" results, "+bad+" wrong, and "+pictures+" pictures in "+bundles.length+" bundles.");
