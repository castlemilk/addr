// Offline preparation and review of OpenAI image batches. No credentials,
// uploads, submission, retries, or automatic installation in public/.
import { createHash } from "node:crypto";
import { createReadStream, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { buildSync } from "esbuild";

const endpoint="/v1/images/generations";
const settings={model:"gpt-image-2.5-sunburst",quality:"high",size:"1536x512",n:1,output_format:"webp"};
export const hash=data=>createHash("sha256").update(data).digest("hex");
const write=(path,data)=>writeFileSync(path,data,{flag:"wx",mode:0o600});
const save=(dir,name,value)=>write(join(dir,name+".json"),JSON.stringify(value,null,2)+"\n");
const perFile=100; // Keep the much larger base64 downloads manageable.

export function nativeCodes(ranges) {
  const codes=new Set();
  let previous=0;
  for (const [first,last] of ranges) {
    if (!Number.isInteger(first) || !Number.isInteger(last) || first<10000 || last>89999 ||
        last<first || first<=previous) throw Error("Invalid native landscape range");
    for (let n=first;n<=last;n++) codes.add(String(n));
    previous=last;
  }
  return codes;
}

export function nativeRanges(codes) {
  const ranges=[];
  for (const sal of [...codes].sort()) {
    const n=Number(sal),end=ranges.at(-1);
    if (end && end[1]===n-1) end[1]=n;
    else ranges.push([n,n]);
  }
  return ranges;
}

function request(sal,prompt) {
  const body={...settings,prompt};
  const id="addr-"+sal+"-sunburst-wide-"+hash(JSON.stringify(body)).slice(0,16);
  return {custom_id:id,method:"POST",url:endpoint,body};
}

// Reuse the application's release validation and exact dedicated-image lookup.
// Keep personal, market, property and community data out of the request.
export function catalogue() {
  const contents=`
    export { snapshot, summary } from "./src/lib/suburbs/database";
    export { hasOriginalLandscape, landscapePath } from "./src/lib/community/landscapes";
    export { isSal, stateNames } from "./src/lib/suburbs/types";
  `;
  const code=buildSync({stdin:{contents,resolveDir:process.cwd()},bundle:true,platform:"node",
    packages:"external",format:"cjs",write:false}).outputFiles[0].text;
  const out={exports:{}};
  new Function("module","exports","require",code)(out,out.exports,createRequire(import.meta.url));
  return out.exports;
}

function brief(place,state,{council,coast,relief,water}) {
  const area=council && !council.startsWith("Unincorporated") && council!==place.name ? ", "+council+" area" : "";
  const name=place.officialName || place.name;
  const cues=[];
  // Coastal council names can dominate a prompt well inland. This distance
  // can also be large for islands measured from the mainland shore.
  const offshore=/\b(?:islands?|isles?|cays?|reefs?|atolls?|archipelago|sea)\b/i.test(name);
  if (coast!=null && coast<=3) cues.push("near tidal water, distinguish inlets from open coast");
  else if (coast>10 && !offshore && place.zone!=="water") cues.push("inland, no sea");
  if (water>=3) cues.push("local water and reflections");
  if (relief!=null && relief<45) cues.push("low relief");
  else if (relief>=400) cues.push("pronounced relief");
  const density=place.areaKm2>0 && place.population!=null ? place.population/place.areaKm2 : null;
  if (density>=3000) cues.push("closely spaced urban buildings");
  else if (place.zone==="rural" && density!=null && density<5 && place.population<1000) cues.push("open countryside");
  else if (place.zone==="res_low") cues.push("low-rise homes");
  if (place.zone==="conservation") cues.push("native vegetation");
  return [
    "An uninterrupted 3:1 scenic panorama, full bleed. No typography, signage, lettering, logos or borders.",
    "Setting only: "+name+area+", "+state+", Australia.",
    cues.length ? "Local context: "+cues.join(", ")+"." : "",
    "Illustrate a characteristic local view with accurate terrain, plants and building scale. Avoid invented landmarks.",
    "Elegant sunlit Australian screenprint, crisp cut-paper shapes, fine paper grain, pale mint sky, deep petrol greens, warm ochre and coral, dusty blue distance.",
    "Keep the left third quiet and light. Place the focal point two thirds across, near mid-height, clear of the edges."
  ].filter(Boolean).join(" ");
}

function plan(dir,selection) {
  const {snapshot,summary,isSal,hasOriginalLandscape,landscapePath,stateNames}=catalogue();
  const all=selection.length===1 && selection[0]==="--all";
  const wanted=new Set(selection);
  if (!all && (!selection.every(isSal) || selection.length!==wanted.size)) throw Error("Use distinct ABS locality codes");
  const {db,release}=snapshot();
  const rows=db.prepare(`SELECT l.sal,l.summary,
    json_extract(p.evidence,'$.council.displayName') AS council,
    json_extract(p.evidence,'$.amenities.distToCoastKm') AS coast,
    json_extract(p.evidence,'$.elevation.elevationMaxM')-json_extract(p.evidence,'$.elevation.elevationMinM') AS relief,
    json_extract(p.evidence,'$.hazards.permanentWaterSharePct') AS water
    FROM locality l LEFT JOIN profile p USING(sal)
    WHERE (? OR l.sal IN (SELECT value FROM json_each(?)))
    ORDER BY l.state,l.population DESC,l.sal`);
  const seen=new Set(),entries=[];
  for (const row of rows.iterate(Number(all),JSON.stringify(selection))) {
    const {sal}=row, place=summary(row);
    if (!isSal(sal) || sal!==place.salCode || seen.has(sal) || !Object.hasOwn(stateNames,place.state)) throw Error("Invalid locality "+sal);
    seen.add(sal);
    if (hasOriginalLandscape(sal) || existsSync(join("public",landscapePath(sal)))) {
      if (!all) throw Error("Already illustrated "+sal);
      continue;
    }
    entries.push(request(sal,brief(place,stateNames[place.state],row)));
  }
  db.close();
  if (seen.size!==(all ? release.geographicLocalities : wanted.size)) throw Error("Incomplete selection or unknown locality");
  if (!entries.length) throw Error("No unillustrated localities selected");
  mkdirSync(dir,{mode:0o700});
  const files=[];
  for (let i=0;i<entries.length;i+=perFile) {
    const part=entries.slice(i,i+perFile),file="batch-"+String(files.length+1).padStart(3,"0")+".jsonl";
    const content=part.map(row=>JSON.stringify(row)+"\n").join("");
    write(join(dir,file),content);
    files.push({file,requests:part.length,sha256:hash(content)});
  }
  // 15 Dec 2026 calculator estimate, before prompt tokens. See community-illustrations.md.
  const report={release:release.version,endpoint,...settings,considered:seen.size,excluded:seen.size-entries.length,
    requests:entries.length,estimatedOutputUSD:entries.length*535*15/1e6};
  save(dir,"manifest",{...report,files});
  console.log("Offline only",report,files.length,"input file(s)");
}

export function readRequests(source,sha256) {
  const bytes=readFileSync(source);
  if (sha256 && hash(bytes)!==sha256) throw Error("Changed input file "+source);
  const expected=new Map(),codes=new Set();
  for (const line of bytes.toString("utf8").trim().split(/\r?\n/)) {
    const row=JSON.parse(line),sal=row.custom_id?.match(/^addr-([1-8]\d{4})-sunburst-wide-/)?.[1];
    if (!sal || typeof row.body?.prompt!=="string" || !row.body.prompt.trim() || codes.has(sal) ||
        JSON.stringify(row)!==JSON.stringify(request(sal,row.body.prompt))) {
      throw Error("Invalid, duplicate or changed input");
    }
    codes.add(sal);
    expected.set(row.custom_id,{sal,prompt:row.body.prompt});
  }
  return expected;
}

export async function collect(dir,[source,...results]) {
  const {default:sharp}=await import("sharp");
  const expected=readRequests(source);
  mkdirSync(dir,{mode:0o700});
  const seen=new Set(),files=[],failed=[],hashes=new Set();
  // Output and error files can arrive in any order. Decode one image at a time.
  for (const file of results) {
    const lines=createInterface({input:createReadStream(file),crlfDelay:Infinity});
    for await (const line of lines) {
      const {custom_id:id,response,error}=JSON.parse(line);
      const sal=expected.get(id)?.sal;
      if (!sal || seen.has(id)) throw Error("Unexpected or duplicate result");
      seen.add(id);
      if (error || response?.status_code!==200 || response.body?.error) {
        const code=(error ?? response?.body?.error)?.code;
        failed.push({sal,id,status:response?.status_code??null,code:typeof code==="string" ? code : null});
        continue;
      }
      const data=response.body?.data;
      if (data?.length!==1 || typeof data[0].b64_json!=="string") throw Error("Expected one image for "+sal);
      const bytes=Buffer.from(data[0].b64_json,"base64"),sha256=hash(bytes);
      const image=sharp(bytes,{failOn:"warning",limitInputPixels:1536*512});
      const {format,width,height,pages}=await image.metadata();
      if (format!=="webp" || width!==1536 || height!==512 || pages>1 || hashes.has(sha256)) {
        throw Error("Wrong size, format or repeated image for "+sal);
      }
      await image.stats(); // Decode fully before accepting even a valid WebP header.
      hashes.add(sha256);
      write(join(dir,sal+".webp"),bytes);
      files.push({sal,id,sha256,usage:response.body.usage});
    }
  }
  const missing=[...expected].filter(([id])=>!seen.has(id)).map(([,row])=>row.sal);
  const review={files,failed,missing};
  save(dir,"review",review);
  return review;
}

if (import.meta.main) {
  const [command,dir,...args]=process.argv.slice(2);
  if (command==="plan" && dir && args.length) plan(dir,args);
  else if (command==="collect" && dir && args.length>=2) {
    const {files,failed,missing}=await collect(dir,args);
    console.log("For visual review",files.length,"failed",failed.length,"missing",missing.length);
    if (failed.length || missing.length) process.exitCode=1;
  } else throw Error("Expected plan <new-dir> <SAL ... | --all> or collect <new-dir> <input.jsonl> <output.jsonl> [errors.jsonl]");
}
