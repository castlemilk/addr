import { createHash } from "node:crypto";
import path from "node:path";
import { readFile, stat } from "node:fs/promises";

// Parse exactly the bytes that passed the release check. Replacing,
// removing or modifying a local file invalidates its own entry.
export function verifiedLayer<T>(parse:(data:Buffer)=>T,capacity=Infinity) {
  const cache=new Map<string,{version:string;features:T}>();
  return async (file:string,expected:string)=>{
    const info=await stat(file);
    const version=[expected,info.dev,info.ino,info.size,info.ctimeMs].join("/");
    const prior=cache.get(file);
    if (prior?.version===version) {
      cache.delete(file);
      cache.set(file,prior);
      return prior.features;
    }
    const data=await readFile(file);
    if (createHash("sha256").update(data).digest("hex")!==expected) return;
    const features=parse(data);
    cache.delete(file);
    cache.set(file,{version,features});
    if (cache.size>capacity) cache.delete(cache.keys().next().value!);
    return features;
  };
}

// Share an extract only at an exact registered position. A moved pin
// needs a fresh spatial search, even on a site with many addresses.
export const pinKey=(p:{lon:number;lat:number})=>p.lon+","+p.lat;

export function nearbyLayer<T>(parse:(data:Buffer)=>T) {
  const read=verifiedLayer(parse);
  return async(directory:string)=>{
    try {
      const sha=(await readFile(path.join(directory,"nearby.sha256"),"utf8")).trim();
      const data=await read(path.join(directory,"nearby.json"),sha);
      if(data)return {version:sha.slice(0,24),data};
    }catch {
      // Optional and independently installed. Never return a previous version
      // while the index is missing, invalid or between atomic replacements.
      return;
    }
  };
}
