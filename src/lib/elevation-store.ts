import { createHash } from "node:crypto";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { inflateSync } from "node:zlib";
import { ELEVATION_ZOOM, NO_GROUND, groundPixel, type Centre, type SiteElevation } from "./elevation";

const filename = path.join(process.cwd(),"data/property-register/elevation.sqlite");

/** The terrain release is optional and independent of the register. Read one
 * complete generation per operation, including when the file is being replaced. */
function read<T>(run:(db:DatabaseSync, version:string)=>T, expected?:string):T | undefined {
  let db:DatabaseSync | undefined;
  try {
    db=new DatabaseSync(filename,{readOnly:true});
    if (db.prepare("PRAGMA user_version").get()?.user_version!==1) return;
    const version=JSON.parse(String(db.prepare("SELECT value FROM metadata WHERE key='version'").get()?.value));
    if (typeof version!=="string" || !/^[a-f0-9]{16}$/.test(version) || (expected && expected!==version)) return;
    return run(db,version);
  } catch {
    // Do not lose the independent property, buildings and survey on a bad or absent terrain release.
  } finally { db?.close(); }
}

export function elevationForGeometry(geometry:string) {
  return read((db,version) => {
    const key=createHash("sha256").update(geometry).digest("hex");
    const row=db.prepare("SELECT details FROM lot WHERE key=?").get(key);
    if (!row) return;
    const e=JSON.parse(String(row.details)) as SiteElevation;
    if (![e.low,e.mean,e.high,e.grade].every(Number.isFinite) || e.grade<0 || e.low>e.mean || e.mean>e.high ||
        !(e.bearing===null || (e.bearing>=0 && e.bearing<360)) || !Array.isArray(e.contours) ||
        !e.profiles.every(p=>p.length>0 && p.ends.length===2 && p.samples.length>1 && p.samples.every(Number.isFinite))) return;
    return {...e,version};
  });
}

export function groundMetric(metric:string) {
  return metric==="grade" || metric==="elevation" || metric==="relief";
}

/** Both Explorer databases already fingerprint the exact GeoJSON. Surface IDs
 * are local to their register and cannot be shared between the two releases. */
export function elevationValues(index:DatabaseSync, metric:string, region:string) {
  if (!groundMetric(metric)) return;
  return read(db=>{
    const values=new Map<number,number>();
    const select=db.prepare("SELECT "+metric+" AS value FROM lot WHERE key=?");
    const sites=index.prepare(`SELECT surface,key FROM site WHERE surface IN
      (SELECT surface FROM address WHERE (?='ALL' OR suburb=?) AND surface IS NOT NULL)`);
    for (const s of sites.iterate(region,region)) {
      const result=select.get(s.key);
      if (typeof result?.value==="number" && Number.isFinite(result.value)) values.set(Number(s.surface),result.value);
    }
    return values;
  });
}

export function elevationTile(z:number,x:number,y:number,version:string) {
  return read(db=>db.prepare("SELECT png FROM tile WHERE z=? AND x=? AND y=?")
    .get(z,x,y)?.png as Uint8Array | undefined,version);
}

export function elevationGrid(origin:Centre, width:number, version:string) {
  const {x,y,step}=groundPixel(origin);
  const radius=Math.ceil(width/(2*step))+2;
  const size=2*radius+1;
  if (!(size>=5 && size<=640)) return;
  const west=Math.floor(x)-radius,north=Math.floor(y)-radius;
  return read(db=>{
    const query=db.prepare("SELECT raw FROM tile WHERE z=? AND x=? AND y=?");
    const bytes=Buffer.alloc(12+size*size*2);
    bytes.writeInt32LE(west,0);
    bytes.writeInt32LE(north,4);
    bytes.writeInt32LE(size,8);
    const values=new Int16Array(bytes.buffer,bytes.byteOffset+12,size*size);
    values.fill(NO_GROUND);
    for (let tx=Math.floor(west/256);tx*256<west+size;tx++) {
      for (let ty=Math.floor(north/256);ty*256<north+size;ty++) {
        const data=query.get(ELEVATION_ZOOM,tx,ty)?.raw;
        if (!(data instanceof Uint8Array)) continue;
        const raw=inflateSync(data,{maxOutputLength:256*256*2});
        if (raw.length!==256*256*2) return;
        const left=Math.max(west,tx*256);
        const length=Math.min(west+size,(tx+1)*256)-left;
        for (let row=Math.max(north,ty*256);row<Math.min(north+size,(ty+1)*256);row++) {
          const start=2*((row-ty*256)*256+left-tx*256);
          raw.copy(bytes,12+2*((row-north)*size+left-west),start,start+2*length);
        }
      }
    }
    return values[radius*size+radius]===NO_GROUND ? undefined : bytes;
  },version);
}
