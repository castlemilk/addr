import { statSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { geoFile, getDb, getNearby, haversineDistance, type Address } from "./geo-engine";
import { STREET_ABBREVS, similarTerm } from "./address-terms";
import { districtFile } from "./mooroolbark";
import { propertyMapping } from "./property-register";
import { isDistrictAddress } from "./explorer/street";
import { outlineArea } from "./property-layers";
import { closestAddresses, sameAddressLabel, type Location, type Match, type PropertyPreview } from "./address-matches";
import type { Position } from "geojson";

type Entry = { address:Address; street:string; unit:string; number:string; place:string };
type Catalogue = { version:string; rows:Entry[]; extra:Address[]; localCount:number };
let cached: Catalogue | undefined;

const words = (s:string) => s.toLowerCase().replace(/[–—−]/g,"-").replace(/['’]/g,"")
  .replace(/[^a-z0-9-]+/g," ").trim();

function entry(address:Address): Entry {
  const { street,unit,number,suburb,state,postcode } = address;
  return { address, street:words(street ?? ""), unit:words(unit ?? "").replace(/^(unit|apt|suite) /,""),
    number:words(number ?? ""), place:words([suburb,state,postcode].join(" ")) };
}

function versionOf(file:string) {
  const info = statSync(file,{throwIfNoEntry:false});
  return info && [info.dev,info.ino,info.size,info.ctimeMs].join("/");
}

/** A read-only search view. Regenerate after an ingest or atomic release switch.
 * Keep source spelling and coordinates intact for the address API's identity checks. */
export function addressCatalogue(): Catalogue {
  const localVersion = versionOf(geoFile), districtVersion=versionOf(districtFile);
  const version = [localVersion,districtVersion].join("|");
  if (cached?.version===version) return cached;
  if (!localVersion && !districtVersion) throw Error("No address records");
  const local = localVersion ? getDb().prepare(
    "SELECT id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon FROM addresses ORDER BY id"
  ).all() as unknown as Address[] : [];
  const extra:Address[]=[];
  let degraded=false;
  if (districtVersion) {
    let db: DatabaseSync | undefined;
    try {
      db = new DatabaseSync(districtFile,{readOnly:true});
      const byId=new Map(local.map(a=>[a.id,a]));
      const linked=new Set<number>();
      for (const r of db.prepare("SELECT * FROM local_link WHERE pfi IS NOT NULL").all()) {
        const a=byId.get(Number(r.local_id));
        if (a && a.uuid===r.local_uuid && a.full_address===r.full_address && a.lat===r.lat && a.lon===r.lon) {
          linked.add(Number(r.pfi));
        }
      }
      const records=db.prepare(`SELECT r.address_id AS id,r.uuid,r.full_address,r.lat,r.lon,r.state,r.suburb,
        o.unit,o.number,o.street,'3138' AS postcode FROM record r JOIN official o ON o.pfi=r.address_id
        WHERE o.active AND o.numbered AND r.uuid='vicmap-addr-' || o.pfi ORDER BY o.pfi`).all() as unknown as Address[];
      for (const a of records) if (!linked.has(a.id)) extra.push(a);
    } catch (error) {
      if (!local.length) throw error;
      degraded=true;
    } finally { db?.close(); }
  }
  const result={version,rows:[...local,...extra].map(entry),extra,localCount:local.length};
  if (!degraded) cached=result;
  return result;
}

export function districtNearby(point:Location, radius:number, limit:number) {
  const hits:Address[]=[];
  const dy=radius/110500, dx=dy/Math.cos(point.lat*Math.PI/180);
  for (const row of addressCatalogue().extra) {
    if (Math.abs(row.lat-point.lat)>dy || Math.abs(row.lon-point.lon)>dx) continue;
    const distance=haversineDistance(point.lat,point.lon,row.lat,row.lon);
    if (distance<=radius) hits.push({...row,distance_meters:distance});
  }
  return hits.sort((a,b)=>a.distance_meters!-b.distance_meters!).slice(0,limit);
}

type Candidate = { address:Address; score:number; distance?:number; suggestion?:boolean };
const compare = new Intl.Collator("en-AU",{numeric:true,sensitivity:"base"});

function matches(query:string, origin?:Location) {
  const tokens=words(query).replace(/^unit unit /,"unit ").replace(/(\d) *- *(?=\d)/g,"$1-").split(" ").filter(Boolean);
  const unitLabel=["unit","suite","apt"].includes(tokens[0]);
  if (unitLabel) tokens.shift();
  const first=tokens[0];
  const numeric=/^\d+[a-z]?(?:-\d+[a-z]?)?$/;
  const unitPair = numeric.test(first) && numeric.test(tokens[1]) &&
    (query.includes("/") || !/^\d{4}$/.test(tokens[1]));
  const unit=unitLabel || unitPair ? tokens.shift() : undefined;
  const number=numeric.test(tokens[0]) && (unitPair || !/^\d{4}$/.test(tokens[0]) || tokens.length>1) ? tokens.shift() : undefined;
  if (!number && !tokens.length && !unit) return [];
  const terms=tokens.map((t,i)=>i===0 && t==="st" && tokens.length>1 ? t : STREET_ABBREVS[t]?.[0] ?? t);
  const search=terms.join(" ");
  const found:Candidate[]=[], alternatives:Candidate[]=[];
  for (const row of addressCatalogue().rows) {
    if (unit && row.unit!==unit && (number || !row.unit.startsWith(unit))) continue;
    const exactNumber=number===row.number;
    if (number && !exactNumber && !(tokens.length===0 && row.number.startsWith(number))) continue;
    let score=0, suggestion=false;
    if (number && exactNumber) score+=100;
    if (!row.unit || unit && row.unit===unit) score+=10;
    if (terms.length) {
      const target=row.street+" "+row.place;
      if (!terms.every(t=>target.startsWith(t) || target.includes(" "+t))) {
        if (found.length || !number || !exactNumber) continue;
        const tokens=target.split(" ");
        if (!terms.every(t=>tokens.some(word=>similarTerm(t,word)))) continue;
        suggestion=true;
      }
      if (target.startsWith(search)) score+=40;
      if (row.street===search || search.startsWith(row.street+" ")) score+=10;
    }
    const {address:a}=row;
    const distance=origin ? haversineDistance(origin.lat,origin.lon,a.lat,a.lon) : undefined;
    (suggestion ? alternatives : found).push({address:a,score,distance,suggestion});
  }
  return (found.length ? found : alternatives).sort((a,b)=>b.score-a.score || (a.distance ?? 0)-(b.distance ?? 0)
    || compare.compare(a.address.full_address,b.address.full_address) || a.address.id-b.address.id);
}

/** Small north-up plan made from verified register geometry. There is no
 * placeholder building for a missing outline, and no photo request as you type. */
function preview(address:Address):{plan:PropertyPreview; geometry:string}|undefined {
  const mapping=propertyMapping(address,isDistrictAddress(address.uuid) ? districtFile : undefined);
  if (!mapping || mapping.propertyIds.length!==1) return;
  const parcel=mapping.outlines.features.find(f=>f.properties?.role==="property");
  if (!parcel) return;
  const rings=(geometry:typeof parcel.geometry) => geometry.type==="Polygon" ? geometry.coordinates
    : geometry.type==="MultiPolygon" ? geometry.coordinates.flat() : [];
  const site=rings(parcel.geometry);
  const points=site.flat();
  if (!points.length || points.length>2000) return;
  const xs=points.map(p=>p[0]), ys=points.map(p=>p[1]);
  const west=Math.min(...xs), north=Math.max(...ys);
  const east=Math.cos(address.lat*Math.PI/180);
  const w=(Math.max(...xs)-west)*east,h=north-Math.min(...ys);
  const k=46/Math.max(w,h);
  if (!Number.isFinite(k)) return;
  const path=(parts:Position[][])=>parts.map(r=>"M"+r.map(([x,y])=>
    Math.round(26+((x-west)*east-w/2)*k)+","+Math.round(26+((north-y)-h/2)*k)).join(" ")+"Z").join("");
  const buildings=mapping.outlines.features
    .filter(f=>f.properties?.role==="building" && f.properties?.supported)
    .slice(0,12).flatMap(f=>rings(f.geometry));
  const strip=mapping.street?.find(edge=>edge.strip)?.strip;
  return { geometry: JSON.stringify(parcel.geometry), plan: {
    pinCheck:mapping.pinCheck,parcel:path(site),buildings:path(buildings),plotArea:outlineArea(parcel.geometry) ?? undefined,
    grade:mapping.elevation?.bearing!=null ? mapping.elevation.grade : undefined,
    trees:mapping.canopy?.coverage===1 ? mapping.canopy.centres : undefined,
    stripWidth:mapping.street?.length===1 ? strip?.width : undefined } };
}

const examples=["27 cambridge road","32 sheldon avenue","8 yates court","16a greenville street"];
function nearbyExamples(origin: Location): Candidate[] {
  const district=districtNearby(origin,500,60);
  const local=addressCatalogue().localCount ? getNearby(origin.lat,origin.lon,500,60).addresses : [];
  const points=new Set<string>();
  return closestAddresses(local,district,60).filter(a=>{
    const key=a.lat+"/"+a.lon;
    if (points.has(key) || (a.distance_meters ?? 0)<.2) return false;
    points.add(key);
    return true;
  }).slice(0,5).map(address=>({address,score:0,distance:address.distance_meters}));
}

export function addressSuggestions(query:string,origin?:Location): Match[] {
  const best=query.trim() ? matches(query,origin).slice(0,12)
    : origin ? nearbyExamples(origin) : examples.flatMap(name=>matches(name).filter(r=>r.address.suburb?.toUpperCase()==="MOOROOLBARK").slice(0,1));
  const plans = best.slice(0,6).map(({address}) => {
    try { return preview(address); } catch { return undefined; }
  });
  return best.map(({address:a,distance,suggestion},i) => {
    const plan=plans[i];
    const duplicates=best.flatMap(({address:b},j) => b.uuid!==a.uuid && sameAddressLabel(a,b) ? [j] : []);
    return { id:a.id,uuid:a.uuid,title:a.full_address,type:"address",subtitle:[a.suburb,a.state,a.postcode].filter(Boolean).join(" "),
      lat:a.lat,lon:a.lon,distance_meters:distance,preview:plan?.plan,suggestion:suggestion || undefined,
      ambiguous:duplicates.length>0 || undefined,
      sharedBoundary:plan && duplicates.some(j=>plans[j]?.geometry===plan.geometry) || undefined };
  });
}
