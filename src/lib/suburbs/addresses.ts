import type { DatabaseSync, SQLOutputValue } from "node:sqlite";
import { STREET_ABBREVS } from "../address-terms";
import { EvidenceError } from "../explorer/evidence-error";
import { haversineDistance } from "../geo-engine";
import { explorerLink } from "../explorer/street";
import { Selection,bad,page,snapshot,suburbByCode,words } from "./database";
import type { Address,ParcelLayer,PinLayer,Properties,PropertySearch,Suburb } from "./types";

type Row=Record<string,SQLOutputValue>;
const columns="a.*, (SELECT count(*) FROM address b WHERE b.sal=a.sal AND b.lon=a.lon AND b.lat=a.lat) AS at_pin";
const keyPattern=/^[A-Za-z0-9-]{1,64}$/;
const number=(v:SQLOutputValue)=>v==null ? null : Number(v);
const label=(row:Row)=>[row.unit && "Unit "+row.unit,row.number,row.street].filter(Boolean).join(" ");

function address(row:Row,selected?:string):Address {
  // The district alias has its own numeric id. Do not pair its UUID with the
  // local register's address number when returning a deep link.
  const alias=selected!=null && selected===row.peer;
  const uuid=alias ? selected : String(row.uuid);
  const id=alias ? Number(uuid.slice("vicmap-addr-".length)) : Number(row.id);
  return {uuid,id,name:label(row),number:String(row.number??""),street:String(row.street),unit:String(row.unit??""),
    postcode:String(row.postcode),lat:Number(row.lat),lon:Number(row.lon),status:String(row.status),
    peerUuid:alias ? String(row.uuid) : row.peer as string|null,parcel:row.parcel as string|null,areaM2:number(row.area),
    builtPercent:number(row.built),gradePercent:number(row.grade),canopyPercent:number(row.canopy),frontageM:number(row.frontage),
    roofM2:number(row.roof),atPin:Number(row.at_pin),outsideBoundary:!!row.outside,explore:explorerLink({id,uuid})};
}

function exact(db:DatabaseSync,sal:string,key:string) {
  if (!keyPattern.test(key)) bad("Use the exact installed UUID.");
  const row=db.prepare("SELECT "+columns+" FROM address a WHERE sal=? AND (uuid=? OR peer=?)").get(sal,key,key);
  if (!row) throw new EvidenceError(404,"This address is not in the selected locality.");
  return address(row,key);
}

export function normalStreet(q:string) {
  // Addresses are stored in full, so a short ending becomes the word it stands for.
  return words(q).replace(/^(unit|apt|suite) /,"").replace(/\b[a-z]+$/,end=>STREET_ABBREVS[end]?.[0] ?? end);
}

function criteria(db:DatabaseSync,q:PropertySearch) {
  const f=new Selection();
  f.add("sal=?",q.sal);
  if (q.street?.trim()) {
    if (q.street.length>100) bad("Street name too long.");
    f.add("street=?",q.street.trim().toUpperCase().replace(/\s+/g," "));
  }
  if (q.pin) {
    const pin=exact(db,q.sal,q.pin);
    f.add("lon=? AND lat=?",pin.lon,pin.lat);
  }
  if (q.parcel) {
    if (!/^[0-9a-f]{64}$/.test(q.parcel)) bad("Choose a registered parcel.");
    f.add("parcel=?",q.parcel);
  }
  if (q.mapped) f.add("parcel IS NOT NULL");
  f.bounds(q.bbox,"pin_index");
  if (q.q?.trim()) {
    const query=normalStreet(q.q);
    if (q.q.length>128 || !query) bad("Enter a street, unit or address number.");
    if (keyPattern.test(q.q) && (q.q.startsWith("vicmap-addr-") || q.q.length===36)) f.add("(uuid=? OR peer=?)",q.q,q.q);
    else f.add("instr(' ' || query,?)>0"," "+query);
  }
  return f;
}

function nearby(db:DatabaseSync,subject:Address) {
  const {lat,lon}=subject;
  const radiusM=500;
  const dLat=radiusM/110000,dLon=dLat/Math.cos(lat*Math.PI/180);
  const rows=db.prepare("SELECT parcel,lat,lon,area,built,grade,canopy,frontage FROM address "+
    "WHERE rowid IN (SELECT id FROM pin_index WHERE east>=? AND west<=? AND north>=? AND south<=?) "+
    "AND parcel IS NOT NULL AND parcel<>? ORDER BY parcel,uuid")
    .iterate(lon-dLon,lon+dLon,lat-dLat,lat+dLat,subject.parcel??"");
  const sites=new Map<string,Row>();
  for (const r of rows) {
    if (!sites.has(String(r.parcel)) && haversineDistance(lat,lon,Number(r.lat),Number(r.lon))<=radiusM) {
      sites.set(String(r.parcel),r);
    }
  }
  const metrics=Object.fromEntries(["area","built","grade","canopy","frontage"].map(k=>{
    const values=Array.from(sites.values()).flatMap(r=>r[k]==null ? [] : [Number(r[k])]).sort((a,b)=>a-b);
    const n=values.length;
    const median=n ? (values[Math.floor((n-1)/2)]+values[Math.floor(n/2)])/2 : null;
    return [k,{count:n,median}];
  }));
  return {radiusM,sites:sites.size,metrics};
}

export function listProperties(q:PropertySearch):Properties {
  const {db,release}=snapshot(q.version);
  const suburb=suburbByCode(db,q.sal);
  const {where,params}=criteria(db,q);
  const count=db.prepare("SELECT count(*) AS n FROM address"+where).get(...params)!;
  let p=page(q,Number(count.n),30);
  const terms=q.q ? normalStreet(q.q) : "";
  const rank=terms ? "CASE WHEN query=? OR lower(number)=? THEN 0 WHEN query LIKE ? THEN 1 ELSE 2 END," : "";
  const order=rank+"street,street_sort,uuid";
  const sort=terms?[terms,terms,terms+"%"]:[];
  if (q.locate) {
    if (!q.selected) bad("Choose the address to locate.");
    // In a window function the rank placeholders precede the filter.
    const match=db.prepare("SELECT position FROM (SELECT uuid,peer,row_number() OVER (ORDER BY "+order+
      ")-1 AS position FROM address"+where+") WHERE uuid=? OR peer=?").get(...sort,...params,q.selected,q.selected);
    if (!match) throw new EvidenceError(404,"This address is outside the selected suburb or filters.");
    p=page({limit:p.limit,offset:Math.floor(Number(match.position)/p.limit)*p.limit},p.total,30);
  }
  const rows=db.prepare("SELECT "+columns+" FROM address a"+where+" ORDER BY "+order+" LIMIT ? OFFSET ?")
    .all(...params,...sort,p.limit,p.offset);
  const streets=db.prepare("SELECT street,count(*) AS n FROM address WHERE sal=? GROUP BY street ORDER BY street")
    .all(q.sal).map(row=>({name:String(row.street),addresses:Number(row.n)}));
  const selected=q.selected ? exact(db,q.sal,q.selected) : null;
  const selectedLot=selected?.parcel ?
    JSON.parse(String(db.prepare("SELECT geometry FROM parcel WHERE key=?").get(selected.parcel)?.geometry)) : null;
  return {release,suburb,page:p,results:rows.map(r=>address(r)),streets,selected,selectedLot,
    nearby:selected ? nearby(db,selected) : null,
    note:"Installed addresses only. Verified register pairs appear once. A pin may represent several buildings or units."};
}

// Compact pin groups are independent of the list page. One locality at a time,
// with an explicit ceiling for future installations in larger districts.
export function pins(q:PropertySearch):PinLayer {
  const {db}=snapshot(q.version);
  suburbByCode(db,q.sal);
  const {where,params}=criteria(db,q);
  const rows=db.prepare("SELECT min(uuid) AS uuid,lon,lat,count(*) AS n,number,street,unit FROM address"+where+
    " GROUP BY lon,lat ORDER BY n DESC,uuid LIMIT 12001").all(...params);
  const limited=rows.length>12000;
  return {limited,total:limited ? Number(db.prepare("SELECT count(*) AS n FROM address"+where).get(...params)?.n) :
    rows.reduce((sum,r)=>sum+Number(r.n),0),
    pins:rows.slice(0,12000).map(r=>[String(r.uuid),Number(r.lon),Number(r.lat),Number(r.n),label(r)])};
}

// Discover visible parcels by indexed pins. Count all matching addresses on
// each of them, including units whose pins are outside the current viewport.
// Refuse a partial set of outlines. It could hide an overlapping candidate.
export function parcels(q:PropertySearch,viewport:string):ParcelLayer {
  const {db}=snapshot(q.version);
  suburbByCode(db,q.sal);
  const filter=criteria(db,q);
  filter.add("parcel IS NOT NULL");
  const where=filter.where,params=[...filter.params];
  filter.bounds(viewport,"pin_index");
  const rows=db.prepare("WITH visible AS (SELECT DISTINCT parcel FROM address"+filter.where+" LIMIT 501) "+
    "SELECT parcel,min(uuid) AS uuid,count(*) AS n,number,street,unit FROM address"+where+
    " AND parcel IN (SELECT parcel FROM visible) GROUP BY parcel").all(...filter.params,...params);
  if (rows.length>500) return {limited:true,outlines:[]};
  const read=db.prepare("SELECT geometry FROM parcel WHERE key=?");
  return {limited:false,outlines:rows.map(row=>({
    key:String(row.parcel),uuid:String(row.uuid),label:label(row),count:Number(row.n),
    geometry:JSON.parse(String(read.get(row.parcel)?.geometry)),
  }))};
}

export type StreetMatch={suburb:Suburb;street:string;count:number};
export function findStreets(text:string,limit:number):StreetMatch[] {
  const query=normalStreet(text);
  if (query.length<3 || /^\d/.test(query)) return [];
  const {db}=snapshot();
  const prefix=query.split(" ")[0].toUpperCase();
  // Search the bounded street dictionary, without scanning individual units.
  const rows=db.prepare("SELECT a.sal,a.street,count(*) AS n,l.summary FROM locality l JOIN address a ON a.sal=l.sal "+
    "WHERE l.properties>0 AND a.street>=? AND a.street<? GROUP BY a.sal,a.street ORDER BY n DESC,a.street,a.sal")
    .all(prefix,prefix+"\uffff");
  return rows.flatMap(row=>{
    const suburb:Suburb=JSON.parse(String(row.summary));
    const street=String(row.street);
    const name=normalStreet(street);
    const parts=query.split(" ");
    const length=name.split(" ").length;
    if (!name.startsWith(query)) {
      if (normalStreet(parts.slice(0,length).join(" "))!==name) return [];
      const remainder=parts.slice(length);
      const place=words(suburb.name+" "+suburb.state).split(" ").concat(suburb.postcodes);
      if (!remainder.every(token=>place.some(word=>word.startsWith(token)))) return [];
    }
    return [{suburb,street,count:Number(row.n)}];
  }).slice(0,limit);
}
