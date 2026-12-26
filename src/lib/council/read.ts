import type { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { snapshot } from "../suburbs/database";
import type { Shape as Geometry,Suburb } from "../suburbs/types";
import { lenses,measures,ZONE,zones,type Zone } from "./lenses";
import { councilSlug,placePath } from "./links";
import { SMALLEST,type Council,type Detail,type Outline,type Place,type Shape } from "./model";

type Json=Record<string,number|string|null|undefined>;
type Evidence={census?:Json;amenities?:Json;elevation?:Json;hazards?:Json;neighbours?:string[];
  planning?:(Omit<Json,"zoneSharesPct"> & {zoneSharesPct?:Record<string,number>})|null};
type Member={sal:string;share:number};
type Register={councils:Map<string,Council>;byPath:Map<string,string>;members:Map<string,Member[]>;of:Map<string,{lga:string;share:number}[]>};

// Which suburbs each council holds, worked out once for an installed release.
const registers=new WeakMap<DatabaseSync,Register>();
function register(db:DatabaseSync):Register {
  const known=registers.get(db);
  if (known) return known;
  const result:Register={councils:new Map(),byPath:new Map(),members:new Map(),of:new Map()};
  for (const row of db.prepare("SELECT code,info FROM council ORDER BY code").iterate()) {
    const info=JSON.parse(String(row.info));
    // The rest are places like "No usual address".
    if (info.kind!=="council" && info.kind!=="unincorporated") continue;
    const code=String(row.code),state=String(info.stateCode);
    // One government looks after the whole ACT, so its name says more than the ABS label.
    const name=state==="ACT" && info.kind==="unincorporated" ? "Australian Capital Territory" : String(info.displayName);
    let slug=councilSlug(name);
    if (result.byPath.has(state+"/"+slug)) slug+="-"+code;
    result.byPath.set(state+"/"+slug,code);
    result.councils.set(code,{code,name,state,slug,areaKm2:typeof info.areaSqkm==="number" ? info.areaSqkm : null});
  }
  for (const row of db.prepare("SELECT sal,json_extract(evidence,'$.council') AS council FROM profile ORDER BY sal").iterate()) {
    const council=row.council ? JSON.parse(String(row.council)) : null;
    if (!council) continue;
    const sal=String(row.sal),parts:{lga:string;share:number}[]=council.overlaps?.length ? council.overlaps : [{lga:council.lga,share:council.share}];
    result.of.set(sal,parts);
    const own=result.councils.get(council.lga);
    if (own && council.website && /^https?:\/\//.test(council.website)) own.website=council.website;
    for (const {lga,share} of parts) {
      if (share<SMALLEST || !result.councils.has(lga)) continue;
      const list=result.members.get(lga);
      if (list) list.push({sal,share});
      else result.members.set(lga,[{sal,share}]);
    }
  }
  registers.set(db,result);
  return result;
}

const num=(value:unknown)=>typeof value==="number" && Number.isFinite(value) ? value : null;
const isZone=(value:unknown):value is Zone=>zones.some(([key])=>key===value);

export function figures(s:Suburb,e:Evidence):Place["figures"] {
  const c=e.census ?? {},a=e.amenities ?? {},shares=e.planning?.zoneSharesPct;
  // A zone that a mapped suburb doesn't have covers none of it. An unmapped suburb has no reading.
  const land=(...keys:Zone[])=>shares && Object.keys(shares).length ? Math.min(100,keys.reduce((sum,key)=>sum+(shares[key] ?? 0),0)) : null;
  const homes=num(c.dwelling_count);
  return {
    land_homes:land("res_low","res_medium_high"),land_rural:land("rural"),land_nature:land("conservation"),land_open:land("open_space"),land_public:land("infrastructure"),
    land_work:land("centre_mixed","industrial"),land_centre:land("centre_mixed"),land_industry:land("industrial"),
    age:num(s.medianAge),kids:num(c.pct_couple_with_children),alone:num(c.pct_lone_person_household),overseas:num(c.pct_born_overseas),english:num(c.pct_english_only),
    rented:num(c.pct_rented),mortgage:num(c.pct_owned_mortgage),owned:num(c.pct_owned_outright),flats:num(c.pct_flat_apartment),rent:num(s.medianRent),
    density:homes==null || !(s.areaKm2>0) ? null : homes/s.areaKm2,
    income:num(s.medianIncome),jobless:num(c.unemployment_rate),labour:num(c.labour_force_participation_rate),degree:num(c.pct_bachelor_or_higher),decile:num(c.seifa_irsad_decile_aus),
    supermarkets:num(a.supermarketsTotal),pubs:num(a.pubsBars),gps:num(a.gpCount),parks:num(a.parksCount),
    shop_km:num(a.nearestSupermarketKm),train_km:num(a.nearestTrainKm),school_km:num(a.nearestSecondaryKm),hospital_km:num(a.nearestHospitalKm),
    bushfire:num(s.bushfirePercent),flood:num(s.floodPercent),heritage:num(e.planning?.heritageSharePct),low:num(e.elevation?.landShareBelow5m),elevation:num(s.elevationM),
    price:num(s.price),growth:num(s.growth),
  };
}

function mixOf(e:Evidence):Place["mix"] {
  const rows=Object.entries(e.planning?.zoneSharesPct ?? {}).filter(([key,value])=>isZone(key) && num(value)!=null);
  return rows.length ? Object.fromEntries(rows) : null;
}

function placesOf(db:DatabaseSync,r:Register,code:string) {
  const read=db.prepare("SELECT summary,evidence FROM locality JOIN profile USING(sal) WHERE sal=?");
  const near=new Set<string>();
  const places=(r.members.get(code) ?? []).map(({sal,share}):Place=>{
    const row=read.get(sal),s:Suburb=JSON.parse(String(row?.summary)),e:Evidence=JSON.parse(String(row?.evidence));
    for (const other of e.neighbours ?? []) near.add(other);
    const zone=e.planning?.dominantZoneFamily;
    return {sal,name:s.name,path:placePath(s),share,people:s.population ?? null,homes:num(e.census?.dwelling_count),areaKm2:s.areaKm2,zone:isZone(zone) ? zone : null,mix:mixOf(e),
      also:(r.of.get(sal) ?? []).filter(o=>o.lga!==code && o.share>=SMALLEST).map(o=>({name:r.councils.get(o.lga)?.name ?? "another area",share:o.share})),figures:figures(s,e)};
  }).sort((a,b)=>a.name.localeCompare(b.name,"en-AU"));
  return {places,near};
}

const WIDE=1000;
/** Draws the suburbs flat, a thousand units across the council, with the ones next to it for company. */
function outline(db:DatabaseSync,places:Place[],near:Set<string>):Outline {
  const own=new Set(places.map(p=>p.sal)),read=db.prepare("SELECT name,preview FROM boundary JOIN locality USING(sal) WHERE sal=?");
  const rings=(sal:string)=>{
    const row=read.get(sal),shape:Geometry|undefined=row && JSON.parse(String(row.preview));
    return {name:String(row?.name ?? ""),rings:!shape ? [] : (shape.type==="Polygon" ? shape.coordinates : shape.coordinates.flat())};
  };
  const mine=new Map([...own].map(sal=>[sal,rings(sal).rings]));
  let west=Infinity,east=-Infinity,south=Infinity,north=-Infinity;
  for (const list of mine.values()) for (const ring of list) for (const [lon,lat] of ring) {
    west=Math.min(west,lon);east=Math.max(east,lon);south=Math.min(south,lat);north=Math.max(north,lat);
  }
  const narrow=Math.cos((south+north)/2*Math.PI/180),scale=WIDE/((east-west)*narrow),height=Math.round((north-south)*scale);
  const at=([lon,lat]:number[])=>[(lon-west)*narrow*scale,(north-lat)*scale];
  const draw=(list:number[][][])=>list.map(ring=>{
    let u=NaN,v=NaN;
    const steps:string[]=[];
    for (const point of ring) {
      const [x,y]=at(point).map(n=>Math.round(n*10)/10);
      if (x===u && y===v) continue;
      steps.push((steps.length ? "L" : "M")+x+" "+y);u=x;v=y;
    }
    return steps.length>2 ? steps.join("")+"Z" : "";
  }).join("");
  const shapes:Record<string,Shape>={};
  for (const [sal,list] of mine) {
    // The label sits in the widest part of the largest ring.
    let best=list[0] ?? [],most=0;
    const box:Shape["box"]=[Infinity,Infinity,-Infinity,-Infinity];
    for (const ring of list) {
      let area=0;
      const points=ring.map(at);
      points.forEach(([x,y],i)=>{
        const [a,b]=points[(i+1)%points.length];
        area+=x*b-a*y;
        box[0]=Math.min(box[0],x);box[1]=Math.min(box[1],y);box[2]=Math.max(box[2],x);box[3]=Math.max(box[3],y);
      });
      if (Math.abs(area)>most) {most=Math.abs(area);best=ring;}
    }
    const [x,y]=middle(best.map(at));
    shapes[sal]={d:draw(list),x:Math.round(x),y:Math.round(y),box:box.map(Math.round) as Shape["box"]};
  }
  return {width:WIDE,height,kmWide:(east-west)*narrow*111.32,shapes,
    around:[...near].filter(sal=>!own.has(sal)).sort().map(sal=>{const r=rings(sal);return {name:r.name,d:draw(r.rings)};}),
    lived:lived(places,shapes,WIDE,height)};
}
/** A point well inside a ring: the middle of its widest crossing, of nine tried. */
function middle(points:number[][]) {
  const ys=points.map(p=>p[1]),top=Math.min(...ys),deep=Math.max(...ys)-top;
  let best=[points[0]?.[0] ?? 0,points[0]?.[1] ?? 0],wide=-1;
  for (let i=1;i<10;i++) {
    const y=top+deep*i/10,cuts:number[]=[];
    points.forEach(([x,v],j)=>{
      const [a,b]=points[(j+1)%points.length];
      if ((v>y)!==(b>y)) cuts.push(x+(y-v)/(b-v)*(a-x));
    });
    cuts.sort((a,b)=>a-b);
    for (let j=0;j+1<cuts.length;j+=2) {
      const span=(cuts[j+1]-cuts[j])*(1-Math.abs(i-5)*.06);
      if (span>wide) {wide=span;best=[(cuts[j]+cuts[j+1])/2,y];}
    }
  }
  return best;
}
/** The part of the drawing that holds the most crowded suburbs, up to four in five of its people. */
function lived(places:Place[],shapes:Record<string,Shape>,width:number,height:number):Outline["lived"] {
  const rows=places.filter(p=>p.people).map(p=>({box:shapes[p.sal].box,people:(p.people ?? 0)*p.share,crowd:(p.people ?? 0)/p.areaKm2})).sort((a,b)=>b.crowd-a.crowd);
  const all=rows.reduce((sum,row)=>sum+row.people,0);
  let sum=0;
  const box:Outline["lived"]=[Infinity,Infinity,-Infinity,-Infinity];
  for (const row of rows) {
    if (sum>=all*.8) break;
    sum+=row.people;
    box[0]=Math.min(box[0],row.box[0]);box[1]=Math.min(box[1],row.box[1]);box[2]=Math.max(box[2],row.box[2]);box[3]=Math.max(box[3],row.box[3]);
  }
  return rows.length ? box : [0,0,width,height];
}

export type Listed=Council & {suburbs:number;sharedWith:string[]};
export function councils():Listed[] {
  const {db}=snapshot(),r=register(db);
  return [...r.councils.values()].flatMap(c=>{
    const list=r.members.get(c.code);
    return list ? [{...c,suburbs:list.length,sharedWith:list.filter(m=>(r.of.get(m.sal) ?? []).filter(o=>o.share>=SMALLEST && r.councils.has(o.lga)).length>1).map(m=>m.sal)}] : [];
  }).sort((a,b)=>a.name.localeCompare(b.name,"en-AU") || a.state.localeCompare(b.state));
}

/** Councils to put side by side, in the order asked for. One that isn't installed is left out. */
export type Glance=Council & {places:Place[];outline:Outline;landFits:boolean};
export function glance(paths:string[]):Glance[] {
  const {db}=snapshot(),r=register(db);
  return paths.flatMap(path=>{
    const [state,slug]=path.split("/"),code=r.byPath.get(state.toUpperCase()+"/"+slug),c=code ? r.councils.get(code) : undefined;
    if (!c || !r.members.has(c.code)) return [];
    const {places}=placesOf(db,r,c.code);
    return [{...c,places,outline:outline(db,places,new Set()),landFits:fits(c,places)}];
  });
}

export type Reach={lens:string;from:string;states:Record<string,[read:number,of:number]>};
const reaches=new WeakMap<DatabaseSync,Reach[]>();
/** How many of each state's people live in a suburb with the first reading of each lens. */
export function reach():Reach[] {
  const {db}=snapshot(),known=reaches.get(db);
  if (known) return known;
  const rows=lenses.map(lens=>({lens,first:lens.id==="overlays" ? ["bushfire","flood"] : [lens.measures[0].id]})).flatMap(({lens,first})=>
    first.map(id=>({id,reach:{lens:lens.id==="overlays" ? measures.get(id)?.label ?? "" : lens.name,from:lens.from,states:{}} as Reach})));
  for (const row of db.prepare("SELECT state,summary,evidence FROM locality JOIN profile USING(sal)").iterate()) {
    const s:Suburb=JSON.parse(String(row.summary)),e:Evidence=JSON.parse(String(row.evidence)),f=figures(s,e),state=String(row.state);
    for (const {id,reach} of rows) {
      const tally=reach.states[state]??=[0,0];
      tally[1]+=s.population ?? 0;
      if (id===ZONE ? isZone(e.planning?.dominantZoneFamily) : f[id]!=null) tally[0]+=s.population ?? 0;
    }
  }
  const list=rows.map(row=>row.reach);
  reaches.set(db,list);
  return list;
}

// Whole suburbs don't always add up to a council. Where they miss its official size, land is only described by suburb.
const fits=(c:Council,places:Place[])=>!!c.areaKm2 && Math.abs(places.reduce((sum,p)=>sum+p.areaKm2*p.share,0)/c.areaKm2-1)<=.1;

export function council(state:string,slug:string):Detail {
  const {db,release}=snapshot(),r=register(db);
  const code=r.byPath.get(state.toUpperCase()+"/"+slug),own=code ? r.councils.get(code) : undefined;
  if (!own || !r.members.has(own.code)) throw new EvidenceError(404,"This council isn’t in the installed geography.");
  const {places,near}=placesOf(db,r,own.code);
  const counts=new Map<string,number>();
  for (const sal of [...near,...places.map(p=>p.sal)]) for (const {lga,share} of r.of.get(sal) ?? []) if (lga!==own.code && share>=SMALLEST && r.councils.has(lga)) counts.set(lga,(counts.get(lga) ?? 0)+1);
  const beside=[...counts].sort((a,b)=>b[1]-a[1] || a[0].localeCompare(b[0])).slice(0,6).flatMap(([lga])=>{
    const c=r.councils.get(lga);
    return c && c.state===own.state ? [{...c,places:placesOf(db,r,lga).places}] : [];
  }).sort((a,b)=>a.name.localeCompare(b.name,"en-AU"));
  return {council:own,places,landFits:fits(own,places),outline:outline(db,places,near),beside,version:release.version,createdAt:release.createdAt};
}

/** The suburb's councils, for the way in from a suburb page. */
export function councilsFor(sal:string):(Council & {share:number})[] {
  const r=register(snapshot().db);
  return (r.of.get(sal) ?? []).flatMap(({lga,share})=>{const c=r.councils.get(lga);return c && share>=SMALLEST ? [{...c,share}] : [];});
}
