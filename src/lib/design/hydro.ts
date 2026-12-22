import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import type { LineString, Point, Polygon } from "geojson";
import { EvidenceError } from "../explorer/evidence-error";
import type { Shape } from "../explorer/types";
import { sitePin, type DrainageIndex, type Release, type SiteGeometry, type SiteQuery,
  type SiteRecordJson, type SiteResults } from "../sites/types";
import { boundsOf, worldGeometry, type Bounds, type Frame } from "./geometry";
import { verifiedLayer } from "./local-layer";
import type { ServiceSource, WaterAsset, WaterContext } from "./types";
import { searchBounds } from "./utilities";
import { measureWater, radiusM, waterFrame, waterMetric } from "./water";
import { validHydroRecord } from "./hydro-record";
import catalogue from "./vicmap-hydro.json";

const {files,groups}=catalogue;

const root=path.join("data","observations","mooroolbark","hydro","hydro");
const provider="Vicmap Hydro";
const credit="Vicmap Hydro © State of Victoria, Department of Transport and Planning. Selected and clipped by addr.";
const reuse="CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/";
const note="Distances use the nearest points on the whole site and feature, measured locally on GRS80. Zero includes edge contact. Overlap areas use the site register scale. These records cannot establish a connection, water depth, capacity, condition or flood risk.";
// Group by original feature code, never by name or proximity. The importer,
// water maps and search share the same codes, source layers and labels.
const taxonomy=Object.fromEntries(Object.entries(groups).map(([key,{label,source,codes}])=>[key,[label,source,codes]]));

type Row={sourceId:string;name:string;geometry:Point|LineString|Polygon;vicmap:NonNullable<WaterAsset["vicmap"]>};
type Source={pages:{count:number;sha256:string;fetched:string}[];features:Row[];outside:number};
type Raw={schema:number;bounds:number[];sources:Record<keyof typeof files,Source>};
type Match=SiteResults["hydroMatches"][string];
type Entry={id:number;record:SiteRecordJson;lot:SiteGeometry};
type Feature=Row & {layer:string;kind:string;bounds:Bounds};

const load=verifiedLayer(bytes=>{
  const {schema,bounds,sources}=JSON.parse(bytes.toString("utf8")) as Raw;
  if (schema!==1 || bounds.length!==4 || !bounds.every(Number.isFinite)) throw Error("Invalid Vicmap Hydro extent");
  const records:Feature[]=[];
  const ids=new Set<number>();
  const keys=new Set<string>();
  const catalogue:ServiceSource[]=[];
  for (const [key,{slug,type}] of Object.entries(files)) {
    const file=sources[key as keyof typeof files];
    const {pages,features,outside}=file;
    if (!pages.length || !Number.isInteger(outside) || outside<0 ||
        pages.some(p=>!/^[0-9a-f]{64}$/.test(p.sha256) || !Number.isInteger(p.count) || p.count<1 || !Number.isFinite(Date.parse(p.fetched))) ||
        pages.reduce((n,p)=>n+p.count,0)!==features.length+outside) throw Error("Incomplete Vicmap Hydro source");
    const codes=new Map<string,[string,string]>();
    for (const [layer,{label,source,codes:kinds}] of Object.entries(groups)) {
      if (source!==key) continue;
      for (const [code,kind] of Object.entries(kinds)) codes.set(code,[layer,kind]);
      catalogue.push({layer,label,provider,group:"hydro",available:true,community:false,
        retrieved:pages[0].fetched.slice(0,10),sourceDate:"",credit,reuse,radiusM,limitations:note,
        sourceCrs:"EPSG:4326",url:"https://discover.data.vic.gov.au/dataset/vicmap-hydro-"+slug,
        sha256:pages.length===1 ? pages[0].sha256 : createHash("sha256").update(pages.map(p=>p.sha256).join("")).digest("hex")});
    }
    for (const row of features) {
      const {geometry:g,sourceId,vicmap:{ufi,code}}=row;
      const group=codes.get(code);
      if (!group || !validHydroRecord(group[0],sourceId,row.vicmap) || ids.has(ufi) || keys.has(sourceId) ||
          typeof row.name!=="string" || g.type!==type) {
        throw Error("Unexpected Vicmap Hydro record");
      }
      const shape=g.type==="Point" ? [[g.coordinates]] : g.type==="LineString" ? [g.coordinates] : g.coordinates;
      if (!shape.length || shape.some(r=>r.length<(type==="Point"?1:type==="LineString"?2:4) ||
          r.some(p=>p.length!==2 || !p.every(Number.isFinite) || !(p[0]>0 && p[0]<180 && p[1]<0 && p[1]>-90)))) {
        throw Error("Invalid Vicmap Hydro shape");
      }
      ids.add(ufi);
      keys.add(sourceId);
      records.push({...row,layer:group[0],kind:group[1],bounds:boundsOf([shape as Shape])});
    }
  }
  const order=Object.keys(groups);
  catalogue.sort((a,b)=>order.indexOf(a.layer)-order.indexOf(b.layer));
  return {bounds,records,catalogue};
});

export async function readHydro(release:Release,required:boolean,expected?:string) {
  const raw=await readFile(root+".sha256","utf8").then(s=>s.trim(),()=>"");
  const db=/^[0-9a-f]{64}$/.test(raw) ? await load(root+".json",raw).catch(()=>undefined) : undefined;
  if (!db || db.bounds.some((v,i)=>v!==release.bounds[i])) {
    if (required) throw new EvidenceError(422,"Vicmap Hydro is unavailable for this map. Check the local snapshot.");
    return;
  }
  const version=createHash("sha256").update(JSON.stringify([release.version,raw,taxonomy,radiusM,waterMetric])).digest("hex").slice(0,24);
  if (expected && expected!==version) throw new EvidenceError(422,"Vicmap Hydro changed. Reload the map and restart this selection.");
  const sources=db.catalogue.map(({layer,label,available,sourceDate,url,sha256})=>({layer,label,available,sourceDate,url,sha256}));
  const info:DrainageIndex={version,provider,credit,reuse,radiusM,note,sources,catchments:[],
    retrieved:db.catalogue.map(s=>s.retrieved).sort().at(-1)!};
  return {...db,info,release};
}
type Hydro=NonNullable<Awaited<ReturnType<typeof readHydro>>>;

async function nearby(site:Frame["site"],db:Hydro,detail:boolean) {
  const frame=waterFrame(site,db.release);
  const box=searchBounds(frame,radiusM);
  const [w,s,e,n]=db.bounds;
  if (box.west<w || box.east>e || box.south<s || box.north>n) {
    throw new EvidenceError(422,"The public water map does not cover this entire search window.");
  }
  const rows=db.records.filter(({bounds:b})=>b.west<=box.east && b.east>=box.west && b.south<=box.north && b.north>=box.south);
  const {assets,paths,combined,measurement}=await measureWater(frame,[],rows,detail,true);
  const lotM2=frame.areaM2(frame.lots);
  const share=(part:Shape[],features=Number(part.length>0))=>{
    const areaM2=frame.areaM2(part);
    return {areaM2,percent:Math.min(100,100*areaM2/lotM2),features};
  };
  const nearby=assets.flatMap((item,i):WaterAsset[]=>{
    if (!item) return [];
    const {layer,sourceId,name,kind,geometry,vicmap}=rows[i];
    const clipped=paths(geometry,item.outline);
    if (detail && !clipped.length) throw Error("Vicmap Hydro feature has no display geometry");
    const sitePart=item.overlap && share(item.overlap);
    return [{layer,sourceId,name:name||kind,kind,vicmap,sitePart,...measurement(item),paths:clipped}];
  }).sort((a,b)=>a.distanceM-b.distanceM || a.sourceId.localeCompare(b.sourceId));
  return {nearby,hydroArea:share(combined,nearby.filter(r=>r.sitePart?.features).length),
    hydroOutline:detail ? worldGeometry(frame,combined) : undefined};
}

export async function hydroMap(site:Frame["site"],uuid:string,db:Hydro):Promise<WaterContext> {
  const pin=sitePin(site,uuid);
  if (!pin) throw new EvidenceError(422,"No exact registered address for this water map.");
  return {available:true,partial:false,addressId:pin.id,radiusM,catchments:[],...await nearby(site,db,true),
    sources:db.catalogue,note};
}

type Summary=Awaited<ReturnType<typeof nearby>>;
let cached:{version:string;sites:Map<number,Summary>}|undefined;

export async function searchHydro(release:Release,entries:Entry[],q:SiteQuery,signal:AbortSignal) {
  if (!q.hydroLayer && q.overview!=="map") return;
  const db=await readHydro(release,!!q.hydroLayer,q.hydroVersion);
  if (!db || !q.hydroLayer) return db && {info:db.info};
  if (!Object.hasOwn(groups,q.hydroLayer)) throw new EvidenceError(400,"Choose a Vicmap Hydro layer.");
  if (cached?.version!==db.info.version) {
    const sites=new Map<number,Summary>();
    for (const {id,record,lot} of entries) {
      signal.throwIfAborted();
      sites.set(id,await nearby({...record,lot,layers:[]},db,false));
    }
    cached={version:db.info.version,sites};
  }
  const rows=new Map<number,Match>();
  const limit=q.maxHydroDistanceM??radiusM;
  for (const [id,site] of cached.sites) {
    const matches=site.nearby.filter(a=>a.layer===q.hydroLayer && a.distanceM<=limit);
    if (!matches.length) continue;
    const {layer,sourceId,distanceM,vicmap}=matches[0];
    rows.set(id,{count:matches.length,layer,sourceId,distanceM,vicmap,
      hydroArea:layer==="waterbodies" ? site.hydroArea : undefined});
  }
  return {info:db.info,rows};
}
