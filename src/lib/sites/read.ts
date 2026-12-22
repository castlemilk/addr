import { createHash } from "node:crypto";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { searchUtilityLines } from "../design/utility-search";
import { searchDrainage } from "../design/water-search";
import { searchHydro } from "../design/hydro";
import { searchSewer } from "../design/sewer-search";
import { districtPhotos } from "../history/district";
import { districtFile } from "../mooroolbark";
import { readHeat } from "./heat-reader";
import { districtSal,meetsScreening,screenSites,screeningNote } from "./screening";
import { planningIndex } from "./controls";
import { EvidenceError } from "../explorer/evidence-error";
import { fingerprint } from "../explorer/index-read";
import type { PropertyContext } from "../explorer/property";
import { RegionError, spatialMeasure, type Measure } from "./region";
import { byHeat, category, developmentFilters, matchingAddress, meetsHeat, positive, sitePin, streetLabel, stripComparisons, studyBuilding, type Assessment, type Outline, type Release, type SiteGeometry,
  type SiteQuery, type SiteRecordJson, type SiteResults, type Totals } from "./types";

type Entry = { id:number; record:SiteRecordJson; lot:SiteGeometry; layers:string; unions:string };
type AreaKey = "lotM2"|"studyM2"|"planningM2"|"eitherM2"|"footprintM2"|"stripM2"|"pavingM2";
type Adjustment = { metric:AreaKey; ids:number[]; delta:number; geometry:SiteGeometry };
type Within=NonNullable<Totals["within"]>;
const metrics:AreaKey[]=["lotM2","planningM2","studyM2","eitherM2","footprintM2","stripM2","pavingM2"];
type Index = {
  release:Release; entries:Entry[]; keys:Map<string,Entry>;
  adjustments:Adjustment[]; streets:SiteResults["streets"]; streetNames:string[];
};
export function siteScaleNote({metresLon,metresLat}:Release) {
  const metres = (value:number)=>value.toLocaleString("en-AU",{maximumFractionDigits:2});
  return `Site areas and setbacks use a fixed scale of ${metres(metresLon)} m per degree of longitude and ${metres(metresLat)} m per degree of latitude. Measuring the same outline on the WGS84 ellipsoid can give a different area.`;
}

function note(release:Release) {
  return "Whole sites selected by positive area. Totals count each location once per layer. Missing evidence is unknown. Mapped controls and study extents cannot establish flood safety, depth or floor levels. "+siteScaleNote(release);
}

function flags(site:SiteRecordJson) {
  const checks:string[]=[];
  if (site.canopyPercent===0 && (site.surveyTrees??0)>=5) checks.push("trees");
  if (site.status==="boundary_review" && (site.candidateStudyM2??0)>=100) checks.push("boundary");
  if ([site.planningM2,site.studyM2].some(v=>positive(v) && v<1)) checks.push("tiny");
  if (site.addresses.length>1) checks.push("shared");
  return checks;
}

// The analysis release pins the district database by digest. Matching its
// official address PFIs handles units, corner sites and hyphenated names
// without parsing labels or guessing a street from the nearest road axis.
function streetRegister() {
  const db=new DatabaseSync(districtFile,{readOnly:true});
  try {
    const names=new Map<number,string>();
    for (const row of db.prepare("SELECT pfi, street FROM official WHERE street IS NOT NULL").iterate()) {
      names.set(Number(row.pfi),streetLabel(String(row.street)));
    }
    return names;
  } finally { db.close(); }
}

function load(db:DatabaseSync,release:Release,streets:Index["streets"]):Index {
  const register=streetRegister(),names=new Set<string>();
  const entries:Entry[]=[], keys=new Map<string,Entry>(), ids=new Map<number,Entry>();
  for (const row of db.prepare("SELECT id, info, lot, layers, unions FROM site ORDER BY id").iterate()) {
    const id=Number(row.id);
    const record:SiteRecordJson=JSON.parse(String(row.info));
    if (!["missing","slopeOnly","lotOnly","buffered"].includes(record.groundCoverage) ||
        id!==record.addresses[0]?.id || !record.lotM2 || !record.key ||
        (!release.study && (record.studyM2!=null || record.studies?.length))) throw Error("Invalid site index");
    for (const address of record.addresses) {
      address.streetName=register.get(address.id)??"";
      if (address.streetName) names.add(address.streetName);
    }
    record.overlappingIds=[];
    record.checks=flags(record);
    const entry={id,record,lot:JSON.parse(String(row.lot)),layers:String(row.layers),unions:String(row.unions)};
    entries.push(entry);
    keys.set(record.key,entry);
    ids.set(id,entry);
  }
  const widths=stripComparisons(entries.map(({record})=>record.stripWidthM));
  for (const {record} of entries) {
    if (record.stripWidthM!=null) record.stripComparison=widths.get(record.stripWidthM);
  }
  const adjustments:Adjustment[]=[];
  for (const row of db.prepare("SELECT metric, ids, delta, geometry FROM adjustment").iterate()) {
    const metric=String(row.metric) as AreaKey;
    const related:number[]=JSON.parse(String(row.ids));
    adjustments.push({metric,ids:related,delta:Number(row.delta),geometry:JSON.parse(String(row.geometry))});
    if (metric==="lotM2" && related.length===2) {
      for (const [i,id] of related.entries()) {
        const site=ids.get(id)?.record;
        if (!site) throw Error("Unlinked area correction");
        if (!site.overlappingIds.length) site.checks.push("nested");
        site.overlappingIds.push(related[1-i]);
      }
    }
  }
  screenSites(entries,release);
  return {entries,keys,release,adjustments,streets,streetNames:[...names].sort()};
}

// The worker serialises reads. Cache parsed data, never an open SQLite handle.
// Every operation verifies the current register digests before using a snapshot.
let cached:Index|undefined;
async function current(snapshot?:string) {
  const local=process.env.ADDR_LOCAL_FLOOD_STUDY==="1";
  const db=new DatabaseSync(path.join(process.cwd(),"data/property-register",local?"analysis-local.sqlite":"analysis.sqlite"),
    {readOnly:true});
  try {
    if (db.prepare("PRAGMA user_version").get()?.user_version!==3) throw Error("Unsupported site index");
    const meta=db.prepare("SELECT value FROM metadata WHERE key=?");
    const read=(key:string)=>JSON.parse(String(meta.get(key)?.value));
    const release:Release=read("release");
    const files:Record<string,string>=read("files");
    if (!release.version || Boolean(release.study)!==local || !files[path.relative(process.cwd(),districtFile)]) throw Error("Invalid site release");
    if (snapshot!=null && snapshot!==release.version) throw new EvidenceError(422,"The district snapshot changed. Restart the query.");
    await Promise.all(Object.entries(files).map(async ([file,expected])=>{
      if (await fingerprint(path.resolve(file))!==expected) throw Error("Stale site index");
    }));
    if (cached?.release.version!==release.version) cached=load(db,release,read("roads"));
    return {...cached,files};
  } finally { db.close(); }
}

function details({record,lot,layers}:Entry,geometry?:string):SiteRecordJson {
  return {...record,lot:geometry ? lot : undefined,
    layers:geometry==="all" ? JSON.parse(layers) : [],trails:geometry==="all" ? record.trails??[] : []};
}

export async function siteAssessment({surfaceKey,data}:PropertyContext,snapshot?:string,heatVersion?:string):Promise<Assessment> {
  if (!surfaceKey) throw new EvidenceError(422,"A single mapped lot is required for a district match.");
  const {release,keys,files}=await current(snapshot);
  const entry=keys.get(surfaceKey);
  if (!entry) throw new EvidenceError(422,"This outline has no exact match in the installed district.");
  const site=details(entry,"all");
  const pin=sitePin(site,data.address.uuid);
  if (!pin && heatVersion) throw new EvidenceError(422,"No exact registered address for this heat query.");
  const heat=pin && await readHeat(files,!!heatVersion,heatVersion);
  if (heat) site.heat=heat.at(site,pin.id);
  return {release,uuid:data.address.uuid,site,note:note(release)+" "+screeningNote,heatIndex:heat?.info};
}

function matches(s:SiteRecordJson,q:SiteQuery) {
  if (!meetsScreening(s,q)) return false;
  if (q.ground==="lot" ? s.groundSamples==null : q.ground && q.ground!==s.groundCoverage) return false;
  if (q.minGrade!=null && (s.gradePercent==null || s.gradePercent<q.minGrade)) return false;
  if (q.canopyBelow!=null && (s.canopyPercent==null || s.canopyPercent>=q.canopyBelow)) return false;
  if (q.minStripWidth!=null && (s.stripWidthM==null || s.stripWidthM<q.minStripWidth)) return false;
  if (q.strip==="estimated" && s.stripM2==null) return false;
  if (q.strip==="missing" && s.stripM2!=null) return false;
  if (q.strip==="partial" && !(s.measuredSides>0 && s.measuredSides<s.frontages.length)) return false;
  if (q.strip==="trail" && !positive(s.trailM)) return false;
  if (q.review && !s.checks.includes(q.review)) return false;
  if (q.building==="supported" && s.footprintM2==null) return false;
  if (q.building==="unknown" && s.footprintM2!=null) return false;
  if (q.building==="planningHit" && !positive(s.planningBuildingM2)) return false;
  if (q.building?.startsWith("study") && studyBuilding(s)!==q.building) return false;
  const which=category(s.planningM2,s.studyM2);
  switch (q.flood) {
    case undefined: return true;
    case "planning": return positive(s.planningM2);
    case "study": return positive(s.studyM2);
    case "either": return positive(s.eitherM2);
    case "different": return which==="planningOnly" || which==="studyOnly";
    default: return q.flood===which;
  }
}

function restricted(entry:Entry,measure:Measure):Entry|undefined {
  const {record,lot}=entry;
  const lotM2=measure(lot,record.lotM2);
  if (!lotM2) return;
  const within:Within={lotM2};
  const layers:SiteRecordJson["layers"]=JSON.parse(entry.layers);
  const shapes:Record<string,SiteGeometry>={...JSON.parse(entry.unions)};
  for (const {kind,geometry} of layers) shapes[kind]=geometry;
  for (const key of metrics) {
    const full=record[key];
    if (full==null || key==="lotM2") continue;
    within[key]=full>0 ? measure(shapes[key.slice(0,-2)],full) : 0;
  }
  return {...entry,record:{...record,within}};
}

function totals(rows:Entry[],adjustments:Adjustment[],measure:Measure|null):Totals {
  const ids=new Set(rows.map(r=>r.id));
  const t:Totals={sites:rows.length,addresses:0,planningChecked:0,studyChecked:0,supported:0,estimatedStrips:0,
    graded:0,lotGrids:0,bufferedGrids:0,groundSamples:0,canopyScanned:0,planningHits:0,studyHits:0,both:0,studyBuildingHits:0,studyBuildingUnknown:0,lotM2:0,compared:0};
  const within:Within|undefined=measure ? {lotM2:0} : undefined;
  for (const {record:s} of rows) {
    t.addresses+=s.addresses.length;
    if (s.planningM2!=null) t.planningChecked++;
    if (s.studyM2!=null) t.studyChecked++;
    if (s.eitherM2!=null) t.compared++;
    if (s.gradePercent!=null) t.graded++;
    if (s.groundSamples!=null) {
      t.lotGrids++;
      t.groundSamples+=s.groundSamples;
    }
    if (s.groundCoverage==="buffered") t.bufferedGrids++;
    if (s.canopyPercent!=null) t.canopyScanned++;
    if (s.footprintM2!=null) t.supported++;
    if (s.stripM2!=null) t.estimatedStrips++;
    if (positive(s.planningM2)) t.planningHits++;
    if (positive(s.studyM2)) {
      t.studyHits++;
      if (positive(s.planningM2)) t.both++;
      if (s.studyBuildingM2==null) t.studyBuildingUnknown++;
      else if (s.studyBuildingM2>0) t.studyBuildingHits++;
    }
    for (const k of metrics) {
      if (s[k]!=null) t[k]=(t[k]??0)+s[k];
      if (within && s.within?.[k]!=null) within[k]=(within[k]??0)+s.within[k];
    }
  }
  for (const a of adjustments) if (a.ids.every(id=>ids.has(id))) {
    t[a.metric]=(t[a.metric]??0)+a.delta;
    if (within && measure) within[a.metric]=(within[a.metric]??0)+Math.sign(a.delta)*measure(a.geometry,Math.abs(a.delta));
  }
  if (within) {
    for (const k of metrics) if (within[k]!=null && Math.abs(within[k])<1e-7) within[k]=0;
    t.within=within;
  }
  return t;
}

const mapPoint=(x:number,y:number)=>[Math.round(x*1e7),Math.round(y*1e7)];

function preview(geometry:SiteGeometry) {
  const rings=geometry.type==="Polygon" ? geometry.coordinates : geometry.coordinates.flat();
  return rings.map(r=>({path:r.slice(0,-1).flatMap(([x,y])=>mapPoint(x,y))}));
}

function outline({record:s,id,lot}:Entry):Outline {
  const percent=(n?:number|null)=>n==null ? null : Math.min(100,100*n/s.lotM2);
  return {
    id,label:s.addresses[0].name.replace(/ MOOROOLBARK 3138$/,""),
    rings:preview(lot),addressPin:mapPoint(s.addresses[0].lon,s.addresses[0].lat),
    planningPercent:percent(s.planningM2),studyPercent:percent(s.studyM2),gradePercent:s.gradePercent,
    canopyPercent:s.canopyPercent,stripWidthM:s.stripWidthM,footprintPercent:percent(s.footprintM2),checks:s.checks,
    building:studyBuilding(s),groundCoverage:s.groundCoverage,
  };
}

// Paging and exporting a large polygon should clip the selection once.
// Cache only the most recent immutable selection in this serial reader.
let previous:{signature:string;rows:Entry[];summary:Totals}|undefined;
export async function querySites(q:SiteQuery,signal:AbortSignal):Promise<SiteResults> {
  if (q.salCode!=null && q.salCode!==districtSal) {
    throw new EvidenceError(422,"Site screening is installed for Mooroolbark (SAL 21755) only. Browse other registers with ListSuburbProperties.");
  }
  if ((q.minLotM2!=null && q.maxLotM2!=null && q.minLotM2>q.maxLotM2) ||
      (q.minGrade!=null && q.maxGrade!=null && q.minGrade>q.maxGrade)) {
    throw new EvidenceError(400,"Minimum lot area and slope must not exceed their maximums.");
  }
  const {release,entries,adjustments,streets,streetNames,files}=await current(q.snapshot);
  const street=q.streetName!=null ? streetLabel(q.streetName) : undefined;
  if (q.streetName!=null && (!street || !streetNames.includes(street))) {
    throw new EvidenceError(422,"Choose a registered street name including its type from streetNames in the district map.");
  }
  if (!release.study && ((q.flood && q.flood!=="planning") || q.building?.startsWith("study") || q.review==="boundary")) {
    throw new EvidenceError(422,"No flood study is installed for this release. The planning layer is available separately.");
  }
  const index=planningIndex(release);
  if (q.planningVersion!=null && q.planningVersion!==index?.info.version) {
    throw new EvidenceError(422,"The planning snapshot changed or is unavailable. Reload the district.");
  }
  const matchesCode=q.planningCode ? index?.codes.get(q.planningCode) : undefined;
  if (q.planningCode && !matchesCode) {
    throw new EvidenceError(422,index ? "Choose a mapped code from planning.options." : "No verified planning index is available for this district.");
  }
  const zone=q.zoneCode ? index?.codes.get(q.zoneCode) : undefined;
  if (q.zoneCode && (!zone || !index?.info.options.some(v=>v.code===q.zoneCode && v.layer==="plan_zone"))) {
    throw new EvidenceError(422,"Choose a verified zone from the district planning layer.");
  }
  const heritage=q.heritage && index ? [...index.codes.entries()].filter(([code])=>/^(?:HO[0-9]*|VHR)$/.test(code)) : undefined;
  if (q.heritage && !heritage?.length) throw new EvidenceError(422,"No verified heritage layer is installed.");
  const heatSearch=byHeat(q);
  const heat=heatSearch || q.overview==="map" ? await readHeat(files,heatSearch,q.heatVersion) : undefined;
  if (q.heatBlock && !heat?.blocks.has(q.heatBlock)) {
    throw new EvidenceError(422,"Choose a mesh block code from the district heat map.");
  }
  const lines=await searchUtilityLines(release,entries,q);
  const water=await searchDrainage(release,entries,q,signal);
  const hydro=await searchHydro(release,entries,q,signal);
  const sewer=q.sewerReview
    ? await searchSewer(release,entries,q.sewerReview,signal) : undefined;
  if (q.sewerVersion!=null && q.sewerVersion!==sewer?.info?.version) {
    throw new EvidenceError(422,"The local sewer check changed. Restart this selection.");
  }
  const photos=q.minPhotoPercent!=null || q.photoReview
    ? await districtPhotos(release.version,entries,signal,!!q.photoReview) : undefined;
  if (q.photoVersion!=null && q.photoVersion!==photos?.info.version) {
    throw new EvidenceError(422,"The registered photo pairs have changed. Restart this selection.");
  }
  const development=developmentFilters.filter(k=>q[k]!=null).map(k=>[k,q[k]]);
  if (q.heritage || q.zoneCode) development.push(["planningVersion",index!.info.version]);
  const signature=JSON.stringify([release.version,...development,street,q.heatScope,q.heatBlock,q.minHeatC,q.blockTreesBelow,
    q.hydroLayer,q.maxHydroDistanceM,hydro?.rows && hydro.info.version,
    heatSearch && heat?.info.version,q.catchmentCode,q.catchmentSplit,q.waterLayer,
    q.maxWaterDistanceM,water?.rows && water.info.version,q.utilityLayer,q.utilityInset,q.utilityLayer && lines?.info.sha256,q.sewerReview,sewer?.info?.version,q.minPhotoPercent,q.photoReview,photos?.info.version,q.planningCode && index?.info.version,q.planningCode,q.minControlPercent,q.bbox,q.polygon,q.flood,q.building,q.ground,q.minGrade,q.canopyBelow,q.strip,q.minStripWidth,q.review]);
  if (previous?.signature!==signature) {
    let measure;
    try { measure=spatialMeasure(q,release); }
    catch (error) {
      if (error instanceof RegionError) throw new EvidenceError(400,error.message);
      throw error;
    }
    const rows:Entry[]=[];
    for (const entry of entries) {
      if (hydro?.rows && !hydro.rows.has(entry.id)) continue;
      if (water?.rows && !water.rows.has(entry.id)) continue;
      if (lines?.rows && !lines.rows.has(entry.id)) continue;
      if (sewer?.rows && !sewer.rows.has(entry.id)) continue;
      if (street && !entry.record.addresses.some(a=>a.streetName===street)) continue;
      if (heatSearch && heat && !meetsHeat(heat.at(entry.record,matchingAddress(entry.record,street).id),q)) continue;
      if (zone && !zone.has(entry.record.key)) continue;
      if (heritage && !heritage.some(([,areas])=>areas.has(entry.record.key))) continue;
      if (matchesCode) {
        const hit=matchesCode.get(entry.record.key);
        if (!hit || hit.match.percent<(q.minControlPercent??0)) continue;
      }
      if (photos) {
        const coverage=photos.rows.get(entry.id);
        if (!coverage || coverage.coveragePercent<(q.minPhotoPercent??0)) continue;
        if (q.photoReview && !coverage.review?.spots.some(p=>q.photoReview==="flagged" || p.kind===q.photoReview)) continue;
      }
      if (!matches(entry.record,q)) continue;
      const row=measure ? restricted(entry,measure) : entry;
      if (row) rows.push(row);
    }
    previous={signature,rows,summary:totals(rows,adjustments,measure)};
  }
  const {rows,summary}=previous;
  const cursor=(offset:number)=>offset+"."+createHash("sha256").update(signature+"."+offset).digest("hex").slice(0,24);
  const offset=q.cursor ? Number(q.cursor.split(".")[0]) : 0;
  if (q.cursor && (cursor(offset)!==q.cursor || offset>=rows.length)) {
    throw new EvidenceError(400,"The cursor does not match the current selection and snapshot.");
  }
  const end=offset+Number(q.limit);
  const ids=q.overview==="ids" || q.overview==="control";
  const controlPercent=matchesCode && (ids || q.overview==="map")
    ? Object.fromEntries(rows.map(({id,record})=>[id,matchesCode.get(record.key)!.match.percent])) : {};
  const photoPercent=photos && (ids || q.overview==="map")
    ? Object.fromEntries(rows.map(({id})=>[id,photos.rows.get(id)!.coveragePercent])) : {};
  const photoReviews=photos && q.photoReview && (ids || q.overview==="map")
    ? Object.fromEntries(rows.map(({id})=>[id,photos.rows.get(id)!.review!])) : {};
  const page=rows.slice(offset,end);
  const mapped=ids || q.overview==="map" ? rows : page;
  // A shared site can span several streets. Keep the representative ID
  // for every join, and only send the exceptions for this search.
  const streetMatches=street ? Object.fromEntries(mapped.flatMap(({id,record})=>{
    const match=matchingAddress(record,street);
    return match.id===id ? [] : [[id,match]];
  })) : {};
  const selectedMatches=<T>(byId?:Map<number,T>)=>byId ? Object.fromEntries(mapped
    .map(({id})=>[id,byId.get(id)!])) : {};
  const sewerMatches=selectedMatches(sewer?.rows);
  const utilityMatches=selectedMatches(lines?.rows);
  const message=note(release)+" "+screeningNote+
    (heatSearch && heat ? " "+heat.info.note : "")+
    (water?.rows ? " "+water.info.note : "")+
    (hydro?.rows ? " "+hydro.info.provider+" · "+hydro.info.note : "")+
    (lines?.rows ? " "+lines.info.note : "")+
    (sewer?.info ? " "+sewer.info.note : "")+
    (photos ? " Photo coverage uses the whole lot. Check each lit area before reviewing differences. Overlapping tiles are never added together." : "")+
    (q.photoReview ? " Review points show colour differences only. The current outlines give context and cannot confirm physical changes." : "")+
    (summary.within ? " The within fields measure only the drawn area. Geometry stays whole." : "")+
    (matchesCode ? " Planning matches measure the selected code across the whole site. Planning totals refer to flood controls only." : "");
  return {salCode:districtSal,release,note:message,streetMatches,utilityIndex:lines?.info,utilityMatches,
    heatIndex:heat?.info,heatBlocks:q.overview==="map" && heat ? heat.data.blocks : [],
    drainageIndex:water?.info,drainageMatches:selectedMatches(water?.rows),
    hydroIndex:hydro?.info,hydroMatches:selectedMatches(hydro?.rows),
    sewerReviewAvailable:!!lines || !!sewer?.available,sewerArchive:sewer?.info,sewerMatches,
    planning:index?.info,controlPercent,photoArchive:photos?.info,photoPercent,photoReviews,streetNames:q.overview==="map" ? streetNames : [],
    totals:summary,results:page.map(e=>{
      const result=details(e,q.geometry);
      if (heatSearch && heat) result.heat=heat.at(result,matchingAddress(result,street).id);
      if (photos) result.photoCoverage=photos.rows.get(e.id);
      if (matchesCode) {
        const {match,clip}=matchesCode.get(e.record.key)!;
        result.planningMatch=match;
        if (q.geometry==="all") result.layers.push({kind:"control",geometry:clip??e.lot});
      }
      return result;
    }),
    nextCursor:end<rows.length ? cursor(end) : undefined,matchedIds:ids ? rows.map(r=>r.id) : [],
    outlines:q.overview==="map" ? rows.map(outline) : [],streets:q.overview==="map" ? streets : [],
    clips:q.overview==="control" && matchesCode ? rows.map(({id,record,lot})=>({
      id,kind:"control",rings:preview(matchesCode.get(record.key)!.clip??lot),
    })) : q.overview==="clips" ? rows.flatMap(({id,layers})=>{
      const shapes:SiteRecordJson["layers"]=JSON.parse(layers);
      return shapes.filter(s=>s.kind!=="candidate").map(s=>({id,kind:s.kind,rings:preview(s.geometry)}));
    }) : []};
}
