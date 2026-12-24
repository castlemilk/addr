import type { DatabaseSync } from "node:sqlite";
import { Selection,bad,page,snapshot,suburbByCode,summary,words } from "./database";
import { publicMode } from "../public/mode";
import { measures,publicMeasures,stateCode,states,isSal,type Comparison,type MapRow,type Measure,type Profile,type Results,type Search,type Suburb } from "./types";

// Both map and list use these predicates. All SQL identifiers are drawn from
// closed sets, including when called directly by the same-origin map route.
export function select(q:Search) {
  const {measure="population",coverage,state,postcode,min,max}=q;
  if (!Object.hasOwn(measures,measure)) bad("Unknown colour measure.");
  if (publicMode() && (!publicMeasures.some(m=>m===measure) || coverage==="installed" || coverage==="profile")) bad("This filter isn’t part of the public site.");
  if (state && !states.some(s=>s===state.toUpperCase())) bad("Unknown state.");
  if (postcode!=null && !/^[0-9]{4}$/.test(postcode)) bad("Use a four-digit postcode.");
  if ((min!=null && !Number.isFinite(min)) || (max!=null && !Number.isFinite(max)) ||
      (min!=null && max!=null && max<min)) bad("Check the minimum and maximum values.");
  const query=words(q.q??"");
  const filter=new Selection();
  const byPostcode=(value:string)=>filter.add("sal IN (SELECT sal FROM postcode WHERE postcode=?)",value);
  if (state) filter.add("state=?",state.toUpperCase());
  if (postcode) byPostcode(postcode);
  if (min!=null) filter.add(measure+">=?",min);
  if (max!=null) filter.add(measure+"<=?",max);
  if (coverage==="installed") filter.add("properties>0");
  else if (coverage==="profile") filter.add("properties=0");
  else if (coverage==="measured") filter.add(measure+" IS NOT NULL");
  else if (coverage==="missing") filter.add(measure+" IS NULL");
  else if (coverage) bad("Unknown coverage filter.");
  filter.bounds(q.bbox,"geo_index");
  if ((q.q?.length??0)>128 || (q.q?.trim() && !query)) bad("Use a locality, state, postcode or SAL code.");
  const jurisdiction=stateCode(query);
  if (jurisdiction) filter.add("state=?",jurisdiction);
  else for (const token of new Set(query.split(" ").filter(Boolean))) {
    if (isSal(token)) filter.add("sal=?",token);
    else if (/^\d{4}$/.test(token)) byPostcode(token);
    else if (states.some(s=>s.toLowerCase()===token)) filter.add("state=?",token.toUpperCase());
    else filter.add("instr(terms,?)>0"," "+token);
  }
  return {filter,query,measure:measure as Measure};
}

export function searchSuburbs(q:Search):Results {
  const {db,release}=snapshot(q.version);
  const {filter:{where,params},query,measure}=select(q);
  const count=db.prepare("SELECT count(*) AS total, count("+measure+") AS measured FROM locality"+where).get(...params)!;
  const p=page(q,Number(count.total),25);
  const sort=q.sort==="name" ? "" : measure+(q.sort==="ascending" ? " ASC" : " DESC")+" NULLS LAST, ";
  const rank=query ? "CASE WHEN name=? THEN 0 WHEN name LIKE ? THEN 1 ELSE 2 END, " : "";
  const rows=db.prepare("SELECT summary FROM locality"+where+" ORDER BY "+rank+sort+"name,state,sal LIMIT ? OFFSET ?")
    .all(...params,...(query ? [query,query+"%"] : []),p.limit,p.offset);
  return {release,results:rows.map(summary),page:p,measure,measured:Number(count.measured)};
}

export function mapSelection(q:Search):MapRow[] {
  const {db}=snapshot(q.version);
  const {filter:{where,params},measure}=select(q);
  return db.prepare("SELECT sal,summary,"+measure+" AS value FROM locality"+where).all(...params).map(row=>{
    const {salCode,name,slug,lon,lat}=summary(row);
    return [salCode,name,slug,row.value==null ? null : Number(row.value),lon,lat];
  });
}

export function compareSuburbs(q:{codes:string;version?:string}):Comparison {
  const {db,release}=snapshot(q.version);
  const codes=q.codes.split(",");
  if (codes.length<2 || codes.length>6 || !codes.every(isSal) || new Set(codes).size!==codes.length) bad("Choose two to six different localities.");
  const results=codes.map(sal=>suburbByCode(db,sal));
  const samePeriod=results.every(s=>s.price!=null && s.period===results[0].period && s.frequency===results[0].frequency);
  const notes=["Population, household income and rent use the 2021 Census. Missing observations are unknown."];
  if (!samePeriod) notes.push("House prices are missing or cover different dates or frequencies. Compare only like periods.");
  notes.push(publicMode() ? "Flood, bushfire and zoning records are shown for Victoria only." :
    "Planning and hazard definitions vary between jurisdictions. Address coverage reflects installed registers.");
  return {release,results,notes,samePeriod};
}

type Candidate={sal:string;populationLog:number;income:number;amenities:number};
// Once per state and immutable connection. Avoid decoding thousands of
// complete locality summaries just to choose five rows for the profile.
const referenceGroups=new WeakMap<DatabaseSync,Map<string,Candidate[]>>();
function similar(db:DatabaseSync,s:Suburb) {
  if (s.population==null || s.medianIncome==null || s.amenityScore==null) return [];
  let groups=referenceGroups.get(db);
  if (!groups) {groups=new Map();referenceGroups.set(db,groups);}
  let group=groups.get(s.state);
  if (!group) {
    group=db.prepare("SELECT sal,population,income,amenities FROM locality WHERE state=? "+
      "AND population IS NOT NULL AND income IS NOT NULL AND amenities IS NOT NULL ORDER BY sal")
      .all(s.state).map(row=>({sal:String(row.sal),populationLog:Math.log1p(Number(row.population)),
        income:Number(row.income),amenities:Number(row.amenities)}));
    groups.set(s.state,group);
  }
  const populationLog=Math.log1p(s.population);
  const best:{sal:string;distance:number}[]=[];
  for (const row of group) {
    if (row.sal===s.salCode) continue;
    const distance=(row.populationLog-populationLog)**2+((row.income-s.medianIncome)/1000)**2+
      ((row.amenities-s.amenityScore)/100)**2;
    // Source order breaks ties by SAL. Keep only the five nearest candidates.
    if (best.length===5 && best[4].distance<=distance) continue;
    best.push({sal:row.sal,distance});
    best.sort((a,b)=>a.distance-b.distance);
    if (best.length>5) best.pop();
  }
  return best.map(item=>suburbByCode(db,item.sal));
}

export function profile(q:{sal:string;version?:string}):Profile {
  const {db,release}=snapshot(q.version);
  const suburb=suburbByCode(db,q.sal);
  const {neighbours,tolerance,fallback,...data}=JSON.parse(String(db.prepare("SELECT evidence FROM profile WHERE sal=?").get(q.sal)?.evidence));
  const notes=["Postcodes approximate ABS Postal Areas. Confirm postal addresses with Australia Post.",
    "Similar localities are in the same state, ranked by population, household income and amenity score. All three measurements are required.",
    "Hazard percentages describe the locality. Check the lot and the relevant authority before making a decision."];
  if (fallback) notes.push("The overview uses a simplified ABS boundary because the overview source failed geometry checks.");
  if (tolerance) notes.push("The display boundary uses a simplification tolerance of "+tolerance+" degrees.");
  if (!data.planning) notes.push("Planning data is unavailable for this locality.");
  if (!suburb.addresses && !publicMode()) notes.push("No property register has been installed here.");
  return {release,suburb,...data,neighbours:neighbours.map((code:string)=>suburbByCode(db,code)),similar:similar(db,suburb),notes};
}

export function boundary(q:{sal:string;version?:string;preview?:boolean}) {
  const {db,release}=snapshot(q.version);
  const {bounds}=suburbByCode(db,q.sal);
  const preview=!!q.preview;
  const row=db.prepare("SELECT "+(preview?"preview":"detail")+" AS geometry FROM boundary WHERE sal=?").get(q.sal);
  return {release,salCode:q.sal,geometry:JSON.parse(String(row?.geometry)),bounds,preview,
    note:"ABS ASGS Edition 3, 2021 · CC BY 4.0 · "+(preview?"overview":"simplified display")+" geometry. Use surveyed boundaries for legal work."};
}
