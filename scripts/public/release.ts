import { createHash,randomUUID } from "node:crypto";
import { createReadStream,existsSync,mkdirSync,readFileSync,renameSync,rmSync,writeFileSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

// Copies the parts of a suburb release that may be published into a new release for the public site. Every table,
// field and source is named here. What isn't named stays behind, so a column added later isn't published by accident.

type Json=Record<string,unknown>;
type Credit={read:string;attribution:string;licence:string;url:string};

const abs="https://www.abs.gov.au/";
const cc4="https://creativecommons.org/licenses/by/4.0/";
/**
 * The sources that may be published, with the credit each asks for. `read` is the licence note the terms were checked
 * against, in scripts/suburbs/evidence.py. If that note changes, publishing stops until someone reads the terms again.
 */
export const credits:Record<string,Credit>={
  boundaries:{read:"CC BY 4.0",attribution:"Australian Bureau of Statistics, ASGS Edition 3 suburbs and localities, simplified for display",licence:"CC BY 4.0",
    url:abs+"statistics/standards/australian-statistical-geography-standard-asgs-edition-3"},
  postcodes:{read:"CC BY 4.0",attribution:"Australian Bureau of Statistics, ASGS Edition 3 postal areas",licence:"CC BY 4.0",
    url:abs+"statistics/standards/australian-statistical-geography-standard-asgs-edition-3"},
  lga:{read:"CC BY 4.0",attribution:"Based on Australian Bureau of Statistics data, council areas by mesh block",licence:"CC BY 4.0",
    url:abs+"statistics/standards/australian-statistical-geography-standard-asgs-edition-3"},
  councils:{read:"CC BY 4.0",attribution:"Australian Bureau of Statistics, local government areas and Census dwellings",licence:"CC BY 4.0",url:abs},
  census:{read:"CC BY 4.0",attribution:"Australian Bureau of Statistics, 2021 Census and SEIFA",licence:"CC BY 4.0",url:abs+"census/find-census-data/datapacks"},
  websites:{read:"CC0 1.0",attribution:"Wikidata, council websites",licence:"CC0 1.0",url:"https://www.wikidata.org/"},
  amenities:{read:"ODbL (derived counts), ACARA terms, CC BY",
    attribution:"© OpenStreetMap contributors. School counts © Australian Curriculum, Assessment and Reporting Authority (ACARA). Counted by suburb",
    licence:"ODbL, CC BY 4.0",url:"https://www.openstreetmap.org/copyright"},
  nbn:{read:"CC BY 4.0",attribution:"NBN Co, coverage footprints, sampled by area",licence:"CC BY 4.0",url:"https://data.gov.au/"},
  elevation:{read:"CC BY 4.0",attribution:"© Commonwealth of Australia (Geoscience Australia), SRTM-derived 1 second smoothed elevation model",licence:"CC BY 4.0",url:"https://www.ga.gov.au/"},
  hazards:{read:"CC BY 4.0, SA and TAS CC BY 3.0 AU",
    attribution:"© Commonwealth of Australia (Geoscience Australia), DEA Water Observations. In Victoria, © State of Victoria, Vicmap Planning and Designated Bushfire Prone Area",
    licence:"CC BY 4.0",url:"https://knowledge.dea.ga.gov.au/"},
  planning:{read:"CC BY per record",attribution:"© State of Victoria (Department of Transport and Planning), Vicmap Planning and Victorian Heritage Register",licence:"CC BY 4.0",
    url:"https://discover.data.vic.gov.au/"},
  heat:{read:"CC BY 4.0",attribution:"© State of Victoria (Department of Transport and Planning), Cooling and Greening Melbourne",licence:"CC BY 4.0",
    url:"https://www.planning.vic.gov.au/guides-and-resources/Data-spatial-and-insights/cooling-and-greening-melbourne-map"},
  vg_vic:{read:"CC BY 4.0",attribution:"© State of Victoria (Valuer-General Victoria), annual house medians",licence:"CC BY 4.0",
    url:"https://www.land.vic.gov.au/valuations/resources-and-reports/property-sales-data"},
  vg_sa:{read:"CC BY",attribution:"South Australian Valuer-General, metropolitan quarterly house medians",licence:"CC BY",
    url:"https://data.sa.gov.au/data/dataset/metro-median-house-sales"},
};
export const licences:Record<string,string>={"CC BY 4.0":cc4,"ODbL":"https://opendatacommons.org/licenses/odbl/1-0/","CC0 1.0":"https://creativecommons.org/publicdomain/zero/1.0/"};

// Flood, bushfire and zoning are confirmed for Victoria only. Elsewhere each state has terms of its own to settle.
const settled=(state:string)=>state==="VIC";
const pick=(value:unknown,names:string)=>value==null ? null :
  Object.fromEntries(names.split(/\s+/).filter(Boolean).map(name=>[name,(value as Json)[name] ?? null]));

export function publicSummary(summary:Json):Json {
  const local=settled(String(summary.state));
  return {...pick(summary,`salCode state name slug officialName aliases postcodes lon lat bounds areaKm2 population medianAge medianIncome medianRent
      price period frequency growth amenityScore elevationM`),
    floodPercent:local ? summary.floodPercent ?? null : null,bushfirePercent:local ? summary.bushfirePercent ?? null : null,
    planningCoverage:local ? summary.planningCoverage ?? null : null,zone:local ? summary.zone ?? null : null,
    // The classification is Shorted's, and the counts are of the private address register.
    character:"",addresses:0,analysed:0,linkedPairs:0,sites:0};
}

export function publicProfile(evidence:Json,state:string):Json {
  const local=settled(state);
  const hazards=evidence.hazards as Json|null;
  return {
    amenities:pick(evidence.amenities,`schoolsTotal supermarketsTotal colesCount woolworthsCount aldiCount igaCount pubsBars parksCount librariesCount hospitalsCount
      gpCount pharmacyCount nearestSupermarketKm nearestTrainKm nearestHospitalKm distToCoastKm schoolsGov schoolsCatholic schoolsIndependent schoolsPrimary
      schoolsSecondary nearestSecondaryKm amenityDensityScore`),
    connectivity:pick(evidence.connectivity,"score tech"),
    census:pick(evidence.census,`population median_age median_weekly_hhd_income median_weekly_per_income median_weekly_rent median_monthly_mortgage
      pct_owned_outright pct_owned_mortgage pct_rented dwelling_count pct_born_overseas pct_english_only pct_low_personal_income pct_high_personal_income
      unemployment_rate labour_force_participation_rate pct_bachelor_or_higher pct_separate_house pct_flat_apartment pct_couple_with_children
      pct_lone_person_household fetched_at`),
    council:evidence.council==null ? null : Object.fromEntries(Object.entries(pick(evidence.council,
      "lga share overlaps areaSqkm centroidLat centroidLon displayName dwellings kind name state stateCode website")!).filter(([,value])=>value!=null)),
    market:(evidence.market as Json[]|null ?? []).filter(row=>row.source==="vg_vic" || row.source==="vg_sa")
      .map(row=>pick(row,"period value source licence fetchedAt frequency preliminary growth")),
    listings:null,benchmarks:null,
    elevation:pick(evidence.elevation,"sampledCellCount elevationMinM elevationMedianM elevationMaxM landShareBelow1m landShareBelow2m landShareBelow5m"),
    hazards:{...pick(hazards ?? {},"sampledCellCount waterObservedSharePct permanentWaterSharePct"),
      ...(local ? pick(hazards ?? {},"floodPlanningSharePct bushfireProneSharePct floodSource bushfireSource") :
        {floodPlanningSharePct:null,bushfireProneSharePct:null,floodSource:null,bushfireSource:null})},
    heat:local ? pick(evidence.heat,"code sourceId treePercent vegetationPercent excessC") : null,
    planning:local && evidence.planning!=null ? Object.fromEntries(Object.entries(pick(evidence.planning,
      "licence dominantZoneFamily zoningCoveragePct zoneSharesPct heritageItemCount heritageSharePct planningInstruments zoningSource heritageSource")!).filter(([,value])=>value!=null)) : null,
    neighbours:evidence.neighbours ?? [],tolerance:evidence.tolerance ?? null,fallback:evidence.fallback ?? false,
  };
}

const schema=`PRAGMA user_version=1;
  CREATE TABLE manifest(document TEXT NOT NULL);
  CREATE TABLE locality(sal TEXT PRIMARY KEY,state TEXT NOT NULL,slug TEXT NOT NULL,name TEXT NOT NULL,terms TEXT NOT NULL,summary TEXT,population INTEGER,
    income REAL,price REAL,growth REAL,rent REAL,amenities REAL,elevation REAL,flood REAL,bushfire REAL,planning REAL,properties INTEGER,UNIQUE(state,slug));
  CREATE INDEX name_idx ON locality(name);
  CREATE INDEX population_idx ON locality(population DESC);
  CREATE TABLE postcode(postcode TEXT,sal TEXT REFERENCES locality,PRIMARY KEY(postcode,sal)) WITHOUT ROWID;
  CREATE VIRTUAL TABLE geo_index USING rtree(id,west,east,south,north);
  CREATE TABLE boundary(sal TEXT PRIMARY KEY REFERENCES locality,preview TEXT,detail TEXT);
  CREATE TABLE profile(sal TEXT PRIMARY KEY REFERENCES locality,evidence TEXT NOT NULL);
  CREATE TABLE council(code TEXT PRIMARY KEY,info TEXT NOT NULL);
  CREATE TABLE map_part(state TEXT PRIMARY KEY,body BLOB NOT NULL);
  -- Empty on purpose. A street or address looked up on the public site is simply not found.
  CREATE TABLE address(uuid TEXT PRIMARY KEY,peer TEXT,id INTEGER,sal TEXT,number TEXT,unit TEXT,street TEXT,street_sort TEXT,query TEXT);`;

async function digest(file:string) {
  const hash=createHash("sha256");
  for await (const part of createReadStream(file)) hash.update(part);
  return hash.digest("hex");
}

/** Builds a public release in `to` from the one installed in `from`, and points the site at it. */
export async function publish(from:string,to:string) {
  if (path.resolve(from)===path.resolve(to)) throw Error("Write the public release to a folder of its own");
  const {active}=JSON.parse(readFileSync(path.join(from,"current.json"),"utf8"));
  if (!/^[a-f0-9]{64}$/.test(active)) throw Error("Invalid release");
  mkdirSync(path.join(to,"releases"),{recursive:true});
  const draft=path.join(to,"releases","draft-"+randomUUID());
  const source=new DatabaseSync(path.join(from,"releases",active+".sqlite"),{readOnly:true});
  try {
    const manifest=JSON.parse(String(source.prepare("SELECT document FROM manifest").get()?.document));
    if (manifest.audience==="public") throw Error("That release is already the public one");
    const sources=(manifest.sources as Json[]).flatMap(row=>{
      const credit=credits[String(row.id)];
      if (!credit || !Object.hasOwn(credits,String(row.id))) return [];
      if (row.licence!==credit.read) throw Error("The terms noted for "+row.id+" changed. Read them again, then update scripts/public/release.ts");
      const {attribution,licence,url}=credit;
      return [{id:row.id,attribution,licence,url,vintage:row.vintage,count:row.count,sha256:row.sha256}];
    });
    const db=new DatabaseSync(draft);
    try {
      db.exec(schema);
      db.exec("BEGIN");
      const copy=(table:string,columns:string)=>{
        const put=db.prepare("INSERT INTO "+table+"("+columns+") VALUES("+columns.replace(/\w+/g,"?")+")");
        for (const row of source.prepare("SELECT "+columns+" FROM "+table).iterate()) put.run(...Object.values(row));
      };
      const put=db.prepare(`INSERT INTO locality(rowid,sal,state,slug,name,terms,summary,population,income,price,growth,rent,amenities,elevation,flood,bushfire,planning,properties)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)`);
      const states=new Map<string,string>();
      for (const row of source.prepare("SELECT rowid AS id,sal,state,slug,name,terms,summary FROM locality ORDER BY rowid").iterate()) {
        const s=publicSummary(JSON.parse(String(row.summary))) as Record<string,string|number|null>;
        states.set(String(row.sal),String(row.state));
        put.run(row.id,row.sal,row.state,row.slug,row.name,row.terms,JSON.stringify(s),s.population,s.medianIncome,s.price,s.growth,s.medianRent,s.amenityScore,s.elevationM,
          s.floodPercent,s.bushfirePercent,s.planningCoverage);
      }
      copy("postcode","postcode,sal");copy("geo_index","id,west,east,south,north");copy("boundary","sal,preview,detail");copy("map_part","state,body");
      const profile=db.prepare("INSERT INTO profile VALUES(?,?)");
      for (const row of source.prepare("SELECT sal,evidence FROM profile").iterate())
        profile.run(row.sal,JSON.stringify(publicProfile(JSON.parse(String(row.evidence)),states.get(String(row.sal))!)));
      const council=db.prepare("INSERT INTO council VALUES(?,?)");
      for (const row of source.prepare("SELECT code,info FROM council").iterate())
        council.run(row.code,JSON.stringify(pick(JSON.parse(String(row.info)),"areaSqkm centroidLat centroidLon displayName dwellings kind name state stateCode")));
      const count=(column:string)=>Number(db.prepare("SELECT count("+column+") AS n FROM locality").get()!.n);
      db.prepare("INSERT INTO manifest VALUES(?)").run(JSON.stringify({schema:1,audience:"public",createdAt:manifest.createdAt,mapFormat:manifest.mapFormat,sources,
        geographicLocalities:count("sal"),sourceEntries:0,linkedPairs:0,addresses:0,transactions:0,installed:{},issues:{},excluded:{},
        marketLocalities:count("price"),marketRows:Number(db.prepare("SELECT total(json_array_length(evidence,'$.market')) AS n FROM profile").get()!.n),
        official:pick(manifest.official,"abs_census_2021 abs_census_2021_gcp vg_vic vg_sa"),
        states:Object.fromEntries(db.prepare("SELECT state,count(*) AS n FROM locality GROUP BY state").all().map(row=>[row.state,row.n])),
        coverage:Object.fromEntries(["population","income","price","rent","flood","bushfire","planning","elevation"].map(key=>[key,count(key)]))}));
      db.exec("COMMIT; ANALYZE");
      if (db.prepare("PRAGMA foreign_key_check").get() || db.prepare("PRAGMA integrity_check").get()?.integrity_check!=="ok") throw Error("The public release is damaged");
    } finally { db.close(); }
    const version=await digest(draft),pointer=path.join(to,"current.json");
    const previous=existsSync(pointer) ? JSON.parse(readFileSync(pointer,"utf8")).active : null;
    renameSync(draft,path.join(to,"releases",version+".sqlite"));
    if (previous!==version) {
      writeFileSync(pointer+".new",JSON.stringify({active:version,previous}));
      renameSync(pointer+".new",pointer);
    }
    return {version,previous,suburbs:Number(manifest.geographicLocalities),sources:sources.map(row=>String(row.id))};
  } finally {
    source.close();
    rmSync(draft,{force:true});
  }
}
