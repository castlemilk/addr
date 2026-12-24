// An invented suburb release for the public site's checks, with the private parts a real one can hold: address
// pins, listing counts and records whose terms aren't settled. Only tests use it, in a temporary directory.
import { createHash } from "node:crypto";
import { mkdirSync,renameSync,writeFileSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { gzipSync } from "node:zlib";

/** Marks that must never reach a public page. Each sits in a field the public site leaves out. */
export const secrets={listings:987654,street:"SECRET LANE",flood:"ACT modelled 1% AEP extent",instrument:"Secret Planning Scheme",register:"Secret register"};

export const places=[
  {sal:"29991",state:"VIC",slug:"fixture-vale",name:"Fixture Vale",lon:145,lat:-37.8,price:600000},
  {sal:"29992",state:"VIC",slug:"fixture-hill",name:"Fixture Hill",lon:145.02,lat:-37.8,price:700000},
  {sal:"80991",state:"ACT",slug:"fixture-plain",name:"Fixture Plain",lon:149.1,lat:-35.3,price:null},
];
const square=({lon,lat})=>[[lon,lat],[lon+.02,lat],[lon+.02,lat+.02],[lon,lat+.02],[lon,lat]];
const sources=[
  ["census","Australian Bureau of Statistics · Census and SEIFA","CC BY 4.0","2021"],["vg_vic","Valuer-General Victoria · annual house medians","CC BY 4.0","2025-12-31"],
  ["lga","ABS council allocation","CC BY 4.0","2024"],["councils","ABS councils","CC BY 4.0","2024"],["websites","Wikidata council websites","CC0 1.0","2026-09"],
  ["nbn","NBN Coverage Footprints","CC BY 4.0","2024"],["elevation","Geoscience Australia elevation","CC BY 4.0","v1.0"],["heat","Cooling and Greening Melbourne","CC BY 4.0","2018 layer"],
  ["vg_sa","SA Valuer-General","CC BY","2026-06-30"],["boundaries","ABS ASGS Edition 3","CC BY 4.0","2021"],["postcodes","ABS Postal Areas","CC BY 4.0","2021"],["amenities","OpenStreetMap contributors, Source: ACARA","ODbL (derived counts), ACARA terms, CC BY","2026-08"],
  ["archetypes","Shorted neighbourhood classification from local amenities","Derived classification","2026-08"],
  ["hazards","Geoscience Australia DEA Water Observations v2.1.0, state mapping","CC BY 4.0, SA and TAS CC BY 3.0 AU","2026-09"],["planning","State planning schemes and heritage registers","CC BY per record","2026-09"],
  ["listings","Shorted · observed listings, minimum three","Public aggregate counts only","2026-12"],["addresses",secrets.register,"individual register terms","Installed register"],
].map(([id,attribution,licence,vintage])=>({id,attribution,licence,vintage,url:"https://example.org/"+id,count:3,sha256:"a".repeat(64)}));

export function release(folder) {
  mkdirSync(path.join(folder,"releases"),{recursive:true});
  const draft=path.join(folder,"draft.sqlite"),db=new DatabaseSync(draft);
  db.exec(`PRAGMA user_version=1; PRAGMA foreign_keys=ON;
    CREATE TABLE manifest(document TEXT NOT NULL);
    CREATE TABLE locality(sal TEXT PRIMARY KEY,state TEXT NOT NULL,slug TEXT NOT NULL,name TEXT NOT NULL,terms TEXT NOT NULL,summary TEXT,population INTEGER,
      income REAL,price REAL,growth REAL,rent REAL,amenities REAL,elevation REAL,flood REAL,bushfire REAL,planning REAL,properties INTEGER,UNIQUE(state,slug));
    CREATE TABLE postcode(postcode TEXT,sal TEXT REFERENCES locality,PRIMARY KEY(postcode,sal)) WITHOUT ROWID;
    CREATE VIRTUAL TABLE geo_index USING rtree(id,west,east,south,north);
    CREATE TABLE boundary(sal TEXT PRIMARY KEY REFERENCES locality,preview TEXT,detail TEXT);
    CREATE TABLE profile(sal TEXT PRIMARY KEY REFERENCES locality,evidence TEXT NOT NULL);
    CREATE TABLE council(code TEXT PRIMARY KEY,info TEXT NOT NULL);
    CREATE TABLE comparable(id TEXT PRIMARY KEY,sal TEXT REFERENCES locality,uuid TEXT,sold_on TEXT,summary TEXT NOT NULL,split TEXT NOT NULL);
    CREATE TABLE validation(sal TEXT,kind TEXT,report TEXT NOT NULL,PRIMARY KEY(sal,kind));
    CREATE TABLE map_part(state TEXT PRIMARY KEY,body BLOB NOT NULL);
    CREATE TABLE parcel(key TEXT PRIMARY KEY,geometry TEXT NOT NULL);
    CREATE TABLE address(uuid TEXT PRIMARY KEY,peer TEXT UNIQUE,id INTEGER NOT NULL,sal TEXT NOT NULL REFERENCES locality,title TEXT NOT NULL,unit TEXT,number TEXT,
      street TEXT NOT NULL,postcode TEXT NOT NULL,lon REAL NOT NULL,lat REAL NOT NULL,status TEXT NOT NULL,link TEXT NOT NULL,parcel TEXT REFERENCES parcel,area REAL,
      built REAL,grade REAL,canopy REAL,frontage REAL,roof REAL,street_sort TEXT NOT NULL,query TEXT NOT NULL,outside INTEGER NOT NULL);
    CREATE VIRTUAL TABLE pin_index USING rtree(id,west,east,south,north);
    CREATE TABLE issues(sal TEXT NOT NULL,kind TEXT NOT NULL,subject TEXT NOT NULL,details TEXT NOT NULL,PRIMARY KEY(sal,kind,subject));
    CREATE TABLE appraisal(uuid TEXT PRIMARY KEY REFERENCES address,sal TEXT REFERENCES locality,kind TEXT,evidence TEXT);`);
  for (const [i,p] of places.entries()) {
    const vic=p.state==="VIC",ring=square(p),shape=JSON.stringify({type:"Polygon",coordinates:[ring]});
    const summary={salCode:p.sal,state:p.state,name:p.name,slug:p.slug,officialName:p.name,aliases:[p.name],postcodes:[vic ? "3999" : "2999"],lon:p.lon+.01,lat:p.lat+.01,
      bounds:[p.lon,p.lat,p.lon+.02,p.lat+.02],areaKm2:3.9,character:"leafy-suburban",population:1000+i,medianAge:40,medianIncome:1500,medianRent:350,price:p.price,
      period:p.price ? "2025-12-31" : null,frequency:p.price ? "A" : null,growth:p.price ? 2 : null,amenityScore:50,elevationM:100,floodPercent:vic ? 4 : 5.5,
      bushfirePercent:6,planningCoverage:98,zone:"res_low",addresses:i ? 0 : 1,analysed:0,linkedPairs:0,sites:i ? 0 : 1};
    db.prepare("INSERT INTO locality VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)").run(p.sal,p.state,p.slug,p.name.toLowerCase()," "+p.name.toLowerCase()+" "+p.state.toLowerCase(),
      JSON.stringify(summary),summary.population,1500,p.price,summary.growth,350,50,100,summary.floodPercent,6,98,summary.addresses);
    const id=Number(db.prepare("SELECT rowid AS id FROM locality WHERE sal=?").get(p.sal).id);
    db.prepare("INSERT INTO geo_index VALUES(?,?,?,?,?)").run(id,p.lon,p.lon+.02,p.lat,p.lat+.02);
    db.prepare("INSERT INTO postcode VALUES(?,?)").run(summary.postcodes[0],p.sal);
    db.prepare("INSERT INTO boundary VALUES(?,?,?)").run(p.sal,shape,shape);
    db.prepare("INSERT INTO profile VALUES(?,?)").run(p.sal,JSON.stringify({
      amenities:{schoolsTotal:3,schoolsGov:2,schoolsCatholic:1,schoolsIndependent:0,supermarketsTotal:1,parksCount:8,librariesCount:1,gpCount:2,pharmacyCount:1,nearestTrainKm:2,
        nearestSecondaryKm:3,nearestSupermarketKm:1,nearestHospitalKm:9,distToCoastKm:80,colesCount:1},
      connectivity:{score:70,tech:"FTTP"},census:{population:summary.population,median_age:40,median_weekly_hhd_income:1500,median_weekly_rent:350,pct_separate_house:90,seifa_irsad_decile_aus:7,pct_flat_apartment:5,
        pct_owned_outright:35,pct_owned_mortgage:41,pct_rented:20,dwelling_count:400,fetched_at:"2026-01-01"},
      council:{lga:vic ? "29999" : "89399",share:1,displayName:vic ? "Fixture Shire" : "Fixture Territory",name:"Fixture",kind:"council",state:p.state,stateCode:p.state,website:"https://council.example"},
      market:p.price ? [["2024-12-31",p.price/1.02,null],["2025-12-31",p.price,2]].map(([period,value,growth])=>({period,value:Math.round(value),source:"vg_vic",licence:"CC-BY-4.0",fetchedAt:"2026-01-01",frequency:"A",preliminary:false,growth})) : [],
      listings:{snapshot_date:"2026-12-01",observed_listings:secrets.listings,source:"shorted_listing_count"},elevation:{sampledCellCount:9,elevationMinM:80,elevationMedianM:100,elevationMaxM:150},
      hazards:{sampledCellCount:9,permanentWaterSharePct:.5,floodPlanningSharePct:summary.floodPercent,bushfireProneSharePct:6,floodSource:vic ? "Vicmap Planning LSIO, FO and SBO" : secrets.flood,bushfireSource:vic ? "Victorian Designated Bushfire Prone Area" : "ACT Bush Fire Prone Area 2026"},
      heat:vic ? {code:p.name,sourceId:"1",treePercent:21,vegetationPercent:50,excessC:5} : null,
      planning:{licence:"CC-BY-4.0",dominantZoneFamily:"res_low",zoningCoveragePct:98,zoneSharesPct:{res_low:90,open_space:8},heritageItemCount:7,heritageSharePct:1,planningInstruments:[vic ? "Fixture Planning Scheme" : secrets.instrument],zoningSource:"Zoning source",heritageSource:"Heritage source"},
      neighbours:i===0 ? ["29992"] : i===1 ? ["29991"] : [],benchmarks:{lotArea:{median:640,count:9}},tolerance:.0001,fallback:false,
    }));
  }
  const put=db.prepare("INSERT INTO map_part VALUES(?,?)");
  for (const state of ["NSW","VIC","QLD","SA","WA","TAS","NT","ACT"]) {
    const part=places.filter(p=>p.state===state).map(p=>{let x=0,y=0;return [p.sal,[square(p).slice(0,-1).flatMap(([lon,lat])=>{const a=Math.round(lon*1e6),b=Math.round(lat*1e6),step=[a-x,b-y];x=a;y=b;return step;})]];});
    put.run(state,gzipSync(JSON.stringify(part)));
  }
  db.prepare("INSERT INTO council VALUES(?,?)").run("29999",JSON.stringify({areaSqkm:9,centroidLat:-37.8,centroidLon:145,displayName:"Fixture Shire",dwellings:900,kind:"council",name:"Fixture",state:"Victoria",stateCode:"VIC"}));
  db.prepare("INSERT INTO parcel VALUES('lot',?)").run(JSON.stringify({type:"Polygon",coordinates:[square(places[0])]}));
  db.prepare("INSERT INTO address VALUES(?,?,1,'29991',?,NULL,'1',?,'3999',145.01,-37.79,'active','none','lot',640,200,1,20,16,180,'1',?,0)")
    .run("00000000-0000-4000-8000-000000000001",null,"1 "+secrets.street,secrets.street,"1 secret lane");
  db.prepare("INSERT INTO issues VALUES('29991','price','2025-12-31','+30.00% year on year')").run();
  const coverage=Object.fromEntries(["population","income","price","rent","flood","bushfire","planning","elevation"].map(k=>[k,Number(db.prepare("SELECT count("+k+") AS n FROM locality").get().n)]));
  db.prepare("INSERT INTO manifest VALUES(?)").run(JSON.stringify({schema:1,createdAt:"2026-12-15T00:00:00Z",sources,geographicLocalities:3,sourceEntries:1,linkedPairs:0,addresses:1,marketRows:4,
    marketLocalities:2,coverage:{...coverage,profilePlanning:3,installed:1},states:{VIC:2,ACT:1},issues:{price:1},installed:{"29991":1},transactions:0,official:{abs_census_2021:3,vg_vic:4,shorted_listing_count:3},excluded:{},mapFormat:"ring-delta-6"}));
  db.close();
  const version=createHash("sha256").update("fixture").digest("hex");
  renameSync(draft,path.join(folder,"releases",version+".sqlite"));
  writeFileSync(path.join(folder,"current.json"),JSON.stringify({active:version}));
  return version;
}

/** A few invented notices, put in through the same steps as real ones. `lib` holds the updates code under test. */
export function news(lib) {
  const today=new Intl.DateTimeFormat("en-CA",{timeZone:"Australia/Sydney",year:"numeric",month:"2-digit",day:"2-digit"}).format(Date.now());
  const db=lib.writer();
  try {
    for (const [id,name,key,items] of [
      ["sro","Fixture revenue office","VIC",[{title:"Fixture notice for the state",url:"https://example.org/state",publishedOn:today,summary:"An invented notice."}]],
      ["maroondah-works","Fixture Shire","LGA:29999",[{title:"Fixture works in the suburb",url:"https://example.org/works",publishedOn:today,places:["29991:MADE UP STREET"]}]],
    ]) {
      const source={id,name,url:"https://example.org/"+id,category:key==="VIC" ? "news" : "works",manual:false,config:"fixture",credit:"Fixture credit {year}. CC BY 4.0.",targets:[lib.resolveTarget(key)]};
      lib.store(db,source,lib.previous(db,source),{rows:lib.batch(source,items),skipped:0});
    }
  } finally { db.close(); }
}
