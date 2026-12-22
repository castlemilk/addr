// Synthetic lookup contracts run without a release. --register also follows
// real local and district identities through the native SQLite snapshots.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mkdtempSync, mkdirSync, renameSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";
import * as three from "three";

const require = createRequire(import.meta.url);

const root = process.cwd();
const bundle = buildSync({
  stdin: { contents: ["address-matches","address-details","address-catalogue","geo-engine",
    "property-roof","map-estimates/catalogue","property-layers"]
    .map(name => 'export * from "./src/lib/' + name + '"').join("\n"), resolveDir: root },
  platform: "node", format: "cjs", packages: "external", bundle: true, write: false,
}).outputFiles[0].text;
function load() {
  const out = { exports: {} };
  new Function("module","exports","require",bundle)(out,out.exports,name => name === "three" ? three : require(name));
  return out.exports;
}
const query = (address,addressUuid,other={}) => new URLSearchParams({address,addressUuid,...other});
const dir = mkdtempSync(path.join(tmpdir(),"addr-lookup-"));
try {
  process.chdir(dir);
  mkdirSync("data/property-register/mooroolbark",{ recursive: true });
  const writeLocal = (name, id) => {
    const db = new DatabaseSync(name);
    db.exec(`CREATE TABLE addresses (id INTEGER, uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon);
      INSERT INTO addresses VALUES (${id},'local-one',NULL,'27','CAMBRIDGE ROAD','Mooroolbark','VIC','3138','27 CAMBRIDGE ROAD',-37.8,145.3),
        (2,'local-two','UNIT 1309','241','HARBOUR ESPLANADE','Docklands','VIC','3008','Unit UNIT 1309 241 HARBOUR ESPLANADE',-37.85,144.9),
        (3,'local-three',NULL,'188-190','HULL ROAD','Mooroolbark','VIC','3138','188-190 HULL ROAD',-37.81,145.32);`);
    db.close();
  };
  writeLocal("data/australia_geo.db",1);
  const db = new DatabaseSync("data/property-register/mooroolbark/current.sqlite");
  db.exec(`CREATE TABLE local_link(pfi,local_id,local_uuid,full_address,lat,lon);
    INSERT INTO local_link VALUES(10,1,'local-one','27 CAMBRIDGE ROAD',-37.8,145.3);
    CREATE TABLE official(pfi,active,numbered,unit,number,street);
    INSERT INTO official VALUES(10,1,1,NULL,'27','CAMBRIDGE ROAD'),(1,1,1,NULL,'32','SHELDON AVENUE'),
      (12,1,1,NULL,'21','SHELDON AVENUE'),(13,1,1,NULL,'21','SHELDON AVENUE'),
      (14,0,1,NULL,'42','SHELDON AVENUE'),(15,1,0,NULL,NULL,'SHELDON AVENUE');
    CREATE TABLE record AS SELECT pfi AS address_id,'vicmap-addr-'||pfi AS uuid,
      number||' '||street||' MOOROOLBARK 3138' AS full_address,
      -37.79 AS lat,145.32 AS lon,'VIC' AS state,'Mooroolbark' AS suburb FROM official;`);
  db.close();

  const { addressCatalogue, addressSuggestions: search, resolveAddress, closestAddresses, districtNearby,
    coordinateQuery, includeDistrict, combineMatches, sameAddressLabel, addressPartsForLookup, addressMapLabel, canopyView } = load();
  const all = addressCatalogue();
  assert.equal(all.rows.length,6);
  assert.equal(search("27 Cambridge Rd")[0].uuid,"local-one");
  assert.equal(search("32 Sheldon Ave, Mooroolbark VIC 3138")[0].uuid,"vicmap-addr-1");
  assert.equal(search("1309/241 Harbour")[0].id,2);
  assert.equal(search("Unit 1309 241 Harbour")[0].id,2);
  assert.equal(addressPartsForLookup(search("1309/241 Harbour")[0].title).street,"Unit 1309 241 HARBOUR ESPLANADE");
  assert.equal(search("188–190 Hull Rd")[0].id,3);
  assert.equal(addressMapLabel({unit:"UNIT 4",number:"29"}),"4/29");
  assert.equal(addressMapLabel({unit:"UNIT 1",number:"21-25"}),"1/21-25");
  assert.equal(addressMapLabel({unit:"A facility",number:"5"}),undefined);
  const unit={unit:"UNIT 18",number:"66-74",street:"BRICE AVENUE",full_address:"Unit UNIT 18 66-74 BRICE AVENUE, Mooroolbark VIC 3138",
    suburb:"Mooroolbark",state:"VIC",postcode:"3138"};
  const slash={...unit,full_address:"18/66-74 BRICE AVENUE MOOROOLBARK 3138",suburb:"MOOROOLBARK"};
  assert(sameAddressLabel(unit,slash));
  for(const change of [{unit:"UNIT 1"},{unit:null},{number:"66"},{suburb:"Croydon"},{street:"BRICE ROAD"}])
    assert(!sameAddressLabel(unit,{...slash,...change}));
  assert.equal(search("42 Sheldon").length,0);
  assert(search("32 Sheldno Ave")[0].suggestion);
  assert(search("27 Cambrdge Rd")[0].suggestion);
  assert(!search("27 Cambridge Rd")[0].suggestion);
  assert.equal(search("1308/241 Harbour").length,0);
  assert(!combineMatches("ZZZghost",[],[{type:"place",title:"Zzzz Best Tees",id:12}]).length);
  assert.equal(search("constructor").length,0);
  assert.equal(search("21 Sheldon").filter(a=>a.ambiguous).length,2);
  assert.equal(resolveAddress(query(1,"vicmap-addr-1")).district,true);
  assert.equal(resolveAddress(query(1,"local-one")).district,false);
  assert.equal(resolveAddress(query(1,"vicmap-addr-13")).status,404);
  assert.equal(resolveAddress(query(1,"local-one",{addressName:"32 SHELDON"})).status,409);
  assert.equal(resolveAddress(query(-1,"local-one")).status,400);
  assert.equal(resolveAddress(query(1,"../bad")).status,400);
  assert.equal(coordinateQuery("-37.89, 190"),"invalid");
  assert.equal(coordinateQuery("1309/241 Harbour"),null);
  const point=coordinateQuery("(-37.79, 145.32)");
  assert.deepEqual(point,{lat:-37.79,lon:145.32});
  const district=districtNearby(point,100,10);
  assert.equal(district.length,3);
  const address={...resolveAddress(query(1,"local-one")).address,distance_meters:27};
  const local={address,nearby_addresses:[address],place:{name:"Cafe"}};
  const reverse=includeDistrict(local,district);
  assert.equal(reverse.address.uuid,"vicmap-addr-1");
  assert.equal(reverse.formatted_title,"Cafe");
  assert.equal(closestAddresses([address],district,5).length,4);
  assert.equal(includeDistrict(local,[{...district[0],distance_meters:400}]),local);
  assert(!canopyView("test").includes("address="));
  const alternative={type:"address",title:"27 CAMBRIDGE ROAD",id:1};
  assert(combineMatches("27 Cambrdge",[],[alternative])[0].suggestion);
  assert(!combineMatches("29 Cambrdge",[],[alternative]).length);
  assert(!combineMatches("27 Victoria",[],[alternative]).length);
  assert.equal(combineMatches("32 Sheldon",search("32 Sheldon"),[alternative]).length,1);
  writeLocal("data/new.db",20);
  renameSync("data/new.db","data/australia_geo.db");
  assert.equal(resolveAddress(query(1,"local-one")).address.id,20);
  assert.equal(addressCatalogue().extra.length,4,"a stale local link cannot hide a district row");
  console.log("Lookup contracts passed ranges, units, aliases, shared points, nearby ranking, reindexing and source conflicts.");
} finally {
  process.chdir(root);
  rmSync(dir,{recursive:true,force:true});
}

if (process.argv.includes("--register")) {
  const { addressCatalogue, addressSuggestions: search, resolveAddress, addressDetails, districtNearby,
    includeDistrict, reverseGeocode, propertyRoof, mapCatalogue }=load();
  const all=addressCatalogue();
  assert.equal(new Set(all.rows.map(r=>r.address.uuid)).size,all.rows.length);
  assert.equal(search("27 Cambridge Road")[0].uuid,"32db808e-1bd3-454c-a020-8512ee05b6e5");
  assert.match(search("188–190 Hull Rd")[0].title,/^188-190 HULL ROAD/);
  assert.match(search("1309/241 Harbour")[0].title,/1309 241 HARBOUR ESPLANADE/);
  for(const q of ["Unit 18 66-74 Brice Ave","18/66-74 Brice Avenue"]){
    const options=search(q);
    assert.equal(options.length,2);
    assert(options.every(r=>r.ambiguous && r.sharedBoundary));
    assert.equal(options.find(r=>r.id===26296).preview.pinCheck.relation,"outside");
    assert.equal(options.find(r=>r.id===172867007).preview.pinCheck.relation,"inside");
  }
  const [hit]=search("32 Sheldon Ave");
  assert.equal(hit.uuid,"vicmap-addr-50998190");
  assert(hit.preview.parcel && hit.preview.buildings);
  assert.equal(Math.round(hit.preview.plotArea),865);
  assert.equal(hit.preview.stripWidth,3.75);
  const pin=includeDistrict(reverseGeocode(hit.lat,hit.lon),districtNearby(hit,300,60));
  assert.equal(pin.address.uuid,hit.uuid);
  assert.equal(pin.address.distance_meters,0);
  const { address,district }=resolveAddress(query(hit.id,hit.uuid));
  const { mapping }=await addressDetails(address,true,district);
  const roof=propertyRoof(address,[],mapping.aerialRoof,mapping.outlines);
  assert.equal(roof.building.areaM2.toFixed(1),"155.9");
  assert(!propertyRoof(address,[],{...mapping.aerialRoof,addressUuid:"wrong"},mapping.outlines));
  const links=mapCatalogue(hit,[]).links;
  assert(links.some(r=>r.uuid===hit.uuid && r.scene===roof.aerial.photo.scene && r.object_id===roof.aerial.objectId));
  const overlaps=search("21 Sheldon");
  assert(overlaps.length >= 3 && overlaps.every(a=>a.ambiguous));
  const shared=overlaps.filter(a=>a.uuid.startsWith("vicmap-addr-"));
  assert.equal(shared.length,2);
  assert(shared.every(a=>a.sharedBoundary));
  assert(!overlaps.find(a=>!a.uuid.startsWith("vicmap-addr-")).sharedBoundary);
  const titles=[];
  for (const match of shared) {
    const { address }=resolveAddress(query(match.id,match.uuid));
    const profile=await addressDetails(address,true,true);
    assert.equal(profile.pin.count,3);
    assert(!profile.mapping.aerialRoof);
    titles.push(profile.mapping.propertyIds[0]);
  }
  assert.notEqual(titles[0],titles[1]);
  console.log(JSON.stringify({local:all.localCount,additional:all.extra.length,selected:pin.address.full_address,
    plans:search("").filter(r=>r.preview).length,nearbyLinks:links.length,sharedTitles:titles}));
}
