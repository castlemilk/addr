// Always runs the small examples. --register writes results for verify_pin_checks.py.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { load } from "./property-layer-fixtures.mjs";

const {checkPin}=load("src/lib/pin-check.ts");
const {nearbyFrame}=load("src/lib/explorer/nearby.ts");
const {districtAlternative,localConflict}=load("src/lib/mooroolbark.ts");
const {localMercator}=load("src/lib/local-mercator.ts");
const origin={lon:145,lat:-38};
const xy=(x,y)=>[origin.lon+x/1000,origin.lat+y/1000];
const square=(x,y,side)=>[xy(x,y),xy(x+side,y),xy(x+side,y+side),xy(x,y+side),xy(x,y)];
const lot={type:"Polygon",coordinates:[square(-1,-1,2)]};
const position=(x,y)=>({lon:xy(x,y)[0],lat:xy(x,y)[1]});
const measure=(x,y,shape=lot)=>checkPin(position(x,y),[shape]);
assert.equal(checkPin(origin,[]),undefined);
assert.equal(checkPin(origin,[lot,lot]),undefined);
assert.equal(checkPin({...origin,lat:NaN},[lot]),undefined);
for (const coordinates of [[],[[]],[[xy(1,1),xy(1,2),xy(1,3),xy(1,1)]],
  [square(0,0,1).slice(1)],[[xy(0,0),xy(1,0),[1,NaN],xy(0,0)]]]){
  assert.equal(measure(0,0,{type:"Polygon",coordinates}),undefined);
}
assert.equal(measure(0,0,{type:"Point",coordinates:xy(0,0)}),undefined);
assert.equal(measure(0,0).relation,"inside");
assert.equal(measure(0,1).relation,"boundary");
assert.equal(measure(1,1).relation,"boundary");
assert.equal(measure(0,1).edgeDistanceM,0);
// A submillimetre separation can round to zero, but still has a side.
assert.equal(measure(1.000001,0).edgeDistanceM,0);
assert.equal(measure(1.000001,0).relation,"outside");
assert.equal(measure(.999999,0).relation,"inside");
const courtyard={type:"Polygon",coordinates:[...lot.coordinates,square(-.2,-.2,.4)]};
assert.equal(measure(0,0,courtyard).relation,"outside");
assert.equal(measure(.2,0,courtyard).relation,"boundary");
assert.equal(measure(.3,0,courtyard).relation,"inside");
assert.deepEqual(measure(.3,0,courtyard).nearestEdge,position(.2,0));
assert.deepEqual(measure(2,2).nearestEdge,position(1,1));
const parts={type:"MultiPolygon",coordinates:[courtyard.coordinates,[square(2,-.5,1)]]};
assert.equal(measure(0,0,parts).relation,"outside");
assert.equal(measure(2.4,0,parts).relation,"inside");
assert.deepEqual(measure(1.8,0,parts).nearestEdge,position(2,0));

// A site can sit entirely outside the search. The fitted labelled positions
// must stay on screen while the true search radius stays at 120 m.
const address=position(0,3.2);
const frame=localMercator(address);
const items=[{group:"lot",rings:lot.coordinates.map(ring=>ring.map(p=>frame.project(...p)))}];
const pinCheck={...checkPin(address,[lot]),vicmapAlternative:{address:origin}};
for(const [w,h] of [[282,356],[675,536]]){
  const source={address,items,pinCheck};
  const off=nearbyFrame(source,false,120,w,h);
  const fit=nearbyFrame(source,true,120,w,h);
  assert(!off.expanded && !off.other && !off.nearest && !off.site.length);
  assert(fit.expanded && fit.scale<off.scale && fit.site.length===1);
  assert.deepEqual(fit.project([address.lon,address.lat]),fit.pin);
  for(const [x,y] of [fit.other,fit.nearest,...fit.site.flat(2).map(fit.project)]){
    assert(Math.abs(x)<=w/2-20 && Math.abs(y)<=h/2-46);
  }
  assert(Math.abs(fit.pin[1])+120*fit.scale<=h/2-46);
  assert.deepEqual(fit.other,fit.project([145,-38]));
}

// Treat the district register as evidence about another record. A matching
// street name alone must never redirect the local lookup.
const dir=mkdtempSync(path.join(tmpdir(),"addr-pin-"));
try{
  const file=path.join(dir,"district.sqlite");
  const local={...address,uuid:"local",id:3,unit:"UNIT 4",number:"2",street:"TEST ROAD",
    full_address:"Unit 4 2 TEST ROAD, Mooroolbark VIC 3138",suburb:"Mooroolbark",state:"VIC",postcode:"3138"};
  const geometry=JSON.stringify(lot);
  const hash=createHash("sha256").update(geometry).digest("hex");
  const candidate=(change={},title="VIC:5",key=hash)=>districtAlternative({...local,...change},title,key,file);
  assert.equal(candidate(),undefined);
  const db=new DatabaseSync(file);
  try {
    db.exec(`
      CREATE TABLE local_link(local_uuid,local_id,full_address,lat,lon,pfi,reason);
      CREATE TABLE official(pfi,unit,number,street,title,government_property,active,numbered,inside_boundary);
      CREATE TABLE record(address_id,uuid,full_address,lat,lon,state,suburb,property_ids);
      CREATE TABLE property(id,surface);
      CREATE TABLE surface(id,geometry);
      INSERT INTO official VALUES (5,'UNIT 4','2','TEST ROAD','4/2 TEST ROAD MOOROOLBARK 3138','VIC:5',1,1,1);
      INSERT INTO record VALUES (5,'vicmap-addr-5','4/2 TEST ROAD MOOROOLBARK 3138',-38,145,'VIC','MOOROOLBARK','["VIC:5"]');
      INSERT INTO property VALUES ('VIC:5',1);
    `);
    db.prepare("INSERT INTO local_link VALUES (?,?,?,?,?,NULL,'position_conflict')")
      .run(local.uuid,local.id,local.full_address,local.lat,local.lon);
    db.prepare("INSERT INTO surface VALUES (1,?)").run(geometry);
    const other=candidate();
    assert.equal(other.address.uuid,"vicmap-addr-5");
    db.exec("CREATE TABLE addresses(id,uuid,unit,number,street,suburb,state,postcode,full_address,lat,lon)");
    db.prepare("INSERT INTO addresses VALUES (?,?,?,?,?,?,?,?,?,?,?)").run(local.id,local.uuid,local.unit,local.number,
      local.street,local.suburb,local.state,local.postcode,local.full_address,local.lat,local.lon);
    const reverse=(patch={})=>localConflict({...other.address,unit:local.unit,street:local.street,number:local.number,...patch},db,file);
    assert.deepEqual({...reverse()},local);
    assert.equal(reverse({unit:null}),undefined);
    assert.equal(reverse({number:"3"}),undefined);
    assert.equal(reverse({street:"OTHER STREET"}),undefined);
    db.exec("INSERT INTO addresses SELECT 9,'second',unit,number,street,suburb,state,postcode,full_address,lat,lon FROM addresses");
    assert.equal(reverse().uuid,local.uuid);
    db.exec("INSERT INTO local_link SELECT 'second',9,full_address,lat,lon,NULL,'position_conflict' FROM local_link");
    assert.equal(reverse(),undefined,"A second conflict must not select a local record automatically");
    db.exec("DELETE FROM local_link WHERE local_uuid='second'");
    assert(other.separationM>350 && other.separationM<360);
    assert.equal(other.edgeDistanceM,checkPin(origin,[lot]).edgeDistanceM);
    for(const change of [{unit:null},{unit:"UNIT 1"},{uuid:"other"},{number:"2B"},{full_address:"changed"},
      {lat:address.lat+.00001},{state:"NSW"},{postcode:"3000"}])assert.equal(candidate(change),undefined);
    assert.equal(candidate({},"VIC:6"),undefined);
    assert.equal(candidate({},"VIC:5","changed"),undefined);
    for(const [sql,reset] of [
      ["UPDATE official SET active=0","UPDATE official SET active=1"],
      ["UPDATE official SET inside_boundary=0","UPDATE official SET inside_boundary=1"],
      ["UPDATE official SET numbered=0","UPDATE official SET numbered=1"],
      ["UPDATE record SET lat=-37.998","UPDATE record SET lat=-38"],
      ["UPDATE record SET uuid='vicmap-addr-2'","UPDATE record SET uuid='vicmap-addr-5'"],
      ["UPDATE local_link SET reason='ambiguous_name'","UPDATE local_link SET reason='position_conflict'"],
      [`UPDATE record SET property_ids='["VIC:5","VIC:6"]'`,`UPDATE record SET property_ids='["VIC:5"]'`],
      ["INSERT INTO official SELECT * FROM official","DELETE FROM official WHERE rowid=2"],
    ]) {
      db.exec(sql);
      assert.equal(candidate(),undefined,sql);
      db.exec(reset);
    }
    assert.deepEqual(candidate(),other);
  }finally{ db.close(); }
}finally{ rmSync(dir,{recursive:true,force:true}); }

if (process.argv.includes("--register")){
  const results={};
  for (const name of ["current.sqlite","mooroolbark/current.sqlite"]){
    const db=new DatabaseSync(path.join("data/property-register",name),{readOnly:true});
    try{
      for(const row of db.prepare(`SELECT r.uuid,r.lon,r.lat,s.geometry FROM record r
        JOIN property p ON p.id IN (SELECT value FROM json_each(r.property_ids))
        JOIN surface s ON s.id=p.surface GROUP BY r.address_id
        HAVING count(DISTINCT s.id)=1 AND count(p.id)=json_array_length(r.property_ids)`).iterate()){
        assert(!Object.hasOwn(results,row.uuid));
        results[row.uuid]=checkPin(row,[JSON.parse(row.geometry)]);
      }
    }finally{ db.close(); }
  }
  process.stdout.write(JSON.stringify(results));
}else{
  console.log("Checked inside, outside, holes, near-boundary pins, fitted plans, missing and ambiguous district matches.");
}
