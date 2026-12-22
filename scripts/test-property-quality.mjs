// Offline synthetic controls for linked lots, quality, independent holdouts and application.
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { load } from "./property-layer-fixtures.mjs";

const {readLinks,identityFor}=load("src/lib/records/links.ts");
const {areaSnapshot}=load("src/lib/explorer/index-read.ts");
const {localRegisterFile}=load("src/lib/register-files.ts");
const {outlineArea,outlineAreas}=load("src/lib/property-layers.ts");
const {combineRows,comparisonCounts,fences}=load("src/lib/records/quality.ts");
const {loadRecord}=load("src/lib/records/client.ts");
const {readQuality,signalsFor}=load("src/lib/records/signals.ts");
const {withRoofHeight,applicationEffect,mapRoof}=load("src/lib/records/application.ts");
const {roofSolid}=load("src/lib/roof-solid.ts");
const {sourceFor,checkId}=load("src/lib/records/types.ts");
const {collectReferences,compareBaseline,freezeBaseline,openBaseline,summarise,eligibleTarget}=load("src/lib/records/benchmark.ts");
const {publicReview}=load("src/lib/records/reviews.ts");
const {resolveApplications,effectiveContext}=load("src/lib/records/effective.ts");
const {surveyItems}=load("src/lib/explorer/geometry.ts");
const {mainRoof}=load("src/lib/explorer/property.ts");
const {sourceReadings}=load("src/lib/records/fields.ts");
const {compareReadings}=load("src/lib/records/comparison.ts");
const uuid="32db808e-1bd3-454c-a020-8512ee05b6e5",peer="vicmap-addr-123";
const address={uuid,id:5,name:"Unit 2, Fake Street",lat:-37,lon:145,suburb:"MOOROOLBARK",state:"VIC",postcode:"3138"};
const partner={...address,uuid:peer,id:123};
const dir=mkdtempSync(join(tmpdir(),"addr-links-"));
const installed=process.env.ADDR_LOCAL_REGISTER_DIR;
try {
  const files=["vicmap","local","geo"].map(name=>join(dir,name+".sqlite"));
  const run=(index,sql)=>{
    const db=new DatabaseSync(files[index]);
    try {db.exec(sql);} finally {db.close();}
  };
  const outline=JSON.stringify({type:"Polygon",coordinates:[[[144,-38],[146,-38],[146,-36],[144,-36],[144,-38]]]});
  const schema=`CREATE TABLE record(uuid,address_id,full_address,lat,lon,state,suburb,property_ids);
    CREATE TABLE property(id,surface);
    CREATE TABLE surface(id,geometry);
    INSERT INTO property VALUES (88,77);
    INSERT INTO surface VALUES (77,'${outline}');`;
  run(0,schema+`INSERT INTO record VALUES('${peer}',123,'${partner.name}',-37,145,'VIC','MOOROOLBARK','[88]');
    CREATE TABLE official(pfi,number,street,unit,active,numbered,inside_boundary,title,government_property);
    INSERT INTO official VALUES (123,1,'Fake','2',1,1,1,'${address.name}',88);
    CREATE TABLE local_link(local_uuid,local_id,full_address,lat,lon,reason,pfi);
    INSERT INTO local_link VALUES ('${uuid}',5,'${address.name}',-37,145,'name_and_property',123);`);
  run(1,schema+`INSERT INTO record VALUES ('${uuid}',5,'${address.name}',-37,145,'VIC','MOOROOLBARK','[88]');`);
  run(2,`CREATE TABLE addresses(uuid,id,full_address,lat,lon,state,suburb,postcode,number,street,unit);
    INSERT INTO addresses VALUES ('${uuid}',5,'${address.name}',-37,145,'VIC','MOOROOLBARK','3138',1,'Fake','2');`);
  const index=readLinks(files);
  const linked=identityFor(address,index);
  for (const entries of [index,new Map()]) {
    const outside=identityFor({...address,status:"address_point_outside"},entries);
    assert.equal(outside.state,"review");assert.equal(outside.reason,"address_point_outside");assert(!outside.peer);
  }
  assert.equal(linked.state,"linked");
  assert.equal(linked.peer.uuid,peer);
  assert.equal(identityFor(partner,index).peer.uuid,uuid);
  assert.equal(identityFor({...partner,lon:144.99},index).state,"review");
  assert.equal(identityFor(address,index,"wrong").reason,"source_mismatch");
  const localRow={...address,siteGroup:linked.siteGroup,value:0};
  const peerRow={...partner,siteGroup:linked.siteGroup,value:1};
  const [row]=combineRows([localRow],[peerRow],index,"width",new Map());
  assert(row.siteGroup && row.siteGroup===linked.siteGroup);
  for (const bad of [undefined,"b".repeat(32)]) {
    for (const inputs of [[[localRow],[{...peerRow,siteGroup:bad}]],[[{...localRow,siteGroup:bad}],[{...peerRow,siteGroup:bad}]]]) {
      const separate=combineRows(...inputs,index,"width",new Map());
      assert.equal(separate.length,2);
      assert(separate.every(r=>r.reason==="index_mismatch" && !r.siteGroup));
    }
  }
  assert.deepEqual(row.differences,[{key:"metric.width",unit:"m",local:0,district:1}]);
  assert(!signalsFor(row,new Map()).signals.includes("missing"));
  const height={key:"roof.height",unit:"m",local:4.807,district:5.542};
  const heights=new Map([[uuid,height]]);
  const both=combineRows([localRow],[peerRow],index,"width",heights);
  assert.equal(both.length,1);
  assert.equal(both[0].differences.length,2);
  assert.deepEqual(comparisonCounts(both,"width",heights),[
    {key:"metric.width",compared:1,conflicts:1},{key:"roof.height",compared:1,conflicts:1},
  ]);
  heights.set(uuid,{...height,district:4.8072});
  const limited=combineRows([localRow],[{...peerRow,value:null}],index,"width",heights);
  assert.deepEqual(comparisonCounts(limited,"width",heights),[
    {key:"metric.width",compared:0,conflicts:0},{key:"roof.height",compared:1,conflicts:0},
  ]);
  assert.equal(comparisonCounts(limited,"width").length,1);
  assert.equal(limited[0].differences.length,0);
  const apart=combineRows([address],[{...partner,id:124}],index,"width",new Map());
  assert.equal(apart.length,2);
  assert(apart.every(r=>r.state==="review" && !r.peerUuid));
  assert.equal(combineRows([address],[],index,"width",new Map())[0].reason,"index_mismatch");
  function held(reason) {
    const result=readLinks(files);
    assert.equal(result.has(peer),false);
    assert.equal(result.get(uuid).identity.reason,reason);
  }
  run(0,"UPDATE official SET unit='3'");held("source_mismatch");
  run(0,"UPDATE official SET unit='2';UPDATE record SET lon=148");held("pin_review");
  run(0,"UPDATE record SET lon=145;UPDATE local_link SET reason='position_conflict'");held("position_conflict");
  run(0,"UPDATE local_link SET reason='linked'");held("source_mismatch");
  run(0,"UPDATE local_link SET reason='name_and_property'");
  run(1,"UPDATE surface SET geometry='{}'");held("different_site");
  run(0,"INSERT INTO local_link SELECT 'other',6,'Other',lat,lon,reason,pfi FROM local_link");held("ambiguous_link");
  // Outline identity works outside Victoria without enabling state-specific releases.
  const {propertyMapping}=load("src/lib/property-register.ts");
  const {createHash}=await import("node:crypto");
  files.push(join(dir,"nsw.sqlite"));
  run(3,schema+`
    INSERT INTO record VALUES ('${uuid}',5,'${address.name}',-37,145,'NSW','ULTIMO','["NSW:8"]');
    INSERT INTO property VALUES ('NSW:8',77);
    CREATE TABLE footprint(id,geometry,source);
    CREATE TABLE intersection(footprint,surface,share,supported);
    ALTER TABLE property ADD COLUMN source TEXT;
    CREATE TABLE source(id,provider,date,url,sha256,bounds);`);
  const nsw=propertyMapping({...address,state:"NSW",suburb:"ULTIMO",full_address:address.name},files[3]);
  assert.equal(nsw.surfaceKey,createHash("sha256").update(outline).digest("hex"));
  assert.equal(nsw.street,undefined);assert.equal(nsw.elevation,undefined);
  run(3,`UPDATE record SET property_ids='["NSW:8","NSW:9"]'`);
  assert.equal(propertyMapping({...address,full_address:address.name},files[3]).surfaceKey,undefined);
  process.env.ADDR_LOCAL_REGISTER_DIR=dir;
  assert.equal(localRegisterFile(),join(dir,"current.sqlite"));
  await assert.rejects(()=>areaSnapshot("buildings","MOOROOLBARK"),{code:"ERR_SQLITE_ERROR"});
  new DatabaseSync(localRegisterFile()).close();
  const staged=new DatabaseSync(join(dir,"explore.sqlite"));
  try {
    staged.exec(`PRAGMA user_version=1;
      CREATE TABLE metadata(key,value);
      INSERT INTO metadata VALUES('register','null'),('streets','null'),('survey','null');
      CREATE TABLE address(id,uuid,name,lat,lon,surface,suburb,metrics);
      INSERT INTO address VALUES(5,'test-staged','Unit 2',-37,145,1,'MOOROOLBARK','{"buildings":2}');`);
    const snapshot=await areaSnapshot("buildings","MOOROOLBARK");
    assert.equal(snapshot.rows.length,1);
    assert.equal(snapshot.rows[0].uuid,"test-staged");
    assert.equal(snapshot.rows[0].value,2);
    staged.exec(`UPDATE metadata SET value='"unavailable"' WHERE key='register'`);
    await assert.rejects(()=>areaSnapshot("buildings","MOOROOLBARK"),/Source changed/);
  } finally {staged.close();}
} finally {
  if (installed===undefined) delete process.env.ADDR_LOCAL_REGISTER_DIR;
  else process.env.ADDR_LOCAL_REGISTER_DIR=installed;
  rmSync(dir,{recursive:true,force:true});
}

// In units of 0.0001 degrees, the first part has area 16 minus a hole of
// area 1 and the other part has area 2. Both share one centroid scale.
const rect=(x,y,w,h)=>[[x,y],[x+w,y],[x+w,y+h],[x,y+h],[x,y]].map(([a,b])=>[145+a/1e4,-38+b/1e4]);
const parcel={type:"MultiPolygon",coordinates:[[rect(0,0,4,4),rect(1,1,1,1)],[rect(0,10,2,1).reverse()]]};
const scale=(111320/1e4)**2*Math.cos((-38+(16*2-1.5+2*10.5)/17/1e4)*Math.PI/180);
assert(Math.abs(outlineArea(parcel)-17*scale)<1e-6,"area should use the register's centroid latitude");
const components=outlineAreas(parcel);
assert.equal(components.length,2);
assert(Math.abs(components[0]-15*scale)<1e-6 && Math.abs(components[1]-2*scale)<1e-6);
assert.equal(components[0]+components[1],outlineArea(parcel));
assert(Math.abs(outlineArea({...parcel,coordinates:[...parcel.coordinates].reverse()})-17*scale)<1e-6);
assert.equal(outlineArea({type:"Polygon",coordinates:[]}),null);
assert.equal(outlineArea({type:"Polygon",coordinates:[rect(0,0,1,1).slice(0,-1)]}),null);

assert.equal(fences(Array(19).fill(0)),undefined);
assert.equal(fences(Array(21).fill(10)),undefined);
assert.deepEqual(fences(Array.from({length:21},(_,i)=>i)),{lower:-10,upper:30});
const fetchPrior=globalThis.fetch;
try {
  const row={uuid,lon:145,lat:-37,groupId:"one"};
  const reply=(offset,nextOffset,item,version="one")=>Response.json({version,metric:"width",suburb:"MOOROOLBARK",addresses:2,
    page:{total:2,offset,nextOffset},rows:[item]});
  const run=(page)=>{
    globalThis.fetch=async url=>String(url).includes("offset=1") ? page() : reply(0,1,row);
    return readQuality("MOOROOLBARK","width",new AbortController().signal,()=>{});
  };
  await assert.rejects(run(()=>reply(1,null,row)),/Duplicate/);
  await assert.rejects(run(()=>reply(1,null,row,"two")),/Incomplete/);
  await assert.rejects(run(()=>reply(1,null,{...row,groupId:"two"})),/Duplicate address/);
  await assert.rejects(run(()=>reply(1,null,{...row,groupId:"two",uuid:peer,state:"linked",peerUuid:uuid})),/Duplicate address/);
  await assert.rejects(run(()=>reply(1,null,{...row,groupId:"two",uuid:peer,lat:181})),/Invalid address/);
  assert.equal((await run(()=>reply(1,null,{...row,uuid:peer,groupId:"two"}))).rows.length,2);
  const a={key:"roof.height",version:"a".repeat(32),dimension:"roofs"};
  const b={...a,key:"roof.width",version:"b".repeat(32)};
  const first={address,version:"a".repeat(32),fieldwork:"connected",readings:[a],page:{offset:0,total:2,nextOffset:1}};
  const last={...first,readings:[b],page:{offset:1,total:2,nextOffset:null}};
  const pages=(one,two)=>{
    globalThis.fetch=async url=>Response.json(String(url).includes("offset=1") ? two : one);
    return loadRecord(uuid,new AbortController().signal,false,true,"roofs");
  };
  assert.deepEqual((await pages(first,last)).readings,[a,b]);
  await assert.rejects(pages({...first,address:partner},last),/address/i);
  for (const changed of [{address:{...address,lon:146}},{readings:[a]},{readings:[{...b,version:a.version}]},
    {page:{offset:0,total:2}},{page:{offset:1,total:3}},{fieldwork:"unavailable"}]) {
    await assert.rejects(pages(first,{...last,...changed}),/record|property data/i);
  }
} finally {globalThis.fetch=fetchPrior;}

const building={height:8,eaveHeight:3,ridgeHeight:5,roofType:"gabled",ridgeAngle:0,
  ringMeters:[[-6,-4],[6,-4],[6,4],[-6,4]],widthMeters:12,depthMeters:8,centroid:{lon:145,lat:-37}};
const roof={building,source:"Synthetic roof"};
const parent=roofSolid(building);
assert(parent);
const edited=withRoofHeight(roof,6.5,parent.measurements.peak);
assert.equal(roofSolid(edited.building).measurements.peak,6.5);
assert.equal(edited.building.eaveHeight,4.5);
assert.equal(building.height,8);
for (const invalid of [0,1,Infinity,151]) assert(!withRoofHeight(roof,invalid,5));
assert(!withRoofHeight(roof,6.5,7));
assert.equal(applicationEffect({key:"metric.planningOverlap"},"4"),"record");
assert.equal(applicationEffect({key:"metric.width"},"0"),"metric");
assert.equal(applicationEffect({key:"trees.xyz.height",kind:"number",unit:"m"},"6"),"record");
const pin={...address,full_address:address.name};
const context={selected:roof,data:{address:pin,items:[mainRoof(pin,roof)],metrics:{},saved:[],sources:[],photos:[],warnings:[],street:[]}};
const fields=sourceReadings(address,context);
const field=fields.find(f=>f.key==="roof.height");
const app={approvedRevision:2};
const metadata={value:"6.5",action:"correct",method:"survey",observedOn:"2025-03-01",evidence:"PRIVATE",share:true,application:app};
const check={id:checkId(field),revision:3,adapter:"addr-fact",projectId:"property-data",status:"approved",source:sourceFor(address,field),
  tags:["applied:"+uuid],metadata};
const changes=(items)=>resolveApplications({context,address,fields},items,{state:"single"},new AbortController().signal);
const active=await changes([check]);
assert.equal(active[0].applied.value,"6.5");
assert(!JSON.stringify(active[0].applied).includes("PRIVATE"));
assert.equal(mapRoof(roof,pin,{...field,applied:active[0].applied}).building.height,6.5);
const moved={...roof,building:{...building,centroid:{lat:-37,lon:145.04}}};
assert.equal(mapRoof(moved,pin,{...field,applied:active[0].applied}),moved);
for (const items of [[check,check],[{...check,status:"in_review"}],[{...check,source:{...check.source,original:"9"}}],
  [{...check,metadata:{...metadata,share:false}}],[{...check,metadata:{...metadata,application:{approvedRevision:3}}}],
  [{...check,metadata:{...metadata,application:{...app,peerUuid:peer}}}]]) assert.deepEqual(await changes(items),[]);

// A historical Vicmap return shares its dimension with a present-day
// crown. Only the crown and the current strip measurement change in Explorer.
{
  const survey=surveyItems([{ufi:1123,lat:address.lat,lon:address.lon,height:4,radius:2}],true,pin);
  const tree={label:"Tree crown",key:"oak",group:"trees",kind:"tree",rings:[building.ringMeters],height:7,source:"Selected tree scan"};
  const input={data:{...context.data,address:{...pin,suburb:"TEST"},items:[...survey,tree],metrics:{streetTrees:4,width:8}}};
  const readings=sourceReadings(address,input);
  const picked=readings.filter(r=>["metric.width","metric.streetTrees"].includes(r.key) || r.key.endsWith(".height"));
  assert.equal(picked.length,4);
  const list=picked.map(r=>({...check,id:checkId(r),source:sourceFor(address,r),metadata:{...metadata,value:"5"}}));
  const port=process.env.ADDR_FIELDWORK_PORT;
  try {
    process.env.ADDR_FIELDWORK_PORT="8123";
    globalThis.fetch=async()=>Response.json({items:list});
    const result=await effectiveContext(input,new AbortController().signal);
    assert.deepEqual(result.data.items.map(i=>i.height),[4,5]);
    assert.deepEqual(result.data.metrics,{streetTrees:4,width:5});
    assert.deepEqual(input.data.items.map(i=>i.height),[4,7]);
    assert.equal(input.data.metrics.width,8);
    assert.deepEqual(result.data.applied.map(a=>a.effect).sort(),["feature","metric","record","record"]);
    assert.equal(eligibleTarget(readings.find(r=>r.key==="metric.streetTrees")),false);
  } finally {
    globalThis.fetch=fetchPrior;
    if (port==null) delete process.env.ADDR_FIELDWORK_PORT; else process.env.ADDR_FIELDWORK_PORT=port;
  }
}

const site="a".repeat(32);
const record={address,readings:[field],fieldwork:"connected",identity:{state:"single",siteGroup:site}};
const held={...check,tags:["holdout"],metadata:{...metadata,application:undefined,independent:true,share:false}};
// An inconsistent reply must never expose a private measurement. Either
// signal is enough to reject it, even with a public approval and application.
for (const invalid of [{...check,tags:[...check.tags,"holdout"]},{...check,metadata:{...metadata,independent:true}}]) {
  assert.equal(publicReview(address,field,invalid),undefined);
  assert.deepEqual(await changes([invalid]),[]);
}
const inputs=new Map([[uuid,record]]);
const {rows}=collectReferences([held],inputs);
assert.equal(rows.length,1);
assert.equal(collectReferences([check],inputs).rows.length,0);
assert.equal(collectReferences([held,held],inputs).rows.length,0);
assert.throws(()=>compareReadings(record,record),/changed/);
const snapshot=await freezeBaseline("Release A",rows);
for (const fieldwork of ["unavailable","unknown",undefined]) {
  const inaccessible=new Map([[uuid,{...record,fieldwork}]]);
  const offline=collectReferences([held],inaccessible);
  const rerun=compareBaseline(snapshot,[held],inaccessible);
  assert.equal(offline.rows.length,0);
  assert.equal(rerun.scores.length,0);
  assert.match(offline.excluded[0].reason,/Review status/);
  assert.deepEqual(offline.excluded,rerun.excluded);
}
const sourceOnly=new Map([[uuid,{...record,fieldwork:"disabled"}]]);
assert.equal(collectReferences([held],sourceOnly).rows.length,1);
assert.equal(compareBaseline(snapshot,[held],sourceOnly).scores.length,1);
assert.doesNotMatch(JSON.stringify(snapshot),/PRIVATE|evidence|agentReviews|annotations|geometry/);
assert.deepEqual(await openBaseline(JSON.parse(JSON.stringify(snapshot))),snapshot);
await assert.rejects(openBaseline({...snapshot,name:"other"}),/Invalid/);
const score=(change,checks=[held],identity=record.identity)=>compareBaseline(snapshot,checks,
  new Map([[uuid,{...record,identity,readings:[{...field,version:"e".repeat(32),...change}]}]]));
const secondVersion = "e".repeat(32);
const independentPeer = {...held,id:"fact-"+secondVersion,source:{...held.source,uuid:peer,version:secondVersion}};
const twoSources = new Map(inputs);
twoSources.set(peer,{...record,address:{...address,uuid:peer}});
const duplicateAfterFreeze = compareBaseline(snapshot,[held,independentPeer],twoSources);
assert.equal(duplicateAfterFreeze.scores.length,0, "a later approval for the same site cannot disambiguate frozen truth");
assert.equal(duplicateAfterFreeze.excluded[0].reason,"Duplicate site and field");
assert.equal(compareBaseline(snapshot,[held,{...independentPeer,status:"in_review"}],twoSources).scores.length,1);
assert.equal(score({original:"   "}).scores.length,0);
assert.equal(score({original:"0xdead"}).scores.length,0);
const run=score({original:"6"});
assert.equal(run.summary[0].before.mae,1.5);
assert.equal(run.summary[0].after.mae,.5);
assert.equal(run.summary[0].after.bias,-.5);
assert.equal(run.summary[0].delta,-1);
assert.equal(score({original:"0"}).scores.length,1);
for (const rejected of [score({unit:"cm"}),score({original:undefined}),score({applied:{value:"6.5"}}),
  score({},[{...held,revision:4}]),score({},[held],{state:"single",siteGroup:"b".repeat(32)})]) {
  assert.equal(rejected.summary.length,0);
  assert.equal(rejected.excluded.length,1);
}
assert.equal(summarise([...run.scores,{...run.scores[0],key:"metric.built",unit:"%"}]).length,2);
console.log("Property identity, quality pages, closed roof application and frozen evaluations passed.");

// Independent field visits are selected by lot, never by local database id.
{
  const {sampleSites}=load("src/lib/records/measurement-sites.ts");
  const {selectSites,readTransfer,transfer,savedFieldList,keepFieldList,inspectFieldList}=load("src/lib/records/field-list.ts");
  const {saveMeasurementCopy,clearMeasurementCopy,measurementDrafts,scanMeasurementDrafts}=load("src/lib/records/measurement-drafts.ts");
  const hash=n=>n.toString(16).padStart(32,"0");
  const row=(i,extra={})=>({siteGroup:hash(i),uuid:"vicmap-addr-"+i,groupId:"g"+i,name:"Address "+i,
    lat:-37,lon:145,state:"single",value:0,...extra});
  const source=[row(1),row(2),row(3),row(4),row(5),row(6,{value:undefined}),row(7,{siteGroup:hash(2)}),
    row(8,{state:"review"}),row(9,{siteGroup:undefined}),row(10,{value:undefined,peerValue:0,peerUuid:uuid,peerName:"Peer",state:"linked"})];
  const grade=source.map((r,i)=>({...r,value:[2,2,8,3,8,9,12,1,0,8][i]}));
  const photo=source.map((r,i)=>({...r,value:i===2 ? undefined : 0}));
  const batch=sampleSites(source,grade,photo);
  assert.deepEqual(batch.counts,{shared:1,partial:1,flat:1,slope:2});
  assert.deepEqual(batch.rows.map(r=>r.siteGroup),[2,3,1,5,10].map(hash));
  assert.equal(batch.rows.at(-1).uuid,uuid);
  assert.deepEqual(batch.rows[0].members,["vicmap-addr-2","vicmap-addr-7"]);
  assert.deepEqual(sampleSites([...source].reverse(),grade,[...photo].reverse()),batch);
  for (const change of [{uuid:peer},{siteGroup:hash(12)},{state:"review"},{lat:0},{groupId:"g2"}]) {
    assert.throws(()=>sampleSites(source,[{...grade[0],...change},...grade.slice(1)],photo),/groups changed/);
  }
  const payload={suburb:"MOOROOLBARK",metric:"width",version:hash(55),...batch,page:{total:5,offset:0,limit:12,nextOffset:null}};
  const signal=new AbortController().signal;
  const run=data=>{
    globalThis.fetch=async()=>Response.json(data);
    return selectSites("width",new Set(["vicmap-addr-7"]),signal);
  };
  try {
    assert.deepEqual((await run(payload)).map(t=>t.site),[3,1,5,10].map(hash));
    for (const change of [{suburb:"OTHER"},{metric:"strip"},{version:"bad"},{counts:{...batch.counts,shared:0}},
      {rows:batch.rows.slice(1)},{page:{...payload.page,offset:1}},{rows:[batch.rows[1],...batch.rows.slice(1)]}]) {
      await assert.rejects(run({...payload,...change}),/Incomplete/);
    }
    const seq=Array.from({length:13},(_,i)=>({siteGroup:hash(i),uuid:"vicmap-addr-"+(i+100),
      members:["vicmap-addr-"+(i+100)],stratum:"shared"}));
    const first={...payload,page:{limit:12,offset:0,total:13,nextOffset:12},counts:{shared:13,partial:0,flat:0,slope:0},rows:seq.slice(0,12)};
    const next={...first,page:{...first.page,offset:12,nextOffset:null},rows:seq.slice(12)};
    const paged=last=>{
      globalThis.fetch=async url=>{
        assert(!url.includes("vicmap-addr-"));
        if (!url.includes("offset=12")) return Response.json(first);
        assert(url.includes("version="+first.version));
        return Response.json(last);
      };
      return selectSites("width",new Set(seq.slice(0,12).map(r=>r.uuid)),signal);
    };
    assert.deepEqual(await paged(next),[{site:hash(12),uuid:seq[12].uuid}]);
    await assert.rejects(paged({...next,version:hash(80)}),/Incomplete/);
    await assert.rejects(paged({...next,rows:[seq[0]]}),/Incomplete/);
  } finally {globalThis.fetch=fetchPrior;}
  const storage=new Map();
  const fake={getItem:key=>storage.get(key)??null,setItem:(key,value)=>storage.set(key,value),removeItem:key=>storage.delete(key),
    get length(){return storage.size;},key:i=>[...storage.keys()][i]};
  const original=Object.getOwnPropertyDescriptors(globalThis);
  for (const key of ["localStorage","sessionStorage"]) Object.defineProperty(globalThis,key,{configurable:true,value:fake});
  try {
    fake.setItem("fieldwork.api.url","https://example.invalid");
    const {draftKey,writeDraft}=load("src/lib/annotations/drafts.ts");
    const {hasPropertyDraft,propertyCopy,inspectPropertyDrafts,reservedDraftIds,newCheck}=load("src/lib/records/checks.ts");
    const {recordWorkspace,sameWorkspace,removeDamagedCopy}=load("src/lib/records/device.ts");
    const target={uuid,site:hash(18),version:hash(24)};
    const list={metric:"width",suburb:"MOOROOLBARK",visits:[{...target,name:"Private address"}]};
    const file={schema:"addr-field-list-v1",metric:"width",targets:[target]};
    assert.deepEqual(transfer(list),file);
    for (const bad of [[],{...file,name:"guess"},{...file,metric:"grade"},{...file,targets:[]},
      {...file,targets:[target,target]},{...file,targets:[{...target,value:5}]},{...file,targets:[{...target,uuid:"../x"}]}]) {
      assert.throws(()=>readTransfer(bad),/Invalid field list/);
    }
    const draft={...target,address:"Private address",label:"Width",revision:0,savedAt:"2026-12-14T10:00:00Z",
      value:"0",method:"site",observedOn:"2026-12-14",evidence:"Private note"};
    fake.setItem("fieldwork.draft.workspace","org-a");keepFieldList(list);saveMeasurementCopy(draft);
    assert.deepEqual(measurementDrafts(),[draft]);assert.deepEqual(savedFieldList(),list);
    assert.throws(()=>keepFieldList(list),/another tab/);
    const newer={...draft,value:"1"};
    saveMeasurementCopy(newer,draft);
    assert.throws(()=>clearMeasurementCopy(draft),/another tab/);
    assert.throws(()=>saveMeasurementCopy(draft,draft),/another tab/);
    const scope=recordWorkspace();
    const normal=newCheck(address,field);
    const raw=writeDraft(normal,0);
    assert.equal(propertyCopy(normal.id).raw,raw);
    assert.deepEqual(inspectPropertyDrafts().drafts.map(d=>d.item),[JSON.parse(JSON.stringify(normal))]);
    assert(hasPropertyDraft(normal.id));
    assert.deepEqual(reservedDraftIds(),new Set([normal.id,checkId(draft)]));
    for(const change of [{metadata:null},{metadata:{...normal.metadata,evidence:{}}},{tags:[23]},
      {annotations:[{geometry:{type:"LineString",coordinates:[]}}]},{source:null},{id:"fact-"+hash(232)}]){
      const bad=JSON.stringify({...JSON.parse(raw),item:{...normal,...change}});
      fake.setItem(draftKey(normal.id),bad);
      const damaged=propertyCopy(normal.id).damaged;
      assert.equal(damaged.raw,bad);
      assert(reservedDraftIds().has(normal.id));
      assert.equal(inspectPropertyDrafts().damaged.length,1);
      removeDamagedCopy(damaged);
      assert(!hasPropertyDraft(normal.id));
    }
    const broken=draftKey("measurement-"+hash(425));
    fake.setItem(broken,'{"partial":');
    const {drafts,damaged}=scanMeasurementDrafts();
    assert.deepEqual(drafts,[newer]);assert.equal(damaged.length,1);
    assert.throws(()=>measurementDrafts(),/unreadable/);
    assert(reservedDraftIds().has("fact-"+hash(425)));
    assert.throws(()=>keepFieldList({...list,suburb:""},list),/Invalid/);
    const listKey=draftKey("field-list");
    fake.setItem(listKey,'{"metric":1}');
    const recovery=inspectFieldList().damaged;
    assert.equal(recovery.raw,'{"metric":1}');
    assert.throws(()=>keepFieldList(list),/unreadable field list/);
    for(const group of ["org-b","legacy"]) {
      fake.setItem("fieldwork.draft.workspace",group);
      assert(!sameWorkspace(scope));
      assert.throws(()=>removeDamagedCopy(recovery),/changed/);
      assert.throws(()=>removeDamagedCopy(damaged[0]),/changed/);
      assert.deepEqual(measurementDrafts(),[]);assert.equal(savedFieldList(),undefined);
    }
    fake.setItem("fieldwork.draft.workspace","org-a");
    assert(sameWorkspace(scope));
    removeDamagedCopy(recovery);assert.equal(savedFieldList(),undefined);
    keepFieldList(list);
    assert.throws(()=>removeDamagedCopy(recovery),/changed/);
    fake.setItem(broken,"updated");
    assert.throws(()=>removeDamagedCopy(damaged[0]),/changed/);
    removeDamagedCopy(scanMeasurementDrafts().damaged[0]);
    assert.deepEqual(measurementDrafts(),[newer]);clearMeasurementCopy(newer);
    keepFieldList(undefined,list);assert.deepEqual(measurementDrafts(),[]);assert.equal(savedFieldList(),undefined);
  } finally {
    for(const key of ["localStorage","sessionStorage"]) {
      if (original[key]) Object.defineProperty(globalThis,key,original[key]);else delete globalThis[key];
    }
  }
}
console.log("Field list grouping, paging, private transfers, workspace isolation, damaged drafts and concurrent edits passed.");
