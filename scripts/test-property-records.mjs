// Offline contract tests. All inputs, including reviewer notes, are synthetic.
import assert from "node:assert/strict";
import { load } from "./property-layer-fixtures.mjs";

const { checkId, sourceFor, valueError, formatReading } = load("src/lib/records/types.ts");
const { featureIdentity } = load("src/lib/records/identity.ts");
const { savedAnalysisFacts } = load("src/lib/records/saved.ts");
const { readingPage } = load("src/lib/records/page.ts");
const { importSnapshot, matchesSource } = load("src/lib/records/snapshot.ts");
const { addressCoverage, coverageTotals, indexChecks, hasGap } = load("src/lib/records/coverage.ts");
const { publicReview, reviewedFields } = load("src/lib/records/reviews.ts");
const { modelEntries, nearestEntry } = load("src/lib/records/locations.ts");

const address={uuid:"example-unit",name:"Unit 1, Example",lon:145,lat:-37};
const feature={kind:"tree",group:"trees",key:"photo-asset-1",label:"Tree 1"};
const {prefix}=featureIdentity(feature);
assert(!prefix.includes("photo-asset"));
assert.notEqual(prefix,featureIdentity({...feature,key:"photo-asset-2"}).prefix);
assert.equal(prefix,featureIdentity({...feature,label:"Translated"}).prefix);
const scans = [{scene_id:"private image",object_id:"private object A",sub_kind:"garage",area_m2:31},
  {scene_id:"private image",object_id:"private object B",sub_kind:"garage",area_m2:31}];
const scanRows = structures=>savedAnalysisFacts({structures,solar:{count:0},pool:{}});
const ordered = scanRows(scans);
assert.equal(ordered.length,2);
assert.notEqual(ordered[0].recordKey,ordered[1].recordKey);
assert.deepEqual(ordered.map(row=>row.name),["Garage 1","Garage 2"]);
assert.deepEqual(ordered,scanRows([...scans].reverse()));
assert.deepEqual(ordered.map(r=>r.recordKey),scanRows(scans.map(s=>({...s,area_m2:35}))).map(r=>r.recordKey));
assert.doesNotMatch(JSON.stringify(ordered),/private/);
const legacy = scanRows([{sub_kind:"shed",area_m2:0},{sub_kind:"shed",area_m2:null}]);
assert(legacy.some(f=>f.value===0 && f.unit==="m²"));
assert(legacy.some(f=>f.value==="Possible" && !f.unit));
const field={key:prefix+".height",version:"f".repeat(32),kind:"number",unit:"m",minimum:0,maximum:90,original:"5",
  subject:"Tree 1",dimension:"trees",label:"Height",source:"Imagery",geometry:{type:"Point",coordinates:[145,-37]}};
assert.equal(formatReading(field,"0"),"0 m");
assert.equal(formatReading({...field,kind:"boolean"},"false"),"No");
for (const value of ["-1","99","1e309","  ","not a number","0x11","NaN","01"]) assert(valueError(field,value));
for (const value of ["0","0.1","90","1e-7"]) assert(!valueError(field,value));
assert(valueError({...field,kind:"integer"},"1.5"));

const metadata={action:"correct",share:true,value:"4.81",method:"site",observedOn:"2025-01-30",
  evidence:"private log",reference:{id:"private link"}};
const item={id:checkId(field),adapter:"addr-fact",projectId:"property-data",source:sourceFor(address,field),
  metadata,status:"approved",revision:2,notes:"private note",tags:["owner:private owner"],actor:"private reviewer",
  annotations:[{notes:"private mark",geometry:{type:"Point",coordinates:[145.01,-37],properties:{name:"private details"}}}]};
const safe=publicReview(address,field,item);
assert.deepEqual(safe,{geometry:{type:"Point",coordinates:[145.01,-37]},confirmed:false,
  value:"4.81",method:"site",observedOn:"2025-01-30",revision:2});
assert.doesNotMatch(JSON.stringify(safe),/private/);
assert.equal(field.original,"5");
assert.deepEqual(sourceFor(address,{...field,reviewed:safe}),item.source);
assert(matchesSource(address,field,{...item.source,geometry:{coordinates:[145,-37],type:"Point"}}));
assert(!matchesSource(address,field,{...item.source,geometry:{coordinates:[145,-38],type:"Point"}}));
assert(!matchesSource(address,field,{...item.source,unit:"cm"}));
assert(!matchesSource(address,field,{...item.source,original:"6"}));
assert(!matchesSource({...address,uuid:"unit-two"},field,item.source));
for (const change of [{projectId:"other"},{id:"different"},{status:"in_review"},{revision:1},{status:"rejected"},
  {source:{...item.source,geometry:{type:"Point",coordinates:[145.001,-37]}}}]) {
  assert(!publicReview(address,field,{...item,...change}));
}
for (const change of [{share:false},{action:"plan"},{action:"flag"},{action:"confirm"},{value:"-1"},{method:"hidden"}]) {
  assert(!publicReview(address,field,{...item,metadata:{...metadata,...change}}));
}
assert(!publicReview({...address,uuid:"unit-two"},field,item));
assert(!publicReview(address,{...field,source:"New source"},item));
assert(!publicReview(address,{...field,original:"6"},item));
assert(!publicReview(address,{...field,version:"e".repeat(32)},item));

const file={
  address:{...address,id:1,suburb:"Suburb",state:"VIC",postcode:"1234",notes:"private"},
  dimensions:[{id:"trees",name:"Trees",total:2,measured:99,reviewed:2,internal:"private"}],
  page:{offset:0,total:2,nextOffset:null},version:"2".repeat(32),
  readings:[{...field,original:"0",reviewed:safe,notes:"private",geometry:item.annotations[0].geometry},
    {...field,key:prefix+".width",version:"c".repeat(32),original:undefined,
      geometry:{type:"Polygon",coordinates:[[[145,-37],[145,-38],[144,-38],[145,-37]]]}}],
};
const portable=importSnapshot(file);
assert.equal(portable.readings[0].original,"0");
assert(!portable.readings[0].reviewed);
assert(!portable.readings[1].original);
assert.deepEqual(portable.dimensions,[{id:"trees",name:"Trees",total:2,measured:1,reviewed:0}]);
assert.doesNotMatch(JSON.stringify(portable),/private/);
const blank = portable.readings[1];
const filled = {...item,id:checkId(blank),source:sourceFor(portable.address,blank),tags:["correct"],
  metadata:{...metadata,value:"0",share:false}};
const withAnswers = indexChecks(portable,[filled,item]);
assert.equal(withAnswers.current.size,1,"a saved check with a different original value must not count");
assert(withAnswers.conflicts.has(item.id));
assert(!hasGap(portable.readings[0],new Map()));
assert(!hasGap(blank,withAnswers.current),"an approved private zero fills a blank");
const complete = addressCoverage(portable,withAnswers.current);
assert.deepEqual(complete.groups[0],{id:"trees",name:"Trees",source:1,filled:1,open:0});
for (const change of [{status:"in_review"},{status:"rejected"},{tags:["flag"]},{source:{...filled.source,unit:"ft"}}]) {
  assert(hasGap(blank,indexChecks(portable,[{...filled,...change}]).current));
}
const other = addressCoverage({...portable,address:{...portable.address,uuid:"unit-two"}},new Map());
const totals = coverageTotals([complete,other]);
assert.deepEqual(totals[0],{id:"trees",name:"Trees",source:2,filled:1,open:1,
  addresses:[{uuid:"unit-two",name:portable.address.name,count:1}]});
for (const change of [{page:{offset:0,total:3,nextOffset:2}},{address:null},{dimensions:[...file.dimensions,...file.dimensions]},
  {dimensions:[{...file.dimensions[0],total:1}]},{readings:[null,field]},{readings:[field,field]}]) {
  assert.throws(()=>importSnapshot({...file,...change}),/property record|dimension|duplicate field/);
}
for(const change of [{version:field.version},{key:field.key},{minimum:"0"},{minimum:90,maximum:30},{unit:{}},
  {geometry:{type:"Point",coordinates:[181,0]}},{geometry:{type:"LineString",coordinates:[[0,1]]}},
  {geometry:{type:"Polygon",coordinates:[[[0,0],[1,0],[1,1],[0,1]]]}},
  {geometry:{type:"Polygon",coordinates:[[[0,0],[1,1],[2,2],[0,0]]]}}]) {
  assert.throws(()=>importSnapshot({...file,readings:[field,{...file.readings[1],...change}]}),/duplicate field|geometry/);
}

const prior=process.env.ADDR_FIELDWORK_PORT;
const orig=globalThis.fetch;
try {
  delete process.env.ADDR_FIELDWORK_PORT;
  assert.equal(await reviewedFields(address,[field]),"disabled");
  process.env.ADDR_FIELDWORK_PORT="1234/extra";
  assert.equal(await reviewedFields(address,[field]),"unavailable");
  process.env.ADDR_FIELDWORK_PORT="18238";
  let calls=0;
  globalThis.fetch=async (url,options)=>{
    const target=new URL(url);
    assert.equal(target.origin,"http://127.0.0.1:18238");
    assert.equal(target.searchParams.get("tag"),"address:example-unit");
    assert.equal(target.searchParams.get("status"),"approved");
    assert.equal(options.redirect,"error");
    assert.equal(options.credentials,"omit");
    calls++;
    return Response.json({items:[item],nextCursor:"cycle"});
  };
  assert.equal(await reviewedFields(address,[field]),"unavailable");
  assert.equal(calls,2);
  assert(!field.reviewed,"an incomplete listing must not publish a partial result");
  globalThis.fetch=async()=>Response.json({items:[item]});
  assert.equal(await reviewedFields(address,[field]),"connected");
  assert.deepEqual(field.reviewed,safe);
} finally {
  globalThis.fetch=orig;
  if (prior === undefined) delete process.env.ADDR_FIELDWORK_PORT;
  else process.env.ADDR_FIELDWORK_PORT=prior;
}

const omitted=readingPage([field],{reviewedOnly:true});
assert.equal(omitted.page.total,1);
assert(!omitted.readings[0].geometry && !omitted.readings[0].reviewed.geometry);
assert.equal(field.reviewed.geometry.type,"Point");
const many=Array.from({length:40},(_,i)=>({...field,key:"f"+i,geometry:{type:"LineString",
  coordinates:Array(8000).fill([145.12345678,-37.12345678])}}));
const page=readingPage(many,{includeGeometry:true,limit:4096});
assert(page.page.nextOffset>0 && page.page.nextOffset<many.length);
const more=readingPage(many,{includeGeometry:true,offset:page.page.nextOffset,limit:4096});
assert.equal(more.readings[0].key,"f"+page.readings.length);
assert.equal(matchWaterEntry("true")?.metres,0);
assert(!matchWaterEntry("false"));
function matchWaterEntry(value) {
  const entries=modelEntries([{...field,key:"entry.1",dimension:"runoff"},{...field,key:"entry.2",dimension:"runoff",
    geometry:{type:"Point",coordinates:[145.1,-37]}}]);
  return nearestEntry(entries,value,field.geometry);
}
console.log("Property record identities, privacy, stale approvals, incomplete pages, geometry bounds and observation matching passed.");
