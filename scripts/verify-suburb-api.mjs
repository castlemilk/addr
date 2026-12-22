// Read-only acceptance against a local Connect-Go property service.
// Enumerate every installed identity, then measure a bounded, warm mixed load.
import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
const origin=new URL(process.env.APP_URL||"http://127.0.0.1:3008");
assert.ok(["127.0.0.1","localhost","[::1]"].includes(origin.hostname),"Use a local release for verification.");
const local="32db808e-1bd3-454c-a020-8512ee05b6e5",alias="vicmap-addr-50999467",unit="5d231741-7bdc-40ae-9645-de8db2bb10e8";
async function request(path,status=200,body) {
  const url=new URL(path,origin);
  const response=await fetch(url,{signal:AbortSignal.timeout(30000),...(body && {method:"POST",body:JSON.stringify(body),
    headers:{"Content-Type":"application/json","Connect-Protocol-Version":"1"}})});
  assert.equal(response.status,status,path);
  assert.match(response.headers.get("cache-control")||"",/no-store/);
  return response.json();
}
const read=(path,status)=>request("/api/v1/"+path,status);
const rpc=(method,body)=>request("/property.v1.PropertyService/"+method,200,body);
const installed=await read("suburbs?coverage=installed&limit=200");
const {release,results}=installed;
const {version}=release;
assert.match(version,/^[a-f0-9]{64}$/);
assert.equal(release.geographicLocalities,15329);
assert.ok(results.length>=19 && results.length===release.coverage.installed);
assert.equal(Object.values(release.states).reduce((a,b)=>a+b),15329);
assert.ok(release.sources.every(s=>s.attribution && s.licence && s.vintage && s.sha256.length===64));
assert.ok(!release.sources.some(s=>s.id==="vg_nsw" || /portal/i.test(s.id)));
const browse=await read("suburbs?q=3138");
assert.equal(browse.results[0].salCode,"21755");
for (const q of ["3138 Mooroolbark","Mooroolbark 3138","21755 VIC"]) {
  assert.equal((await read("suburbs?q="+encodeURIComponent(q))).results[0].salCode,"21755",q);
}
for (const [q,state] of [["VIC","VIC"],["New South Wales","NSW"]]) {
  const results=await read("suburbs?q="+encodeURIComponent(q));
  assert.equal(results.page.total,release.states[state]);
  assert.ok(results.results.every(s=>s.state===state));
}
const dup=await read("suburbs?q=Richmond");
for (const state of ["VIC","NSW"]) assert.ok(dup.results.some(s=>s.state===state && s.name==="Richmond"));
const profile=await read("suburbs/21755?version="+version);
assert.equal(profile.suburb.population,23059);
const history=profile.market.find(m=>m.period==="2025-12-31");
assert.equal(history.value,880000);assert.equal(history.growth,2.33);
assert.ok(profile.market.every(m=>m.source==="vg_vic" && m.frequency==="A" && m.licence==="CC-BY-4.0"));
assert.ok(profile.neighbours.length && profile.similar.length);
assert.ok(profile.suburb.floodPercent>0 && profile.suburb.bushfirePercent>0 && profile.suburb.planningCoverage===100);
assert.ok(profile.planning.heritageSharePct>0 && profile.council.displayName.includes("Yarra Ranges"));
const perth=await read("suburbs/51230");
assert.equal(perth.planning,null);
assert.equal(perth.suburb.planningCoverage,null);
assert.equal(perth.suburb.price,null);
assert.equal((await read("suburbs/51230/properties")).page.total,0);
const detail=await read("suburbs/21755/boundary"),preview=await read("suburbs/21755/boundary?preview=true");
assert.ok(JSON.stringify(preview.geometry).length<JSON.stringify(detail.geometry).length);
assert.deepEqual(preview.bounds,detail.bounds);
const compare=await read("compare/suburbs?codes=21755,51230");
assert.equal(compare.samePeriod,false);
const selection=await read("suburbs/21755/properties?selected="+alias+"&locate=true");
assert.equal(selection.selected.id,50999467);
assert.equal(selection.selected.peerUuid,local);
assert.equal(selection.selected.uuid,alias);
assert.ok(selection.page.offset>0 && selection.results.some(a=>a.uuid===local));
assert.ok(selection.selectedLot && selection.nearby.sites>0);
const dock=await read("suburbs/20766/properties?pin="+unit+"&selected="+unit+"&locate=true");
assert.equal(dock.selected.unit,"1309");
assert.equal(dock.selected.number,"241");
assert.equal(dock.selected.atPin,dock.page.total);
assert.ok(dock.page.total>=540 && dock.results.some(a=>a.uuid===unit));
const property=await read("properties/"+local+"?includeHistory=true");
assert.equal(property.address.id,29790);
assert.ok(Math.abs(property.elevation.gradePercent-9.73)<.01);
assert.ok(property.planning && property.planning.percent===0);
assert.ok(property.history.captures.length>=2 && property.serviceAreas.areas.length>=4);
assert.match(JSON.stringify(property.serviceAreas.areas),/Yarra Valley Water/);
const model=await read("properties/"+local+"/model?includeSun=true&rainMm=30");
assert.ok(Math.abs(model.measurements.surfaceM2-377.62)<.1 && model.sunlight.facets.length===11);
assert.equal(property.roof.heightM,model.measurements.peakM);
assert.ok(Math.abs(property.roof.heightM-4.807)<.01);
assert.equal(model.eaveHeightM,2.7);
assert.equal(property.roof.facts.find(f=>f.name==="Eaves").value,model.eaveHeightM);
const valuation=await read("properties/"+local+"/valuation");
const comparables=await read("properties/"+local+"/comparables");
assert.deepEqual(valuation.evidence,comparables);
if (!release.sources.some(s=>s.id==="transactions")) {
  assert.equal(valuation.available,false);
  assert.equal(valuation.lowAud,null);assert.equal(valuation.highAud,null);
  assert.equal(valuation.validation,null);assert.equal(comparables.results.length,0);
  assert.match(comparables.reasons.join(" "),/No authorised/);
}
const criteria={salCode:"21755",streetName:"Cambridge Road",minLotM2:1200,maxLotM2:1500,
  minFrontageM:30,minDepthM:35,maxGrade:10,maxCoveragePercent:20,minRemainingM2:1000,zoneCode:"GRZ1",planningCode:"DDO8"};
const sites=await read("sites?"+new URLSearchParams(criteria));
assert.equal(sites.totals.sites,1);
const site=sites.results[0],screen=site.screening;
assert.ok(site.addresses.some(a=>a.uuid===alias));
assert.ok(screen.remainingM2>=1000 && screen.depthM>=35 && screen.coveragePercent<=20);
assert.ok(screen.adjoining.some(s=>s.label.includes("29 CAMBRIDGE") && s.combinedM2>3000));
const paired=await read("sites?salCode=21755&minCombinedM2=3000&limit=2");
assert.ok(paired.nextCursor && paired.results.every(s=>s.screening.adjoining[0].combinedM2>=3000));
const second=await read("sites?"+new URLSearchParams({salCode:"21755",minCombinedM2:"3000",limit:"2",cursor:paired.nextCursor}));
assert.ok(second.results.every(s=>!paired.results.some(a=>a.key===s.key)));
const corner=await read("sites?corner=candidate&limit=10");
assert.ok(corner.results.length && corner.results.every(s=>s.screening.cornerCandidate));
assert.ok((await read("sites?heritage=mapped&limit=1")).totals.sites>0);
assert.ok((await read("sites?flood=planning&limit=1")).totals.sites>0);
for (const [path,status] of [
  ["suburbs/21755?version="+"0".repeat(64),422],["suburbs/21755/properties?pin="+unit,404],
  ["suburbs/21755/properties?locate=true",400],["suburbs/21755/properties?street=BAD&selected="+local+"&locate=true",404],
  ["suburbs?limit=201",400],["suburbs?measure=price&measure=rent",400],["suburbs?min=5&max=2",400],
  ["suburbs?bbox=180,0,-180,1",400],["suburbs/19999",404],["compare/suburbs?codes=21755,21755",400],
  ["sites?salCode=20766",422],["sites?minLotM2=200&maxLotM2=100",400],
  ["sites?minCombinedM2=3001&cursor="+encodeURIComponent(paired.nextCursor),400],
]) await read(path,status);

// Protobuf JSON omits default scalars and nil fields. Compare semantic values.
const common={sal:"21755",version};
for (const [method,args,expected,project] of [
  ["SearchSuburbs",{q:"3138",version},browse,v=>v.results.map(s=>s.salCode)],
  ["GetSuburbProfile",common,profile,v=>v.market.map(m=>[m.period,m.value])],
  ["GetSuburbBoundary",{...common,preview:true},preview,v=>v.geometry],
  ["ListSuburbProperties",{...common,selected:alias,locate:true},selection,v=>[v.selected.uuid,v.selected.peerUuid,v.page.offset]],
  ["CompareSuburbs",{codes:"21755,51230",version},compare,v=>v.results.map(s=>s.salCode)],
  ["GetPropertyComparables",{key:local,version},comparables,v=>[v.uuid,v.reasons,v.method]],
  ["GetPropertyValuation",{key:local,version},valuation,v=>[v.evidence.uuid,!!v.available,v.confidence]],
  ["QuerySites",criteria,sites,v=>[v.salCode,v.results[0].key,v.results[0].screening.remainingM2]],
]) {
  const value=await rpc(method,args);
  assert.deepEqual(project(value),project(expected),method);
  if (method!=="QuerySites") assert.equal((value.release??value.evidence.release).version,version);
}
console.log("Verified all seven RPCs, QuerySites, stale pins, unavailability and Cambridge Road.");
const identities=new Set();
let canonical=0;
for (const suburb of results) {
  let offset=0;
  do {
    const page=await read("suburbs/"+suburb.salCode+"/properties?limit=200&offset="+offset+"&version="+version);
    assert.equal(page.release.version,version);
    assert.equal(page.page.total,suburb.addresses);
    assert.equal(page.page.offset,offset);
    assert.equal(page.results.length,Math.min(200,suburb.addresses-offset));
    for (const a of page.results) {
      assert.ok(a.uuid && a.explore.includes(a.uuid) && a.name && a.street);
      for (const id of [a.uuid,a.peerUuid].filter(Boolean)) {
        assert.ok(!identities.has(id),"duplicate "+id);
        identities.add(id);
      }
      canonical++;
    }
    offset=page.page.nextOffset;
  } while(offset!=null);
}
assert.equal(canonical,release.addresses);
assert.equal(identities.size,release.sourceEntries);
console.log("Enumerated",results.length,"suburbs,",canonical,"addresses,",identities.size,"unique register identities.");
const workload=["suburbs?q=3138","suburbs?q=Richmond","suburbs?state=VIC&measure=price&limit=20",
  "suburbs/21755","suburbs/21755/boundary?preview=true","suburbs/21755/properties?street=CAMBRIDGE%20ROAD&q=27",
  "suburbs/20766/properties?pin="+unit,"compare/suburbs?codes=21755,20766","properties/"+alias+"/valuation"];
const samples=[];
for (const route of workload) await read(route);
const start=performance.now();
const concurrency=4;
await Promise.all(Array.from({length:concurrency},async(_,worker)=>{
  for(let i=0;i<45;i++){
    const route=workload[(worker+i)%workload.length],t=performance.now();
    const result=await read(route);
    assert.equal((result.release??result.evidence.release).version,version);
    samples.push(performance.now()-t);
  }
}));
samples.sort((a,b)=>a-b);
const percentile=p=>Math.round(samples[Math.ceil(samples.length*p)-1]);
console.log(JSON.stringify({version,concurrency,requests:samples.length,errors:0,requestsPerSecond:Math.round(1000*samples.length/(performance.now()-start)),
  p50Ms:percentile(.5),p95Ms:percentile(.95),p99Ms:percentile(.99),maxMs:percentile(1)}));
