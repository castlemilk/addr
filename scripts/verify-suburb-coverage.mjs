// Full release audit through the local HTTP transport. Keep this separate from
// browser smoke tests. It reads every summary, profile and detailed boundary.
import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";

const origin=new URL(process.env.APP_URL||"http://127.0.0.1:3008");
assert.ok(["127.0.0.1","localhost","[::1]"].includes(origin.hostname),"Use a local release for verification.");
const start=performance.now();
let release;
const times={profiles:[],boundaries:[]};
async function read(path,category) {
  const target=new URL("/api/v1/suburbs"+path,origin);
  if (release) target.searchParams.set("version",release.version);
  const began=performance.now();
  const response=await fetch(target,{signal:AbortSignal.timeout(30000),redirect:"error"});
  assert.equal(response.status,200,path);
  const data=await response.json();
  if (category) times[category].push(performance.now()-began);
  release??=data.release;
  assert.equal(data.release.version,release.version);
  return data;
}
const localities=new Map(),profiles=new Set(),routes=new Set();
let offset=0;
do {
  const {page,results}=await read("?limit=200&sort=name&offset="+offset);
  assert.equal(page.offset,offset);
  assert.equal(page.total,release.geographicLocalities);
  for (const s of results) {
    const route=s.state+"/"+s.slug;
    assert.ok(!routes.has(route) && /^[A-Z]{2,3}\/[a-z0-9]+(-[a-z0-9]+)*$/.test(route),route);
    assert.ok(!localities.has(s.salCode) && /^[1-8]\d{4}$/.test(s.salCode),s.salCode);
    assert.ok(s.postcodes.length && s.postcodes.every(p=>/^\d{4}$/.test(p)),route);
    routes.add(route);localities.set(s.salCode,s);
  }
  offset=page.nextOffset;
} while (offset!=null);
assert.equal(localities.size,15329);
console.log("Unique geographic profiles and routes",localities.size,release.version);
const coverage=Object.fromEntries(Object.keys(release.coverage).map(k=>[k,0]));
const byState={},sales={},neighbours=new Map();
let markets=0,listings=0,heat=0;
async function check(s) {
  const code=s.salCode;
  const p=await read("/"+code,"profiles");
  assert.deepEqual(p.suburb,s);
  assert.equal(p.census.sal_code,code);
  assert.equal(p.census.population,s.population);
  assert.equal(p.census.median_weekly_hhd_income,s.medianIncome);
  assert.equal(p.census.median_weekly_rent,s.medianRent);
  assert.ok(p.council?.displayName && p.amenities && p.elevation && p.hazards && p.connectivity);
  assert.ok(s.areaKm2>0 && s.bounds[0]<=s.lon && s.lon<=s.bounds[2] && s.bounds[1]<=s.lat && s.lat<=s.bounds[3]);
  for (const value of [s.floodPercent,s.bushfirePercent,s.planningCoverage]) assert.ok(value==null || (value>=0 && value<=100));
  const values={population:s.population,income:s.medianIncome,price:s.price,rent:s.medianRent,
    flood:s.floodPercent,bushfire:s.bushfirePercent,elevation:s.elevationM,planning:s.planningCoverage,
    profilePlanning:p.planning,installed:s.addresses||null};
  for (const [key,val] of Object.entries(values)) if (val!=null) coverage[key]++;
  byState[s.state]=(byState[s.state]??0)+1;
  if (p.listings) {
    assert.ok(p.listings.observed_listings>=3);
    listings++;
  }
  if (p.heat) heat++;
  const series=new Map();
  for (const v of p.market) {
    assert.ok(v.value>0 && v.period>([...series.keys()].at(-1)??""));
    const previous=series.get((Number(v.period.slice(0,4))-1)+v.period.slice(4));
    if (previous!=null) assert.ok(v.growth!=null && Math.abs(v.growth-(v.value/previous-1)*100)<.00501);
    else assert.equal(v.growth,null);
    assert.ok((s.state==="SA" && v.frequency==="Q" && v.source==="vg_sa") ||
      (s.state==="VIC" && v.frequency==="A" && v.source==="vg_vic"));
    series.set(v.period,v.value);
    sales[v.source]=(sales[v.source]??0)+1;
    markets++;
  }
  assert.equal(p.market.at(-1)?.value??null,s.price);
  assert.equal(p.market.at(-1)?.period??null,s.period);
  if (s.population==null || s.medianIncome==null || s.amenityScore==null) assert.equal(p.similar.length,0);
  assert.ok(p.similar.length<=5 && p.similar.every(n=>n.salCode!==code && n.state===s.state));
  for (const n of [...p.similar,...p.neighbours]) assert.deepEqual(localities.get(n.salCode),n);
  neighbours.set(code,new Set(p.neighbours.map(n=>n.salCode)));
  const b=await read("/"+code+"/boundary","boundaries");
  assert.equal(b.salCode,code);assert.deepEqual(b.bounds,s.bounds);
  assert.ok(!b.preview && ["Polygon","MultiPolygon"].includes(b.geometry.type) && b.geometry.coordinates.length);
  profiles.add(code);
}
const queue=localities.values();
let failed=0;
async function worker() {
  for (const s of queue) {
    try {await check(s);}
    catch (error) {
      console.error(s.salCode,s.state,s.name,error.message.slice(0,300));
      if (++failed>10) throw error;
    }
    if (profiles.size && profiles.size%2000===0) console.log("Checked",profiles.size,"profiles and boundaries");
  }
}
await Promise.all([worker(),worker()]);
assert.equal(failed,0);
assert.equal(profiles.size,localities.size);
for (const [sal,links] of neighbours) for (const neighbour of links) assert.ok(neighbours.get(neighbour)?.has(sal),sal);
assert.deepEqual(byState,release.states);
assert.deepEqual(coverage,release.coverage);
assert.equal(markets,release.marketRows);
for (const [key,n] of Object.entries({...sales,listings,heat})) {
  assert.equal(n,release.sources.find(source=>source.id===key)?.count??0,key);
}
const p95=Object.fromEntries(Object.entries(times).map(([key,t])=>[key,Math.round(t.sort((a,b)=>a-b)[Math.floor(.95*t.length)])]));
console.log(JSON.stringify({version:release.version,profiles:profiles.size,boundaries:times.boundaries.length,
  sales,heat,listings,coverage,failed,p95Ms:p95,elapsedSeconds:Math.round((performance.now()-start)/1000)}));
