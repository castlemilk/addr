// Exercise the generated Connect-ES client against a running Go server or the
// same-origin app proxy. The browser workflow and MCP checks use the GET binding.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";
import { Code, createPromiseClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";

const require = createRequire(import.meta.url);
const out = { exports: {} };
const bundle = buildSync({
  entryPoints: ["src/gen/property/v1/property_connect.ts"],
  bundle: true, platform: "node", format: "cjs", packages: "external", write: false,
});
new Function("module", "exports", "require", bundle.outputFiles[0].text)(out, out.exports, require);
const { PropertyService } = out.exports;
const baseUrl = process.env.APP_URL || "http://127.0.0.1:3008";
const contract = require("../internal/property/openapi.json");
const catalog = require("../src/gen/property/v1/catalog.json");
const key = "32db808e-1bd3-454c-a020-8512ee05b6e5";
const methods = Object.fromEntries(Object.entries(PropertyService.methods).map(([method, {name}]) =>
  [`/${PropertyService.typeName}/${name}`, method]));
assert.deepEqual(catalog.operations.map(op => op.procedure).sort(), Object.keys(methods).sort());

async function checkSuburbs(client) {
  const query = { postcode: "3138", state: "VIC" };
  const sal = "21755", codes = sal + ",51230";
  let suburbs;
  try {
    suburbs = await client.searchSuburbs(query);
  } catch (error) {
    if (error.code !== Code.Unavailable || process.env.ADDR_EXPECT_SUBURBS === "1") throw error;
    for (const [operation, request] of [
      ["getSuburbProfile", { sal }], ["getSuburbBoundary", { sal }],
      ["listSuburbProperties", { sal }], ["compareSuburbs", { codes }],
      ["getPropertyComparables", { key }], ["getPropertyValuation", { key }],
    ]) await assert.rejects(client[operation](request), { code: Code.Unavailable });
    console.log("Suburb release unavailable. Verified all seven refusals.");
    return;
  }
  const { version } = suburbs.release;
  assert.match(version, /^[a-f0-9]{64}$/);
  assert.equal(suburbs.results[0].salCode, sal);
  const profile = await client.getSuburbProfile({ sal, version });
  assert.equal(profile.suburb.population, 23059);
  assert.ok(profile.market.some(m => m.period === "2025-12-31" && m.value === 880000));
  const boundary = await client.getSuburbBoundary({ sal, version, preview: true });
  assert.ok(boundary.preview && boundary.geometry.coordinates.toJson().length);
  const page = await client.listSuburbProperties({ sal, version, selected: key, locate: true });
  assert.equal(page.selected.uuid, key);
  assert.ok(page.results.some(a => a.uuid === key));
  const pair = await client.compareSuburbs({ codes, version });
  assert.deepEqual(pair.results.map(s => s.salCode), codes.split(","));
  assert.equal(pair.samePeriod, false);
  const sales = await client.getPropertyComparables({ key, version });
  const value = await client.getPropertyValuation({ key, version });
  assert.deepEqual(value.evidence.toJson(), sales.toJson());
  if (!sales.results.length) {
    assert.ok(sales.reasons.length);
    assert.equal(value.available, false);
    assert.equal(value.lowAud, undefined);
    assert.equal(value.highAud, undefined);
  }
  await assert.rejects(client.getSuburbProfile({ sal, version: "0".repeat(64) }), { code: Code.FailedPrecondition });
  await assert.rejects(client.querySites({ salCode: "20766" }), { code: Code.FailedPrecondition });
  const sites = await client.querySites({
    salCode: sal, streetName: "Cambridge Road", minLotM2: 1200, maxLotM2: 1500,
    minFrontageM: 30, minDepthM: 35, maxGrade: 10, maxCoveragePercent: 20, minRemainingM2: 1000,
    minCombinedM2: 3000, zoneCode: "GRZ1", planningCode: "DDO8",
  });
  assert.equal(sites.totals.sites, 1);
  assert.ok(sites.results[0].screening.adjoining.some(p => p.combinedM2 >= 3000));
}

for (const useBinaryFormat of [false, true]) {
  const transport = createConnectTransport({ baseUrl, useBinaryFormat });
  const client = createPromiseClient(PropertyService, transport);
  const discovery = await client.getCatalog({});
  assert.deepEqual(discovery.toJson({ emitDefaultValues: true }), catalog);
  assert.deepEqual((await client.getOpenApi({})).document.toJson(), contract);

  await checkSuburbs(client);
  const query = { q: "27 Cambridge Road", limit: 1 };
  const search = await client.searchProperties(query);
  assert.equal(search.results[0].uuid, key);
  const units=(await client.searchProperties({q:"18/66-74 Brice Ave",limit:2})).results;
  assert.equal(units.length,2);
  assert(units.every(r=>r.ambiguous && r.sharedBoundary && !r.preview.pinCheck.vicmapAlternative));
  assert.equal(units.find(r=>r.id===26296).preview.pinCheck.edgeDistanceM,.513);
  assert.equal(units.find(r=>r.id===172867007).preview.pinCheck.edgeDistanceM,1.427);
  const byGet = createPromiseClient(PropertyService, createConnectTransport({ baseUrl, useBinaryFormat, useHttpGet: true }));
  assert.deepEqual((await byGet.searchProperties(query)).toJson(), search.toJson());
  const property = await client.getProperty({ key });
  assert.equal(property.address.id, 29790);
  assert.deepEqual(search.results[0].preview.pinCheck.toJson(),property.pinCheck.toJson());
  assert.equal(property.pinCheck.relation,"inside");
  assert.equal(property.pinCheck.edgeDistanceM,6.95);
  assert.equal(property.pinCheck.vicmapAlternative,undefined);
  const conflict=await client.getProperty({key:"28826"});
  assert.equal(conflict.address.uuid,"60aa7490-c2a0-4154-ab05-732cedc0a658");
  const check=conflict.pinCheck;
  assert.equal(check.relation,"outside");
  assert.equal(check.edgeDistanceM,263.232);
  assert(Math.abs(check.nearestEdge.lat+37.78876181)<1e-7);
  assert.equal(check.vicmapAlternative.separationM,278.693);
  assert.equal(check.vicmapAlternative.address.uuid,"vicmap-addr-54164070");
  const vp=await byGet.getProperty({key:check.vicmapAlternative.address.uuid});
  assert.deepEqual(vp.address.toJson(),check.vicmapAlternative.address.toJson());
  assert.equal(vp.pinCheck.relation,"inside");
  assert.equal(vp.pinCheck.edgeDistanceM,7.874);
  assert.equal(check.vicmapAlternative.edgeDistanceM,vp.pinCheck.edgeDistanceM);
  assert.equal(vp.pinCheck.vicmapAlternative,undefined);
  const reverse=vp.pinCheck.localAlternative;
  assert.deepEqual(reverse.address.toJson(),conflict.address.toJson());
  assert.equal(reverse.edgeDistanceM,check.edgeDistanceM);
  assert.equal(reverse.separationM,check.vicmapAlternative.separationM);
  assert.deepEqual(reverse.nearby?.toJson(),check.vicmapAlternative.nearby?.toJson());
  assert.equal(property.links.stationWind,"/api/v1/properties/"+property.address.uuid+"/station-wind");
  assert.equal(property.links.rainfall,"/api/v1/properties/"+property.address.uuid+"/rainfall");
  assert(property.elevation.gradePercent > 5);
  if (process.env.ADDR_EXPECT_SERVICE_AREAS === "1" || property.serviceAreas) {
    const areas = property.serviceAreas;
    assert(areas);
    assert.equal(property.layers.providers.count,areas.areas.length);
    assert.equal(areas.sources.length,2);
    assert.equal(areas.areas.find(a=>a.layer==="electricity_distributor").name,"AusNet");
    assert.equal(areas.areas.find(a=>a.role==="Melbourne Water Retailer").name,"Yarra Valley Water");
    const page=await client.getPropertyLayer({key,layer:"providers",limit:2});
    assert.deepEqual(page.serviceAreas.toJson(),areas.toJson());
    assert.equal(page.page.nextOffset,2);
    assert.deepEqual(page.features.map(f=>f.properties.serviceArea.toJson()),areas.areas.slice(0,2).map(a=>a.toJson()));
    for (const [selected,count] of [["13342",0],["13473",2],["10001",1]]) {
      const data=await client.getPropertyLayer({key:selected,layer:"providers"});
      assert.equal(data.features.filter(f=>f.properties.serviceArea.layer==="electricity_distributor" &&
        f.properties.serviceArea.relation!=="nearby").length,count);
    }
  }
  await assert.rejects(client.getPropertyLayer({key:"1",layer:"providers"}),
    {code:Code.FailedPrecondition},"The NSW address must have no Victorian service area coverage");
  assert.equal(property.stormwater,undefined);
  await assert.rejects(client.getPropertyLayer({key,layer:"stormwater"}),{code:Code.FailedPrecondition});
  const city=await client.getProperty({key:"2001"});
  assert.equal(city.pinCheck,undefined);
  if(process.env.ADDR_EXPECT_MOOROOLBARK_CONTEXT==="1" || property.surroundings){
    const first=await client.getPropertyLayer({key,layer:"surroundings"});
    const summary=property.surroundings;
    assert.deepEqual(first.surroundings.toJson(),summary.toJson());
    assert.deepEqual([summary.parcels,summary.casements,summary.lines],[81,1,24]);
    assert.equal(summary.atPin[0].pfi,"3228117");
    assert.equal(first.features[0].properties.surrounding.nearestPoint,undefined);
    const casement=first.features[1].properties.surrounding;
    assert.equal(casement.distanceM,6.95);
    const nearest=summary.nearestTransport;
    assert.deepEqual(nearest.roadCasement.toJson(),casement.toJson());
    for(const [kind,ufi,distance] of [["trail","67112028",9.69],["unnamedRoad","51103946",22.046],["namedRoad","51137562",35.888]]){
      const row=nearest[kind];
      assert.equal(row.ufi,ufi);
      assert.equal(row.distanceM,distance);
      assert.deepEqual(row.toJson(),first.features.find(f=>f.properties.surrounding.ufi===ufi).properties.surrounding.toJson());
    }
    const page=await client.getPropertyLayer({key,layer:"surroundings",limit:1});
    assert.deepEqual(page.surroundings.nearestTransport.toJson(),nearest.toJson());
    assert(Math.abs(casement.nearestPoint.lon-145.31248157634)<1e-9);
    assert(Math.abs(casement.nearestPoint.lat+37.79049295339)<1e-9);
    const parcelOnly=await client.getProperty({key:"vicmap-addr-173026800"});
    assert.equal(parcelOnly.surroundings.parcels,11);
    assert.deepEqual(parcelOnly.surroundings.nearestTransport.toJson(),{});
    const tail=await client.getPropertyLayer({key,layer:"surroundings",layerVersion:first.layerVersion,offset:100});
    assert.equal(tail.features.length,6);
    assert.equal(tail.page.total,106);
    const overlap=check.vicmapAlternative.nearby;
    assert.equal(overlap.version,conflict.surroundings.version);
    assert.equal(overlap.version,vp.surroundings.version);
    assert.equal(overlap.radiusM,120);
    assert.deepEqual([overlap.localOnly.length,overlap.shared.length,overlap.vicmapOnly.length],[122,4,100]);
    assert(overlap.shared.includes("tr_road.58433344"));
    const equal=(await client.getProperty({key:"28663"})).pinCheck.vicmapAlternative.nearby;
    assert.deepEqual([equal.localOnly.length,equal.shared.length,equal.vicmapOnly.length],[1,62,1]);
    const vic=await client.getPropertyLayer({key:"vicmap-addr-50999467",layer:"surroundings"});
    assert.equal(vic.surroundings.atPin[0].pfi,"3228117");
    assert.notEqual(first.layerVersion,vic.layerVersion);
  }else{
    assert.equal(check.vicmapAlternative.nearby,undefined);
    await assert.rejects(client.getPropertyLayer({key,layer:"surroundings"}),{code:Code.FailedPrecondition});
  }
  await assert.rejects(client.getPropertyLayer({key:"1",layer:"surroundings"}),{code:Code.FailedPrecondition});
  if(process.env.ADDR_EXPECT_SURROUNDINGS==="1" || city.surroundings) {
    const summary=city.surroundings;
    assert(summary);
    assert.deepEqual([summary.parcels,summary.casements,summary.lines,summary.radiusM],[10,4,20,120]);
    assert.equal(city.layers.surroundings.count,34);
    assert.equal(summary.atPin[0].ufi,"878818136");
    const first=await client.getPropertyLayer({key:city.address.uuid,layer:"surroundings",limit:2});
    assert.deepEqual(first.surroundings.toJson(),summary.toJson());
    assert.equal(first.page.nextOffset,2);
    assert.deepEqual(first.features.map(f=>f.geometry.type),["MultiPolygon","Polygon"]);
    assert.equal(first.features[0].properties.surrounding.nearestPoint,undefined);
    assert(Number.isFinite(first.features[1].properties.surrounding.nearestPoint.lon));
    assert.deepEqual(first.features[0].properties.surrounding.toJson(),summary.atPin[0].toJson());
    assert.equal(first.features[1].properties.surrounding.distanceM,9.199);
    assert.equal((await client.getProperty({key:"3036"})).surroundings.atPin.length,2);
    assert.equal((await client.getProperty({key:"7009"})).surroundings.atPin.length,0);
    const tail=await client.getPropertyLayer({key:"9596",layer:"surroundings",offset:100,limit:100});
    assert.equal(tail.page.total,138);
    assert.equal(tail.features.length,38);
  }else{
    await assert.rejects(client.getPropertyLayer({key:"2001",layer:"surroundings"}),{code:Code.FailedPrecondition});
  }
  if(process.env.ADDR_EXPECT_STORMWATER==="1" || city.stormwater){
    const s=city.stormwater;
    assert(s);
    assert.deepEqual([s.radiusM,s.pits,s.pipes,s.nearestPitM,s.nearestPipeM],[60,5,3,48.604,54.313]);
    assert.equal(s.sources.length,3);
    const first=await client.getPropertyLayer({key:city.address.uuid,layer:"stormwater",limit:2});
    assert.deepEqual(first.stormwater.toJson(),s.toJson());
    assert.equal(first.page.nextOffset,2);
    assert.deepEqual(first.features.map(f=>f.geometry.type),["Point","LineString"]);
    const pipe=first.features[1].properties.stormwater;
    assert.equal(pipe.key,"pipe-1139553");
    assert.equal(pipe.attributes.upstr_pit,"1153960");
    assert.equal(pipe.upstream.endpointGapM,2.727);
    const empty=await client.getPropertyLayer({key:"5012",layer:"stormwater"});
    assert.equal(empty.page.total,0);
    assert.equal(empty.stormwater.nearestPitM,undefined);
    const end=await client.getPropertyLayer({key:"4872",layer:"stormwater",offset:200,limit:100});
    assert.equal(end.features.length,21);
    assert.equal(end.page.total,221);
  }else{
    await assert.rejects(client.getPropertyLayer({key:"2001",layer:"stormwater"}),{code:Code.FailedPrecondition});
  }
  if (process.env.ADDR_EXPECT_SURVEY_MARKS === "1") {
    const controls = property.surveyMarks;
    assert.equal(controls.terrainVersion, property.elevation.version);
    assert.equal(controls.radiusM, 250);
    assert.deepEqual(controls.marks.map(m => [m.ufi, m.distanceM, m.heightAhdM, m.terrainAhdM]), [
      [52349974, 52.11, 105.6, 105], [52351907, 211.44, 111.62, 111.37],
    ]);
    assert(controls.marks.every(m => m.groundToMarkM === undefined));
    assert.deepEqual(controls.marks.map(m => [m.smesSymbol, m.heightClass]), [
      ["SST", "estimated"], ["SCT", "levelled"],
    ]);
    const adjusted = await client.getProperty({ key: "vicmap-addr-51341104" });
    const levelled = adjusted.surveyMarks.marks.find(m => m.ufi === 52351966);
    assert.deepEqual([levelled.smesSymbol, levelled.heightClass, levelled.verticalUncertaintyM],
      ["ASCT", "level-adjusted", 0.017]);
    assert.equal(adjusted.elevation, undefined);
    assert.equal(adjusted.surveyMarks.terrainVersion, controls.terrainVersion);
    assert.equal(levelled.terrainAhdM, 111.77);
    const empty = await client.getProperty({ key: "vicmap-addr-51696510" });
    assert.equal(empty.surveyMarks.marks.length, 0);
  }
  assert.equal(property.links.record, "/api/v1/properties/"+key+"/record");
  const outside=await client.getPropertyRecord({key:"6baf1604-445c-40b9-bad4-d51df1f880ef",limit:1});
  assert.equal(outside.identity.state,"review");
  assert.equal(outside.identity.reason,"address_point_outside");
  const areas=await client.listMeasurementAreas({});
  assert(areas.areas.find(a=>a.suburb==="MOOROOLBARK").counts.width>0);
  assert.equal(new Set(areas.areas.map(a=>a.suburb)).size,areas.areas.length);
  assert.deepEqual((await byGet.listMeasurementAreas({})).toJson(),areas.toJson());
  const selection=await client.queryMeasurementSites({metric:"width",limit:12});
  assert.deepEqual(selection.rows.map(r=>r.stratum),Array(3).fill(["shared","partial","flat","slope"]).flat());
  assert.equal(new Set(selection.rows.map(r=>r.siteGroup)).size,12);
  assert(selection.rows.every(r=>r.members.includes(r.uuid)));
  assert.equal((await client.getPropertyRecord({key:selection.rows[0].uuid,limit:1})).identity.siteGroup,selection.rows[0].siteGroup);
  assert.deepEqual((await byGet.queryMeasurementSites({version:selection.version})).toJson(),selection.toJson());
  await assert.rejects(client.queryMeasurementSites({metric:"grade"}),e=>e.code===Code.InvalidArgument);
  await assert.rejects(client.queryMeasurementSites({version:"0".repeat(32)}),e=>e.code===Code.FailedPrecondition);
  const quality = await client.queryPropertyQuality({signal:"conflict",limit:25});
  assert.equal(quality.addresses+quality.linked,quality.records);
  assert.deepEqual(quality.comparisons.map(c=>c.key),["metric.width","roof.height"]);
  assert(quality.comparisons.every(c=>c.compared>0 && c.compared<=quality.linked && c.conflicts<=c.compared));
  assert(quality.comparisons[1].conflicts>=1);
  assert(quality.rows.some(row=>row.uuid===key && row.peerUuid==="vicmap-addr-50999467" &&
    row.differences.some(d=>d.key==="roof.height" && d.local!==d.district)));
  const record = await client.getPropertyRecord({key,limit:1});
  assert.equal(record.identity.peer.uuid,"vicmap-addr-50999467");
  assert.match(record.identity.siteGroup,/^[0-9a-f]{32}$/);
  assert.equal(quality.rows.find(row=>row.uuid===key).siteGroup,record.identity.siteGroup);
  const districtRecord=await byGet.getPropertyRecord({key:record.identity.peer.uuid,limit:1});
  assert.equal(districtRecord.identity.peer.uuid,key);
  assert.equal(districtRecord.identity.groupId,record.identity.groupId);
  assert.equal((await client.getPropertyRecord({key:"26296",limit:1})).identity.peer,undefined);
  assert.equal(record.dimensions.length,17);
  assert.equal(record.readings.length,1);
  assert.equal(record.page.nextOffset,1);
  const roofRecord = await byGet.getPropertyRecord({key,dimension:"roofs",includeGeometry:true,version:record.version});
  const heightCheck = roofRecord.readings.find(f=>f.key==="roof.height");
  assert.equal(heightCheck.geometry.toJson().type,"Polygon");
  assert.equal(Number(heightCheck.original),property.roof.heightM);
  const previewHeight=await client.getPropertyModel({key,trialHeightM:6.5});
  assert.equal(previewHeight.sourceVersion,heightCheck.version);
  assert.equal(previewHeight.measurements.peakM,6.5);
  assert.equal(previewHeight.trialHeightM,6.5);
  assert.equal((await byGet.getPropertyModel({key,original:true})).measurements.peakM,Number(heightCheck.original));
  const savedProperty = await client.getProperty({key:"30288"});
  const inventory = await byGet.getPropertyRecord({key:savedProperty.address.uuid,dimension:"imagery"});
  const structures = savedProperty.saved.filter(f=>f.recordKey?.startsWith("saved.structure."));
  assert.deepEqual(structures.map(f=>Number(f.value.toJson())).sort((a,b)=>a-b),[8.954,22.02,33.054,39.716]);
  assert.equal(new Set(structures.map(f=>f.recordKey)).size,4);
  for (const fact of savedProperty.saved) {
    const reading = inventory.readings.find(r=>r.key===fact.recordKey);
    assert.equal(reading.label,fact.name);
    assert.equal(reading.original,String(fact.value.toJson()));
  }
  assert.equal(property.links.groundSection, "/api/v1/properties/"+key+"/ground-section");
  const section = await client.getGroundSection({ key });
  assert.equal(section.alongPercent, 50);
  assert.equal(section.runoff.excessMm, 10);
  assert.equal(section.runoff.marginM, 40);
  const wider = await client.getGroundSection({key:"30288",marginM:80});
  assert.equal(wider.runoff.marginM,80);
  assert.equal(wider.runoff.comparison.marginM,40);
  const extra = await client.getGroundSection({key:"30288",includeMap:true,includeUpstream:true});
  assert.equal(extra.runoff.upstream.additionalCells,47);
  assert.equal(extra.runoff.upstream.runs.reduce((a,r)=>a+r.cells,0),47);
  assert.equal(extra.runoff.upstream.contributingM2,wider.runoff.contributingM2);
  assert.equal(extra.runoff.contributingM2,1988);
  assert(wider.runoff.comparison.atEdge);
  assert(wider.runoff.contributingM2>wider.runoff.comparison.contributingM2);
  assert.equal(section.runoff.grid, undefined);
  assert.equal(section.runoff.shifts.length, 3);
  assert.ok(section.section.fallOnLotM > 3);
  const groundRequest={key,version:section.version,frontage:1,alongPercent:25,excessMm:0,includeMap:true};
  const drySection = await client.getGroundSection(groundRequest);
  assert.deepEqual(drySection.toJson(),(await byGet.getGroundSection(groundRequest)).toJson());
  assert.equal(drySection.runoff.incomingL,0);
  assert.equal(drySection.runoff.contributingM2,section.runoff.contributingM2);
  assert.equal(drySection.runoff.grid.entryIds.length,drySection.runoff.grid.cols*drySection.runoff.grid.rows);
  await assert.rejects(client.getGroundSection({key,version:"0".repeat(24)}),e=>e.code===Code.FailedPrecondition);
  await assert.rejects(client.getGroundSection({key,alongPercent:101}),e=>e.code===Code.InvalidArgument);
  const terrain = await client.getPropertyTerrain({ key });
  const values = terrain.grid.values.toJson();
  assert.equal(values.length, terrain.grid.rows * terrain.grid.cols);
  assert(values.includes(null) && values.some(v => v > 90));
  const roof = await client.getPropertyModel({ key });
  assert.equal(roof.measurements.planM2, property.roof.areaM2);
  const trees = await client.getPropertyLayer({ key, layer: "trees", limit: 2 });
  assert.equal(trees.features.length, 2);
  assert(trees.features.every(f => f.properties.addressUuid === key && f.geometry.type === "Polygon"));
  assert(trees.features.some(f => f.properties.height > 0));
  assert.equal(trees.page.nextOffset, 2);
  assert.match(trees.layerVersion,/^[0-9a-f]{24}$/);
  const cursor={key,layer:"trees",offset:trees.page.nextOffset,layerVersion:trees.layerVersion};
  const following=await byGet.getPropertyLayer(cursor);
  assert.equal(following.page.offset,2);
  assert.equal(following.layerVersion,trees.layerVersion);
  await assert.rejects(client.getPropertyLayer({...cursor,layer:"roofs"}),{code:Code.FailedPrecondition});
  await assert.rejects(client.getPropertyLayer({...cursor,layerVersion:"wrong"}),{code:Code.InvalidArgument});
  if (process.env.ADDR_EXPECT_TREE_SURVEY === "1") {
    const wetland = { key: "vicmap-addr-51696510", limit: 100 };
    const canopies = await client.getPropertyLayer({ ...wetland, layer: "trees" });
    const patches = canopies.features.filter(f => f.properties.label.startsWith("Canopy patch"));
    assert.equal(patches.length, 1);
    const { properties, geometry } = patches[0];
    assert.equal(geometry.type, "Polygon");
    assert.equal(properties.height, undefined);
    const facts = Object.fromEntries(properties.facts.toJson().map(f => [f.name, f.value]));
    assert.equal(facts["2019 positions with heights"], 22);
    assert.equal(facts["Median historical height"], 9.98);
    const survey = await client.getPropertyLayer({ ...wetland, layer: "survey" });
    assert.equal(survey.features.length, 43);
    assert(survey.features.every(f => f.geometry.type === "Point" && f.properties.height > 0));
  }
  const sites = await client.compareProperties({ metric: "planningOverlap", overlap: "any", group: "site", limit: 1 });
  assert(sites.results[0].value > 0);
  const stationQuery = {key:"28374", date:"2022-10-26", gauge:"229249A", includeMonth:true, includePeaks:true};
  const observation = {key:"28756",year:2024,hour:0,season:"autumn",minAirC:0};
  const observed = await client.getStationWind(observation).catch(error=>{
    if (error.code!==Code.FailedPrecondition || process.env.ADDR_EXPECT_WIND==="1") throw error;
  });
  if (observed) {
    assert.deepEqual((await byGet.getStationWind(observation)).toJson(),observed.toJson());
    assert.equal(observed.scheduled,92);
    assert.equal(observed.hour,0);
    assert.equal(observed.minAirC,0);
    assert.equal(observed.stations.length,3);
    assert(observed.stations.every(s=>s.sectors.length===8 && s.count===s.calm+s.sectors.reduce((a,b)=>a+b.count,0)));
    assert.deepEqual(observed.rainPeriods.map(p=>[p.first,p.last]),[
      ["2011-02-01","2011-02-28"],["2020-01-01","2025-08-24"],
    ]);
    const early=await client.getStationWind({key,rainDate:"2011-02-05"});
    const old=early.stations.find(s=>s.id==="94872099999");
    assert.equal(old.location.inferred,true);
    assert.equal(old.location.bureauId,"086372");
    assert.equal(old.name,"Dunns Hill");
    assert.equal(old.count,8);
    assert.equal(old.missing,16);
    const final=await client.getStationWind({key,rainDate:"2025-08-24"});
    assert.equal(final.timeline[24].gaugeTime,"2025-08-24T09:00:00+10:00");
    await assert.rejects(client.getStationWind({key,rainDate:"2025-08-25"}),{code:Code.FailedPrecondition});
    const day={key,rainDate:"2022-10-26",version:observed.version};
    const weather=await client.getStationWind(day);
    assert.deepEqual((await byGet.getStationWind(day)).toJson(),weather.toJson());
    assert.equal(weather.timeline.length,25);
    assert.equal(weather.timeline[8].localTime,"2022-10-25T18:00:00+11:00");
    assert.equal(weather.timeline[8].readings.find(r=>r.stationId==="94872099999").fromDegrees,320);
    await assert.rejects(client.getStationWind({...day,hour:0}),{code:Code.InvalidArgument});
    await assert.rejects(client.getStationWind({key,hour:24}),{code:Code.InvalidArgument});
    await assert.rejects(client.getStationWind({key,version:"0".repeat(24)}),{code:Code.FailedPrecondition});
  }
  const storm = await client.getRainfall(stationQuery).catch(error=>{
    if (process.env.ADDR_EXPECT_RAINFALL==="1" || error.code!==Code.FailedPrecondition) throw error;
  });
  if (storm) {
    assert.deepEqual((await byGet.getRainfall(stationQuery)).toJson(),storm.toJson());
    assert.equal(storm.month.length,31);
    assert.deepEqual(storm.weatherPeriods.map(p=>[p.first,p.last]),observed ? [
      ["2011-02-01","2011-02-28"],["2022-01-01","2025-08-24"],
    ] : []);
    assert.equal(storm.gauges.length,4);
    assert.equal(storm.peaks.days[0].date,"2024-04-02");
    assert.equal(storm.peaks.hours[0].hour,8);
    assert.equal(storm.peaks.hours[0].at,storm.hours[7].end);
    assert.equal(storm.peaks.levels[1].status,"review");
    assert.equal(storm.peaks.coverage.reduce((n,y)=>n+y.checked,0),633);
    assert.equal(storm.hours[7].throughMm,45.4);
    assert.deepEqual(storm.gauges.map(g=>g.cumulativeMm[7]),[45.4,75,undefined,22.4]);
    assert.equal(storm.hours[7].highM,3.109);
    assert.equal(storm.hours[23].throughMm,57.4);
    if (process.env.ADDR_EXPECT_STREAMFLOW==="1") assert.ok(storm.flow);
    if (storm.flow) {
      assert.equal(storm.flow.checkedHours,20);
      assert.equal(storm.flow.checkedDays,1740);
      assert.equal(storm.flow.meanM3s,undefined);
      assert.equal(storm.hours[7].flow.quality,110);
      assert.equal(storm.hours[7].flow.meanM3s,undefined);
      const winter = await client.getRainfall({...stationQuery,date:storm.flow.highs[0].date});
      assert.equal(winter.flow.meanM3s,2.26);
      assert.equal(winter.flow.version,storm.flow.version);
      assert.equal(winter.hours[14].flow.start,"2022-08-22T23:00:00+10:00");
      assert.equal(winter.hours[14].flow.meanM3s,6.827);
    }
    const record = storm.hours[7].rainRecord;
    // The district outline and its verified local correction remain separate.
    const district=await client.getRainfall({...stationQuery,key:"vicmap-addr-50999467"});
    assert.equal(district.roofUuid,property.address.uuid);
    assert.equal(district.hours[7].rainRecord,record);
    const measured=await client.getPropertyModel({key:district.roofUuid,rainRecord:record});
    const manual=await client.getPropertyModel({key:district.roofUuid,rainMm:45.4});
    assert.equal(measured.catchment.recorded.rainRecord,record);
    assert.equal(measured.catchment.recorded.steps.length,0);
    assert.equal(measured.catchment.recorded.comparisons.length,0);
    assert.equal(measured.catchment.facets.length,11);
    assert.deepEqual(measured.catchment.facets.map(f=>f.toJson()),manual.catchment.facets.map(f=>f.toJson()));
    assert.equal(measured.catchment.grossLitres,manual.catchment.grossLitres);
    assert.equal(Math.round(measured.catchment.grossLitres),14598);
    await assert.rejects(client.getPropertyModel({key,rainRecord:record,rainMm:0}),{code:Code.InvalidArgument});
    await assert.rejects(client.getPropertyModel({key,rainRecord:record.replace("2022-10-26","2011-02-05")}),{code:Code.FailedPrecondition});
    const used = await client.getSiteDesign({key:"28374",rainRecord:record});
    const numeric = await client.getSiteDesign({key:"28374",rainMm:45.4});
    assert.deepEqual(used.rain.existing.toJson(), numeric.rain.existing.toJson());
    assert.equal(used.rain.recorded.steps.length,8);
    assert.deepEqual(used.rain.recorded.comparisons.map(c=>c.balance.throughMm),[45.4,75,22.4]);
    assert.equal(used.rain.recorded.steps.at(-1).grossL,used.rain.grossL);
    await assert.rejects(client.getSiteDesign({key,rainRecord:record,rainMm:0}),{code:Code.InvalidArgument});
    await assert.rejects(client.getRainfall({...stationQuery,version:"a".repeat(24)}),{code:Code.FailedPrecondition});
    const review = await client.getRainfall({...stationQuery,date:"2011-02-05"});
    assert.equal(review.gauges.find(g=>g.id===review.gauge).day.status,"review");
    assert.ok(review.hours.every(h=>h.rainRecord===undefined));
    console.log("Verified recorded rainfall, checked references and held totals.");
  }
  const design = await client.getSiteDesign({key:"28374",rainMm:0,detail:true});
  assert.equal(design.sitePfi,50998367);
  assert.equal(design.rain.grossL,0);
  assert.equal(design.rain.existing.runoffL,0);
  assert.ok(design.terrain.cols>0);
  assert.equal(design.assessment.release.version,design.snapshot);
  assert.ok(design.shade.unavailable);
  assert.equal(design.sun.impact,undefined);
  assert.equal(design.cells,undefined);
  const {cells:dry} = await client.getSiteDesign({key:"28374",rainMm:0,includeCells:true});
  assert.equal(dry.proposed,undefined);
  assert.equal(dry.shadow,undefined);
  for (const field of ["east","north","leavingL","remainingL"]) {
    assert.equal(dry.existing[field].length,dry.rows*dry.cols);
    assert.ok(dry.existing[field].every(n=>n===0));
  }
  assert.equal((await client.getSiteDesign({key:"28434",includeCells:true})).cells,undefined);
  const patch = {key:"28374",surfaceType:"garden",surfaceRetentionMm:40,
    surfacePolygon:JSON.stringify([[145.3230635597,-37.7878049063],[145.3230910416,-37.7877555777],
      [145.3230494333,-37.7877410973],[145.3230219514,-37.7877904258]])};
  const {rain} = await client.getSiteDesign({...patch,detail:true});
  assert.equal(rain.surface.applied.type,"Polygon");
  assert.equal(rain.surface.excessL,0);
  assert.equal(Math.round(rain.changeL),-480);
  const covered = await client.getSiteDesign({...patch,polygon:patch.surfacePolygon});
  assert.equal(covered.rain.surface.appliedM2,0);
  assert.equal(covered.rain.surface.applied,undefined);
  const kipling = design.utilities;
  assert.equal(design.water,undefined);
  const catchmentKey="vicmap-addr-51238843";
  await assert.rejects(client.getSiteDesign({key:catchmentKey,waterContext:"forecast"}),{code:Code.InvalidArgument});
  for (const waterContext of ["summary","map"]) {
    const {water,assessment}=await client.getSiteDesign({key:catchmentKey,waterContext});
    assert.equal(assessment,undefined);
    assert.equal(water.available,kipling.available);
    assert.equal(water.addressId,51238843);
    if (water.available) {
      assert.equal(water.sources.length,5);
      assert.equal(water.catchments.length,3);
      assert.equal(water.catchments.find(c=>c.atPin)?.name,"MELBA AVE DRAIN");
      assert.ok(water.catchments.every(c=>!!c.geometry===(waterContext==="map")));
      assert.equal(water.nearby[0].distanceM,0);
      assert.equal(water.nearby.length,7);
      assert.ok(water.nearby.every(a=>!!a.paths.length===(waterContext==="map")));
      assert.ok(water.nearby.every(a=>!!a.distanceLine===(waterContext==="map" && a.distanceM>0)));
    } else assert.deepEqual([water.sources,water.catchments,water.nearby],[[],[],[]]);
  }
  await assert.rejects(client.querySites({sewerReview:"depth"}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({sewerVersion:"b".repeat(24)}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({utilityLayer:"yvw_sewer_access"}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({utilityInset:"below"}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({catchmentSplit:"all"}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({maxWaterDistanceM:0}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({waterLayer:"any",maxWaterDistanceM:150.01}),{code:Code.InvalidArgument});
  const hydroVersion=design.hydroVersion;
  const hydroKey="vicmap-addr-51696510";
  const publicSearch={hydroLayer:"waterbodies",maxHydroDistanceM:0,limit:1,overview:"ids",hydroVersion};
  await assert.rejects(client.querySites({maxHydroDistanceM:0}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({hydroLayer:"drains",maxHydroDistanceM:151}),{code:Code.InvalidArgument});
  await assert.rejects(client.getSiteDesign({key,waterContext:"map",hydroVersion:"a".repeat(24)}),{code:Code.InvalidArgument});
  if (hydroVersion) {
    const waterSites=await client.querySites(publicSearch);
    assert.equal(waterSites.hydroIndex.version,hydroVersion);
    assert.equal(waterSites.totals.sites,6);
    assert.equal(Object.keys(waterSites.hydroMatches).length,6);
    const hit=waterSites.hydroMatches["51696510"];
    const {water}=await client.getSiteDesign({key:hydroKey,waterContext:"hydro",hydroVersion});
    assert.equal(water.sources.length,9);
    assert.equal(water.hydroOutline.type,"MultiPolygon");
    assert.equal(water.hydroArea.features,2);
    assert.equal(water.hydroArea.areaM2.toFixed(2),"6338.74");
    assert.deepEqual(hit.hydroArea,water.hydroArea);
    assert.equal(hit.distanceM,0);
    assert.ok(water.nearby.every(row=>!!row.distanceLine===(row.distanceM>0)));
    const nearby=(await client.getSiteDesign({key,waterContext:"hydro",hydroVersion})).water.nearby[0];
    assert.equal(nearby.distanceM.toFixed(2),"34.78");
    assert.equal(nearby.distanceLine.type,"LineString");
    assert.deepEqual(nearby.distanceLine.coordinates.toJson()[1],nearby.paths[0].coordinates.toJson());
    assert.deepEqual(hit.vicmap,water.nearby.find(row=>row.sourceId===hit.sourceId).vicmap);
    await assert.rejects(client.querySites({...publicSearch,hydroVersion:"f".repeat(24)}),{code:Code.FailedPrecondition});
  } else {
    assert.notEqual(process.env.ADDR_EXPECT_HYDRO,"1");
    await assert.rejects(client.querySites(publicSearch),{code:Code.FailedPrecondition});
    await assert.rejects(client.getSiteDesign({key,waterContext:"hydro"}),{code:Code.FailedPrecondition});
  }
  const lines={utilityLayer:"vic_easements_approved",limit:2};
  if (kipling.available) {
    const sample=await client.querySites(lines);
    const {options,sha256:utilityDigest}=sample.utilityIndex;
    assert.equal(options.length,11);
    assert.match(utilityDigest,/^[0-9a-f]{64}$/);
    assert.equal(Object.keys(sample.utilityMatches).length,2);
    for (const option of options) {
      const subset=await client.querySites({...lines,utilityLayer:option.layer,utilityDigest,overview:"ids"});
      assert.equal(subset.totals.sites,option.sites);
      const matches=Object.values(subset.utilityMatches);
      assert.equal(matches.length,option.sites);
      assert.equal(matches.filter(m=>m.insetLines>0).length,option.retainedSites);
      assert.equal(matches.filter(m=>m.insetLines==null).length,option.unavailableSites);
      assert.ok(matches.every(m=>m.lines>0 && m.firstSourceId && (m.insetLines==null || m.insetLines<=m.lines)));
    }
    const noInset=await client.querySites({...lines,utilityDigest,utilityInset:"unavailable"});
    assert.equal(noInset.totals.sites,1);
    assert.equal(noInset.utilityMatches["51696831"].firstSourceId,"easement.346279");
    assert.equal(noInset.utilityMatches["51696831"].insetLines,undefined);
    await assert.rejects(client.querySites({...lines,utilityDigest:"9".repeat(64)}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({...lines,utilityInset:"below",cursor:sample.nextCursor}),{code:Code.InvalidArgument});
    const drainage={catchmentSplit:"multiple",overview:"ids",limit:1};
    const split=await client.querySites(drainage);
    assert.equal(split.totals.sites,616);
    assert.equal(split.drainageIndex.sources.length,5);
    assert.equal(split.drainageIndex.catchments.length,23);
    const drainageVersion=split.drainageIndex.version;
    assert.equal(Object.keys(split.drainageMatches).length,616);
    assert.ok(split.drainageMatches["50998763"].catchments[1].percent<.01);
    const larger=await client.querySites({...drainage,drainageVersion,catchmentSplit:"aboveOne"});
    assert.equal(larger.totals.sites,248);
    assert.equal(larger.drainageMatches["50998763"],undefined);
    for (const [id,m] of Object.entries(larger.drainageMatches)) {
      assert.ok(m.catchments[1].percent>1);
      assert.deepEqual(m,split.drainageMatches[id]);
    }
    const wet={waterLayer:"mw_waterways",maxWaterDistanceM:0,overview:"ids",drainageVersion,limit:1};
    const touch=await client.querySites(wet);
    assert.equal(touch.totals.sites,25);
    assert.ok(Object.values(touch.drainageMatches).every(r=>r.nearby.distanceM===0 && r.nearby.count>0));
    const combined=await client.querySites({...wet,catchmentCode:"5560",catchmentSplit:"aboveOne"});
    assert.equal(combined.totals.sites,4);
    assert.ok(combined.drainageMatches["51341104"].nearby.count);
    const next=await client.querySites({...wet,overview:undefined,cursor:touch.nextCursor});
    assert.equal(Object.keys(next.drainageMatches).length,1);
    assert.ok(next.drainageMatches[next.results[0].addresses[0].id]);
    await assert.rejects(client.querySites({...wet,drainageVersion:"a".repeat(24)}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({...wet,maxWaterDistanceM:1,cursor:touch.nextCursor}),{code:Code.InvalidArgument});
    const query={sewerReview:"flagged",overview:"ids",limit:1};
    const page=await client.querySites(query);
    const sewerVersion=page.sewerArchive.version;
    assert.equal(page.totals.sites,1067);
    assert.equal(page.sewerReviewAvailable,true);
    assert.match(sewerVersion,/^[0-9a-f]{24}$/);
    assert.equal(Object.keys(page.sewerMatches).length,1067);
    assert.equal(page.sewerMatches["50998767"].nearby,2);
    for(const [sewerReview,count] of [["inside",694],["outside",373],["incomplete",819]]) {
      const subset=await client.querySites({...query,sewerReview,sewerVersion});
      assert.equal(subset.totals.sites,count);
      assert.equal(Object.keys(subset.sewerMatches).length,count);
      for (const [id,match] of Object.entries(subset.sewerMatches)) {
        assert.ok(match.inside+match.boundary+match.nearby>0);
        if (sewerReview!=="incomplete") {
          assert.equal(match.inside>0,sewerReview==="inside");
          assert.deepEqual(match,page.sewerMatches[id]);
        }
      }
    }
    await assert.rejects(client.querySites({...query,sewerVersion:"0".repeat(24)}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({sewerReview:"inside",cursor:page.nextCursor}),{code:Code.InvalidArgument});
  } else {
    await assert.rejects(client.querySites({waterLayer:"any"}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({catchmentCode:"5560"}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites(lines),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({sewerReview:"flagged"}),{code:Code.FailedPrecondition});
  }
  const {utilities} = await client.getSiteDesign({key:"vicmap-addr-424921909",detail:true});
  assert.equal(utilities.available,kipling.available);
  if (kipling.available) {
    assert.equal(utilities.sources.length,17);
    const pipe = kipling.records.find(r=>r.sourceId==="SEWERPIPES.74727626");
    assert.equal(pipe.attributes.find(a=>a.field==="NOMINAL_PIPE_SIZE").value,"375");
    assert.equal(pipe.levelCheck.sourceStatus,"agrees");
    assert.equal(pipe.levelCheck.terrainStatus,"within_limit");
    assert.equal(pipe.levelCheck.review,false);
    assert.equal(kipling.levelMethod.terrainLimitM,5);
    assert.equal(kipling.levelMethod.matchM,.01);
    assert.equal(kipling.levelMethod.sourceTolerance,.02);
    assert.match(kipling.levelMethod.elevationVersion,/^[a-f0-9]{16}$/);
    for(const [key,id,sourceStatus,terrainStatus] of [
      ["420854224","127004710","disagrees","not_checked"],
      ["50998938","125857160","agrees","outside_limit"],
      ["50998890","126401352","nonpositive","not_checked"],
    ]) {
      const {utilities:checks}=await client.getSiteDesign({key:"vicmap-addr-"+key});
      const branch=checks.records.find(r=>r.sourceId==="SEWERBRANCHES."+id);
      assert.equal(branch.levelCheck.sourceStatus,sourceStatus);
      assert.equal(branch.levelCheck.terrainStatus,terrainStatus);
      assert.equal(branch.levelCheck.review,true);
      assert.ok(checks.records.every(r=>!!r.levelCheck===(r.group==="sewer")));
      assert.ok(checks.observations.every(r=>!r.levelCheck));
    }
    assert.equal(kipling.observations.length,0);
    const {utilities:compact} = await client.getSiteDesign({key:"vicmap-addr-424921909"});
    const expected = utilities.sources.filter(s=>s.community && s.available && s.layer!=="osm_drain_covers").length;
    assert.equal(utilities.observations.length,expected);
    assert.equal(compact.observations.length,expected);
    assert.ok(compact.observations.every(r=>!r.paths.length && r.attributes.length));
    assert.ok(utilities.observations.every(r=>r.paths.length && r.provider==="OpenStreetMap"));
    assert.ok(utilities.records.every(r=>r.provider!=="OpenStreetMap"));
  } else for (const item of [kipling,utilities]) {
    assert.equal(item.sources.length+item.records.length+item.observations.length,0);
    assert.equal(item.levelMethod,undefined);
  }
  const light = await client.getSiteDesign({key,detail:true});
  assert.equal(light.shade.samples.length,16);
  assert.equal(light.shade.samples[0].cells.length,light.terrain.cols*light.terrain.rows);
  if (light.planning.available) {
    const {envelope,planning} = await client.getSiteDesign({
      key,detail:true,setbackM:2,streetSetbackM:6,avoidCodes:"TRZ3",planningVersion:light.planning.version,
    });
    assert.equal(planning.fieldnotePoints,1);
    assert.equal(planning.boundaries.length,7);
    assert.ok(planning.controls.find(c=>c.code==="TRZ3" && c.small && c.geometry));
    assert.equal(Math.round(envelope.remainingM2),946);
    assert.equal(envelope.remaining.type,"Polygon");
    assert.deepEqual(envelope.avoidCodes,["TRZ3"]);
    assert.equal(planning.streetEdges[0].method,"profile");
    const curve = await client.getSiteDesign({key:"vicmap-addr-50998850",detail:true,setbackM:2,streetSetbackM:6});
    const [edge] = curve.planning.streetEdges;
    assert.equal(edge.method,"roadReserve");
    assert.equal(edge.roadId,5664369);
    assert.deepEqual(edge.reservePfis,["218438800"]);
    assert.deepEqual(edge.boundaryPfis,["407610571"]);
    assert.equal(Math.round(curve.envelope.remainingM2),657);
    await assert.rejects(client.getSiteDesign({key:"vicmap-addr-53335131",streetSetbackM:6}),
      {code:Code.FailedPrecondition});
  }
  await assert.rejects(client.getSiteDesign({key,streetSetbackM:-.1}),{code:Code.InvalidArgument});
  await assert.rejects(client.getSiteDesign({key,avoidCodes:"SBO,"}),{code:Code.InvalidArgument});
  const shade = await client.getSiteDesign({key,season:"winter",hour:16,includeCells:true,
    polygon:"[[145.31245616149,-37.79042778015],[145.31251419735,-37.79045608366],[145.31253807118,-37.79042550404],[145.31248003532,-37.79039720053]]"});
  const {addedM2,overlapM2,treeM2} = shade.sun.impact;
  assert.ok(addedM2>0 && treeM2>0 && treeM2<=overlapM2);
  assert.ok(Math.abs(addedM2+overlapM2-shade.sun.shadowM2)<1e-6);
  assert.equal(shade.shade.samples.length,0);
  const {cells} = shade;
  assert.equal(cells.areaM2.length,cells.rows*cells.cols);
  assert.equal(cells.shadow.classes.length,cells.areaM2.length);
  assert.equal(cells.shadow.shadedM2.length,cells.areaM2.length);
  assert.ok(cells.credit && cells.origin && cells.elevation);
  const total = keys=>cells.shadow.shadedM2.reduce((sum,a,i)=>sum+(keys.includes(cells.shadow.classes[i])?a:0),0);
  assert.ok(Math.abs(total("N")-addedM2)<1e-6 && Math.abs(total("BT")-overlapM2)<1e-6);
  assert.ok(Math.abs(total("T")-treeM2)<1e-6);
  for (const stage of ["existing","proposed"]) {
    const flow = cells[stage], budget = shade.rain[stage];
    for (const field of ["east","north","leavingL","remainingL"]) {
      assert.equal(flow[field].length,cells.areaM2.length);
      assert.ok(flow[field].every((n,i)=>Number.isFinite(n) && (n===0 || cells.areaM2[i]>0)));
    }
    assert.ok(Math.abs(flow.leavingL.reduce((sum,l)=>sum+l)-budget.edgeL)<1e-6);
    assert.ok(Math.abs(flow.remainingL.reduce((sum,l)=>sum+l)-budget.remainingL)<1e-6);
  }
  const sketch = [[145.3230635597,-37.7878049063],[145.3230910416,-37.7877555777],
    [145.3230494333,-37.7877410973],[145.3230219514,-37.7877904258]];
  const placed = await client.getSiteDesign({key:"28374",polygon:JSON.stringify(sketch),storageL:500,outletPercent:0,includeCells:true});
  assert.match(placed.cells.shadow.classes,/^[?-]+$/);
  assert.ok(placed.cells.shadow.classes.includes("?"));
  assert.equal(placed.rain.outlet.percent,0);
  assert.ok(placed.rain.outlet.routed);
  assert.equal(Math.round(placed.rain.outlet.releasedL),220);
  await assert.rejects(client.getSiteDesign({key:"28374",outletPercent:0}),{code:Code.InvalidArgument});
  await assert.rejects(client.getSiteDesign({key:"28374",lossMm:-1}),{code:Code.InvalidArgument});
  const assessment = await client.getSiteAssessment({ key: "28345" });
  assert.equal(assessment.site.addresses[0].id, 50998375);
  assert.equal(assessment.site.planningM2.toFixed(1), "215.9");
  assert.equal(assessment.site.planningBuildingM2, 0);
  const road = {streetName:"cambridge  ROAD",minGrade:10,canopyBelow:15,limit:7,snapshot:assessment.release.version};
  const markers=await client.querySites({streetName:"Kipling Avenue",overview:"ids",limit:1});
  assert.deepEqual(Object.keys(markers.streetMatches),["423893630"]);
  assert.equal(markers.streetMatches["423893630"].id,425155761);
  assert.equal(markers.streetMatches["423893630"].streetName,"KIPLING AVENUE");
  assert.deepEqual((await client.querySites({streetName:"Kipling Avenue",limit:1})).streetMatches,{});
  const street = await client.querySites(road);
  assert.equal(street.totals.sites,15);
  assert(street.results.every(site=>site.addresses.some(a=>a.streetName==="CAMBRIDGE ROAD")));
  assert.deepEqual((await byGet.querySites(road)).toJson(),street.toJson());
  const continuation=await client.querySites({...road,streetName:"Cambridge Road",cursor:street.nextCursor});
  assert.equal(continuation.results.length,7);
  await assert.rejects(client.querySites({...road,streetName:"Kipling Avenue",cursor:street.nextCursor}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({streetName:"Not a registered road"}),{code:Code.FailedPrecondition});
  const spatial = { bbox: "145.31,-37.79,145.32,-37.78", limit: 2, geometry: "all", snapshot: assessment.release.version };
  const first = await client.querySites(spatial);
  assert.equal(first.totals.sites, 1149);
  assert.equal(Math.round(first.totals.within.lotM2), 808757);
  assert.equal(first.results.length, 2);
  assert(first.results.every(r => r.lot.type && r.within.lotM2 > 0 && r.within.lotM2 <= r.lotM2 + 1e-6));
  const page = await byGet.querySites({ ...spatial, cursor: first.nextCursor });
  assert.deepEqual(page.totals.toJson(), first.totals.toJson());
  assert(!page.results.some(r => first.results.some(p => p.key === r.key)));
  await assert.rejects(client.querySites({ ...spatial, polygon: "[[0,0],[1,1],[1,2]]" }), { code: Code.InvalidArgument });
  await assert.rejects(client.querySites({ minControlPercent: 0 }), { code: Code.InvalidArgument });
  if (first.planning) {
    assert.equal(first.planning.version, light.planning.version);
    const byCode = { planningCode:"SBO", minControlPercent:1, planningVersion:first.planning.version, overview:"ids", limit:3 };
    const hits = await client.querySites(byCode);
    assert.equal(hits.totals.sites,824);
    assert(hits.results.some(r=>r.planningMatch.repairedSourceIds.includes("20829905")));
    const shapes = await client.querySites({...byCode, overview:"control", geometry:"all"});
    assert.equal(shapes.clips.length,hits.totals.sites);
    assert.equal(shapes.clips[0].id,hits.matchedIds[0]);
    assert(shapes.results[0].layers.find(layer=>layer.kind==="control").geometry);
    assert.equal(hits.matchedIds.length,824);
    assert.equal(hits.controlPercent[hits.matchedIds[0]],hits.results[0].planningMatch.percent);
    assert.deepEqual((await byGet.querySites(byCode)).toJson(),hits.toJson());
    await assert.rejects(client.querySites({ ...byCode, minControlPercent:0, cursor:hits.nextCursor }), { code: Code.InvalidArgument });
  }
  const recovery = await client.querySites({ ground: "lotOnly", limit: 1 });
  assert.equal(recovery.totals.sites, 469);
  assert.equal(recovery.totals.bufferedGrids, 0);
  assert.equal(recovery.results[0].groundCoverage, "lotOnly");
  const ground = await client.getPropertyTerrain({ key: "28345", scope: "lot" });
  assert.equal(ground.buffered, false);
  assert.equal(assessment.site.groundSamples, 873);
  assert.equal(assessment.site.groundCoverage, "lotOnly");
  assert.equal(ground.grid.values.toJson().filter(v => v !== null).length, 873);
  const model = await client.getPropertyModel({ key, rainMm: 10 });
  assert.equal(Math.round(model.catchment.grossLitres), 3215);
  assert.equal(model.sunlight,undefined);
  const solar = await client.getPropertyModel({key,rainMm:10,includeSun:true});
  assert.deepEqual(solar.catchment.toJson(),model.catchment.toJson());
  assert.equal(solar.sunlight.facets.length,model.catchment.facets.length);
  assert.equal(solar.sunlight.unavailable,"");
  assert.equal(solar.sunlight.sampleMinutes,1);
  assert(solar.sunlight.facets[0].winter.hours>0);
  for (const [index,facet] of solar.sunlight.facets.entries()) {
    const rain = model.catchment.facets[index];
    assert.deepEqual(facet.triangles,rain.triangles);
    assert.equal(facet.surfaceM2,rain.surfaceM2);
    assert(facet.samples>0);
    for (const season of [facet.summer,facet.winter]) {
      assert(season.hours>=0 && season.hours<=season.withoutTreesHours && season.withoutTreesHours<=9);
      for (const [bins,mean] of [[season.areaM2,season.hours],[season.withoutTreesM2,season.withoutTreesHours]]) {
        assert.equal(bins.length,19);
        assert(bins.every(area=>area>=0));
        assert(Math.abs(bins.reduce((a,b)=>a+b)-facet.surfaceM2)<1e-6);
        const lower=bins.reduce((a,b,i)=>a+i*b/2,0)/facet.surfaceM2;
        const upper=lower+.5*(1-bins[18]/facet.surfaceM2);
        assert(mean>=lower-1e-6 && mean<=upper+1e-6);
      }
    }
  }
  const shared = await client.getPropertyModel({key:"29778",includeSun:true});
  assert.equal(shared.sharedRoof,true);
  assert.match(shared.sunlight.unavailable,/buffer/);
  assert.equal(solar.sharedRoof,false);
  const noLight = await client.getPropertyModel({key:"28374",includeSun:true,rainMm:1});
  assert.match(noLight.sunlight.unavailable,/terrain/);
  assert.equal(noLight.sunlight.facets.length,0);
  assert(noLight.catchment.grossLitres>0);
  await assert.rejects(client.getPropertyModel({key:"29492",includeSun:true}),{code:Code.FailedPrecondition});

  for (const { scenario, uuid, settings } of catalog.examples) {
    const method = methods[catalog.operations.find(op => op.operationId === scenario).procedure];
    const report = await client[method]({ key: uuid, series: true });
    assert.deepEqual(report.input.toJson(), settings);
    assert(report.result.sampleAreaM2 > 0 && report.series.points.length > 1);
    if (scenario === "heat") {
      assert.equal(report.duration.threeHourM2, 564);
      assert.equal(report.duration.meanAddedHours, 4.32);
    }
    if (scenario === "wind") {
      const northeast = report.series.points.find(p => p.at === 45);
      assert.equal(northeast.withTrees, 35.81);
      assert.equal(northeast.withoutTrees, 77.51);
    }
  }
  const earlier=await client.getProperty({key:"29785",includeHistory:true});
  const history=earlier.history;
  if (process.env.ADDR_EXPECT_STANDARD==="1") assert(history.unavailable);
  assert.equal(street.photoArchive,undefined);
  await assert.rejects(client.querySites({photoVersion:"0".repeat(24)}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({minPhotoPercent:101}),{code:Code.InvalidArgument});
  await assert.rejects(client.querySites({photoReview:"confirmed"}),{code:Code.InvalidArgument});
  if (history.unavailable) {
    await assert.rejects(client.querySites({minPhotoPercent:0}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({photoReview:"flagged"}),{code:Code.FailedPrecondition});
    assert.notEqual(process.env.ADDR_EXPECT_HISTORY,"1");
    assert.equal(history.coveragePercent,undefined);
    assert.equal(history.captures.length,0);
  } else {
    const dates={minPhotoPercent:0,overview:"ids",limit:2};
    const all=await client.querySites(dates);
    assert.equal(all.photoArchive.coveredSites,104);
    assert.equal(all.photoArchive.fullSites,55);
    assert.equal(all.photoArchive.litSites,103);
    assert.deepEqual((await byGet.querySites(dates)).toJson(),all.toJson());
    assert(all.results.every(r=>r.photoCoverage.review===undefined));
    const checks=await client.querySites({photoReview:"flagged",overview:"ids",limit:25});
    assert.equal(checks.totals.sites,7);
    assert.deepEqual(all.photoReviews,{});
    const one=await client.querySites({photoReview:"flagged",limit:1,overview:"ids",photoVersion:checks.photoArchive.version});
    assert.equal(one.results.length,1);
    assert.equal(Object.keys(one.photoReviews).length,7);
    assert.deepEqual(one.photoReviews,checks.photoReviews);
    for (const row of checks.results) assert.deepEqual(one.photoReviews[row.addresses[0].id],row.photoCoverage.review);
    assert.equal(checks.results.flatMap(r=>r.photoCoverage.review.spots).length,26);
    const reviewed=await client.querySites({photoReview:"paving",photoVersion:checks.photoArchive.version});
    assert.equal(reviewed.results.length,1);
    assert.deepEqual(reviewed.photoReviews,{});
    const {review}=reviewed.results[0].photoCoverage;
    const direct=await client.getProperty({key:review.addressUuid,includeHistory:true});
    assert.equal(review.version,direct.history.version);
    assert.deepEqual(review.spots,direct.history.spots);
    assert.equal(review.flaggedM2,30.9);
    const version=all.photoArchive.version;
    const selected=await client.querySites({...dates,minPhotoPercent:100,photoVersion:version});
    assert.equal(selected.matchedIds.length,55);
    assert(selected.results.every(r=>r.photoCoverage.coveragePercent===100));
    assert((await client.querySites({...dates,minPhotoPercent:6.60})).matchedIds.includes(50999467));
    assert(!(await client.querySites({...dates,minPhotoPercent:6.61})).matchedIds.includes(50999467));
    await assert.rejects(client.querySites({...dates,photoVersion:"0".repeat(24)}),{code:Code.FailedPrecondition});
    await assert.rejects(client.querySites({...dates,minPhotoPercent:80,cursor:all.nextCursor}),{code:Code.InvalidArgument});
    assert.equal(history.coveragePercent,100);
    assert.deepEqual(history.captures.map(c=>c.acquired),["2023-12-20","2025-11-06"]);
    assert.equal(history.areas[0].kind,"lot");
    assert(history.spots.length>0);
    const partial=(await client.getProperty({key,includeHistory:true})).history;
    assert.equal(partial.coveragePercent.toFixed(2),"6.61");
    assert.equal(partial.areas[3].flaggedM2,undefined);
  }
  const tree={lon:145.311376994,lat:-37.790938718,heightM:8,diameterM:6,baseM:2};
  const planting=JSON.stringify([tree]);
  const plan={key:"30288",planting,series:true};
  const hot=await client.exploreHeat(plan);
  const effect=hot.canopy.impact;
  assert.equal(hot.canopy.planted[0].cell,956);
  assert.equal(hot.canopy.matches.length,20);
  assert.equal(hot.result.shadeM2,375);
  assert.equal(effect.newShadeM2,31);
  assert.equal(effect.retainedPercent,46.99);
  assert.equal(hot.series.points.find(p=>p.at===15).retained,effect.retainedPercent);
  assert.equal(hot.duration.oneHourNewM2,68);
  assert.equal(hot.duration.meanNewHours,.27);
  const historical=await client.exploreHeat({...plan,historicalHeights:true});
  assert.equal(historical.result.shadeM2,376);
  assert.equal(historical.canopy.impact.newShadeM2,31);
  const trialWind=await client.exploreWind(plan);
  assert.equal(trialWind.canopy.impact.screenedPoints,2.73);
  assert.equal(trialWind.series.points.find(p=>p.at===45).retained,trialWind.series.points.find(p=>p.at===45).withTrees);
  await assert.rejects(client.exploreHeat({...plan,key}),{code:Code.InvalidArgument});
  await assert.rejects(client.exploreWind({...plan,planting:JSON.stringify([tree,tree])}),{code:Code.InvalidArgument});
  const wind = await client.exploreWind({ key: catalog.examples.find(e => e.scenario === "wind").uuid, trees: false, bearing: 0 });
  assert.equal(wind.input.trees, false);
  assert.equal(wind.input.bearing, 0);
  await assert.rejects(client.searchProperties({ q: "x", limit: 13 }), { code: Code.InvalidArgument });
  await assert.rejects(client.getProperty({ key: "999999999999" }), { code: Code.NotFound });
  await assert.rejects(client.getPropertyTerrain({ key: "5d231741-7bdc-40ae-9645-de8db2bb10e8" }),
    { code: Code.FailedPrecondition });
  console.log("Verified all Connect operations using", useBinaryFormat ? "binary protobuf" : "JSON");
}
