// Synthetic fixtures for map selection, evidence, roof volumes and downloads.
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {buildSync} from "esbuild";

const modules=["sites/heat","sites/question","sites/types","sites/region","sites/map","sites/roof","sites/export","sites/client","property-layers","roof-solid"];
const code=buildSync({
  stdin:{contents:modules.map(n=>'export * from "./src/lib/'+n+'"').join("\n"),resolveDir:process.cwd()},
  bundle:true,platform:"node",format:"cjs",packages:"external",write:false,
}).outputFiles[0].text;
const out={exports:{}};
new Function("module","exports","require",code)(out,out.exports,createRequire(import.meta.url));
const {spatialMeasure,regionRing,category,stripComparisons,studyBuilding,screen,world,fit,displayEvidence,roofPaths,roofLonLat,roofCatchment,selectionExport,
  siteGeoJson,terrainGeoJson,daylightGeoJson,sitePolygons,siteUrl,assessmentUrl}=out.exports;
{
  const tile={release:{metresLon:88100,metresLat:111000,bounds:[145.30,-37.80,145.34,-37.76]},outlines:[],streets:[]};
  const pin={lon:145.3125228881836,lat:-37.79043960571289};
  const register=out.exports.district(tile);
  assert.deepEqual(register.project([145.30,-37.76]),[0,0]);
  const photo=out.exports.district(tile,pin);
  const mark=[145.314522742,-37.791493316];
  const [x,y]=photo.project(mark);
  assert(x>175 && x<177 && y>117 && y<118,"East and south of the pin");
  const [lon,lat]=photo.invert([x,y]);
  assert(Math.abs(mark[0]-lon)<1e-10 && Math.abs(mark[1]-lat)<1e-10);
  assert(photo.window.left<0 && photo.window.top<0 && photo.window.right>x && photo.window.bottom>y);
}
const choices={streetNames:["CAMBRIDGE ROAD","KIPLING AVENUE","KYA-LAMI RISE","THE RIDGE"],planning:{options:[{code:"SBO"}]},study:false};
assert.deepEqual(out.exports.siteFilters(new URLSearchParams("minPhotoPercent=0&minControlPercent=79.2&planningCode=DDO5&limit=10"),
  ["minPhotoPercent","minControlPercent","planningCode","streetName"]),{minPhotoPercent:0,minControlPercent:79.2,planningCode:"DDO5"});
assert.equal(out.exports.colour({},"photos",100),out.exports.fullPhotoColour);
assert.notEqual(out.exports.colour({},"photos",99.9999),out.exports.fullPhotoColour);
assert.notEqual(out.exports.colour({},"photos",0),out.exports.colour({},"photos"));
// Map clusters keep source indices after a filter, even for a single site.
const records={45:{version:"photo-one",addressUuid:"abc",spots:[
  {lon:1,lat:10,kind:"roof"},{lon:3,lat:11,kind:"paving"},{lon:220,lat:0,kind:"roof"}]},
  91:{version:"photo-two",addressUuid:"def",spots:[{lon:3,lat:11,kind:"canopy"}]}};
const {reviewGroups,zoomToReviews,reviewLink}=out.exports;
const projection={project:p=>p},start={x:0,y:0,scale:1},phone={width:320,height:360};
const allPoints=reviewGroups(records,"flagged",projection,start,phone);
assert.equal(allPoints.total,4);
assert.equal(allPoints.groups.length,1);
assert.equal(allPoints.groups[0].points.length,3);
const next=zoomToReviews(allPoints.groups[0].bounds,start,phone);
const close=reviewGroups(records,"flagged",projection,next,phone);
assert.equal(next.scale,out.exports.maxScale);
assert.deepEqual(close.groups.map(g=>g.points.length),[1,2]); // coincident points keep both links
const paving=reviewGroups(records,"paving",projection,start,phone);
assert.equal(paving.total,1);
assert.deepEqual(paving.groups[0].points,[{id:45,index:1}]);
assert.deepEqual(paving.groups[0].at,[163,191]);
const target="/explore?address=45&addressUuid=abc&view=history&photoReview=paving&photoSpot=2&photoComparison=photo-one";
assert.equal(reviewLink(45,records[45],{photoReview:"paving"}),target);
assert.equal(reviewLink(45,records[45],{photoReview:"flagged"},1),target.replace("paving","flagged"));
assert.equal(reviewLink(45,records[45],{photoReview:"roof"},1),undefined);
assert.equal(reviewLink(45,records[45],{photoReview:"flagged"},3),undefined);
assert.equal(reviewLink(45,undefined,{photoReview:"roof"}),undefined);
assert.equal(String(out.exports.selectionFilters(new URLSearchParams(
  "streetName=HULL+ROAD&minPhotoPercent=0&photoReview=paving&cursor=old&next=//remote&snapshot=stale&address=1"))),
  "streetName=HULL+ROAD&minPhotoPercent=0&photoReview=paving");
{
  const one={pin:[4,17],row:{id:1},label:"1 Hull Road",addressId:1},two={pin:[6,17],row:{id:2},addressId:2};
  const map={byId:new Map([[1,one],[2,two]])},ids=new Set([1,2]);
  const base={...map,sites:[one,two],project:([x,y])=>[x+2,y-1]};
  assert.equal(out.exports.streetPins(base,{}),base);
  const alternate=out.exports.streetPins(base,{1:{id:201,name:"6-10 KIPLING AVENUE MOOROOLBARK 3138",lon:20,lat:30}});
  const link=alternate.byId.get(1);
  assert.equal(link.addressId,201);
  assert.equal(link.label,"6-10 Kipling Avenue");
  assert.deepEqual(link.pin,[22,29]);
  assert.equal(link.row,one.row);
  assert.equal(alternate.byId.get(2),two);
  assert.equal(alternate.sites[0],link);
  assert.equal(out.exports.hitMatchPin(alternate,ids,[22,29],.7),link);
  assert.equal(base.byId.get(1).addressId,1);
  assert.deepEqual(one.pin,[4,17]);
  assert.equal(out.exports.hitMatchPin(map,ids,[5.9,17],.7),two);
  assert.equal(out.exports.hitMatchPin(map,ids,[4,17],.7),one);
  assert.equal(out.exports.hitMatchPin(map,ids,[4,17],.7,1),two);
  assert.equal(out.exports.hitMatchPin(map,ids,[40,17],.7),undefined);
  assert.equal(out.exports.showMatchPins(ids,"sewer",.9),true);
  assert.equal(out.exports.showMatchPins(ids,"photos",.9),false);
}
const drainageIndex={version:"d".repeat(24),provider:"Example",retrieved:"2026-12-13",radiusM:150,
  catchments:[{code:"5560",name:"BRUSHY CREEK (UPPER)"},{code:"0409",name:"KILSYTH"}],
  sources:[{layer:"mw_drain_catchments",available:true},{layer:"mw_waterways",available:true}]};
const hydroIndex={...drainageIndex,catchments:[],sources:["hydrants","drains","waterbodies","dams","streams","tanks"].map(layer=>({layer,available:layer!=="tanks"}))};
const askHydro=text=>out.exports.parseSiteQuestion(text,{...choices,drainageIndex,hydroIndex});
assert.deepEqual(askHydro("Find sites within 30 metres of a hydrant").query,{hydroLayer:"hydrants",maxHydroDistanceM:30});
assert.deepEqual(askHydro("Within 0 m of a mapped water area").query,{hydroLayer:"waterbodies",maxHydroDistanceM:0});
assert.deepEqual(askHydro("within 0 m of a Vicmap drain and within 30 m of a waterway").query,
  {hydroLayer:"drains",maxHydroDistanceM:0,waterLayer:"mw_waterways",maxWaterDistanceM:30});
assert.ok(out.exports.parseSiteQuestion("within 30 m of a hydrant",choices).error);
for (const query of ["within 10 m of a water tank","within 151 m of a Vicmap stream","near a pipe","within 1 m of a lake",
  "within 0 m of a Vicmap drain and within 30 m of a hydrant"]) assert.ok(askHydro(query).error,query);
const wet={catchments:[{code:"5560",percent:99},{code:"0409",percent:1}],
  nearby:{count:1,layer:"mw_waterways",sourceId:"2585",distanceM:0}};
const byWater={catchmentCode:"0409",catchmentSplit:"multiple",waterLayer:"mw_waterways",maxWaterDistanceM:0};
const askWater=text=>out.exports.parseSiteQuestion(text,{...choices,drainageIndex});
assert.deepEqual(askWater("Find sites in catchment 0409 with multiple catchments and within 0 m of a waterway").query,byWater);
assert.ok(askWater("within 30 metres of a retarding basin").error);
assert.deepEqual(askWater("within 30 metres of a waterway").query,{waterLayer:"mw_waterways",maxWaterDistanceM:30});
assert.ok(out.exports.meetsCatchments(wet.catchments,byWater));
assert.equal(out.exports.meetsCatchments(wet.catchments,{catchmentSplit:"aboveOne"}),false);
assert.equal(out.exports.meetsCatchments([{code:"5560",percent:100}],byWater),false);
assert.equal(out.exports.drainageColour(wet),out.exports.drainageColours[0]);
assert.equal(out.exports.drainageColour({catchments:wet.catchments}),out.exports.drainageColours[1]);
for (const q of ["within 150.1 m of a waterway","within 10 of a waterway","catchment 409","catchment 9999",
  "multiple catchments and split catchments","sites with no flood risk","within 5 m of a pipe"]) assert.ok(askWater(q).error,q);
assert.ok(out.exports.parseSiteQuestion("split catchments",choices).error);
const waterURL=new URL(out.exports.drainageLink({id:7,uuid:"vicmap-addr-7"},{...byWater,cursor:"stale"}),"http://localhost");
assert.equal(waterURL.searchParams.get("tool"),"water");
assert.equal(waterURL.searchParams.has("cursor"),false);
assert.deepEqual(out.exports.siteFilters(waterURL.searchParams,out.exports.filters),byWater);
const utilityIndex={sha256:"c".repeat(64),retrieved:"2026-12-13",insetM:2,minLineM:1,note:"Test only",options:[
  {layer:"vic_easements_approved",label:"Approved easement",provider:"provider",credit:"test",reuse:"local"},
  {layer:"mw_drains_survey_2021",label:"Survey drain · 2021"},{layer:"yvw_sewer_branches",label:"Sewer branch"},
]};
const lineMatch={lines:2,insetLines:1,firstSourceId:"easement.12"};
for (const [insetLines,key] of [[1,"retained"],[0,"below"],[null,"unavailable"]]) {
  const m={...lineMatch,insetLines};
  assert.equal(out.exports.insetGroup(m),key);
  assert.equal(out.exports.colour({},"utilities",undefined,undefined,m),out.exports.crossingColours[key]);
}
const askLine=q=>out.exports.parseSiteQuestion(q,{...choices,utilityIndex});
assert.deepEqual(askLine("Find approved easements and retained after inset").query,
  {utilityLayer:"vic_easements_approved",utilityInset:"retained"});
assert.deepEqual(askLine("Survey drains on Kipling Avenue").query,{utilityLayer:"mw_drains_survey_2021",streetName:"KIPLING AVENUE"});
assert.deepEqual(askLine("Sewer branches with inset unavailable").query,{utilityLayer:"yvw_sewer_branches",utilityInset:"unavailable"});
assert.match(askLine("below inset threshold").error,/line layer/);
assert.match(askLine("sewer branches and survey drains").error,/one condition/);
assert.match(out.exports.parseSiteQuestion("power lines",choices).error,/local utility/);
assert.equal(out.exports.serviceLink({id:45,uuid:"abc"},{utilityLayer:"vic_easements_approved",
  utilityInset:"below",utilityDigest:"c".repeat(64),cursor:"old"},"vic_easements_approved","easement.7"),
  "/explore?address=45&addressUuid=abc&view=design&utilityLayer=vic_easements_approved&utilityInset=below&tool=services&service=vic_easements_approved%2Feasement.7");
const sewerMatch={inside:1,boundary:1,nearby:2,firstLayer:"yvw_sewer_branches",firstSourceId:"SEWERBRANCHES.9"};
assert.equal(out.exports.sewerLocations(sewerMatch),"1 inside · 1 at the edge · 2 nearby");
assert.equal(out.exports.serviceLink({id:45,uuid:"abc"},{sewerReview:"inside",streetName:"HULL ROAD",
  cursor:"old",sewerVersion:"old",next:"//remote"},sewerMatch.firstLayer,sewerMatch.firstSourceId),"/explore?address=45&addressUuid=abc&view=design&streetName=HULL+ROAD&sewerReview=inside&tool=services&service=yvw_sewer_branches%2FSEWERBRANCHES.9");
for(const [kind,inside,boundary] of [["inside",1,1],["boundary",0,1],["nearby",0,0]]) {
  assert.equal(out.exports.colour({},"sewer",undefined,{...sewerMatch,inside,boundary}),out.exports.sewerColours[kind]);
}
const interpret=text=>out.exports.parseSiteQuestion(text,choices);
{
  const heat=text=>out.exports.parseSiteQuestion(text,{...choices,heatAvailable:true});
  assert.deepEqual(heat("Find sites with block heat ≥ 8°C and block trees below 15% and lot canopy below 10%").query,
    {minHeatC:8,blockTreesBelow:15,canopyBelow:10});
  assert.deepEqual(heat("Cambridge Road, mesh block 20653860000").query,
    {streetName:"CAMBRIDGE ROAD",heatBlock:"20653860000"});
  assert.deepEqual(heat("heat excess at least 0 C").query,{minHeatC:0});
  assert(heat("block trees below 0%").error);
  assert(heat("unmapped heat pins and block heat ≥ 8°C").error);
  assert(interpret("multiple heat blocks").error);
  assert.deepEqual(heat("multiple heat blocks").query,{heatScope:"multiple"});
  assert.deepEqual(heat("partial heat coverage").query,{heatScope:"partial"});
  assert(heat("air temperature ≥ 30°C").error);
  assert.equal(out.exports.share(99.999999),">99.9%");
  assert.equal(out.exports.share(.0004),"<0.1%");
  assert.equal(out.exports.excess(-1.65),"−1.65°C");
  assert.equal(out.exports.blockColour({excessC:8},"heat"),out.exports.blockScales.heat.colours[4]);
  assert.equal(out.exports.blockColour({treePercent:15},"trees"),out.exports.blockScales.trees.colours[3]);
}
assert.deepEqual(interpret("Which sites on Cambridge Rd have a slope of at least 10% and canopy below 15%?").query,
  {streetName:"CAMBRIDGE ROAD",minGrade:10,canopyBelow:15});
assert.deepEqual(interpret("Show me sites on Cambridge Road with slope at least 10% and canopy below 15%").query,
  {streetName:"CAMBRIDGE ROAD",minGrade:10,canopyBelow:15});
assert.deepEqual(interpret("Kya-Lami Rise, grade ≥ 0%, nature strip at least 5.2 metres wide").query,
  {streetName:"KYA-LAMI RISE",minGrade:0,minStripWidth:5.2});
assert.deepEqual(interpret("Find lots in Mooroolbark with SBO covering at least 1% of the site and buffered terrain").query,
  {planningCode:"SBO",minControlPercent:1,ground:"buffered"});
assert.deepEqual(interpret("Show properties with flood planning controls on Kipling Ave").query,
  {streetName:"KIPLING AVENUE",flood:"planning"});
for (const [text,query] of [
  ["lots over 600 m²",{minLotM2:600}],["Blocks over 1,000 square metres",{minLotM2:1000}],["sites with land under 800 sqm and slope under 5%",{maxLotM2:800,maxGrade:5}],
  ["Lots in Mooroolbark over 600m2 on Cambridge Rd",{minLotM2:600,streetName:"CAMBRIDGE ROAD"}],["more than 700 m² of land and grade above 10%",{minLotM2:700,minGrade:10}],
  ["land at least 500 m², land up to 900 m²",{minLotM2:500,maxLotM2:900}],["Properties smaller than 500 m2",{maxLotM2:500}],["slope less than 3 percent",{maxGrade:3}],["slope greater than 10%",{minGrade:10}],
  ["sites with at least 20 m² of remaining land",{minRemainingM2:20}]]) assert.deepEqual(interpret(text).query,query,text);
// A size on its own could be a roof or a yard, so it still has to say which.
for (const text of ["over 600 m²","Cambridge Road and over 600 m²","roof over 600 m²","lots over 600","lots over 600 m","slope under 5 m","lots over 900 m² and land under 600 m²"]) assert(interpret(text).error,text);
assert.deepEqual(interpret("The Ridge with less than 20 percent tree canopy").query,
  {streetName:"THE RIDGE",canopyBelow:20});
assert.deepEqual(interpret("Sites on Cambridge Road with two photo dates").query,{streetName:"CAMBRIDGE ROAD",minPhotoPercent:0});
assert.deepEqual(interpret("Find sites where both photos cover at least 80%").query,{minPhotoPercent:80});
assert.deepEqual(interpret("Photo overlap ≥ 90.5% and slope ≥ 5%").query,{minPhotoPercent:90.5,minGrade:5});
assert.deepEqual(interpret("Show lots with full photo overlap").query,{minPhotoPercent:100});
assert.match(interpret("Sites with flagged sewer records").error,/local utility/);
assert.deepEqual(out.exports.parseSiteQuestion("Sites with sewer flags inside on Cambridge Road",
  {...choices,sewerAvailable:true}).query,{sewerReview:"inside",streetName:"CAMBRIDGE ROAD"});
assert.deepEqual(interpret("Sites with roof photo differences and photo overlap ≥ 80%").query,{photoReview:"roof",minPhotoPercent:80});
assert.deepEqual(interpret("Find sites with flagged photos on Cambridge Road").query,{photoReview:"flagged",streetName:"CAMBRIDGE ROAD"});
for(const q of ["roof replaced","tree removal","confirmed additions","photo overlap ≥ 101%","photo overlap ≥ 80","photo overlap < 20%","two photo dates or flood controls","Find lots","on Cambridge","canopy below 2","canopy < 0%","canopy < 101%",
  "slope ≥ 1% or canopy < 1%","not in SBO","SBO covering at least 200%","Cambridge Road with flood study overlap",
  "Cambridge Road and Kipling Avenue","canopy < 2% and canopy < 7%","Kipling Avenue and cheap","strip at least 3 ft",
  "Cambridge Road with no flood risk","Cambridge Road with slope ≥ 10% and"]) {
  assert.ok(interpret(q).error && !interpret(q).query,q);
}
const widths=stripComparisons([undefined,2,9,4,4,6,null,12]);
assert.equal(widths.size,5);
assert.deepEqual(widths.get(4),{medianM:5,measuredSites:6,atLeastAsWide:5});
assert.equal(widths.get(12).atLeastAsWide,1);
assert.equal(stripComparisons([null,undefined]).size,0);
assert.equal(stripComparisons([1,3,10]).get(1).medianM,3);
const box=(x,y,u,v)=>[[x,y],[u,y],[u,v],[x,v],[x,y]];
const shape=(...coordinates)=>({type:"Polygon",coordinates});
const approx=(x,y)=>assert(Math.abs(x-y)<.000001,x+" differs from "+y);
const release={version:"a".repeat(24),bounds:[0,0,10,10],metresLon:1,metresLat:1,sources:[],planningDate:"2026-01-01"};
const selection=spatialMeasure({bbox:"1,1,5,5"},release);
const drawing=spatialMeasure({polygon:JSON.stringify(box(1,1,5,5).reverse())},release);
for (const clip of [selection,drawing]) {
  assert.equal(clip(shape(box(-1,-1,1,2))),0);
  assert.equal(clip(shape(box(5,5,8,8))),0);
  approx(clip(shape(box(0,0,10,10),box(.5,.5,6,6))),0);
  approx(clip(shape(box(0,0,10,10),box(2,2,3,4))),14);
  approx(clip({type:"MultiPolygon",coordinates:[[box(0,0,2,2)],[box(4,1,7,4)]]}),4);
  approx(clip(shape(box(4.99,0,6,10))),.04);
}
const concave=spatialMeasure({polygon:"[[1,1],[5,1],[5,2],[2,2],[2,5],[1,5]]"},release);
approx(concave(shape(box(0,0,10,10))),7);
assert.equal(concave(shape(box(2,2,3,3))),0);
assert.equal(regionRing({}),null);
for (const bbox of ["0,1,1,0","0,1,,2","-181,0,1,1","2,3,2,4","-3,4,5,91","0,0,NaN,6"]) {
  assert.throws(()=>regionRing({bbox}));
}
for (const polygon of ["bad","[]","[[1,1],[0,0],[1,0],[0,1]]","[[1,1],[1,1],[0,0]]",
  "[[1,1],[2,2],[3,3]]","[[1,1],[1,2],[2,99]]","[[1,1],null,[2,2]]","[[0,0],[1,0],[0.5,0],[0,1]]"]) {
  assert.throws(()=>regionRing({polygon}));
}
assert.throws(()=>regionRing({polygon:"[]",bbox:"1,2,3,4"}));
assert.equal(category(0,null),"incomplete");
assert.equal(category(null,0),"incomplete");
assert.equal(category(0,0),"neither");
assert.equal(category(.01,0),"planningOnly");
assert.equal(category(0,2),"studyOnly");
assert.equal(category(.1,2),"both");
assert.equal(studyBuilding({studyM2:1,studyBuildingM2:null}),"studyUnknown");
assert.equal(studyBuilding({studyM2:1,studyBuildingM2:0}),"studyMiss");
assert.equal(studyBuilding({studyM2:1,studyBuildingM2:.01}),"studyHit");
assert.equal(studyBuilding({studyM2:0,studyBuildingM2:0}),"");
for (const size of [{width:320,height:340},{width:1800,height:1000}]) {
  const v=fit({left:0,right:350,top:0,bottom:120},size);
  const local=world(v,size,screen(v,size,[83.222,14.1]));
  approx(local[0],83.222);approx(local[1],14.1);
}
assert.equal(siteUrl({minGrade:0,flood:"both"}),"/api/v1/sites?minGrade=0&flood=both");
assert.equal(assessmentUrl("vicmap-addr-22"),"/api/v1/properties/vicmap-addr-22/assessment");

const terrain={uuid:"test",version:"v1",buffered:false,grid:{
  cols:2,rows:2,west:0,north:2,origin:{lat:0,lon:0},step:1,values:[0,null,2,3],
}};
const heights=terrainGeoJson(terrain);
assert.equal(heights.features.length,3);
assert.equal(heights.features[0].properties.elevation_m_ahd,0);
assert.equal(heights.features[0].properties.buffered,false);
for (const degree of heights.features[1].geometry.coordinates) approx(degree*40075016.686/360,.5);
const summer={uuid:"a",input:{scenario:"heat",season:"summer",trees:false},result:{assumptions:["Approximate"]}};
const added=daylightGeoJson(summer,{kind:"addedShade",duration:{addedShade:terrain.grid}});
assert.equal(added.features[0].properties.crowns,"paired");
assert.equal(added.features.length,3);
assert.equal(added.features[2].properties.hours,3);
assert.throws(()=>daylightGeoJson({...summer,result:null},{kind:"directSun",duration:{}}));

// Two adjacent triangles per plane. The vertical end is excluded, and a
// separate flat awning must not be merged with the pitched faces.
const mesh={
  points:[[0,0,0],[2,0,2],[2,3,2],[0,3,0],[4,0,0],[4,3,0],[0,0,2],[6,0,0],[7,0,0],[6,1,0]],
  groups:{roof:[0,1,2,0,2,3,1,4,5,1,5,2,0,6,1,7,8,9]},measurements:{plan:12.5},
};
const rain=roofCatchment(mesh,10);
assert.equal(rain.grossLitres,125);
const paths=roofPaths({...mesh,catchment:rain},([x,y])=>[x,-y]);
assert.equal(paths.length,rain.facets.length);
assert.equal(paths[0],"M0,0L2,0L2,-3ZM0,0L2,-3L0,-3Z");
const outlines=roofPaths({...mesh,catchment:rain},([x,y])=>[x,-y],true);
assert.equal(outlines[0],"M0,0L2,0L2,-3L0,-3Z");
const {roofStudy,studyLink,sunAssessment}=out.exports;
const choice=roofStudy(new URLSearchParams("roofStudy=sun"));
assert.deepEqual(choice,{sun:true,season:"winter",trees:true,min:4});
assert.equal(roofStudy(new URLSearchParams("sunHours=4h&roofSeason=may")).min,4);
assert.equal(out.exports.facetIndex("a",out.exports.facetKey("a",10)),10);
assert.equal(out.exports.facetIndex("b",out.exports.facetKey("a",10)),0);
assert.equal(out.exports.facetIndex("a","a:-1"),0);
const summerLink="?x=1"+studyLink({...choice,trees:false,min:9,season:"summer"});
assert.deepEqual(roofStudy(new URLSearchParams(summerLink)),{...choice,trees:false,min:9,season:"summer"});
const hours={hours:4,withoutTreesHours:6,
  areaM2:Array.from({length:19},(_,i)=>i===7 || i===9 ? 2 : 0),
  withoutTreesM2:Array.from({length:19},(_,i)=>i===12 ? 4 : 0)};
const mock={catchment:{facets:[{}]},sunlight:{facets:[{winter:hours,summer:hours}]}};
// One half qualifies despite the face's mean meeting the threshold exactly.
assert.equal(sunAssessment(mock,choice).total,2);
assert.equal(sunAssessment(mock,choice).loss,2);
assert.equal(sunAssessment(mock,choice).gain,2);
assert.equal(sunAssessment(mock,choice).drop,0);
assert.equal(sunAssessment(mock,{...choice,min:9}).drop,undefined);
assert.equal(sunAssessment(mock,{...choice,min:6,trees:false}).drop,4);
assert.equal(sunAssessment(mock,{...choice,min:5}).total,0);
assert.equal(sunAssessment(mock,{...choice,trees:false,min:6}).total,4);
assert.equal(sunAssessment({...mock,sunlight:{unavailable:"No terrain",facets:[]}},choice),undefined);
assert.equal(sunAssessment({...mock,sunlight:{facets:[{winter:hours}]}},choice),undefined);
const geo=roofLonLat({lon:145.3,lat:-37.8});
const [lon,lat]=geo([10,12]);
const metres=40075016.686*Math.cos(-37.8*Math.PI/180);
const northing=y=>Math.log(Math.tan(Math.PI/4+y*Math.PI/360));
approx((lon-145.3)*metres/360,10);
approx((northing(lat)-northing(-37.8))*metres/(2*Math.PI),12);
assert.equal(rain.facets.length,3);
assert.deepEqual(rain.facets.map(f=>f.bearing),[270,90,null]);
approx(rain.facets[0].pitchDegrees,45);
approx(rain.facets[0].surfaceM2,6*Math.SQRT2);
approx(rain.facets.reduce((s,f)=>s+f.grossLitres,0),125);
assert(roofCatchment(mesh,0).facets.every(f=>f.grossLitres===0));

const sample=id=>({key:"row"+id,lot:shape(box(0,0,1,1)),addresses:[{id,uuid:"key"+id,name:"=Check me"}],
  layers:[{kind:"planning",geometry:shape(box(0,0,1,.5))},{kind:"study",geometry:shape(box(0,0,.5,1))}],
  planningM2:.5,planningBuildingM2:null,studyM2:.5,studyBuildingM2:0,controls:[{code:"SBO"}],studies:[],
  checks:[],footprintIds:[],overlappingIds:[],frontages:[],trails:[],within:{lotM2:.4,studyM2:.2},
});
const original={type:"FeatureCollection",features:[{type:"Feature",properties:{role:"aerial_roof"}}]};
const display=displayEvidence(original,{site:sample(2),release});
assert.deepEqual(display.features.map(f=>f.properties.role),["flood_plan","flood_extent","aerial_roof"]);
assert.equal(original.features.length,1);
assert.equal(display.features[0].properties.building,null);
assert.equal(display.features[1].properties.building,0);
assert.equal(displayEvidence(original),original);
const whole={totals:{sites:2},results:[sample(1),sample(2)],matchedIds:[1,2],release,note:"fixture"};
{
  const {meetsHeat}=out.exports;
  const block={code:"20653860000",excessC:8,treePercent:15};
  const heatIndex={version:"f".repeat(24),year:2018};
  const gap={addressId:1,pinStatus:"outside",suburbStatus:"outside",coveragePercent:15,shares:[{block,percent:15}]};
  const full={...gap,block,pinStatus:"mapped",addressId:2,coveragePercent:100,shares:[{block,percent:100}]};
  assert(meetsHeat(gap,{heatScope:"partial"}));
  assert(meetsHeat(gap,{heatScope:"unmapped"}));
  assert(!meetsHeat(gap,{minHeatC:0}));
  assert(meetsHeat(full,{minHeatC:8}));
  assert(!meetsHeat(full,{blockTreesBelow:15}));
  assert(!meetsHeat(full,{heatScope:"partial"}));
  assert(!meetsHeat(full,{heatScope:"multiple"}));
  const selected={...whole,heatIndex,results:[{...sample(1),heat:gap},{...sample(2),heat:full}]};
  const {signal}=new AbortController();
  const save=(format="geojson",q={heatScope:"all"})=>selectionExport(q,selected,signal,()=>{},format);
  const before=globalThis.fetch;
  let page=selected;
  try {
    globalThis.fetch=async url=>{
      const params=new URL(url,"http://localhost").searchParams;
      assert.equal(params.get("heatVersion"),heatIndex.version);
      return Response.json(page);
    };
    const exported=JSON.parse(await (await save()).text());
    const [a,b]=exported.features.map(f=>f.properties);
    assert.equal(a.heat_block_excess_c,null);
    assert.equal(a.heat_lot_shares_pct,"15");
    assert.equal(a.heat_coverage_pct,15);
    assert.equal(b.heat_block_excess_c,8);
    assert.equal(exported.heatIndex.version,heatIndex.version);
    const csv=await (await save("csv")).text();
    assert(csv.includes("heat_block_code"));
    assert(csv.includes("20653860000"));
    await assert.rejects(save("csv",{minHeatC:0}),/selection changed/);
    await assert.rejects(save("csv",{heatScope:"all",heatVersion:"old"}),/heat layer/);
    for (const bad of [{...selected,heatIndex:{version:"old"}},
      ...[undefined,{...gap,addressId:2},{...gap,coveragePercent:100},{...gap,block}].map(heat=>
        ({...selected,results:[{...sample(1),heat},selected.results[1]]}))]) {
      page=bad;
      await assert.rejects(save(),/selection changed/);
    }
  } finally { globalThis.fetch=before; }
}
{
  const query={hydroLayer:"waterbodies",maxHydroDistanceM:0};
  const vicmap={ufi:48972870,pfi:17519203,code:"wetland_swamp",qualityId:5894,created:"2016-02-09T09:45:18Z"};
  const area={features:1,areaM2:12,percent:3};
  const record={layer:"waterbodies",sourceId:"hy_water_area_polygon.107911",count:1,distanceM:0,vicmap,hydroArea:area};
  // Touching a boundary and covering land both qualify at zero distance.
  const touch={...record,hydroArea:{features:0,areaM2:0,percent:0}};
  const selected={...whole,hydroIndex,hydroMatches:{1:record,2:touch}};
  const {signal}=new AbortController();
  const save=(format="geojson")=>selectionExport(query,selected,signal,()=>{},format);
  const before=globalThis.fetch;
  let page=selected;
  try {
    globalThis.fetch=async path=>{
      const url=new URL(path,"http://localhost");
      assert.equal(url.searchParams.get("hydroVersion"),hydroIndex.version);
      assert.equal(url.searchParams.get("maxHydroDistanceM"),"0");
      return Response.json(page);
    };
    const result=JSON.parse(await (await save()).text());
    const [a,b]=result.features.map(f=>f.properties);
    assert.equal(a.hydro_site_m2,12);
    assert.equal(a.hydro_ufi,vicmap.ufi);
    assert.equal(b.hydro_site_m2,0);
    assert.equal(b.hydro_nearest_m,0);
    assert.equal(result.hydroIndex.version,hydroIndex.version);
    assert((await (await save("csv")).text()).includes("wetland_swamp"));
    for (const bad of [{...selected,hydroIndex:{...hydroIndex,version:"old"}},{...selected,hydroMatches:{}},
      ...[{distanceM:1},{layer:"dams"},{sourceId:"hy_water_point.1"},{count:0},
        ...[{ufi:0},{qualityId:1.2},{code:"watercourse_stream"},{created:"missing"}].map(m=>({vicmap:{...vicmap,...m}})),
        ...[{features:-1,areaM2:0,percent:0},{features:1.5},{features:2},{percent:0},{percent:101},{areaM2:0}]
          .map(m=>({hydroArea:{...area,...m}}))].map(m=>({...selected,hydroMatches:{1:{...record,...m},2:touch}}))]) {
      page=bad;
      await assert.rejects(save(),/selection changed/);
    }
  } finally { globalThis.fetch=before; }
}
{
  const selected={...whole,drainageIndex,drainageMatches:{1:wet,2:wet}};
  const {signal}=new AbortController();
  const save=()=>selectionExport(byWater,selected,signal,()=>{},"geojson");
  const before=globalThis.fetch;
  try {
    let page=selected;
    globalThis.fetch=async path=>{
      const url=new URL(path,"http://localhost");
      assert.equal(url.searchParams.get("drainageVersion"),drainageIndex.version);
      assert.equal(url.searchParams.get("maxWaterDistanceM"),"0");
      return Response.json(page);
    };
    const exported=JSON.parse(await (await save()).text());
    const attrs=exported.features[0].properties;
    assert.equal(attrs.drainage_nearest_m,0);
    assert.equal(attrs.drainage_max_m,0);
    assert.equal(attrs.drainage_codes,"5560 | 0409");
    assert.equal(attrs.drainage_selected_pct,1);
    assert.equal(exported.drainageIndex.version,drainageIndex.version);
    for (const bad of [{...selected,drainageMatches:{}},{...selected,drainageIndex:{...drainageIndex,version:"other"}},
      ...[{...wet,catchments:wet.catchments.slice(0,1)},{...wet,nearby:{...wet.nearby,distanceM:1}},
        {...wet,nearby:{...wet.nearby,sourceId:""}},{...wet,nearby:null}].map(w=>({...selected,drainageMatches:{1:w,2:wet}}))]) {
      page=bad;
      await assert.rejects(save(),/selection changed/);
    }
  } finally { globalThis.fetch=before; }
}
{
  const sewerArchive={version:"e".repeat(24),provider:"water",retrieved:"2026-12-13",sourceUrl:"local",note:"Check on site"};
  const test={...whole,sewerArchive,sewerMatches:{1:sewerMatch,2:sewerMatch}};
  const {signal}=new AbortController();
  const save=()=>selectionExport({sewerReview:"inside"},test,signal,()=>{},"geojson");
  const before=globalThis.fetch;
  try {
    let page=test;
    globalThis.fetch=async path=>{
      const url=new URL(path,"http://localhost");
      assert.equal(url.searchParams.get("sewerVersion"),sewerArchive.version);
      return Response.json(page);
    };
    const evidence=JSON.parse(await (await save()).text());
    assert.equal(evidence.features[1].properties.sewer_inside,1);
    assert.equal(evidence.features[0].properties.sewer_review,"inside");
    assert.equal(evidence.sewerArchive.version,sewerArchive.version);
    assert.doesNotMatch(JSON.stringify(evidence),/levelCheck|INVERT|DEPTH/);
    page={...test,sewerMatches:{}};
    await assert.rejects(save(),/selection changed/);
    page={...test,sewerArchive:{...sewerArchive,version:"old"}};
    await assert.rejects(save(),/selection changed/);
    page={...test,sewerMatches:{...test.sewerMatches,1:{...sewerMatch,inside:0}}};
    await assert.rejects(save(),/selection changed/);
  } finally { globalThis.fetch=before; }
}
{
  const layer=utilityIndex.options[0].layer;
  const selection={...whole,utilityIndex,utilityMatches:{1:lineMatch,2:{...lineMatch,insetLines:null}}};
  const {signal}=new AbortController();
  const save=(filters={},format="geojson")=>selectionExport({utilityLayer:layer,...filters},selection,signal,()=>{},format);
  const before=globalThis.fetch;
  try {
    let page=selection;
    globalThis.fetch=async path=>{
      const url=new URL(path,"http://localhost");
      assert.equal(url.searchParams.get("utilityLayer"),layer);
      assert.equal(url.searchParams.get("utilityDigest"),utilityIndex.sha256);
      return Response.json(page);
    };
    const data=JSON.parse(await (await save()).text());
    assert.equal(data.utilityIndex.options.length,1);
    assert.equal(data.features[0].properties.utility_first_id,lineMatch.firstSourceId);
    assert.equal(data.features[1].properties.utility_inset_status,"unavailable");
    assert.equal(data.features[1].properties.utility_inset_lines,null);
    assert.doesNotMatch(JSON.stringify(data),/SEWER|levelCheck|DEPTH|INVERT|paths/);
    const csv=await (await save({},"csv")).text();
    assert.match(csv,/utility_layer/);
    assert.match(csv,/unavailable/);
    await assert.rejects(save({utilityDigest:"0".repeat(64)}),/crossing/);
    await assert.rejects(save({utilityInset:"retained"}),/selection changed/);
    page={...selection,utilityIndex:{...utilityIndex,sha256:"d".repeat(64)}};
    await assert.rejects(save(),/selection changed/);
    page={...selection,utilityMatches:{}};
    await assert.rejects(save(),/selection changed/);
    page={...selection,utilityMatches:{...selection.utilityMatches,1:{...lineMatch,insetLines:3}}};
    await assert.rejects(save(),/selection changed/);
    assert.doesNotMatch(JSON.stringify(siteGeoJson({...whole,utilityIndex})),/utility_/);
  } finally { globalThis.fetch=before; }
}
{
  const registry={id:1,uuid:"one",name:"1 Hull Road",streetName:"HULL ROAD"};
  const linked={id:92,uuid:"ninety-two",name:"2 Cross Street",streetName:"CROSS STREET"};
  const query={streetName:" cross   Street "};
  const selection={...whole,totals:{sites:1},matchedIds:[1],streetMatches:{1:linked},
    results:[{...sample(1),addresses:[registry,linked]}]};
  const {signal}=new AbortController();
  const before=globalThis.fetch;
  const save=()=>selectionExport(query,selection,signal,()=>{},"geojson");
  try {
    globalThis.fetch=async()=>Response.json(selection);
    const {features:[{properties}]}=JSON.parse(await (await save()).text());
    assert.equal(properties.representative_uuid,"one");
    assert.equal(properties.matched_uuid,"ninety-two");
    assert.equal(properties.matched_address,linked.name);
    assert.equal(properties.matched_street,linked.streetName);
    globalThis.fetch=async()=>Response.json({...selection,streetMatches:{}});
    await assert.rejects(save(),/matching address changed/);
  } finally { globalThis.fetch=before; }
}
const layers=siteGeoJson(whole,true);
assert.equal(layers.features.length,6);
assert.equal(layers.features[0].properties.within_study_m2,.2);
const request=async(format,last=sample(2),version=release.version)=>{
  const progress=[],signal=new AbortController().signal;
  const previous=globalThis.fetch;
  try {
    globalThis.fetch=async path=>{
      const url=new URL(path,"http://localhost");
      assert.equal(url.searchParams.get("snapshot"),release.version);
      const page=url.searchParams.has("cursor") ? {results:[last],release:{...release,version}} :
        {results:[sample(1)],nextCursor:"next"};
      return Response.json({...whole,...page});
    };
    const data=await selectionExport({bbox:"0,0,1,1"},whole,signal,n=>progress.push(n),format);
    assert.deepEqual(progress,[1,2]);
    return await data.text();
  } finally { globalThis.fetch=previous; }
};
const originalFetch=globalThis.fetch;
try {
  const feature={type:"Feature",geometry:shape(box(0,0,1,1)),properties:{addressUuid:"k",kind:"tree"}};
  const layer={type:"FeatureCollection",layer:"trees",layerVersion:"1".repeat(24)};
  const endpoint="/api/v1/properties/k/layers/trees?limit=100",signal=new AbortController().signal;
  let uuid="k";
  globalThis.fetch=async path=>{
    if (path===endpoint) return Response.json({...layer,uuid:"k",features:Array(100).fill(feature),page:{limit:100,offset:0,total:101,nextOffset:100}},
      {headers:{"content-type":"application/geo+json; charset=utf-8"}});
    assert.equal(path,endpoint+"&layerVersion="+layer.layerVersion+"&offset=100");
    return Response.json({...layer,uuid,features:[feature],page:{limit:100,offset:100,total:101,nextOffset:null}});
  };
  assert.equal((await sitePolygons(endpoint,signal)).length,101);
  uuid="different";
  await assert.rejects(sitePolygons(endpoint,signal),/layer changed/);
  const street=endpoint.replace("trees?limit=100","street?limit=1");
  let surfaceKey;
  globalThis.fetch=async url=>{
    const offset=Number(new URL(url,"http://localhost").searchParams.get("offset"));
    const key="street-"+offset;
    const features=[{...feature,properties:{addressUuid:"k",kind:"strip",key}}];
    return Response.json({...layer,layer:"street",uuid:"k",street:{surfaces:[{key:surfaceKey ?? key}]},
      features,page:{limit:1,total:2,offset,nextOffset:offset===0 ? 1 : null}});
  };
  const whole=await out.exports.completeLayer(street,signal);
  assert.deepEqual(whole.street.surfaces.map(s=>s.key),["street-0","street-1"]);
  surfaceKey="street-0";
  await assert.rejects(out.exports.completeLayer(street,signal),/layer changed/);
} finally { globalThis.fetch=originalFetch; }

const rows=await request("csv");
assert.equal(rows.trim().split("\r\n").length,3);
assert(rows.includes("'=Check me"));
assert.equal(rows.match(/"site_key"/g).length,1);
assert.equal(JSON.parse(await request("geojson")).features.length,2);
assert.deepEqual(JSON.parse(await request("layers")).features,JSON.parse(JSON.stringify(layers.features)));
await assert.rejects(request("layers",sample(1)),/duplicated/);
await assert.rejects(request("csv",sample(3)),/outside/);
await assert.rejects(request("csv",sample(2),"stale"),/changed/);
console.log("Site selection, focus, masks, layer isolation, projected rainfall and paged export checks passed.");
