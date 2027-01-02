// The property explorer, site search, site design, the Mooroolbark register, property reports and the property API.
// The records come from scripts/mock/data/40-captures to 44-weather, and the price estimates from 20-suburbs.
import { homes,streets } from "../world.mjs";
import { extras,pfi } from "../lib/property.mjs";

const kind=name=>homes.find(h=>h.kind===name),at=(number,street)=>homes.find(h=>h.number===String(number) && h.street===street);
const official=h=>({id:h.pfi ?? pfi(homes.indexOf(h)),uuid:"vicmap-addr-"+(h.pfi ?? pfi(homes.indexOf(h))),number:h.number,street:h.street});
const extra=number=>official(extras.find(e=>e.number===String(number) && !e.unit)),ours=homes.find(h=>h.id===29790);
const [mockingbird,sample,,lorem,example,madeUp,pretend]=streets;
const title=text=>text.toLowerCase().replace(/(^|\s)[a-z]/g,c=>c.toUpperCase()),name=h=>title(h.number+" "+h.street);
const query=h=>"address="+h.id+"&addressUuid="+h.uuid,data="data/property-register";
const units=kind("units"),empty=kind("empty"),noLot=kind("no-lot"),unsure=kind("unsure"),far=homes.at(-1),moved=extras.find(e=>e.kind==="moved"),movedGov=official(moved);
const shop=extra(3),large=extra(17),cut=at(21,pretend),missed=at(24,example),heritage=homes[40],overlaid=at(6,sample),reserve=official(extras.find(e=>e.kind==="reserve")),town=extras.find(e=>e.kind==="townhouse");

// One home, on one of the explorer's tabs.
const property=(label,h,more,state,seen,has=[],rest={})=>({name:"Property: "+label,path:"/explore?"+query(h)+more,state,needs:data,text:["Councils"],
  reads:[{path:"/api/explore?"+query(h)+(rest.with ?? ""),status:rest.status ?? 200,has:has.length ? has : [h.uuid]},...(rest.status ? [] : [{path:"/api/address/top?"+query(h),status:200,has:[h.uuid,"full_address"]}])],seen,...(rest.act && {act:rest.act})});
const past=(label,h,state,seen,has)=>property("photo history, "+label,h,"&view=history",state,seen,has,{with:"&history=1"});
const what=(label,h,more,state,seen,has=["\"scenarios\":{"])=>property("scenario, "+label,h,"&view=scenarios&scenario="+more,state,seen,has,{with:"&scenarios=1"});
const area=(label,params,state,seen,has,status=200)=>({name:"Compare: "+label,path:"/explore?view=area&"+params,state,needs:data,text:["Councils"],
  reads:[{path:"/api/explore/area?"+new URLSearchParams([...new URLSearchParams(params)].filter(([k])=>k==="metric" || k==="suburb")),status,has}],seen});
const sites=(label,params,state,seen,filter="",has=["\"sites\":"],status=200)=>({name:"Find sites: "+label,path:"/explore?view=sites"+(params && "&"+params),state,needs:data+"/analysis.sqlite",text:["Councils"],
  reads:[{path:"/api/v1/sites?overview=map",status:200,has:["\"outlines\":"]},...(filter ? [{path:"/api/v1/sites?"+filter,status,has}] : [])],seen});
const design=(label,h,tool,state,seen,has=["\"assessment\":"],status=200)=>({name:"Site design: "+label,path:"/explore?"+query(h)+"&view=design"+(tool && "&tool="+tool),state,needs:data+"/analysis.sqlite",text:["Councils"],
  reads:[{path:"/api/v1/properties/"+h.uuid+"/design?detail=true",status,has}],seen});
const storm=(label,date,more,state,seen,has,status=200)=>({name:"Recorded rain: "+label,path:"/explore?"+query(ours)+"&view=design&tool=storms&rainDate="+date+more,state,needs:"data/observations/mooroolbark",text:["Councils"],
  reads:[{path:"/api/v1/properties/"+ours.uuid+"/rainfall?date="+date+more.replace(/&(?:through|creek)=[^&]*/g,"")+"&includeMonth=true&includePeaks=true",status,has}],seen});
const register=(label,params,state,text)=>({name:"Mooroolbark register: "+label,path:"/mooroolbark"+(params && "?"+params),state,needs:data+"/mooroolbark",text:["Property coverage",...text],seen:text});
const report=(label,h,state,seen,has=[])=>({name:"Property report: "+label,path:"/reports/"+h.uuid,state,needs:data,text:["Property report"],
  reads:[{path:"/api/v1/properties/"+h.uuid,status:200,has:[h.uuid,...has]},{path:"/api/v1/properties/"+h.uuid+"/valuation",status:200,has:["\"evidence\":"]}],seen});
const beside=(label,h,state,seen)=>({name:"Beside its street: "+label,path:"/reports/"+h.uuid+"/street",state,needs:"data/suburbs",text:["beside its street"],
  reads:[{path:"/api/v1/properties/"+h.uuid+"/valuation",status:200,has:["\"evidence\":"]}],seen});
const api=(label,path,has,status=200,state="full")=>({name:"Property API: "+label,path:"/api/v1"+path,state,needs:data,text:has,...(status!==200 && {status})});
const home="/properties/"+ours.uuid;

export default [
  // One home on every tab
  {name:"Property: the example home",path:"/explore",state:"full",needs:data,text:["Opening the property"],reads:[{path:"/api/explore?"+query(ours),status:200,has:["\"primary\"","\"strip\"","\"contour\"","\"solar_panel\"","\"tree\""]}],
    seen:["27 Mockingbird Parade","Nature strip","Property record"],act:[{press:"Elevation",seen:"m AHD"},{press:"Trees",seen:"crowns overlap the lot"},{press:"Scenarios",seen:"Flood, shade and wind"}]},
  property("overview",ours,"&layer=overview","full",["27 Mockingbird Parade","site area","Compare this property"],["Mock Power West","\"surveyMarks\"","\"stormwater\""]),
  property("nature strip with its surface",ours,"&layer=street&cover=1","full",["estimated strip","Green cover","Dark or obscured"],["\"grid\":"]),
  property("nature strip with no width",at(9,mockingbird),"&layer=street","partial",["mapped frontage"],["\"strip\":null"]),
  property("elevation",ours,"&layer=elevation","full",["Contour labels are metres above Australian Height Datum."],["\"profiles\""]),
  property("street and runoff",ours,"&layer=elevation&section=1","full",["Street & runoff"]),
  property("runoff with its upstream area",ours,"&layer=elevation&runoff=1&upstream=1","full",["Street & runoff"]),
  property("elevation where no contours reach",far,"&layer=elevation","empty",["Lot profile unavailable"]),
  property("roofs",ours,"&layer=roofs","full",["Selected roof"],["\"Roof surface\""]),
  property("trees",ours,"&layer=trees","full",["crowns overlap the lot"],["\"canopy\":{"]),
  property("trees the scan missed",missed,"&layer=trees","partial",["0 crowns overlap the lot"],["\"crowns\":0"]),
  property("ground",ours,"&layer=ground","full",["Driveway"],["\"driveway\""]),
  property("objects",ours,"&layer=objects","full",["Solar"],["\"solar_panel\""]),
  property("tree survey",ours,"&layer=survey","full",["Compare survey counts"],["\"lotPoint\""]),
  property("what is nearby",ours,"&layer=overview&nearby=1","full",["Distances are from the address pin."],["\"surroundings\":{"]),
  property("the record of every reading",ours,"&layer=overview&record=1","full",["Property record"]),
  // The awkward homes
  property("one of twelve units",units,"&layer=overview","full",["Shared location","Addresses at this point"],["\"pinCount\":12","shared_site"]),
  property("a vacant lot",empty,"&layer=overview","partial",["10 Sample Street"],["no_building_observed"]),
  property("no lot matched",noLot,"&layer=overview","partial",["3 Placeholder Avenue"],["no_named_property"]),
  property("a roof that can’t be read",unsure,"&layer=roofs","partial",["14 Placeholder Avenue"],["several_buildings"]),
  property("an address too long for one line",kind("long"),"&layer=overview","long",[name(kind("long"))]),
  property("half in the photo",cut,"&layer=overview","partial",["21 Pretend Place"]),
  property("a heritage home with five planning controls",heritage,"&layer=overview","full",[name(heritage)]),
  property("a pin in the wrong place",moved,"&layer=overview","partial",["15 Specimen Close"],["address_point_outside","vicmapAlternative"]),
  property("the same home in the government register",movedGov,"&layer=overview","full",["15 Specimen Close","Vicmap "+movedGov.id],["localAlternative"]),
  property("a shop under a shared roof",shop,"&layer=roofs","partial",["3 Specimen Close"],["boundary_review"]),
  property("a townhouse inside a larger title",town,"&layer=overview","partial",["11 Specimen Close"]),
  property("a lot larger than the plan",large,"&layer=overview","large",["17 Specimen Close"],["This site extends beyond"]),
  property("an address nobody has",{id:1,uuid:"00000000-0000-4000-a000-000000000000"},"","error",["Property unavailable","Try again"],["That address is absent from the local register."],{status:404}),
  property("a reserve with no number",reserve,"","error",["Property unavailable"],["This district record is unavailable."],{status:404}),
  {name:"Property: a broken address number",path:"/explore?address=abc",state:"error",needs:data,text:["Councils"],reads:[{path:"/api/explore?address=abc",status:400,has:["Choose a valid address identifier."]}],seen:["Property unavailable"]},
  {name:"Property: search as you type",path:"/explore?"+query(ours),state:"full",needs:data,text:["Councils"],reads:[{path:"/api/explore/search?q=27%20mocking",status:200,has:["MOCKINGBIRD PARADE"]},{path:"/api/explore/search?q=zzzz",status:200,has:["\"results\":[]"]}],seen:["27 Mockingbird Parade"]},
  // Two photos of one lot
  past("nothing changed",ours,"full",["Photo coverage","No large differences flagged"],["\"coveragePercent\":100","\"spots\":[]"]),
  past("changes to check",at(5,mockingbird),"full",["Photo coverage","Start review"],["\"kind\":\"roof\"","\"kind\":\"canopy\""]),
  past("half the lot in both photos",at(3,mockingbird),"partial",["3 Mockingbird Parade","Photo history","Partial coverage."],["\"coveragePercent\""]),
  past("no pair of photos",kind("long"),"empty",["No two verified photo dates overlap this lot"],["No two verified photo dates overlap this lot"]),
  past("no lot to compare",noLot,"empty",["Select a site with a single mapped lot"],["Select a site with a single mapped lot"]),
  // Scenarios
  what("water on a lot with a flood overlay",overlaid,"flood&rise=1","full",["Water level","Mapped flood areas"]),
  what("water on a lot with none",ours,"flood","full",["Water level","Mapped flood areas"]),
  what("summer shade",ours,"heat&season=summer&hour=15","full",["How much ground is shaded?"]),
  what("shade the trees add in a day",at(6,sample),"heat&daylight=addedShade","full",["Average across open ground"]),
  what("winter without trees",ours,"heat&season=winter&hour=9&trees=false","full",["How much ground is shaded?"]),
  what("wind and nearby stations",ours,"wind&bearing=315","full",["How open is the site upwind?","Wind at nearby stations","Mock Hill"]),
  what("wind on a wet day",ours,"wind&rainDate=2024-01-08","full",["Wind at nearby stations"]),
  what("no ground heights",far,"flood","empty",["Scenario unavailable"],["Ground elevation is unavailable for this lot."]),
  what("ground heights stop beside the lot",kind("long"),"heat","partial",["Scenario unavailable"],["There is no complete terrain grid"]),
  what("settings that make no sense",ours,"flood&rise=banana","error",["Some link settings were invalid."]),
  // Comparing homes
  ...[["strip","Nature strip area"],["frontage","Street frontage"],["width"],["remaining"],["green"],["dark"],["streetTrees"],["paths"],["crossings"],["planningOverlap"],["grade"],["relief"],["elevation"],["lot"],["buildings"],["built"],["aerialRoof"],["savedRoof"],["crowns"],["canopy"],["survey"],["solar"],["pool"]]
    .map(([metric])=>area(metric,"suburb=MOOROOLBARK&metric="+metric,"full",["Compare properties","Matches"],["\"metric\":\""+metric+"\"","MOCKINGBIRD PARADE"])),
  area("the government register","suburb=MOOROOLBARK-VICMAP&metric=canopy","full",["Compare properties","Mooroolbark · Vicmap district"],["vicmap-addr-"]),
  area("every suburb at once","suburb=ALL&metric=lot","large",["Compare properties","All local suburbs"],["PINFULL"]),
  area("a measurement only the other register has","suburb=MOOROOLBARK-VICMAP&metric=solar","empty",["No measurements","in Mooroolbark · Local"],["\"otherArea\":"]),
  area("a suburb with nothing measured","suburb=SAMPLETON&metric=grade","empty",["No measurements"],["\"rows\":["]),
  area("with the missing ones shown","suburb=MOOROOLBARK&metric=grade&missing=1&sort=lowest","partial",["Include missing"],["\"value\":null"]),
  area("only the flood overlay","suburb=MOOROOLBARK&metric=planningOverlap&range=any","partial",["with overlap"],["\"planningOverlap\""]),
  area("a filter that matches nothing","suburb=MOOROOLBARK&metric=lot&q=zebra","empty",["No matches."],["\"lot\""]),
  area("a suburb addr doesn’t have","suburb=NOWHERE&metric=lot","error",["Choose a suburb from the local register."],["Choose a suburb from the local register."],404),
  // Finding sites
  sites("the whole district","","full",["Mooroolbark","27 Mockingbird Parade"]),
  sites("flood overlays","theme=planning&flood=planning&panel=results","full",["Matching sites"],"flood=planning"),
  sites("one planning control","theme=control&planningCode=SLO22&panel=results","full",["Matching sites","SLO22 coverage"],"planningCode=SLO22"),
  sites("a control on one home","theme=control&planningCode=HO900&panel=results","partial",["Matching sites"],"planningCode=HO900",["\"sites\":1"]),
  sites("a sliver of a control","review=tiny&panel=results","partial",["Matching sites"],"review=tiny",["\"sites\":1"]),
  sites("neighbourhood heat","theme=heat","full",["Surface heat","Above non-urban baseline"],"heatScope=mapped"),
  sites("heat on a lot outside every block","theme=heat&site="+far.uuid,"partial",[name(far)],"heatScope=unmapped"),
  sites("photo overlap","theme=photos&minPhotoPercent=50&panel=results","full",["Matching sites","Photo overlap"],"minPhotoPercent=50"),
  sites("photo changes on driveways","theme=photos&photoReview=paving&panel=results","full",["Matching sites"],"photoReview=paving"),
  ...["streams","drains","waterbodies","dams","hydrants","tanks","pipelines","structures","connectors"].map(layer=>sites("mapped water, "+layer,"theme=hydro&hydroLayer="+layer+"&panel=results","full",["Matching sites","Nearest Vicmap feature"],"hydroLayer="+layer)),
  sites("nature strips","theme=strip&strip=estimated&panel=results","full",["Matching sites"],"strip=estimated"),
  sites("a corner measured on one side","theme=strip&strip=partial&panel=results","partial",["Matching sites"],"strip=partial",["\"sites\":1"]),
  sites("trees the scan missed","theme=trees&review=trees&panel=results","partial",["Matching sites"],"review=trees",["\"sites\":1"]),
  sites("canopy","theme=canopy&canopyBelow=5&panel=results","full",["Matching sites"],"canopyBelow=5"),
  sites("steep ground","theme=grade&minGrade=8&panel=results","full",["Matching sites"],"minGrade=8"),
  sites("where ground heights reach","theme=coverage","full",["Terrain coverage"],"ground=missing"),
  sites("building cover","theme=footprint&detail=roof&site="+ours.uuid,"full",["27 Mockingbird Parade"]),
  sites("lots inside other lots","review=nested&panel=results","partial",["Matching sites"],"review=nested"),
  sites("one shop","site="+shop.uuid+"&focus=site","full",["3 Specimen Close"]),
  sites("the very large lot","site="+large.uuid+"&focus=site","large",["17 Specimen Close"]),
  sites("the filters","panel=filters","full",["Filter sites"]),
  sites("the totals","flood=planning&panel=totals","full",["Area totals"],"flood=planning"),
  sites("ready to export","flood=planning&panel=export","full",["Export selection"],"flood=planning"),
  sites("nothing matches","minLotM2=9999999&panel=results","empty",["No matching sites"],"minLotM2=9999999",["\"sites\":0"]),
  sites("a home with no lot","site="+noLot.uuid,"error",["Site data unavailable"]),
  sites("the flood study that isn’t here","flood=study&panel=results","error",["No flood study is installed for this release."],"flood=study",["No flood study is installed for this release."],422),
  // Designing on a site
  design("the example home",ours,"","full",["27 Mockingbird Parade"],["\"available\":true","GRZ1"]),
  design("no service records",ours,"services","empty",["Utility records unavailable"]),
  design("planning controls",heritage,"planning","full",[name(heritage),"of site"],["HO900","VHR"]),
  design("two parcels on one lot",empty,"planning","partial",["10 Sample Street"],["\"parcels\":[{"]),
  design("a townhouse on another level",town,"planning","partial",["11 Specimen Close"],["\"cadastreStatus\":\"vertical\""]),
  design("rain on the lot",ours,"rain","full",["One event across the lot"]),
  design("a footprint to test",ours,"proposal","full",["Test a footprint"]),
  design("no ground heights",far,"rain","partial",[name(far)]),
  design("a very large lot",large,"planning","large",["17 Specimen Close"]),
  design("no lot",noLot,"","error",["Site design unavailable"],["A single mapped lot is required"],422),
  design("mapped water",ours,"hydro","full",["Vicmap Hydro"]),
  design("drainage records that aren’t here",ours,"water","empty",["unavailable"]),
  storm("a summer storm","2024-01-08","&through=18&creek=flow","full",["Recorded rain","Mock Creek · Sample Bridge"],["\"status\":\"checked\""]),
  storm("the hour addr opens","2022-10-26","&gauge=229249A&through=8","full",["Recorded rain"],["\"status\":\"checked\""]),
  storm("a gauge that disagrees with the rest","2011-02-05","&gauge=999004A","partial",["Recorded rain"],["\"status\":\"review\""]),
  storm("a gauge with no creek flow","2024-04-02","&gauge=999003A","partial",["Lorem Creek · Upper"],["No matching local flow archive."]),
  storm("a day before the records start","2019-01-01","","error",["Recorded rain unavailable"],["Date outside the local gauge archive."],422),
  // The register, one address at a time
  register("the first page","","full",["Active numbered addresses","1 Example Road","Page 1 of"]),
  register("the next page","page=2","large",["Page 2 of","Previous"]),
  register("roofs agree","pfi="+official(ours).id,"full",["Mapped building and aerial roof agree","Explore property data","1 building matches"]),
  register("only the photo shows a roof","pfi="+official(at(22,sample)).id,"partial",["One roof candidate from aerial imagery"]),
  register("only the map shows a roof","pfi="+official(at(5,sample)).id,"partial",["One candidate from mapped footprints"]),
  register("the outlines disagree","pfi="+official(at(21,sample)).id,"partial",["The two roof outlines disagree"]),
  register("several outlines","pfi="+official(at(15,mockingbird)).id,"partial",["Several possible roof outlines"]),
  register("half in the photo","pfi="+official(cut).id,"partial",["Partial roof imagery"]),
  register("no roof at all","pfi="+official(empty).id,"empty",["Roof assignment needs review"]),
  register("one of twelve units","pfi="+official(units).id,"partial",["Individual address assignment needs review"]),
  register("no lot matched","pfi="+official(noLot).id,"partial",["Its property outline still needs reconciliation."]),
  register("five shops under one roof","pfi="+shop.id,"full",["Shared roof","5 addresses","Commercial C1Z"]),
  register("three shops the scan is unsure of","pfi="+extra(25).id,"partial",["A lower-scoring aerial detection overlaps","Proposed shared roof"]),
  register("part of a neighbour’s roof","pfi="+extra(21).id,"partial",["A whole-roof assignment remains open."]),
  register("townhouses under one roof","pfi="+official(town).id,"partial",["A continuous roof spans separate unit properties here."]),
  register("a proposed address","pfi="+extra(13).id,"partial",["Proposed address","Vicmap lists this address as proposed."]),
  register("a reserve with no number","pfi="+reserve.id,"partial",["Unnumbered site"]),
  register("a very long name","pfi="+official(kind("long")).id,"long",["The Very Long And Completely Invented Street Name Esplanade"]),
  register("a search","q=specimen","partial",["18 records"]),
  register("a search that finds nothing","q=zzzz","empty",["0 records","No matching addresses."]),
  register("a number it doesn’t have","pfi=1","error",["This address identifier was not found in the suburb register."]),
  {name:"Mooroolbark coverage map",path:"/mooroolbark/map",state:"full",needs:data+"/mooroolbark",text:["Mooroolbark map","Roof evidence needed","Two sources agree"],seen:["Two sources agree"]},
  {name:"Mooroolbark coverage map: one home",path:"/mooroolbark/map?pfi="+official(at(11,lorem)).id,state:"full",needs:data+"/mooroolbark",text:["Mooroolbark map"],seen:["11 LOREM LANE"]},
  // How a roof was measured. Its figures are in the page itself.
  {name:"How a roof is measured",path:"/measured",state:"full",needs:"nothing",text:["Opening the measured roof"],seen:["When it doesn’t go smoothly"]},
  {name:"How a roof is measured: the second home",path:"/measured?home=24",state:"full",needs:"nothing",text:["Opening the measured roof"],seen:["When it doesn’t go smoothly"]},
  // Reports
  {name:"Saved homes and searches",path:"/reports",state:"empty",needs:"nothing",text:["Saved in this browser only."],seen:["Saved in this browser only.","Homes 0"]},
  report("the example home",ours,"full",["27 Mockingbird Parade","What to know about it","Street","Photos","Tools"],["\"roof\":{"]),
  report("one of twelve units",units,"partial",["One of 12 registered addresses"],["\"pinCount\":12"]),
  report("a vacant lot",empty,"partial",["10 Sample Street"]),
  report("no lot matched",noLot,"partial",["3 Placeholder Avenue"],["no_named_property"]),
  report("no ground heights",far,"partial",[name(far)],["\"elevation\":null"]),
  report("a very long name",kind("long"),"long",[name(kind("long"))]),
  report("a pin in the wrong place",moved,"partial",["15 Specimen Close"],["\"relation\":\"outside\""]),
  report("a shop in the government register",shop,"partial",["3 Specimen Close"]),
  {name:"Property report: an address nobody has",path:"/reports/00000000-0000-4000-a000-000000000000",state:"error",needs:data,text:["Property report"],reads:[{path:"/api/v1/properties/00000000-0000-4000-a000-000000000000",status:404,has:["That address is absent from the local register."]}],seen:["That address is absent from the local register."]},
  {name:"Property report: not an address",path:"/reports/nope",state:"error",needs:"nothing",status:404,text:["Page not found"],seen:["Nothing at this address"]},
  beside("the example home",ours,"full",["27 Mockingbird Parade beside","What stands out"]),
  beside("a made-up court",at(7,madeUp),"full",["What stands out"]),
  beside("a very long name",kind("long"),"long",[name(kind("long"))]),
  beside("no lot of its own",noLot,"partial",["3 Placeholder Avenue beside"]),
  {name:"Beside its street: an address nobody has",path:"/reports/00000000-0000-4000-a000-000000000000/street",state:"error",needs:data,text:["beside its street"],reads:[{path:"/api/v1/properties/00000000-0000-4000-a000-000000000000",status:404,has:["That address is absent"]}],seen:["That address is absent from the local register."]},
  // The address search and the API the pages and the service share
  api("what it offers","",["compare","operations"]),
  api("its description","/openapi.json",["openapi"]),
  api("search","/search?q=27%20mocking",["MOCKINGBIRD PARADE"]),
  api("a home",home,["27 MOCKINGBIRD PARADE","\"rainfall\""]),
  api("a home’s record",home+"/record",["\"dimensions\""]),
  api("a home’s photos over time",home+"?includeHistory=true",["\"history\""]),
  ...["elevation","ground","lot","objects","planning","providers","roofs","stormwater","street","surroundings","survey","trees"].map(layer=>api("layer, "+layer,home+"/layers/"+layer,["FeatureCollection","\"layer\":\""+layer+"\""])),
  api("a layer this home doesn’t have","/properties/"+at(9,example).uuid+"/layers/stormwater",["No checked City of Melbourne drainage records for this pin."],422,"empty"),
  api("the roof",home+"/model?includeSun=true&rainMm=20",["\"uuid\""]),
  api("the ground",home+"/terrain?scope=lot",["\"uuid\""]),
  api("the street in section",home+"/ground-section?includeUpstream=true",["\"uuid\""]),
  api("a flood scenario",home+"/scenarios/flood?series=true",["\"uuid\""]),
  api("a heat scenario",home+"/scenarios/heat?series=true",["\"uuid\""]),
  api("a wind scenario",home+"/scenarios/wind?series=true",["\"uuid\""]),
  api("wind stations",home+"/station-wind",["Mock Hill","Sample Flat"]),
  api("rain",home+"/rainfall?date=2024-01-08",["Mock Creek"]),
  api("a site",home+"/assessment",["\"site\""]),
  api("comparison","/compare?metric=grade",["\"results\""]),
  api("data quality","/quality?metric=grade",["\"outliers\""]),
  api("measurement areas","/measurement-areas",["MOOROOLBARK"]),
  api("homes to measure","/measurement-sites",["\"siteGroup\""]),
];
