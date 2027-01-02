// Suburbs, councils, local news, the brief and the front page. Codes and names come from the made-up country itself.
import { country,find,odd } from "../lib/places.mjs";
import { uuid } from "../world.mjs";

const sal=key=>find(key).sal,at=key=>{const s=find(key);return "/suburbs/"+s.state.toLowerCase()+"/"+s.slug;},own=sal("mooroolbark"),sample="32db808e-1bd3-454c-a020-8512ee05b6e5";
const api="/api/v1/suburbs",release="data/suburbs",news="data/updates",has=(path,...words)=>({path,status:200,has:words}),fails=(path,status,...words)=>({path,status,has:words});
const within=council=>country().suburbs.find(s=>s.council===council && !s.odd && !s.lga.overlaps).sal,shared=country().suburbs.find(s=>s.council==="Maroondah" && s.lga.overlaps).sal;
const total=country().suburbs.length,inState=code=>country().suburbs.filter(s=>s.state===code).length;
const long="the-completely-invented-upper-placeholder-and-lower-lorem",four="vic/maroondah,vic/knox,vic/whitehorse,nsw/grand-example";

/** A suburb page: its name is served, and the rest comes from the profile. */
const suburb=(key,name,state,seen,read=[],more={})=>({name,path:at(key),state,needs:release,text:[find(key).name.split("'").at(-1)],reads:[has(api+"/"+sal(key),find(key).name,...read)],seen,...more});
const list=(name,query,state,seen,read,more={})=>({name,path:"/suburbs"+query,state,needs:release,text:["Search suburbs"],reads:[read],seen,...more});
const lens=(council,id,name,state,text,query="",more={})=>({name,path:"/council/"+council+"/"+id+query,state,needs:release,text,seen:text,...more});
const brief=(name,place,state,read,seen,more={})=>({name,path:"/brief?place="+encodeURIComponent(place),state,needs:news,text:["Local brief"],reads:[read ?? has("/api/brief?place="+encodeURIComponent(place))],seen,...more});
const updates=(name,query,state,read,seen)=>({name,path:"/community?view=updates"+query,state,needs:news,text:["Community"],reads:[has("/api/updates?"+query.slice(1),...read)],seen});

export default [
  // The front page.
  {name:"Front page",path:"/",state:"full",needs:release,text:["Mooroolbark","Ask one address anything","For councils","What people are talking about","Everything addr does"],seen:["Mooroolbark","For councils","Everything addr does"]},
  {name:"Front page, an old link to a part that moved",path:"/#layers",state:"full",needs:release,text:["Mooroolbark"],seen:["Look under the picture","Try it here"]},
  {name:"Front page, an old link to a sample",path:"/?example=pins#nearby",state:"full",needs:release,text:["Everything addr does"],seen:["Try it here"]},
  {name:"Front page, search with matches",path:"/?q=mooroolbark",state:"full",needs:release,text:["Suburb · VIC · 3138"],reads:[has("/api/search?q=mooroolbark","MOOROOLBARK")],seen:["Suburb · VIC · 3138"]},
  {name:"Front page, a name in two states",path:"/?q=twinford",state:"partial",needs:release,text:["Suburb · VIC","Suburb · NSW"],seen:["Twinford"]},
  {name:"Front page, a council by name",path:"/?q=maroondah",state:"full",needs:release,text:["Council · VIC · 14 suburbs"],reads:[has("/api/explore/search?q=city%20of%20maroondah","/council/vic/maroondah")],seen:["Council · VIC · 14 suburbs"]},
  {name:"Front page, a suburb spelt one letter wrong",path:"/?q=moorolbark",state:"partial",needs:release,text:["Suburb · VIC · 3138"],reads:[has("/api/suburbs/map?near=moorolbark","Mooroolbark")],seen:["Choose a similar result","Suburb · VIC · 3138"]},
  {name:"Front page, search with nothing",path:"/?q=zzzznothing",state:"empty",needs:release,text:["zzzznothing"],reads:[has("/api/search?q=zzzznothing",'"results":[]')],seen:["Mooroolbark"]},
  {name:"Front page, choosing a community",path:"/?community=mooroolbark",state:"full",needs:release,text:["Mooroolbark"],seen:["Mooroolbark"]},

  // The list of suburbs and its map.
  list("Every suburb","","large",["Every suburb in Australia",total+" localities","1–25 of "+total],has(api+"?limit=25&measure=population","Extreme Highs",'"total":'+total),{text:[total+" suburbs, towns and localities"],
    act:[{press:"Filters",seen:"Coverage"},{press:'button[aria-label="Next page"]',seen:"26–50 of "+total},{press:"Compare",seen:"Choose a second suburb"}]}),
  list("Suburbs, last page","?offset="+Math.floor((total-1)/25)*25,"partial",["of "+total],has(api+"?limit=25&offset="+Math.floor((total-1)/25)*25,'"offset":'+Math.floor((total-1)/25)*25)),
  list("Suburbs, a name spelt one letter wrong","?q=moorolbark","partial",["Did you mean","Mooroolbark, VIC"],has(api+"?q=moorolbark",'"total":0')),
  list("Suburbs, a council's name","?q=maroondah","partial",["is a council in VIC"],has(api+"?q=maroondah",'"total":0')),
  list("Suburbs in one state","?state=VIC","large",["Victoria",inState("VIC")+" localities"],has(api+"?state=VIC&limit=25",'"total":'+inState("VIC")),{text:["Victoria",inState("VIC")+" suburbs, towns and localities"]}),
  list("Suburbs in a state with few readings","?state=NT&measure=income","partial",["Northern Territory","6 with data"],has(api+"?state=NT&measure=income",'"measured":6')),
  list("Suburbs by price","?measure=price","full",["$98,765,000","House median"],has(api+"?measure=price&limit=25","Extreme Highs")),
  list("Suburbs by price, where nobody publishes one","?state=NSW&measure=price","partial",["No locality in this list has a figure."],has(api+"?state=NSW&measure=price",'"total":'+inState("NSW"))),
  list("Suburbs by price change, falls and rises","?measure=growth&sort=ascending","full",["-99.4%"],has(api+"?measure=growth&sort=ascending&limit=25","Extreme Lows")),
  list("Suburbs with address lists","?measure=properties&coverage=installed","partial",["5 localities","Pinfull Plains"],has(api+"?measure=properties&coverage=installed",'"total":5')),
  list("Suburbs missing a reading","?measure=population&coverage=missing","partial",["Nothing Known"],has(api+"?measure=population&coverage=missing","Nothing Known")),
  list("Suburbs in a price range","?measure=price&min=600000&max=700000&sort=name","partial",["Filters · 3"],has(api+"?measure=price&min=600000&max=700000&sort=name","Mock source")),
  list("Suburbs, one name in two states","?q=twinford","partial",["Twinford"],has(api+"?q=twinford",'"total":2')),
  list("Suburbs, one name twice in a state","?q=samename","partial",["Samename (Lorem Plains - Vic.)","Samename (Figment - Vic.)"],has(api+"?q=samename",'"total":2')),
  list("Suburbs, a very long name","?q=very%20long","long",[odd.long[0]],has(api+"?q=very%20long",odd.long[0])),
  list("Suburbs by postcode","?q=3138","partial",["Mooroolbark"],has(api+"?q=3138","Mooroolbark")),
  list("Suburbs, search with nothing","?q=zzzznothing","empty",["No matching localities"],has(api+"?q=zzzznothing",'"total":0'),{act:[{press:"Reset search",seen:"Every suburb in Australia"}]}),
  list("Suburbs, an impossible range","?min=9&max=1","error",["Check the minimum and maximum values."],fails(api+"?min=9&max=1",400,"Check the minimum and maximum values.")),
  list("Suburbs, one chosen on the map","?pick="+own,"full",["Open suburb"],has(api+"?q="+own+"&limit=1","Mooroolbark")),
  {name:"State address goes to the list",path:"/suburbs/tas",state:"full",needs:release,text:["Tasmania"],seen:["Tasmania"]},
  {name:"State that isn't one",path:"/suburbs/zz",status:404,state:"error",needs:release,text:["Locality unavailable"],seen:["Locality unavailable"]},
  {name:"Suburb that isn't one",path:"/suburbs/vic/not-a-place",status:404,state:"error",needs:release,text:["Locality unavailable"],seen:["Locality unavailable"]},

  // A suburb's own page.
  suburb("mooroolbark","Suburb with everything known","full",["Mooroolbark in short","Go on from here","Its suburbs, side by side","is the median house price","Work and study","Maroondah through the council lenses","installed addresses"],["vegetationPercent","observed_listings"],
    {reads:[has(api+"/"+own,"Mooroolbark","vegetationPercent","observed_listings"),has(api+"/"+own+"/boundary","Polygon"),has(api+"/"+own+"/properties?limit=30","MOCKINGBIRD PARADE")],act:[{press:"Sources and coverage",seen:"Mock source, made up"}]}),
  suburb("mooroolbark","Suburb, opened by its ABS code","full",["Maroondah council","For sale in Mooroolbark"],[],{path:"/suburbs/vic/"+sal("mooroolbark")}),
  list("Suburb, a code this release leaves out","/vic/21165","empty",["No matching localities"],has(api+"?q=21165",'"total":0')),
  suburb("mooroolbark","Suburb, and the search offers the last places opened","full",["Suburb profile"],[],{store:{"addr:private:recent:1":[{kind:"suburb",id:own,title:"Mooroolbark",detail:"Suburb, VIC",path:at("mooroolbark")},
    {kind:"address",id:sample,title:"27 Mockingbird Parade",detail:"Mooroolbark VIC 3138",path:"/reports/"+sample},{kind:"council",id:"vic/maroondah",title:"Maroondah",detail:"Council, VIC",path:"/council/vic/maroondah"}],
    "addr:private:shortlist:1":[{id:sal("high"),label:find("high").name+", "+find("high").state,kind:"suburb"}]},act:[{press:'header input[role="combobox"]',seen:"Where you’ve been"}]}),
  suburb("mooroolbark","Suburb with an address chosen","full",["27 Mockingbird Parade","Property report","Analyse property"],[],{path:at("mooroolbark")+"?selected="+sample+"#properties",reads:[has(api+"/"+own+"/properties?limit=30&locate=true&selected="+sample,'"selected"',"MOCKINGBIRD PARADE")]}),
  suburb("mooroolbark","Suburb with one street chosen","partial",["Discuss Placeholder Avenue"],[],{path:at("mooroolbark")+"?street=PLACEHOLDER+AVENUE#properties",reads:[has(api+"/"+own+"/properties?street=PLACEHOLDER%20AVENUE","PLACEHOLDER AVENUE")]}),
  suburb("mooroolbark","Suburb, address search with nothing","empty",["No matching addresses"],[],{path:at("mooroolbark")+"?q=zzzznothing#properties",reads:[has(api+"/"+own+"/properties?q=zzzznothing",'"total":0')]}),
  suburb("mooroolbark","Suburb, an address that isn't in it","error",["Clear selected address"],[],{path:at("mooroolbark")+"?selected=00000000-0000-4000-8000-000000000000#properties",reads:[fails(api+"/"+own+"/properties?selected=00000000-0000-4000-8000-000000000000",404)]}),
  suburb("mooroolbark","Suburb beside five others","full",["Compare suburbs","cover different dates"],[],{path:at("mooroolbark")+"?compare="+["mooroolbark","nothing","high","low","twinToo","postcodes"].map(sal).join(",")+"#compare",reads:[has("/api/v1/compare/suburbs?codes="+["mooroolbark","nothing","high","low","twinToo","postcodes"].map(sal).join(","),"Extreme Highs","House prices are missing or cover different dates")]}),
  suburb("nothing","Suburb with nothing known","empty",["in short","Not available","No eligible official house price series","Tenure is unavailable","No postcode association available"]),
  suburb("noPrice","Suburb with no price","partial",["No eligible official house price series is available for No Price Yet."]),
  suburb("gaps","Suburb with gaps in its price history","partial",["All 5 observations","-1.54% in one year"],["-1.54"]),
  suburb("oneYear","Suburb with one year of prices","partial",["1 observation","Prior year unavailable"]),
  suburb("empty","Suburb where nobody lives","empty",["0 dwellings","Tenure is unavailable"],['"population":0']),
  suburb("long","Suburb with a very long name","long",[odd.long[0]]),
  suburb("one","Suburb with one neighbour","partial",["Next door"]),
  suburb("noBoundary","Suburb with no outline","error",["Property data is unavailable"],[],{reads:[has(api+"/"+sal("noBoundary"),"No Boundary"),fails(api+"/"+sal("noBoundary")+"/boundary",503)]}),
  suburb("high","Suburb with the highest figures","large",["1,234,567","$98,765,000 is the median house price","+997.39%"]),
  suburb("low","Suburb with the lowest figures","partial",["-99.4%","0.06"]),
  suburb("partial","Suburb zoned in part","partial",["Less than half the locality has zoning coverage","No national ranking is available"]),
  suburb("twin","Suburb that shares its name, in Victoria","full",["Victoria"]),
  suburb("twinToo","Suburb that shares its name, in New South Wales","full",["Median height control","New South Wales"],["nswHeightMedianM"]),
  suburb("sameA","Suburb that shares its name within a state","partial",["Samename (Lorem Plains - Vic.)"]),
  suburb("apostrophe","Suburb in a state without zones","partial",["No zone composition is available","No flood planning layer available"]),
  suburb("postcodes","Suburb with fourteen postcodes and quarterly prices","long",["5900, 5901","Quarterly"],['"frequency":"Q"']),
  suburb("big","Suburb with more pins than the map draws","large",["Zoom in to see all pins","12,544 installed addresses"],[],{reads:[has(api+"/"+sal("big")+"/properties?limit=30",'"total":12544')]}),
  suburb("some","Suburb with a mixed address list","partial",["40 at pin","Shared lot"],[],{path:at("some")+"?offset=90#properties",reads:[has(api+"/"+sal("some")+"/properties?offset=90&limit=30","TOWER PLACE")]}),
  suburb("some","Suburb, forty flats on one pin","large",["Showing addresses at one map pin"],[],{path:at("some")+"?pin="+uuid("tower 1")+"#properties",reads:[has(api+"/"+sal("some")+"/properties?pin="+uuid("tower 1"),'"total":40')]}),
  suburb("single","Suburb with one address","partial",["1 installed address ·","1 distinct parcel"],[],{reads:[has(api+"/"+sal("single")+"/properties","ONLY STREET",'"total":1')]}),
  suburb("noLots","Suburb where no lot matched","partial",["No single lot","0 with lot measurements"],[],{reads:[has(api+"/"+sal("noLots")+"/properties","UNMATCHED ROAD")]}),
  {name:"Island suburb with no neighbours",path:"/suburbs/tas/lone-island-town",state:"partial",needs:release,text:["Lone Island Town"],reads:[has(api+"/69090/boundary","MultiPolygon")],seen:["No shared locality edges recorded."]},
  {name:"Mooroolbark from above",path:"/suburbs/vic/mooroolbark/above",state:"full",needs:release,text:["Mooroolbark","Installed addresses"],seen:["Mooroolbark"]},
  {name:"From above, for a suburb with no scan",path:"/suburbs/nsw/twinford/above",status:404,state:"error",needs:release,text:["Locality unavailable"],seen:["Locality unavailable"]},
  {name:"From photos to roofs",path:"/suburbs/vic/mooroolbark/scan",state:"full",needs:release,text:["Mooroolbark"],seen:["Mooroolbark"]},

  // Councils.
  {name:"Councils, first screen",path:"/council",state:"full",needs:release,text:["Analyse my council","Maroondah","Which council is yours?"],seen:["What you can find out"],act:[{press:"All of Australia",seen:"council areas"}]},
  {name:"Councils, all of them",path:"/council?state=ALL",state:"large",needs:release,text:["38 council areas","Lone Island"],seen:["38 council areas"]},
  {name:"Councils in one state",path:"/council?state=SA",state:"partial",needs:release,text:["4 council areas in South Australia"],seen:["Elit Valley"]},
  {name:"Councils, a very long name",path:"/council?q=placeholder%20and%20lower",state:"long",needs:release,text:["The Completely Invented Upper Placeholder and Lower Lorem"],seen:["1 council area"]},
  {name:"Councils, search with nothing",path:"/council?q=zzzznothing",state:"empty",needs:release,text:["No council matches."],seen:["0 council areas"]},
  {name:"Council with everything",path:"/council/vic/maroondah",state:"full",needs:release,text:["What stands out in Maroondah","Eight lenses","Council site"],seen:["What stands out in Maroondah"]},
  {name:"Council with nothing recorded",path:"/council/nt/nothing-recorded",state:"empty",needs:release,text:["Nothing Recorded","have planning zones for this council yet"],seen:["—"]},
  {name:"Council with one suburb",path:"/council/tas/lone-island",state:"partial",needs:release,text:["1 suburb across"],seen:["Lone Island"]},
  {name:"Council with a very long name",path:"/council/vic/"+long,state:"long",needs:release,text:["The Completely Invented Upper Placeholder and Lower Lorem"],seen:["Eight lenses"]},
  {name:"Council with forty suburbs",path:"/council/nsw/grand-example",state:"large",needs:release,text:["What stands out in Grand Example"],seen:["Eight lenses"]},
  {name:"Council without a website or zones",path:"/council/qld/whimsy",state:"partial",needs:release,text:["Whimsy","have planning zones for this council yet"],seen:["Whimsy"]},
  {name:"Council of awkward suburbs",path:"/council/vic/oddment",state:"partial",needs:release,text:["Extreme Highs"],seen:["1,236,000"]},
  {name:"Territory with one government",path:"/council/act/australian-capital-territory",state:"full",needs:release,text:["Australian Capital Territory"],seen:["Eight lenses"]},
  {name:"Council that isn't one",path:"/council/vic/nowhere",status:404,state:"error",needs:release,text:["Nothing at this address"],seen:["Find an address"]},
  {name:"Lens that isn't one",path:"/council/vic/maroondah/nonsense",status:404,state:"error",needs:release,text:["Nothing at this address"],seen:["Find an address"]},
  ...[["land","Land type"],["people","People"],["homes","Homes"],["work","Income and work"],["business","Business land"],["overlays","Overlays"],["services","Getting to things"],["prices","House prices"]].map(([id,name])=>
    lens("vic/maroondah",id,"Council lens: "+name,"full",[name,"Maroondah overview","Where two things overlap"],"",id==="land" ? {act:[{press:"Whole council",seen:"km"}]} : {})),
  lens("nsw/grand-example","people","Council lens over forty suburbs","large",["Show all 4","Median age"],"",{act:[{press:"Show all",seen:"Show fewer"}]}),
  lens("wa/labore","land","Council lens with no zones","partial",["No suburb here has a reading."]),
  lens("nt/nothing-recorded","people","Council lens with no readings","empty",["No suburb here has a reading."]),
  lens("nt/nothing-recorded","prices","Council lens with no prices","empty",["have house prices for this council yet"]),
  lens("vic/oddment","prices","Council lens with extreme prices","partial",["$98.77m","No reading"],"?by=price"),
  lens("vic/maroondah","overlays","Council lens, filtered","partial",["2 to 5 km","Clear"],"?where=train_km.2,bushfire:20~",{text:["Bushfire-prone land","Clear"],seen:["Clear"]}),
  lens("vic/maroondah","homes","Council lens, filtered to nothing","empty",["No suburb matches"],"?where=rent:99999~"),
  lens("vic/maroondah","people","Council lens, one suburb chosen","full",["Open the suburb","people in 2021"],"?pick="+own),
  lens("vic/oddment","people","Council lens, a suburb chosen with no figures","partial",["Population not available"],"?pick="+sal("nothing")),
  lens("vic/maroondah","land","Council lens, own suburbs only","partial",["Leave out suburbs that are mostly in another council"],"?own=1"),
  {name:"Compare councils, first screen",path:"/council/compare",state:"full",needs:release,text:["What a comparison looks like","Maroondah, Knox and Whitehorse"],seen:["Which council is yours?"]},
  {name:"Compare councils, one chosen",path:"/council/compare?with=vic/maroondah",state:"partial",needs:release,text:["Add a council to put it side by side.","Next door"],seen:["Add a council"]},
  {name:"Compare councils, two of them",path:"/council/compare?with=vic/maroondah,tas/lone-island&by=age",state:"full",needs:release,text:["Side by side","1 suburb","Every figure"],seen:["Side by side"]},
  {name:"Compare councils, as many as fit",path:"/council/compare?with="+four,state:"large",needs:release,text:["the most at once","Every figure"],seen:["Take one off to add another."]},
  {name:"Compare councils, nothing to compare",path:"/council/compare?with=qld/whimsy,wa/labore&by=zone",state:"empty",needs:release,text:["Nothing to compare here."],seen:["Nothing to compare here."]},
  {name:"Compare councils, one with no readings",path:"/council/compare?with=vic/maroondah,nt/nothing-recorded&by=age",state:"partial",needs:release,text:["— people"],seen:["Side by side"]},
  {name:"Compare councils, an address nobody has",path:"/council/compare?with=vic/nowhere",state:"error",needs:release,text:["What a comparison looks like"],seen:["Which council is yours?"]},

  // The local brief and the weekly digest.
  brief("Local brief with local notices",own,"full",has("/api/brief?place="+own,"Shared path on Mockingbird Parade","weeklyRent"),["changing in Mooroolbark","Median weekly rent","Dwellings approved"],{act:[{press:"Save suburb",seen:"Saved"}]}),
  brief("Local brief for a street",own+":SAMPLE STREET","full",has("/api/brief?place="+own+"%3ASAMPLE%20STREET","Road resurfacing on Sample Street"),["changing on Sample Street","Suggested question"]),
  brief("Local brief for a home",sample,"full",has("/api/brief?place="+sample,"MOCK/","27 Mockingbird Parade"),["Check the permit reference"]),
  brief("Local brief with only state news",sal("nothing"),"partial",has("/api/brief?place="+sal("nothing"),"Placeholder housing plan"),["Wider updates","No Census figures available for this suburb."]),
  brief("Local brief with no news",within("Nothing Recorded"),"empty",has("/api/brief?place="+within("Nothing Recorded"),'"news":[]'),["No recent notices matched this area."]),
  brief("Local brief across two councils",shared,"partial",has("/api/brief?place="+shared,'"partial":true'),["Each series covers its whole council area."]),
  brief("Local brief from a source that stopped",within("Figment"),"partial",has("/api/brief?place="+within("Figment"),'"stale":true',"Road works near the made-up bridge"),["Some sources need a refresh"]),
  brief("Local brief for a place that isn't there","29999","error",fails("/api/brief?place=29999",404,"This locality is not in the installed geography."),["This locality is not in the installed geography."]),
  brief("Local brief for somewhere too wide","VIC","error",fails("/api/brief?place=VIC",400,"Choose a suburb, street or address"),["Choose a suburb, street or address for a local brief."]),
  {name:"Local brief, nothing saved",path:"/brief",state:"full",needs:news,text:["Local brief"],reads:[has("/api/brief?place="+sample,"Mockingbird Parade")],seen:["Example"]},
  {name:"Weekly digest, nothing saved",path:"/brief/weekly",state:"empty",needs:news,text:["Weekly digest"],reads:[has("/api/brief?view=week&place="+own,'"notices"','"kind":"closing"','"kind":"revised"'),has("/api/brief?view=week&place="+sal("sameB"),'"held":2'),has("/api/brief?view=week&place="+sal("nothing"),'"notices":[]')],seen:["Choose your first place"]},

  // Every update, as the community's Updates tab shows them.
  updates("Updates across the country","","large",['"total":2',"Made-up national story"],["Made-up national story"]),
  updates("Updates for a suburb","&place="+own,"large",["Playground renewal in Mooroolbark"],["3 versions","Suburb mentioned"]),
  updates("Updates, last page","&place="+own+"&offset=156","partial",['"offset":156'],["of 1"]),
  updates("Updates with long headlines and no summary","&place="+own+"&q=wirtschaft","long",["Wirtschaftlichkeits"],["1 update"]),
  updates("Updates, search with nothing","&place="+own+"&q=zzzznothing","empty",['"total":0'],["0 updates"]),
  updates("Updates in a territory with no news of its own","&place=NT&scope=state","empty",['"total":0'],["0 updates"]),
  updates("Updates, a source that failed","&place="+within("Figment"),"partial",['"failed":true'],["Road works near the made-up bridge"]),
  updates("Updates, a notice withdrawn elsewhere","&place="+within("Knox")+"&scope=council","partial",['"withdrawn":true'],["Withdrawn in another feed"]),
  updates("Updates from the last century","&place=NSW&q=century","partial",["1899-12-31"],["A notice from another century"]),
  updates("Updates on every kind of law","&place=VIC&kind=legislation","full",["registered","withdrawn","compilation"],["Mock Planning Amendment Act"]),
];
