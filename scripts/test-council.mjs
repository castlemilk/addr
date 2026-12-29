// Builds a small invented register, then checks the council view over it: who belongs to a council, how shared suburbs are
// split, what each filter keeps, and that a suburb without a reading never gets one.
import assert from "node:assert/strict";
import { mkdirSync,mkdtempSync,rmSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { build } from "esbuild";
import { page } from "./render-page.mjs";

const folder=mkdtempSync(path.join(tmpdir(),"addr-council-")),version="c".repeat(64);
process.env.ADDR_SUBURBS_DIR=folder;
try {
  mkdirSync(path.join(folder,"releases"));
  writeFileSync(path.join(folder,"current.json"),JSON.stringify({active:version}));
  const db=new DatabaseSync(path.join(folder,"releases",version+".sqlite"));
  db.exec(`PRAGMA user_version=1;CREATE TABLE manifest(document TEXT);CREATE TABLE locality(sal TEXT PRIMARY KEY,state TEXT,name TEXT,summary TEXT,population REAL AS (json_extract(summary,'$.population')));
    CREATE TABLE profile(sal TEXT PRIMARY KEY,evidence TEXT);CREATE TABLE boundary(sal TEXT PRIMARY KEY,preview TEXT);CREATE TABLE council(code TEXT PRIMARY KEY,info TEXT);`);
  db.prepare("INSERT INTO manifest VALUES(?)").run(JSON.stringify({schema:1,createdAt:"2026-01-02T00:00:00Z",geographicLocalities:5,sourceEntries:0,linkedPairs:0,addresses:0,marketRows:0,coverage:{},states:{VIC:5},sources:[{id:"census"}]}));
  const areas={27001:["Northvale",40,"council"],27002:["O’Dell’s Reach",20,"council"],27003:["Emptyshire",5,"council"],29499:["No usual address",null,"pseudo"]};
  for (const [code,[displayName,areaSqkm,kind]] of Object.entries(areas)) db.prepare("INSERT INTO council VALUES(?,?)").run(code,JSON.stringify({displayName,areaSqkm,kind,stateCode:"VIC",state:"Victoria",name:displayName}));
  const add=(sal,name,x,{people=1000,homes=400,area=10,council,zones,fire=null,rented=null,shop=1,census={}})=>{
    const lon=145+x/10,ring=[[lon,-38],[lon+.1,-38],[lon+.1,-37.9],[lon,-37.9],[lon,-38]],best=zones && Object.entries(zones).sort((a,b)=>b[1]-a[1])[0][0];
    db.prepare("INSERT INTO locality VALUES(?,?,?,?)").run(sal,"VIC",name.toLowerCase(),JSON.stringify({salCode:sal,state:"VIC",slug:name.toLowerCase(),name,areaKm2:area,population:people,medianAge:40,medianIncome:null,medianRent:300,
      price:null,growth:null,elevationM:50,bushfirePercent:fire,floodPercent:null}));
    db.prepare("INSERT INTO boundary VALUES(?,?)").run(sal,JSON.stringify({type:"Polygon",coordinates:[ring]}));
    const [first,...rest]=council;
    db.prepare("INSERT INTO profile VALUES(?,?)").run(sal,JSON.stringify({neighbours:[String(Number(sal)-1),String(Number(sal)+1)].filter(n=>n>="20001" && n<="20005"),
      census:{dwelling_count:homes,pct_rented:rented,...census},amenities:{nearestSupermarketKm:shop,supermarketsTotal:0},elevation:{landShareBelow5m:0},hazards:{bushfireSource:"Victorian Designated Bushfire Prone Area",floodSource:"Vicmap Planning LSIO, FO and SBO"},market:[],
      planning:zones ? {zoneSharesPct:zones,dominantZoneFamily:best,heritageSharePct:0,zoningSource:"vic_plan_zone",heritageSource:sal==="20001" ? "a_new_map" : "vic_plan_overlay_ho"} : null,
      council:{lga:first[0],share:first[1],displayName:areas[first[0]][0],kind:"council",stateCode:"VIC",website:first[0]==="27002" ? "javascript:alert(1)" : "https://north.example/",...(rest.length ? {overlaps:council.map(([lga,share])=>({lga,share}))} : {})}}));
  };
  add("20001","Alder",0,{council:[["27001",1]],zones:{rural:80,conservation:20},fire:90,rented:10,shop:6});
  add("20002","Birch",1,{council:[["27001",1]],zones:{res_low:70,centre_mixed:20,industrial:5},fire:10,rented:50,people:5000,homes:2000});
  add("20003","Cedar",2,{council:[["27001",.6],["27002",.4]],zones:{res_low:60,rural:40},fire:85,rented:20,people:2000,homes:800,area:20});
  add("20004","Dogwood",3,{council:[["27002",.97],["27001",.03]],people:null,homes:null});
  add("20005","Elm",4,{council:[["27002",1]],zones:{conservation:100},fire:100,people:0,homes:0,area:2});
  db.close();

  const {outputFiles}=await build({stdin:{resolveDir:process.cwd(),loader:"ts",contents:`export * from "./src/lib/council/read";export * from "./src/lib/suburbs/near";export * from "./src/lib/council/model";export * from "./src/lib/council/lenses";export * from "./src/lib/council/links";export * from "./src/lib/council/paths";export * from "./src/lib/council/credits";export * from "./src/lib/council/hooks";export * from "./src/lib/council/overlap";`},
    bundle:true,write:false,format:"cjs",platform:"node",packages:"external"});
  const loaded={exports:{}};
  new Function("module","exports","require",outputFiles[0].text)(loaded,loaded.exports,createRequire(path.resolve("package.json")));
  const lib=loaded.exports,m=id=>lib.measures.get(id);

  // Who is in, and where each council lives.
  const list=lib.councils();
  assert.deepEqual(list.map(c=>[c.name,c.slug,c.suburbs,c.sharedWith]),[["Northvale","northvale",3,["20003"]],["O’Dell’s Reach","odells-reach",3,["20003"]]],"A council with no suburb, and places that aren't councils, stay out");
  assert.throws(()=>lib.council("vic","emptyshire"),error=>error.status===404);
  assert.throws(()=>lib.council("nsw","northvale"),error=>error.status===404);
  // The same search that finds suburbs finds a council by its name, however someone writes it.
  const named=text=>lib.councilMatches(text).map(c=>c.path+(c.exact ? " exact" : ""));
  for (const text of ["northvale","Northvale Council","City of Northvale","northvale vic"]) assert.deepEqual(named(text),["/council/vic/northvale exact"],text);
  assert.deepEqual(named("north"),["/council/vic/northvale"],"Part of a name isn't the whole of it");
  assert.deepEqual([named("emptyshire"),named("northvale nsw"),named("no"),named("27 northvale"),named("orthvale")],[[],[],[],[],[]]);
  process.env.ADDR_PUBLIC="1";assert.deepEqual(named("northvale"),[],"The public site has no council pages to offer");delete process.env.ADDR_PUBLIC;
  // A suburb spelt almost right is offered. A short name, a number or a real name isn't guessed at.
  const near=text=>lib.nearSuburbs(text).map(s=>s.name);
  assert.deepEqual([near("ceder"),near("dogwod"),near("dogwood"),near("elmm"),near("elm"),near("dogwod nsw"),near("20001"),near("x".repeat(90))],[["Cedar"],["Dogwood"],[],["Elm"],[],[],[],[]]);
  const north=lib.council("vic","northvale"),reach=lib.council("VIC","odells-reach");
  assert.deepEqual(north.places.map(p=>[p.name,p.share]),[["Alder",1],["Birch",1],["Cedar",.6]],"A suburb with 3% of its people here is left out");
  assert.equal(north.council.website,"https://north.example/");
  assert.equal(reach.council.website,undefined,"Only a web address becomes a link");
  assert.deepEqual(lib.nextDoor("vic/northvale").map(c=>c.name),["O’Dell’s Reach"]);
  assert.deepEqual([lib.nextDoor("vic/nowhere"),lib.nextDoor("vic/emptyshire")],[[],[]]);

  // Shared suburbs are split by where people live. Alder 1000, Birch 5000, Cedar 1200 of 2000.
  assert.deepEqual(lib.total(north.places),{places:3,people:7200,homes:2880,areaKm2:32});
  assert.equal(north.landFits,false,"32 km² of suburbs doesn't stand for a council of 40");
  assert.equal(lib.total(reach.places).people,800,"An unknown population adds nothing");

  assert.deepEqual([lib.noun("people",1.2),lib.noun("people",0),lib.noun("people",7200),lib.noun("homes",1)],["person","people","people","home"],"One of them is a person");

  // Groups and gaps.
  const group=(place,id)=>lib.groupOf(m(id),north.places.concat(reach.places).find(p=>p.name===place));
  assert.equal(group("Alder","zone"),"rural");
  assert.equal(group("Dogwood","zone"),lib.MISSING);
  assert.equal(group("Dogwood","land_homes"),lib.MISSING,"An unmapped suburb isn't 0% homes");
  assert.equal(group("Elm","land_homes"),"0","A mapped suburb without homes is");
  assert.deepEqual([group("Birch","rented"),group("Birch","bushfire"),group("Alder","bushfire"),group("Alder","income")],["4","1","4",lib.MISSING]);
  assert.equal(north.places[1].figures.land_work,25);
  for (const measure of lib.measures.values()) {
    const groups=lib.groups(measure);
    assert.equal(new Set(groups.map(g=>g.label)).size,groups.length,measure.id+" has a name for each group");
    assert(!groups.some(g=>/undefined|NaN|Infinity/.test(g.label)),measure.id+" names every group");
    if (measure.id!==lib.ZONE) assert(measure.edges.every((edge,i)=>!i || edge>measure.edges[i-1]),measure.id+" rises");
  }

  // Filters, and the address they live in.
  const keep=text=>lib.keep(north.places,lib.readFilters(text.split(","))).map(p=>p.name);
  assert.deepEqual(keep("bushfire.4"),["Alder","Cedar"]);
  assert.deepEqual(keep("bushfire.4,rented:15~"),["Cedar"]);
  assert.deepEqual(keep("rented:~20"),["Alder","Cedar"]);
  assert.deepEqual(keep("income:0~"),[],"A range never keeps a suburb with no reading");
  assert.deepEqual(keep("income."+lib.MISSING),["Alder","Birch","Cedar"]);
  assert.deepEqual(keep("nothing.1,zone:1~2,rented:x~y,rented.,bushfire:1~2~3,"),["Alder","Birch","Cedar"],"Nonsense in the address is ignored");
  const round=text=>lib.readFilters(text.split(",")).map(lib.writeFilter).join(",");
  for (const text of ["zone.rural-res_low","rented:15~40","rented:~0","growth:-5~"]) assert.equal(round(text),text);
  let filters=lib.toggle([],"zone","rural");
  filters=lib.toggle(filters,"zone","res_low");
  assert.deepEqual(filters,[{id:"zone",keys:["rural","res_low"]}]);
  assert.deepEqual(lib.toggle(lib.toggle(filters,"zone","rural"),"zone","res_low"),[],"Taking the last group out takes the filter off");
  assert.deepEqual(lib.keep(north.places,filters,"zone").length,3,"A measure's own groups are counted without its filter");

  assert.deepEqual([lib.opening(north.places).id,lib.opening(north.places,["income","rented"]).id,lib.opening(north.places,["rented"],"rented").id],["zone","rented","zone"],"A page opens on a lens with something to show");
  const bare=north.places.map(p=>({...p,zone:null,mix:null,figures:{...p.figures,...Object.fromEntries([...lib.measures.keys()].filter(id=>id.startsWith("land_")).map(id=>[id,null]))}}));
  assert(!lib.opening(bare).id.startsWith("land_") && lib.opening(bare).id!=="zone","Without zoning, the page doesn't open on the land");

  // Sums the pages lean on.
  assert.equal(lib.typical(north.places,m("rented")),50,"Most people live in Birch");
  assert.equal(lib.typical(north.places,m("land_rural")),(80*10+0*10+40*12)/32,"Land is averaged by area");
  assert.equal(lib.typical(reach.places,m("income")),null);
  const half=lib.half(north.places,p=>p.homes*p.share);
  assert.deepEqual([half.top.map(p=>p.name),half.all,half.of],[["Birch"],2880,3]);
  const found=lib.findings(north.places),fire=found.find(f=>f.id==="bushfire");
  assert.equal(fire.figure+" "+fire.text,"2,200 people live in 2 suburbs where 80% or more of the land is bushfire-prone.");
  assert(!found.some(f=>f.id==="flood"),"No flood reading, so no flood finding");
  assert.deepEqual([lib.about(94),lib.about(1949),lib.about(155927)],[94,1900,156000]);
  assert.deepEqual(lib.readCouncils("vic/northvale,VIC/northvale,../../etc,vic/a b,nsw/x"),["vic/northvale","nsw/x"]);

  // Credits name only what was read, once for each maker.
  const words=(ids,...found)=>lib.creditsFor(ids,found).map(lib.inWords);
  assert.deepEqual(north.found,{zoning:["vic_plan_zone"],heritage:["a_new_map","vic_plan_overlay_ho"],bushfire:["Victorian Designated Bushfire Prone Area"]},"No flood figure or price here, so no credit for one");
  assert.deepEqual(words(["zone","bushfire","people","areas"],north.found),["© State of Victoria (Department of Transport and Planning): Vicmap Planning zones and Designated Bushfire Prone Area, CC BY 4.0",
    "Australian Bureau of Statistics: 2021 Census and suburb and council boundaries, CC BY 4.0"]);
  assert(words(["heritage"],north.found).includes("a_new_map"),"A map nobody has written a credit for is still named");
  assert.deepEqual([words(["flood","price"],north.found),words(["gps"],north.found),words(["school_km"],north.found).length,words(["shop_km"],north.found)],[[],["© Commonwealth of Australia (Geoscience Australia): National HealthDirect Health Facilities, CC BY 4.0"],1,["© OpenStreetMap contributors, ODbL"]]);
  for (const measure of lib.measures.values()) assert(lib.kindOf(measure.id) || words([measure.id]).length,measure.id+" has a source to credit");

  // Each lens says what it can answer here, and never more.
  const why=(places,id)=>lib.hook(lib.lenses.find(l=>l.id===id),places);
  assert.equal(why(north.places,"land").fact,"44% of the land is zoned for homes, and 40% rural.");
  assert.deepEqual(why(north.places,"prices"),{by:"price",none:"addr doesn’t have house prices for this council yet."});
  assert.equal(why(north.places,"overlays").ask,"Where do bushfire and heritage controls apply?","No flood reading, so flood isn't promised");
  assert.equal(why(bare,"land").none,"addr doesn’t have planning zones for this council yet.");
  assert.equal(why(bare,"business").by,"supermarkets");
  const blind=bare.map(p=>({...p,figures:{...p.figures,supermarkets:null}}));
  assert.equal(why(blind,"business").none,"addr doesn’t have planning zones for this council yet.","No count of supermarkets isn't a count of none");
  assert.equal(why([...bare,...blind],"business").fact,"0 suburbs of 3 have a supermarket.");
  assert.equal(why(north.places,"services").fact,"1,000 people live 5 km or more from a supermarket.");
  for (const places of [north.places,reach.places,bare,[]]) for (const {lens,hook} of lib.hooks(places)) {
    assert(!/undefined|NaN|Infinity|No reading/.test(JSON.stringify(hook)),lens.id+" reads well");
    assert(lens.measures.some(x=>x.id===hook.by),lens.id+" opens one of its own measures");
  }

  // Two things at once: whole suburbs in three rows by three columns, none counted twice or lost.
  const range=(id)=>lib.levels(m(id)).map(l=>l.name+" "+l.range);
  assert.deepEqual(range("bushfire"),["Less under 20%","Middle 20 to 50%","More 50% or more"]);
  assert.deepEqual([range("hospital_km")[2],range("gps")[1],range("age")[0],range("price")[1]],["Further 10 km or more","Middle 2 to 3","Younger under 35","Middle $750,000 to $1m"]);
  for (const measure of lib.sides) {
    assert.deepEqual(lib.levels(measure).flatMap(l=>l.filter.keys),lib.groups(measure).map(g=>g.key).filter(k=>k!==lib.MISSING),measure.id+" puts each group in one level");
    for (const i of [0,1,2]) assert(!/undefined/.test(lib.fact(measure,i)),measure.id+" can finish the sentence");
  }
  const cross=lib.overlap(north.places,m("rented"),m("bushfire"));
  assert.deepEqual(cross.squares.map(row=>row.map(s=>s.places.map(p=>p.name).join())),[["","","Alder"],["","","Cedar"],["Birch","",""]]);
  assert.deepEqual([cross.left,cross.squares[1][2].sum.people,lib.fullest(cross.squares)],[0,1200,[2,0]],"A shared suburb brings only its share of people");
  const blank=bare.map(p=>({...p,figures:{}}));
  assert.equal(lib.overlap(blank,m("rented"),m("bushfire")).left,3,"No reading, no square");
  for (const places of [north.places,reach.places,bare,[]]) for (const lens of lib.lenses) for (const q of lib.asks(places,lens))
    assert(lib.overlap(places,m(q.down),m(q.across)).squares[q.at[0]][q.at[1]].places.length,"Only asks what this council can answer: "+q.ask);
  assert.deepEqual(lib.asks(blank,lib.lenses[0]),[]);

  // Addresses. The council, those beside it, the lens and the filters all move between the two halves.
  const query=new URLSearchParams("where=bushfire.4,rented:15~&own=1&pick=20001");
  assert.equal(lib.analysePath([]),"/council");
  assert.equal(lib.analysePath(["vic/a","vic/b"]),"/council/vic/a?with=vic/b");
  assert.equal(lib.analysePath(["vic/a","vic/b"],"rented",query),"/council/vic/a/homes?with=vic/b&by=rented&where=bushfire.4,rented:15~&own=1");
  assert.equal(lib.analysePath(["vic/a"],"nonsense"),"/council/vic/a");
  assert.equal(lib.comparePath(["vic/a","vic/b"],"rented",query),"/council/compare?with=vic/a,vic/b&by=rented&where=bushfire.4,rented:15~&own=1");
  assert.equal(lib.lensPath({state:"VIC",slug:"a"},"overlays",{by:"bushfire",where:[{id:"bushfire",keys:["4"]}]}),"/council/vic/a/overlays?by=bushfire&where=bushfire.4");

  // The drawing.
  assert.equal(Object.keys(north.outline.shapes).length,3);
  assert(north.outline.around.some(a=>a.name==="dogwood"),"The suburb next door is drawn for company");
  const {x,y,box}=north.outline.shapes["20002"];
  assert(x>box[0] && x<box[2] && y>box[1] && y<box[3],"A label sits inside its suburb");

  // A spreadsheet that can't run anything.
  const odd={...north.places[0],name:'=HYPERLINK("x")'},sheet=lib.sheet(north.council,[odd],["Credit"]);
  assert(sheet.includes(`"'=HYPERLINK(""x"")"`) && sheet.trimEnd().endsWith('"Credit"'));
  assert(!/undefined|NaN/.test(sheet));
  assert(sheet.includes(',"Rural",') && !sheet.includes('"rural"'),"A zone has its name in the spreadsheet, not its code");

  // The first screen: two things to do, and no list until someone asks for one.
  const start=await page("src/components/council/Start.tsx"),first=(query,props={})=>{globalThis.pageQuery=query;return start({active:"analyse",list,example:lib.glance(["vic/northvale","vic/odells-reach"]),...props},()=>undefined);};
  const land=first("");
  for (const text of ["Analyse my council","Compare my council","Which council is yours?",'href="/council" aria-current="page"','href="/council/compare"','href="/council/vic/northvale/homes"',"Northvale’s answers","Vicmap Planning zones"]) assert(land.includes(text),"Starts with "+text);
  for (const text of ["3 suburbs ·","How far each lens reaches","none"]) assert(!land.includes(">"+text),"Leaves out "+text);
  assert(first("q=odell").includes('href="/council/vic/odells-reach"') && !first("q=odell").includes("<strong>Northvale<"),"Search finds a name with or without its apostrophe");
  assert(first("q=O%27Dell").includes('href="/council/vic/odells-reach"'),"However the apostrophe is typed");
  for (const query of ["state=VIC","state=all"]) assert(first(query).includes("2 council areas"));
  assert(first("q=zzz").includes("No council matches"));
  const other=first("state=VIC",{active:"compare"});
  for (const text of ['href="/council/compare" aria-current="page"','href="/council/compare?with=vic/northvale"',"What a comparison looks like","Open this one"]) assert(other.includes(text),"The other tab has "+text);
  assert(first("",{example:[]}).includes("Which council is yours?"),"Works without the example councils");

  // Step one, the overview.
  const overview=await page("src/components/council/Overview.tsx"),over=(query,detail=north)=>{globalThis.pageQuery=query;return overview({detail},()=>undefined);};
  const top=over("with=vic/odells-reach");
  for (const text of ["<h1>Northvale</h1>","3 suburbs and towns","7,200","2,900","What stands out in Northvale","See this suburb<","Explore more of Northvale",'href="/council/vic/northvale/overlays?with=vic/odells-reach&by=bushfire&where=bushfire.4"',
    'href="/council/vic/northvale/land?with=vic/odells-reach"','href="/council/compare?with=vic/northvale,vic/odells-reach"',"addr doesn’t have house prices for this council yet."]) assert(top.replaceAll("&amp;","&").includes(text),"The overview shows "+text);
  for (const text of ["Narrow it down","suburbs in view","next door"]) assert(!top.includes(text),"The overview leaves out "+text);
  assert.equal(top.match(/<li>/g).length,8,"All eight lenses are there at once");

  // Step two, one lens.
  const view=await page("src/components/council/Lenses.tsx"),render=(query,detail=north,lens="land")=>{globalThis.pageQuery=query;return view({detail,lens},()=>undefined).replaceAll("&amp;","&");};
  const full=render("");
  // The table opens on what the page is about, so a phone shows it without sliding.
  assert.match(render("",north,"land"),/<th scope="col">Suburb<\/th><th scope="col" data-on="true">[^<]+<\/th><th scope="col">People<\/th>/);
  for (const text of ["<h1>Land type</h1>","Northvale overview","What is the land zoned for?","Where two things overlap","3 suburbs in view",'href="/suburbs/vic/alder"',"60% here",'href="/council/vic/northvale/land" aria-current="page"','href="/council/vic/northvale/people"',
    'href="/council/compare?with=vic/northvale&by=zone"',"Vicmap Planning zones"]) assert(full.includes(text),"A lens shows "+text);
  for (const text of ["next door","What each lens can see","What stands out"]) assert(!full.includes(text),"A lens leaves out "+text);
  assert(!full.includes("</strong> km²"),"No total for land that doesn't add up");
  const narrow=render("where=bushfire.4,zone.res_low&pick=20003&with=vic/odells-reach",north,"homes");
  for (const text of ["<h1>Homes</h1>","1 of 3","And only where","Bushfire-prone land","60% live in Northvale, the rest in O’Dell’s Reach",'aria-label="Remove the bushfire-prone land filter"','href="/council/vic/northvale/people?with=vic/odells-reach&where=bushfire.4,zone.res_low"',
    'href="/council/vic/northvale?with=vic/odells-reach"']) assert(narrow.includes(text),"A filtered lens shows "+text);
  assert(render("where=income:0~").includes("No suburb matches all of these"));
  assert(render("",north,"prices").includes("No suburb here has a reading.</strong> addr doesn’t have house prices"),"An empty lens says so");
  assert(render("own=1",reach).includes("2</strong> suburbs and towns"),"Leaves out what is mostly next door");
  assert(render("by=rented&and=nonsense&pick=nobody").includes('aria-pressed="true">Largest zone'),"A measure from another lens is ignored");
  assert(render("",reach).includes("No reading"));

  // What one lens holds back, what it carries on, and figures nobody has.
  assert(render("own=1&where=bushfire.4").includes('href="/council/vic/northvale/people?where=bushfire.4&own=1"'),"Leaving out other councils' suburbs lasts from lens to lens");
  assert(render("pick=20004",reach).includes("<strong>No reading</strong> for largest zone"));
  assert(render("",reach).includes('aria-label="No reading: 1 suburb, population not available"') && render("",reach).includes('aria-label="Conservation: 1 suburb, about 0 people"'),"Not counted isn't nobody");
  assert(render("where=zone.none",reach).includes("<strong>—</strong> people"));
  const offered=full.slice(full.indexOf("Choose what to match"),full.indexOf("</select>"));
  assert(offered.includes("Rented") && !/Flood planning area|House prices/.test(offered),"No filter for what has no readings here");
  const fits={...north,landFits:true,council:{...north.council,areaKm2:31}};
  assert(render("where=bushfire.0-1-2-3-4",fits).includes("<strong>31</strong> km²"),"Part of a council is never larger than all of it");
  const small={...north,places:north.places.map(p=>p.name==="Cedar" ? {...p,share:.4} : p)};
  assert(render("own=1&down=rented&across=bushfire&at=20",small,"homes").includes("5,000 people live there, 74% of the council."),"A share is of the whole council, whatever is left out");
  assert(render("down=low&across=elevation&own=1&where=nothing",{...reach,places:reach.places.filter(p=>p.name==="Dogwood")},"overlays").includes("Population not available."));
  assert.equal(lib.lower("ABS advantage decile")+lib.lower("GP clinics")+lib.lower("Rented"),"ABS advantage decileGP clinicsrented");

  const asked=render("down=rented&across=bushfire&at=12&by=zone",north,"homes");
  for (const text of ["In 1 suburb, 20 to 30% of homes are rented and 50% or more of the land is bushfire-prone.","1,200 people live there, 17% of the council.","That counts everyone in that suburb","Down the side","Across the top",'aria-label="Swap the two sides"',
    'aria-label="Rented 20 to 30%, bushfire-prone land 50% or more: 1 suburb"',"Show it on the big map"]) assert(asked.includes(text),"The overlap shows "+text);
  assert(render("down=rented&across=bushfire&at=00").includes("There’s no suburb where under 20% of homes are rented and under 20% of the land is bushfire-prone."));
  assert(!/<option[^>]*>Flood planning area/.test(asked.slice(asked.indexOf("Down the side"),asked.indexOf("Press a square"))),"Neither side offers a measure with no readings here");
  assert(render("down=nonsense&across=flood&at=99").includes("Where two things overlap"));

  // The other half: one council beside its neighbours, then up to four side by side.
  const compare=await page("src/components/council/Comparison.tsx"),choices=list.map(c=>({key:lib.keyOf(c),name:c.name,state:c.state}));
  const beside=(query,keys)=>{globalThis.pageQuery=query;return compare({councils:lib.glance(keys),near:lib.nextDoor(keys[0]),choices},()=>undefined).replaceAll("&amp;","&");};
  const alone=beside("with=vic/northvale",["vic/northvale"]);
  for (const text of ["<h1>Northvale</h1>","Northvale and the councils next door",'aria-label="Add O’Dell’s Reach"','href="/council/vic/northvale"']) assert(alone.includes(text),"One council shows "+text);
  assert(!alone.includes("Every figure") && !alone.includes("Side by side"),"One council isn't a table of itself");
  const both=beside("by=bushfire",["vic/northvale","vic/odells-reach","vic/gone"]);
  for (const text of ["Side by side","Beside O’Dell’s Reach.","Every figure",'aria-label="Remove O’Dell’s Reach"','href="/council/vic/northvale/overlays?with=vic/odells-reach&by=bushfire"',"Designated Bushfire Prone Area"]) assert(both.includes(text),"Compares "+text);
  assert(!both.includes('aria-label="Remove Northvale"'),"Your own council stays");
} finally { rmSync(folder,{recursive:true,force:true}); }
console.log("Verified the council view: membership, shared suburbs, groups, filters, sums, overlaps, credits, the spreadsheet and every page.");
