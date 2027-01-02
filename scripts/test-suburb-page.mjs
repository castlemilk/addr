// Renders the suburb page with complete and with missing evidence. The figures are made up
// and stay in this file. Checks that every measure keeps its place and that a gap reads as a gap.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const show=await page("src/components/suburbs/Profile.tsx");

const place=(salCode,name,extra)=>({salCode,name,slug:name.toLowerCase(),state:"VIC",postcodes:["3999"],areaKm2:10,lat:-37,lon:145,bounds:[],
  population:null,medianAge:null,medianIncome:null,medianRent:null,price:null,period:null,frequency:null,growth:null,amenityScore:null,elevationM:null,
  floodPercent:null,bushfirePercent:null,planningCoverage:null,zone:null,addresses:0,analysed:0,linkedPairs:0,sites:0,...extra});
const release={version:"a".repeat(64),createdAt:"2026-01-01T00:00:00Z",geographicLocalities:2,sourceEntries:0,linkedPairs:0,sources:[]};
const gaps={release,notes:[],similar:[],neighbours:[],market:[],amenities:{},census:{},elevation:{},hazards:{},planning:null,heat:null,listings:null,
  connectivity:null,council:null,benchmarks:null};
const render=data=>show({s:data.suburb,scene:"21755"},url=>url.includes("boundary") || url.includes("properties") ? undefined : data);

const empty=render({...gaps,suburb:place("29999","Gapton")});
for (const id of ["population","homes","market","lifestyle","environment","planning","properties","compare"]) {
  assert(empty.includes('id="'+id+'"') && empty.includes('href="#'+id+'"'),id+" is on the page and in its links");
}
for (const text of ["Not available","No eligible official house price series","No zone composition is available","No property register is installed",
  "Suburb profile only","Tenure is unavailable","No national ranking is available","No shared locality edges recorded","Insufficient data to rank similar",
  "No flood planning layer available","Urban heat and canopy evidence is unavailable"]) assert(empty.includes(text),"Says so: "+text);
assert(!empty.includes("0 residents"),"A missing count is not zero");

const full=render({...gaps,suburb:place("29998","Filltown",{population:5000,medianAge:41,medianIncome:1500,medianRent:300,price:600000,period:"2025-12-31",
  frequency:"A",growth:1.5,amenityScore:50,elevationM:120,floodPercent:4,bushfirePercent:6,planningCoverage:98,zone:"res_low",addresses:12}),
  neighbours:[place("29997","Nextby",{population:900})],similar:[place("29996","Likely")],
  market:[["2024-12-31",591000],["2025-12-31",600000]].map(([period,value])=>({period,value,growth:null,frequency:"A",preliminary:false,source:"x",fetchedAt:"2026-01-01"})),
  census:{median_weekly_per_income:800,pct_bachelor_or_higher:20,labour_force_participation_rate:65,unemployment_rate:3,seifa_irsad_decile_aus:6,dwelling_count:2000,
    pct_separate_house:90,pct_flat_apartment:5,pct_owned_outright:35,pct_owned_mortgage:41,pct_rented:20,pct_lone_person_household:18,pct_couple_with_children:33,
    median_monthly_mortgage:1700},
  amenities:{schoolsTotal:3,schoolsGov:2,schoolsCatholic:1,schoolsIndependent:0,supermarketsTotal:1,parksCount:8,librariesCount:1,gpCount:2,pharmacyCount:1,
    nearestTrainKm:2,nearestSecondaryKm:3,nearestSupermarketKm:1,nearestHospitalKm:9,distToCoastKm:80},
  connectivity:{score:70,tech:"FTTP"},elevation:{elevationMinM:90,elevationMaxM:190},heat:{treePercent:21,vegetationPercent:50,excessC:5},
  hazards:{floodSource:"Flood source",bushfireSource:"Bushfire source",permanentWaterSharePct:.5},
  planning:{zoneSharesPct:{res_low:70,open_space:12,infrastructure:8,industrial:4,rural:2},heritageItemCount:7,heritageSharePct:1,nswHeightMedianM:9,nswMinLotMedianM2:450,nswFsrMedian:.5},
  council:{displayName:"Fill Council",share:.8,lga:"x",website:"https://council.example"},listings:{snapshot_date:"2026-01-01",observed_listings:5}});
for (const text of ["$600,000 is the median house price","+1.5% in one year","2 observations","is the median age","Work and study","Bachelor’s degree or higher",
  "Labour force participation","Unemployment","Advantage and disadvantage","2,000 dwellings","41% are paying it off","Most are separate houses","other or not stated",
  "Separate houses","Flats and apartments","One-person households","Couples with children","Median monthly mortgage","Observed listings",
  "2 government, 1 Catholic","GP clinics","Pharmacies","Libraries","Parks","Supermarkets","Train station","Secondary school","Hospital","Coast","NBN technology","FTTP",
  "Connectivity score","Amenity density","lowest","highest","Tree cover","Vegetation cover","Surface heat excess","Flood planning","Bushfire prone","Permanent water",
  "All 5 zones","Heritage area","Mapped heritage items","Council area share","Median height control","Median minimum lot","Median floor space ratio","Fill Council",
  "Partial property register","Save suburb","Local brief","Discuss suburb","the whole picture","AI illustration","Beside its neighbours","Nextby","Likely","ABS locality 29998"]) assert(full.includes(text),"Keeps "+text);
for (const [n,words] of [[96,"Nearly all"],[80,"Most"],[53,"More than half"],[50,"About half"],[46,"Nearly half"],[41,"41%"],[33,"About a third"],[25,"About a quarter"],[10,"10%"]])
  assert(render({...gaps,suburb:place("29995","Shareton"),census:{pct_rented:n}}).includes(words+" rent"),n+" reads as "+words);
assert(full.includes('aria-label="Compare Nextby"'),"Each neighbour can join the comparison");
assert(/41%<\/strong> with a mortgage/.test(full) && /4%<\/strong> other or not stated/.test(full),"Shares add up to the whole");
// The ways on from the top: its council, and a second suburb to set beside it.
const top=full.slice(0,full.indexOf('aria-label="Suburb profile"'));
assert(top.includes(">Fill Council · 10 km²") && top.includes('href="#compare"'),"The council’s name isn’t doubled, and Compare is at the top");
// The answers come first, each leading to its part, and a gap keeps its line.
const said=html=>[...html.slice(html.indexOf('aria-label="The short answers"'),html.indexOf('id="onward"')).matchAll(/href="#([a-z]+)">.*?<strong>([^<]+)<\/strong><span>([^<]*)<\/span>/g)].map(m=>m.slice(1).join("|"));
assert.deepEqual(said(full),["market|Prices|$600,000 is the median house. Up 1.5% in a year.","population|People|5,000 people. The median age is 41.",
  "homes|Homes|90% are separate houses and 20% of homes are rented.","lifestyle|Getting to things|The nearest supermarket is 1 km away and the nearest train station 2 km.",
  "environment|Flood and fire|4% is in flood planning areas and 6% is bushfire prone.","planning|Planning|Mostly low-density residential land."]);
assert(said(empty).length===6 && said(empty).every(row=>row.endsWith("|Not available")),"With nothing known, each answer says so");
const hazard=extra=>said(render({...gaps,suburb:place("29994","Dryton",extra)}))[4].split("|")[2];
assert.equal(hazard({floodPercent:0,bushfirePercent:0}),"No flood planning areas or bushfire prone land mapped here. That doesn’t rule out flooding.");
assert.equal(hazard({floodPercent:0,bushfirePercent:.4}),"None is in flood planning areas and 0.4% is bushfire prone.");
assert.equal(hazard({bushfirePercent:0}),"No bushfire prone land mapped here. That doesn’t rule out fire.");
const onward=top.slice(top.indexOf('id="onward"'));
for (const href of ["/community?place=29998","/brief","#properties","#compare"]) assert(onward.includes('href="'+href),"Goes on to "+href);
assert(onward.includes("What’s changing") && onward.includes("Nextby") && !onward.includes("for sale"),"Every way on is listed, and homes only once there are some");
assert(!empty.slice(0,empty.indexOf('aria-label="Suburb profile"')).includes("Next door"),"No way next door without a neighbour");
const ruled=render({...gaps,suburb:place("29998","Filltown"),council:{displayName:"Northvale",share:1,lga:"x",kind:"council",stateCode:"VIC"}});
assert(/<a [^>]*href="\/council\/vic\/northvale"[^>]*>Northvale council<\/a>/.test(ruled.slice(0,ruled.indexOf('aria-label="Suburb profile"'))),"The council’s name leads to its page");
assert(ruled.includes('href="/council/vic/northvale?pick=29998"'),"The planning part still opens the council with this suburb picked");
assert(!full.includes('href="#for-sale"'),"No menu entry for homes until there are some");
console.log("Verified the suburb page: every section, every measure, and gaps that read as gaps.");
