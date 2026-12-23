// Renders the site explorer with a made-up district. Checks that a question asked above the map is read
// into the filter panel before anything changes, that a search needing a missing layer isn't offered, that
// every tool keeps its place, and that the map's key never tells groups apart by colour alone.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

// The map draws on a canvas, which nothing here can see. Its outlines only need somewhere to go.
globalThis.Path2D??=class { moveTo() {} lineTo() {} closePath() {} };
const show=await page("src/components/sites/SitesView.tsx");
const names=["EXAMPLE STREET","SAMPLE COURT"];
const totals={sites:6,addresses:7,lotM2:4200,planningChecked:6,planningHits:2,planningM2:310,compared:0,studyChecked:0,studyHits:0,both:0,graded:5,lotGrids:4,bufferedGrids:3,canopyScanned:6,supported:4,footprintM2:900,estimatedStrips:3,stripM2:240,pavingM2:30,studyBuildingHits:0,studyBuildingUnknown:0};
const uuid=n=>"vicmap-addr-"+n;
const label=n=>n+" "+names[n%2]+" FILLTOWN 3999";
// Six lots, each about 20 by 30 metres, on two sides of one road.
const corner=n=>[1450000000+n%3*2300,-370000000-Math.floor(n/3)*3600];
const outlines=[0,1,2,3,4,5].map(n=>{
  const [x,y]=corner(n);
  return {id:n+1,label:label(n+1),addressPin:[x+1100,y-200],rings:[{path:[x,y,x+2200,y,x+2200,y-2700,x,y-2700]}],planningPercent:n===1 ? 40 : 0,studyPercent:null,gradePercent:n===4 ? null : n*4,
    canopyPercent:n*7,footprintPercent:30,stripWidthM:n>2 ? null : 5,groundCoverage:["buffered","lotOnly","slopeOnly","missing"][n%4],checks:n===2 ? ["trees"] : []};
});
const site=n=>({key:"k"+n,addresses:[{id:n,uuid:uuid(n),name:label(n),streetName:names[n%2],lon:145.0001,lat:-37.0001}],status:"supported",lotM2:700,planningM2:0,studyM2:null,commonM2:null,eitherM2:null,controls:[],studies:[],footprintIds:[],footprintM2:180,
  gradePercent:6.5,elevationAhd:101.2,reliefM:1.4,canopyPercent:8,stripWidthM:5,frontages:[],overlappingIds:[],checks:[],layers:[],trails:[],groundCoverage:"lotOnly"});
const district={release:{district:"Filltown",version:"v1",planningDate:"2026-01-01",bounds:[145,-37.0008,145.0008,-37],metresLon:88900,metresLat:111000},totals,results:[site(1),site(2)],matchedIds:[],outlines,
  streets:[{name:"Example Street",major:true,path:[144.9999,-37.00031,145.0009,-37.00031]}],clips:[],streetNames:names,controlPercent:{},photoPercent:{},photoReviews:{},heatBlocks:[],utilityMatches:{},sewerMatches:{},drainageMatches:{},hydroMatches:{},streetMatches:{},
  planning:{version:"p1",options:[{code:"BPA",name:"BUSHFIRE PRONE AREA",layer:"bushfire_prone_area",sites:2,smallSites:0},{code:"GRZ1",name:"GENERAL RESIDENTIAL ZONE",layer:"plan_zone",sites:6,smallSites:0}]}};
const assessment={uuid:uuid(1),site:site(1),release:district.release};
const evidence=(data=district,found={...district,matchedIds:[2,3],totals:{...totals,sites:2,addresses:2}})=>url=>
  url.includes("overview=map") ? data : url.includes("/assessment") || url.includes("assessments") ? assessment : url.includes("limit=20") ? found : undefined;
const render=(query="view=sites",...args)=>{globalThis.pageQuery=query;return show({},evidence(...args));};

const start=render();
assert(start.includes("<h1>Filltown</h1><p aria-live=\"polite\">6 sites · 7 addresses</p>"),"The count stays right under the district's name");
for (const text of ["Map layer","Describe the sites you want","Zoom in","Zoom out","Fit district","Zoom to selected site","Pan map","Draw a box","Draw a polygon","Example property"]) assert(start.includes('aria-label="'+text+'"'),"Keeps "+text);
for (const text of ["Filters","Export","Results","Area totals","Open property","Flood maps","Terrain","Trees &amp; street","Roof","Site design","Water scenario","Wind exposure"]) assert(start.includes(text),"Keeps "+text);
assert(start.includes("Bushfire prone</button>") && start.includes("Heritage listed</button>"));
assert(!start.includes("Warm block, little shade</button>") && !start.includes("mapped water</button>"),"Nothing is offered that this release can't answer");
assert(!start.includes("Flood comparison") && !start.includes("1% AEP study</option>"),"The study layers stay hidden without the study");

const steep=render("view=sites&minGrade=10&canopyBelow=10&panel=results");
assert(/aria-pressed="true"[^>]*><svg[^]*?<\/svg>Steep, with few trees/.test(steep),"A ready search shows it is on");
assert(steep.includes('aria-label="Remove Slope ≥ 10%"') && steep.includes("2 sites · 2 addresses") && steep.includes("Compare roof sun") && steep.includes("Save search"));

const filters=render("view=sites&panel=filters");
for (const name of ["streetName","minLotM2","corner","zoneCode","heritage","minGrade","canopyBelow","minPhotoPercent","photoReview","planningCode","flood","building","ground","strip","review","minStripWidth"]) assert(filters.includes('name="'+name+'"'),"Keeps the "+name+" filter");

const panel=await page("src/components/sites/Selection.tsx","FilterPanel");
const props={query:{},study:false,heatAvailable:false,sewerAvailable:false,planning:district.planning,streetNames:names,apply(){}};
const asked=text=>panel({...props,asked:text},()=>undefined);
const read=asked("slope at least 10% and canopy below 15%");
assert(/name="minGrade"[^>]*value="10"/.test(read) && /name="canopyBelow"[^>]*value="15"/.test(read) && read.includes("Review the new values below"),"A question fills the fields, and waits to be applied");
assert(asked("somewhere nice").includes('role="alert"') && asked("somewhere nice").includes("The filters below are unchanged."),"A question it can't read says so");

const terrain=render("view=sites&theme=coverage&detail=terrain");
assert(terrain.includes('data-mark="missing"') && terrain.includes("No data<b>1</b>"),"No reading gets lines as well as a colour");
console.log("Verified the site explorer: questions, ready searches, filters, tools and the map's key.");
