// Renders the property map's panel with a made-up address, in the light and the dark map. Checks that the
// ways into a property come before the layer switches, that every action keeps its place, that a point with
// no address offers nothing it can't do, and that the panel's colours come from the shared palette.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

globalThis.pageQuery="";
const css=name=>readFileSync(`src/app/map/${name}.css`,"utf8");
const show=await page("src/components/Sidebar.tsx");
const uuid="00000000-0000-4000-8000-000000000001";
const address={id:1,uuid,full_address:"1 EXAMPLE STREET, FILLTOWN VIC 3999",suburb:"FILLTOWN",state:"VIC",postcode:"3999",lat:-37.1,lon:145.1,distance_meters:4.2};
const near=[2,3].map(n=>({...address,id:n,uuid:uuid.slice(0,-1)+n,full_address:n+" EXAMPLE STREET, FILLTOWN VIC 3999",lat:-37.1-n/9e3,distance_meters:n*11}));
const ring=[[145.1,-37.1],[145.1002,-37.1],[145.1002,-37.1003],[145.1,-37.1003],[145.1,-37.1]];
const outline=role=>({type:"Feature",properties:{role,id:role},geometry:{type:"Polygon",coordinates:[ring]}});
const mapping={status:"one_building_candidate",propertyIds:["1"],buildingCount:1,pinCount:1,sources:[],outlines:{type:"FeatureCollection",features:[outline("property"),outline("building")]},street:[]};
const result={query:{lat:-37.1,lon:145.1},address,place:null,match_type:"address_only",formatted_title:address.full_address,formatted_subtitle:"",nearby_places:[{id:1,name:"Example cafe",category:"cafe",lat:-37.1,lon:145.1,distance_meters:40}],nearby_addresses:near,execution_time_ms:3};
const quiet=()=>{};
const props={selectedLocation:{lat:-37.1,lon:145.1},reverseResult:result,propertyMapping:mapping,isLoadingReverse:false,onSelectCoordinates:quiet,showPois:true,setShowPois:quiet,showAddresses:true,setShowAddresses:quiet,onToggleTheme:quiet,onToggleLayer:quiet,onOpenDeep3D:quiet,onOpenCrm:quiet};
const render=(more={})=>show({...props,...more},()=>undefined);

const light=render();
const at=text=>{const i=light.indexOf(text);assert(i>0,"Keeps "+text);return i;};
const tabs=light.slice(at('aria-label="This address"'),light.indexOf("</nav>",at('aria-label="This address"')));
assert(at('aria-label="This address"') < at("Show on the map") && at("Inspect in Deep 3D Studio") < at("Show on the map"),"The ways into a property come first");
for (const [name,href] of [["Report","/reports/"+uuid],["Map","/map?"],["Street","/reports/"+uuid+"/street"],["Photos","/explore?"],["Tools","/explore?"]]) assert(new RegExp('href="'+href.replace("?","\\?")+'[^>]*>'+name+"<").test(tabs),"Its tabs hold "+name);
assert(/aria-current="page"[^>]*>Map</.test(tabs) && at("1 Example Street")<at('aria-label="This address"'),"The address stands over its tabs, and Map is the one open");
for (const text of ["Address CRM","Explore property data","Property outlines","Lot boundary","Buildings","Lot area","Map layers","Places","Address points","Nearby addresses","Nearby places (1)","Mooroolbark coverage","Melbourne CBD","Compare area","G-NAF Rooftop Address, 4.2 m from the address point","Fieldwork","Manage offline index","Copy coordinates","Property mapping and sources"]) at(text);
assert.equal(light.match(/<h1/g).length,1);
assert(light.includes('href="/reports/'+uuid+'"') && light.includes("Switch to dark map") && render({isDarkMode:true}).includes("Switch to light map"));

// Layers sit in groups by subject. A group starts open, so no switch is hidden, and counts what is on the map.
const context={enabled:["parcels","lines"],caption:"2 shown",summary:undefined,toggle:quiet,showAll:quiet,select:quiet};
const layered=render({propertyMapping:{...mapping,elevation:{grade:8.4}},hiddenLayers:["elevation"],surroundings:context}),groups=layered.split('<details class="layer-group" open="">').slice(1);
assert.equal(groups.length,4);
assert(/^<summary>[^]*?Ground<span>None on<[^]*?Elevation[^]*?8\.4% slope/.test(groups[0]) && /^<summary>[^]*?Land and roads<span>2 on<[^]*?Parcels and roads/.test(groups[2]));
assert(css("map").includes(".layer-group:not(:has(> div > *)) { display: none; }"),"A group with nothing in it stays away");

const point=render({reverseResult:{...result,address:null,nearby_addresses:[]},propertyMapping:null,verifiedAddress:false});
assert(point.includes("No registered address point within 300 m of the pin.") && !point.includes("This address") && !point.includes("Show on the map"));
assert(/<button[^>]*disabled[^>]*>[^]{0,900}?Address CRM/.test(point),"No address, no record to edit");

// Dark map turns the shared palette, so the panel must not carry colours of its own.
const sheet=css("map"),block=sheet.slice(sheet.indexOf(".address-app {"),sheet.indexOf("width: 100%;"));
assert(!/#[0-9a-f]{3}/i.test(block) && readFileSync("src/app/map/page.tsx","utf8").includes('data-daylight={isDarkMode ? "night" : undefined}'));
// A price stands above the house number on the same point. The number is 26px tall, or reaches 31px up on the chosen home.
const {above}=await import("../src/lib/homes/pins.ts"),home={lat:-37.1,lon:145.1};
assert(above(home)[1]<=-13 && above(home,{lat:-37.1,lon:145.2})[1]===above(home)[1] && above(home,{...home})[1]<=-31);
assert(/\.map-selected-number \{[^}]*bottom: 18px;[^}]*height: 23px;/.test(sheet) && /\.custom-address-marker, \.map-stage \.custom-poi-marker \{ width: 26px; height: 26px;/.test(sheet));
console.log("Verified the map panel: address first, then what to open, then the layer switches.");
