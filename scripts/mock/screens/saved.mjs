// What a browser keeps for itself: saved places and searches, the weekly digest's settings and recent scenes.
import { homes,streets,uuid } from "../world.mjs";

const title=text=>text.toLowerCase().replace(/(^|\s)[a-z]/g,letter=>letter.toUpperCase()),day=864e5,example=homes.find(h=>h.id===29790);
const address=h=>({id:h.uuid,label:title(h.address.split(",")[0]),kind:"address"}),suburb=(id,label)=>({id,label,kind:"suburb"});
const list="addr:private:shortlist:1",week="addr:private:weekly:1";
const reviewed=(item,days)=>({...item,review:{at:Date.now()-days*day,versions:{suburbs:"0".repeat(64),updates:"an earlier version"}}});
const street={id:"21755:"+streets[1],label:title(streets[1])+", Mooroolbark",kind:"street"};
const houses=homes.filter(h=>h.kind==="house"),odd=["empty","no-lot","unsure"].map(kind=>homes.find(h=>h.kind===kind)),long=homes.find(h=>h.kind==="long");
const settings={weekday:1,groups:["projects","housing","discussions"],council:true};
const gone={id:uuid("a home that was removed"),label:"9 Gone Lane",kind:"address"};
const saved=(name,hash,state,items,seen,more={})=>({name:"Saved: "+name,path:"/reports#"+hash,state,needs:"this browser",text:["Saved in this browser only."],store:{[list]:items},seen,...more});

const screens=[
  saved("two homes side by side","properties","full",[address(example),address(houses[3])],["Side by side","27 Mockingbird Parade"]),
  saved("one home, with things not known","properties","partial",[address(odd[1])],[title(odd[1].address.split(",")[0])]),
  saved("a dozen homes","properties","large",[...houses.slice(0,8),...odd,long].map(address),["Homes 12"]),
  saved("a home that is no longer on record","properties","error",[gone],["9 Gone Lane"]),
  saved("suburbs and a street","places","full",[suburb("21755","Mooroolbark"),street],["Suburbs and streets 2","Sample Street"]),
  saved("a search and a site search","searches","full",[{id:"search:1",label:"Suburbs in Victoria under $700,000",kind:"search",query:"state=VIC&priceMax=700000"},{id:"site:1",label:"Large lots with little canopy",kind:"site",query:"view=sites&minLotM2=600&canopyBelow=10"}],["Searches 2","Large lots with little canopy"]),
  {name:"Weekly digest: turned on, with saved places",path:"/brief/weekly",state:"full",needs:"data/updates",store:{[list]:[suburb("21755","Mooroolbark"),reviewed(address(example),9),street],[week]:{...settings,readOn:new Date(Date.now()-9*day).toISOString().slice(0,10)}},seen:["Mooroolbark"]},
  {name:"Weekly digest: turned on, nothing saved",path:"/brief/weekly",state:"empty",needs:"data/updates",store:{[week]:{...settings,readOn:new Date(Date.now()-9*day).toISOString().slice(0,10)}},seen:["Weekly"]},
  {name:"Local brief: a place reviewed nine days ago",path:"/brief?place=21755",state:"full",needs:"data/updates",store:{[list]:[reviewed(suburb("21755","Mooroolbark"),9)]},seen:["Mooroolbark"]},
  {name:"Scenes: opened lately",path:"/scenes",state:"full",needs:"data/scenes",store:{"addr.scenes.recent":[{id:"roof_training_250-29790",title:"27 Mockingbird Parade",opened:new Date(Date.now()-day).toISOString()}]},seen:["27 Mockingbird Parade"]},
];
export default screens;
