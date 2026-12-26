import { number } from "../suburbs/format";

// What a council can look through. Each lens is a few measures of the same subject, and every measure is one figure for a whole
// suburb. Bands are fixed, so a group means the same thing in every council. Nothing here ranks one place over another.

export type Unit="%"|"$"|"km"|"m"|"years"|"count"|"decile"|"change"|"density";
export type Measure={id:string;label:string;unit:Unit;edges:number[];about?:string};
export type Lens={id:string;name:string;question:string;from:string;measures:Measure[];gap?:string};

export const zones=[
  ["res_low","Low-density homes","#bdb4e6"],["res_medium_high","Medium and high-density homes","#5a55a8"],["centre_mixed","Centres and mixed use","#ee7a5a"],
  ["industrial","Industry","#96527f"],["rural","Rural","#f3d98b"],["conservation","Conservation","#3f8a68"],["open_space","Parks and open space","#a7d6a2"],
  ["infrastructure","Roads, services and public land","#a3a7b8"],["water","Water","#4a93cc"],["other","Growth areas and unzoned","#dfd3c3"],
] as const;
export type Zone=(typeof zones)[number][0];
/** The colour for each band, light to dark, as on the suburb map. */
export const ramp=["#fbe9b5","#e6cdbf","#b9b0dc","#8583cd","#54509f","#2b2868"];
export const noReading="#e4e4ec";

const share=(id:string,label:string,edges=[1,10,30,60],about?:string):Measure=>({id,label,unit:"%",edges,about});
export const ZONE="zone";

export const lenses:Lens[]=[
  {id:"land",name:"Land type",question:"What is the land zoned for?",from:"State planning schemes",
    gap:"Zoning is held for New South Wales, Victoria, South Australia, Tasmania and the ACT. Queensland, Western Australia and the Northern Territory need a source.",
    measures:[{id:ZONE,label:"Largest zone",unit:"%",edges:[],about:"The zone that covers the most of each suburb."},
      share("land_homes","Zoned for homes"),share("land_rural","Zoned rural"),share("land_nature","Zoned for conservation"),share("land_open","Zoned for parks and open space",[1,5,10,25]),
      share("land_public","Zoned for services and public land",[1,5,10,25])]},
  {id:"people",name:"People",question:"Who lives where?",from:"2021 Census",
    measures:[{id:"age",label:"Median age",unit:"years",edges:[30,35,40,45,50]},share("kids","Couples with children",[20,30,40,50],"Share of households."),
      share("alone","People living alone",[10,20,30,40],"Share of households."),share("overseas","Born overseas",[10,20,30,45]),
      share("english","Only English at home",[50,70,80,90])]},
  {id:"homes",name:"Homes",question:"How are homes built and held?",from:"2021 Census",
    measures:[share("rented","Rented",[10,20,30,45],"Share of occupied homes."),share("mortgage","Being paid off",[20,30,40,50],"Share of occupied homes."),
      share("owned","Owned outright",[20,30,40,50],"Share of occupied homes."),share("flats","Flats and apartments",[1,5,20,50]),
      {id:"rent",label:"Median weekly rent",unit:"$",edges:[250,350,450,550]},{id:"density",label:"Homes per km²",unit:"density",edges:[10,100,500,1500]}]},
  {id:"work",name:"Income and work",question:"What do households live on?",from:"2021 Census",
    measures:[{id:"income",label:"Household income a week",unit:"$",edges:[1000,1500,2000,2500]},share("jobless","Unemployment",[2,4,6,10],"Share of the labour force."),
      share("labour","In the labour force",[50,60,65,70],"Share of people 15 and over."),share("degree","Bachelor’s degree or higher",[10,20,30,45]),
      {id:"decile",label:"ABS advantage decile",unit:"decile",edges:[3,5,7,9],about:"The ABS index compares areas across Australia. Ten is the most advantaged tenth."}]},
  {id:"business",name:"Business land",question:"Where can businesses set up?",from:"State planning schemes and mapped shops",
    gap:"addr holds no count of businesses or jobs yet. The Bureau of Statistics publishes both by area.",
    measures:[share("land_work","Zoned for centres or industry",[.5,2,5,15],"Centres, mixed use and industry together."),share("land_centre","Zoned for centres and mixed use",[.5,2,5,15]),
      share("land_industry","Zoned for industry",[.5,2,5,15]),{id:"supermarkets",label:"Supermarkets",unit:"count",edges:[1,2,4,8]},{id:"pubs",label:"Pubs and bars",unit:"count",edges:[1,2,5,15]}]},
  {id:"overlays",name:"Overlays",question:"Which controls and hazards apply?",from:"State hazard and heritage maps",
    gap:"Flood planning maps cover about a third of suburbs. An unmapped suburb isn’t a dry one.",
    measures:[share("bushfire","Bushfire-prone land",[1,20,50,80]),share("flood","Flood planning area",[.01,1,5,20]),share("heritage","Heritage area",[.01,1,5,20]),
      share("low","Land under 5 m",[.01,1,10,30],"Share of land less than 5 metres above sea level."),{id:"elevation",label:"Height above sea level",unit:"m",edges:[10,50,150,300]}]},
  {id:"services",name:"Getting to things",question:"How far is it to the everyday?",from:"OpenStreetMap, ACARA and Geoscience Australia",
    gap:"Distances are straight lines from the middle of each suburb. Travel time needs roads and timetables.",
    measures:[{id:"shop_km",label:"To a supermarket",unit:"km",edges:[1,2,5,10]},{id:"train_km",label:"To a train station",unit:"km",edges:[1,2,5,15]},
      {id:"school_km",label:"To a secondary school",unit:"km",edges:[1,2,5,10]},{id:"hospital_km",label:"To a hospital",unit:"km",edges:[2,5,10,20]},
      {id:"gps",label:"GP clinics",unit:"count",edges:[1,2,4,8]},{id:"parks",label:"Parks",unit:"count",edges:[1,5,15,40]}]},
  {id:"prices",name:"House prices",question:"What do houses sell for?",from:"Valuers-General",
    gap:"Official medians are held for Victoria and metropolitan Adelaide.",
    measures:[{id:"price",label:"Median house price",unit:"$",edges:[500000,750000,1000000,1500000]},{id:"growth",label:"Change over a year",unit:"change",edges:[-5,0,5,10]}]},
];

export const measures=new Map(lenses.flatMap(lens=>lens.measures.map(m=>[m.id,m] as const)));
export const lensOf=(id:string)=>lenses.find(lens=>lens.measures.some(m=>m.id===id)) ?? lenses[0];

/** One figure in the words of its unit. */
export function say(m:Measure,value:number|null|undefined) {
  if (value==null) return "No reading";
  const n=(places=0)=>number(value,places);
  switch (m.unit) {
    case "%": return value>0 && value<.1 ? "<0.1%" : n(value<10 ? 1 : 0)+"%";
    case "$": return value>=1e6 ? "$"+number(value/1e6,2)+"m" : "$"+n();
    case "km": return n(1)+" km";
    case "m": return n()+" m";
    case "change": return (value>0 ? "+" : "")+n(1)+"%";
    case "decile": return n()+" of 10";
    default: return n();
  }
}
const short=(m:Measure,value:number)=>m.unit==="decile" ? String(value) : m.unit==="$" && value>=1e6 ? "$"+value/1e6+"m" : m.unit==="$" && value>=1e5 ? "$"+value/1000+"k" : say(m,value);
const bare=(m:Measure,value:number)=>m.unit==="$" ? short(m,value) : (m.unit==="change" && value>0 ? "+" : "")+number(value,2);

export type Group={key:string;label:string;colour:string};
export const MISSING="none";
/** Every group a measure sorts suburbs into, in order. The last holds the suburbs with no reading. */
export function groups(m:Measure):Group[] {
  const last={key:MISSING,label:"No reading",colour:noReading};
  if (m.id===ZONE) return [...zones.map(([key,label,colour])=>({key,label,colour})),last];
  const {edges}=m,whole=m.unit==="count" || m.unit==="decile";
  const colours=edges.length===5 ? ramp : ramp.slice(0,5);
  return [...[-Infinity,...edges].map((low,i)=>{
    const high=edges[i];
    const label=whole ? (i===0 ? (high===1 ? "None" : "1 to "+(high-1)) : high===undefined ? (m.unit==="decile" && low===9 ? "9 and 10" : low+" or more") : high-low===1 ? String(low) : low+" to "+(high-1)) :
      i===0 ? (high===.01 ? "None" : "Under "+short(m,high)) : high===undefined ? short(m,low)+" or more" :
      low===.01 ? "Up to "+short(m,high) : bare(m,low)+" to "+short(m,high);
    return {key:String(i),label,colour:colours[i]};
  }),last];
}
export function groupOf(m:Measure,values:Values):string {
  if (m.id===ZONE) return values.zone ?? MISSING;
  const value=values.figures[m.id];
  return value==null ? MISSING : String(m.edges.filter(edge=>value>=edge).length);
}
export type Values={zone:Zone|null;mix:Partial<Record<Zone,number>>|null;figures:Record<string,number|null>};
