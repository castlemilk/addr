import { number } from "../suburbs/format";
import { lensOf,measures,say,ZONE,type Lens,type Measure } from "./lenses";
import { keep,measured,total,type Filter,type Place,type Sum } from "./model";

// Two measures of the same suburbs, each cut in three. A square holds whole suburbs, so it counts everyone who lives in them:
// it can't say that the same people are in both halves, and no sentence here does.

/** The measures that can go on either side. A zone is a name and not an amount, so its shares stand in for it. */
export const sides=[...measures.values()].filter(m=>m.id!==ZONE);
export type Level={name:string;range:string;filter:Filter};
/** What a side is called. A distance needs the word, once it's away from the lens that asks how far things are. */
export const sideName=(m:Measure)=>m.unit==="km" ? "Distance "+m.label[0].toLowerCase()+m.label.slice(1) : m.label;
const ends=(m:Measure)=>m.unit==="km" ? ["Closer","Further"] : m.unit==="years" ? ["Younger","Older"] : m.unit==="count" ? ["Fewer","More"] : m.unit==="%" ? ["Less","More"] : ["Lower","Higher"];
/** Three levels, cut where the lens's own groups are, so they mean the same in every council. */
export function levels(m:Measure):Level[] {
  const {edges}=m,low=edges[1],high=edges[edges.length-2],whole=m.unit==="count" || m.unit==="decile",last=edges.length,keys=(from:number,to:number)=>Array.from({length:to-from},(_,i)=>String(from+i));
  // A decile reads better as a number in a range than as "7 of 10" twice.
  const at=(value:number)=>m.unit==="decile" ? String(value) : say(m,value);
  return [{name:ends(m)[0],range:(m.unit==="count" ? "fewer than " : "under ")+at(low),keys:keys(0,2)},{name:"Middle",range:whole && low===high-1 ? at(low) : at(low).replace(/(%| km| m)$/,"")+" to "+at(whole ? high-1 : high),keys:keys(2,last-1)},{name:ends(m)[1],range:at(high)+" or more",keys:keys(last-1,last+1)}]
    .map(({name,range,keys})=>({name,range,filter:{id:m.id,keys}}));
}

const facts:Record<string,(r:string)=>string>={
  land_homes:r=>r+" of the land is zoned for homes",land_rural:r=>r+" of the land is zoned rural",land_nature:r=>r+" of the land is zoned for conservation",land_open:r=>r+" of the land is zoned for parks",land_public:r=>r+" of the land is zoned for services and public land",
  age:r=>"the median age is "+r,kids:r=>r+" of households are couples with children",alone:r=>r+" of households are one person",overseas:r=>r+" of people were born overseas",english:r=>r+" of people speak only English at home",
  rented:r=>r+" of homes are rented",mortgage:r=>r+" of homes are being paid off",owned:r=>r+" of homes are owned outright",flats:r=>r+" of homes are flats",rent:r=>"the median rent is "+r+" a week",density:r=>"there are "+r+" homes per km²",
  income:r=>"the typical household income is "+r+" a week",jobless:r=>"unemployment is "+r,labour:r=>r+" of people 15 and over are in the labour force",degree:r=>r+" of people have a bachelor’s degree or higher",decile:r=>"the ABS advantage decile is "+r,
  land_work:r=>r+" of the land is zoned for centres or industry",land_centre:r=>r+" of the land is zoned for centres and mixed use",land_industry:r=>r+" of the land is zoned for industry",supermarkets:r=>"there are "+r+" supermarkets",pubs:r=>"there are "+r+" pubs and bars",
  bushfire:r=>r+" of the land is bushfire-prone",flood:r=>r+" of the land is in a flood planning area",heritage:r=>r+" of the land is in a heritage area",low:r=>r+" of the land is under 5 metres",elevation:r=>"the height above sea level is "+r,
  shop_km:r=>"the nearest supermarket is "+r+" away",train_km:r=>"the nearest train station is "+r+" away",school_km:r=>"the nearest secondary school is "+r+" away",hospital_km:r=>"the nearest hospital is "+r+" away",
  gps:r=>"there are "+r+" GP clinics",parks:r=>"there are "+r+" parks",price:r=>"the median house price is "+r,growth:r=>"the year’s change in the median house price is "+r,
};
/** What is true of every suburb at one level, to finish a sentence that starts "In these suburbs". */
export const fact=(m:Measure,level:number)=>facts[m.id](levels(m)[level].range);

export type Square={places:Place[];sum:Sum};
/** Three rows by three columns, and how many suburbs are missing a reading for one side or the other. */
export function overlap(places:Place[],down:Measure,across:Measure) {
  const squares=levels(down).map(row=>levels(across).map((column):Square=>{const found=keep(places,[row.filter,column.filter]);return {places:found,sum:total(found)};}));
  return {squares,left:places.length-squares.flat().reduce((sum,s)=>sum+s.places.length,0)};
}

export type Ask={ask:string;down:string;across:string;at:[number,number]};
const all:[string,string,number,string,number][]=[
  ["Which suburbs with an older population are far from a hospital?","age",2,"hospital_km",2],
  ["Which suburbs have many rented homes and mostly bushfire-prone land?","rented",2,"bushfire",2],
  ["Which suburbs with many families are far from a secondary school?","kids",2,"school_km",2],
  ["Which suburbs with land zoned rural are far from a supermarket?","land_rural",2,"shop_km",2],
  ["Which suburbs with land zoned for homes are close to a train?","land_homes",2,"train_km",0],
  ["Which suburbs with lower household incomes are far from a supermarket?","income",0,"shop_km",2],
  ["Which suburbs with land zoned for business are also in a flood planning area?","land_work",2,"flood",2],
  ["Which suburbs with many homes owned outright are mostly bushfire-prone?","owned",2,"bushfire",2],
  ["Which suburbs with many homes being paid off have lower household incomes?","mortgage",2,"income",0],
  ["Which suburbs with lower house prices are close to a train?","price",0,"train_km",0],
  ["Which suburbs with land zoned for business are close to a train?","land_work",2,"train_km",0],
  ["Which suburbs with higher unemployment are far from a train?","jobless",2,"train_km",2],
  ["Which suburbs have few supermarkets and many families?","supermarkets",0,"kids",2],
  ["Which suburbs with an older population have few GP clinics?","age",2,"gps",0],
  ["Which suburbs have many flats and few parks?","flats",2,"parks",0],
  ["Which suburbs have higher house prices and mostly bushfire-prone land?","price",2,"bushfire",2],
  ["Which suburbs with many people living alone are far from a train?","alone",2,"train_km",2],
];
/** Questions worth asking of this council: only those with readings on both sides and a suburb in the answer, this lens's own first. */
export function asks(places:Place[],lens:Lens):Ask[] {
  return all.flatMap(([ask,a,i,b,j])=>{
    const down=measures.get(a)!,across=measures.get(b)!,own=lensOf(a)===lens || lensOf(b)===lens;
    return measured(places,down) && measured(places,across) && keep(places,[levels(down)[i].filter,levels(across)[j].filter]).length ? [{own,ask:{ask,down:a,across:b,at:[i,j]} as Ask}] : [];
  }).sort((a,b)=>Number(b.own)-Number(a.own)).slice(0,4).map(row=>row.ask);
}
/** The square with the most people in it, for a pair nobody has asked about yet. */
export const fullest=(squares:Square[][]):[number,number]=>squares.flatMap((row,i)=>row.map((s,j)=>({at:[i,j] as [number,number],s}))).sort((a,b)=>b.s.sum.people-a.s.sum.people || b.s.places.length-a.s.places.length)[0].at;
export const share=(part:number,whole:number)=>whole>0 ? part/whole<.01 ? "under 1%" : number(part/whole*100)+"%" : "";
