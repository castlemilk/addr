// What the property registers know that the rest of the mock place doesn't need: a government address and a title for
// every home, a block of shops and townhouses for the shared roofs, an address whose pin is in the wrong place, and a lot too large to draw whole.
// scripts/mock/data/property.py turns it into the files addr's own importers read.
import { mkdirSync,writeFileSync } from "node:fs";
import { at,box,homes,place,streets,uuid } from "../world.mjs";

export const close="SPECIMEN CLOSE";
const suburb=place.name.toUpperCase();
// Find sites opens these two government records by number until a home is chosen, so they are the first street's homes here.
const opened={5:50998375,17:50999467};
export const pfi=index=>opened[index] ?? 71000001+index;
const lots=[...new Set(homes.map(h=>h.lotKey ?? "none "+h.id))];
export const titleOf=h=>h.lotKey ? 61000001+lots.indexOf(h.lotKey) : 61999999;

// Metres from the centre: [address, unit, number, x, y, width, depth].
const more=[
  ...[1,3,5,7,9].map((n,i)=>({kind:"shop",number:String(n),lot:[150+i*7,0,7,28]})),
  {kind:"parent",number:"11",lot:[190,0,36,30]},
  ...[1,2,3].map(n=>({kind:"townhouse",unit:"UNIT "+n,number:"11",lot:[190+(n-1)*12,0,12,30]})),
  {kind:"reserve",number:"",lot:[150,40,55,48]},
  {kind:"proposed",number:"13",lot:[190,0,36,30]},
  {kind:"moved",number:"15",lot:[230,0,18,34],house:[233,11,11,15]},
  {kind:"acreage",number:"17",lot:[-450,-60,290,180],house:[-300,20,22,14]},
  // Two homes under one roof, mostly over the first. Then three shops whose shared roof the scan was less sure of.
  {kind:"half",number:"19",lot:[262,0,14,30]},{kind:"half",number:"21",lot:[276,0,9,30]},
  ...[23,25,27].map((n,i)=>({kind:"doubt",number:String(n),lot:[212+i*7,45,7,25]})),
];
export const extras=more.map((e,i)=>{
  const [x,y,w,h]=e.lot;
  const name=(e.unit ? e.unit+" " : "")+(e.number ? e.number+" " : e.kind==="reserve" ? "SPECIMEN RESERVE, " : "")+close;
  return {...e,id:950001+i,pfi:72000001+i,title:62000001+(e.kind==="proposed" ? 5 : i),uuid:uuid("extra "+i),street:close,name,
    address:(e.unit ? "Unit " : "")+name+", "+place.name+" "+place.state+" "+place.postcode,point:at(x+w/2,y+h/2),
    // The local register has this one's pin on the road. The government's is on the lot.
    pin:e.kind==="moved" ? at(x+w/2,-9) : at(x+w/2,y+h/2),
    ring:e.kind==="proposed" ? null : box(x,y,w,h)};
});

/** Everything the Python side needs, as one file outside every reader's reach. */
export function plan(data) {
  const file=data("mock","property.json");
  mkdirSync(data("mock"),{recursive:true});
  writeFileSync(file,JSON.stringify({
    now:new Date(Math.floor(Date.now()/864e5)*864e5).toISOString(),suburb,streets:[...streets,close],
    homes:homes.map((h,i)=>({...h,index:i,pfi:pfi(i),title:titleOf(h),unit:h.unit && "UNIT "+h.unit,
      official:(h.unit ? "UNIT "+h.unit+" " : "")+h.number+" "+h.street+" "+suburb+" "+place.postcode})),
    extras:extras.map(e=>({...e,official:e.name.replace(", "," ")+" "+suburb+" "+place.postcode})),
  }));
  return file;
}
