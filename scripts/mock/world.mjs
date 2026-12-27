// The made-up place that every kind of mock data describes, so a home on the map is the same home in its report, in the
// community and in Fieldwork. Streets, homes and people are invented. The suburb is called Mooroolbark because addr's
// pages for a whole district are written for it, and the lots are drawn on a plain grid that matches no real street.
import { createHash } from "node:crypto";

/** The same numbers on every run and every computer. */
export function dice(seed) {
  let state=createHash("sha256").update("addr mock "+seed).digest().readUInt32LE(0);
  const next=()=>{state=(state+0x6d2b79f5)|0;let t=Math.imul(state^state>>>15,1|state);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};
  return {next,between:(low,high)=>low+(high-low)*next(),whole:(low,high)=>Math.floor(low+(high-low+1)*next()),pick:list=>list[Math.floor(next()*list.length)],chance:p=>next()<p};
}
export const uuid=name=>{const h=createHash("sha256").update("addr mock "+name).digest("hex");return [h.slice(0,8),h.slice(8,12),"4"+h.slice(13,16),"a"+h.slice(17,20),h.slice(20,32)].join("-");};
export const sha=text=>createHash("sha256").update(text).digest("hex");

export const place={sal:"21755",name:"Mooroolbark",state:"VIC",postcode:"3138",slug:"mooroolbark"};
export const centre=[145.3125,-37.7904];
const east=111320*Math.cos(centre[1]*Math.PI/180),north=110990;
/** Metres east and north of the centre, as longitude and latitude. */
export const at=(x,y)=>[+(centre[0]+x/east).toFixed(8),+(centre[1]+y/north).toFixed(8)];
export const metres=([lon,lat])=>[(lon-centre[0])*east,(lat-centre[1])*north];
/** A closed ring, anticlockwise from its south-west corner. */
export const box=(x,y,w,h)=>[at(x,y),at(x+w,y),at(x+w,y+h),at(x,y+h),at(x,y)];

export const streets=["MOCKINGBIRD PARADE","SAMPLE STREET","PLACEHOLDER AVENUE","LOREM LANE","EXAMPLE ROAD","MADE UP COURT",
  "PRETEND PLACE","THE VERY LONG AND COMPLETELY INVENTED STREET NAME ESPLANADE"];
export const people=["Pat Example","Robin Sample","Alex Placeholder","Sam Madeup","Kit Pretend","Jo Lorem","Bartholomew Featherstonehaugh-Placeholder the Third","Io"];
export const roofs=["gable","hip","hip-and-valley","dutch-gable","flat","skillion"];

/**
 * Homes on both sides of each street: a lot, a house, sometimes a shed, trees and solar panels, in metres from the
 * centre and as longitude and latitude. `kind` marks the ones that stand for an awkward case:
 *   units      one lot with twelve addresses on the same pin
 *   empty      a vacant lot, with no building
 *   no-lot     an address with no lot matched to it
 *   unsure     a building whose roof can't be read
 *   long       an address too long for one line
 */
export const homes=[];
{
  const roll=dice("homes");
  let id=900001;
  for (const [row,street] of streets.entries()) for (const side of [0,1]) for (let n=0;n<12;n++) {
    const width=18,depth=36,x=-108+n*width,y=(row-4)*92+(side ? 46 : -0),number=n*2+1+side;
    const key=row+"-"+side+"-"+n,first=row===0 && side===0 && n===5;
    const kind=key==="1-0-3" ? "units" : key==="1-1-4" ? "empty" : key==="2-0-1" ? "no-lot" : key==="2-1-6" ? "unsure" : row===7 ? "long" : "house";
    const house={x:x+3,y:y+(side ? 7 : 11),w:roll.between(10.5,12),h:roll.between(14,18)},roof=roll.pick(roofs);
    const shed=roll.chance(.45) ? {x:x+width-5,y:side ? y+depth-6 : y+2,w:3.4,h:3} : null;
    const trees=Array.from({length:roll.whole(0,5)},()=>({x:x+roll.between(2,width-2),y:side ? y+depth-roll.between(1.5,9) : y+roll.between(1.5,9),radius:+roll.between(1.2,4.2).toFixed(1),height:+roll.between(3,14).toFixed(1)}));
    const solar=roll.chance(.3) ? roll.whole(6,24) : 0,pool=roll.chance(.12);
    const units=kind==="units" ? 12 : 1;
    for (let unit=1;unit<=units;unit++) {
      const mine=units>1 ? String(unit) : null;
      homes.push({
        // The landing page's example home keeps the number addr's links use for it.
        id:first ? 29790 : id++,uuid:first ? "32db808e-1bd3-454c-a020-8512ee05b6e5" : uuid("home "+key+" "+unit),kind,unit:mine,number:String(first ? 27 : number),street,
        address:(mine ? "UNIT "+mine+", " : "")+(first ? 27 : number)+" "+street+", "+place.name+" "+place.state+" "+place.postcode,
        point:at(x+width/2,y+depth/2),lotKey:kind==="no-lot" ? null : "MOCK-"+key,lot:kind==="no-lot" ? null : box(x,y,width,depth),lotArea:width*depth,
        house:kind==="empty" ? null : {...house,ring:box(house.x,house.y,house.w,house.h),area:+(house.w*house.h).toFixed(1),roof:kind==="unsure" ? "unknown" : roof,height:+roll.between(3.6,7.8).toFixed(1),pitch:roof==="flat" ? 2 : roll.whole(15,28)},
        shed:shed && {...shed,ring:box(shed.x,shed.y,shed.w,shed.h)},trees,solar,pool,front:{side:side ? "north" : "south",from:at(x,side ? y+depth : y),to:at(x+width,side ? y+depth : y),length:width},
      });
    }
  }
}
/** West, south, east, north around every home. */
export const bounds=(()=>{const [w,s]=at(-140,-420),[e,n]=at(140,370);return [w,s,e,n];})();

/** Days before now, so news is never stale. The time of day is fixed. */
export const daysAgo=days=>new Date(Math.floor(Date.now()/864e5)*864e5-days*864e5).toISOString();
