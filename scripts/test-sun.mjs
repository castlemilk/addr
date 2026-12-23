// Checks that the sun rises, sets and peaks where its own height says, and that each state keeps its own clock.
import assert from "node:assert/strict";
import { build } from "esbuild";

const {outputFiles}=await build({entryPoints:["src/lib/sun.ts"],bundle:true,write:false,platform:"node",format:"esm"});
const {clock,clockAhead,daylight,middles,sunOn}=await import("data:text/javascript;base64,"+Buffer.from(outputFiles[0].text).toString("base64"));
const places={Melbourne:[{lat:-37.81,lon:144.96},"VIC"],Perth:[{lat:-31.95,lon:115.86},"WA"],Darwin:[{lat:-12.46,lon:130.84},"NT"]};
for (const [name,[place,state]] of Object.entries(places)) for (const month of [0,3,6,9]) {
  const ahead=clockAhead(state,month),day=daylight(place,ahead,month),at=h=>sunOn(place,ahead,middles[month],h);
  assert(Math.abs(at(day.from).altitude+.833)<.2 && Math.abs(at(day.to).altitude+.833)<.2,name+" rises and sets at the horizon");
  assert(Math.abs(at(day.noon).altitude-day.high)<.3,name+" is highest at its noon");
}
const summer=daylight(places.Melbourne[0],clockAhead("VIC",0),0),winter=daylight(places.Melbourne[0],clockAhead("vic",5),5);
assert(summer.hours>14.4 && summer.hours<14.7 && winter.hours>9.4 && winter.hours<9.8);
assert(summer.from>6.1 && summer.from<6.35,"Summer sunrise is on daylight saving time");
assert.equal(clockAhead("QLD",0),10);
assert.equal(clockAhead("SA",0),10.5);
assert.equal(clockAhead("OT",0),undefined);
assert.deepEqual([clock(0),clock(12),clock(17.5),clock(23.999)],["12 am","12 pm","5:30 pm","12 am"]);
console.log("The sun: rises, sets and peaks where it should, on each state's own clock");
