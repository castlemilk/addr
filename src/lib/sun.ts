// Where the sun is, from the date and the place alone. No cloud, hills or trees.
const rad=Math.PI/180;
export type Spot={lat:number;lon:number};

/** The sun's bearing and height in degrees. `offset` is the clock's hours ahead of UTC, and `day` counts from 1 January. */
export function sunOn({lon,lat}:Spot,offset:number,day:number,hour:number) {
  const t=2*Math.PI/365*(day-1+(hour-12)/24);
  const {minutes,decl}=drift(t);
  const h=((hour-offset)*15+minutes/4+lon-180)*rad;
  const east=-Math.cos(decl)*Math.sin(h);
  const north=Math.sin(decl)*Math.cos(lat*rad)-Math.cos(decl)*Math.sin(lat*rad)*Math.cos(h);
  const up=Math.sin(decl)*Math.sin(lat*rad)+Math.cos(decl)*Math.cos(lat*rad)*Math.cos(h);
  return {azimuth:(Math.atan2(east,north)/rad+360)%360,altitude:Math.asin(up)/rad};
}
/** How far the sun runs ahead of a steady clock, and how far south it stands. */
function drift(t:number) {
  return {minutes:229.18*(.000075+.001868*Math.cos(t)-.032077*Math.sin(t)-.014615*Math.cos(2*t)-.040849*Math.sin(2*t)),
    decl:.006918-.399912*Math.cos(t)+.070257*Math.sin(t)-.006758*Math.cos(2*t)+.000907*Math.sin(2*t)-.002697*Math.cos(3*t)+.00148*Math.sin(3*t)};
}

export const months=["January","February","March","April","May","June","July","August","September","October","November","December"];
/** The day of the year for the 15th of each month. */
export const middles=[15,46,74,105,135,166,196,227,258,288,319,349];

const clocks:Record<string,[standard:number,summer:boolean]>={VIC:[10,true],NSW:[10,true],ACT:[10,true],TAS:[10,true],QLD:[10,false],SA:[9.5,true],NT:[9.5,false],WA:[8,false]};
/** Hours ahead of UTC in a state on the 15th of a month. Undefined for places that keep their own time. */
export function clockAhead(state:string,month:number) {
  const clock=clocks[state.toUpperCase()];
  return clock && clock[0]+(clock[1] && (month<3 || month>8) ? 1 : 0);
}

/** Sunrise, sunset and the highest sun on the 15th of a month, as hours on the local clock. */
export function daylight({lat,lon}:Spot,offset:number,month:number) {
  const {minutes,decl}=drift(2*Math.PI/365*(middles[month]-1));
  // The rim clears a flat horizon a little before the centre does, and the air bends it into view.
  const edge=(Math.cos(90.833*rad)-Math.sin(lat*rad)*Math.sin(decl))/(Math.cos(lat*rad)*Math.cos(decl));
  const half=Math.acos(Math.max(-1,Math.min(1,edge)))/rad/15;
  const noon=12+offset-lon/15-minutes/60;
  return {from:noon-half,to:noon+half,hours:2*half,noon,high:90-Math.abs(lat-decl/rad)};
}

export type Light="night"|"dawn"|"day"|"golden";
export function lightAt(altitude:number,morning:boolean):Light {
  return altitude<-3 ? "night" : altitude<13 ? morning ? "dawn" : "golden" : "day";
}

export function clock(hour:number) {
  const minutes=Math.round(hour*60),h=Math.floor(minutes/60)%24,m=minutes%60;
  return (h%12 || 12)+(m ? ":"+String(m).padStart(2,"0") : "")+(h<12 ? " am" : " pm");
}
