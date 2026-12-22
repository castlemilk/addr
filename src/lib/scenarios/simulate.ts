import type { Centre } from "../elevation";
import type { Settings, StudyResult } from "./types";
import { reach, type Field } from "./grid";

const rad=Math.PI/180;
const round=(v:number)=>Number(v.toFixed(2));
const percent=(a:number,b:number)=>round(a*100/b);
// Zero has a categorical meaning on the map (dry or shaded). Keep even the
// shallowest positive cells distinct so counting them reproduces the area.
const positiveCell=(v:number)=>v<.01 ? Number(v.toPrecision(2)) : round(v);

/** NOAA fractional-year approximation. Representative 15 January or 15 July,
 * Melbourne civil time. Clock offset is explicit to avoid host timezone drift. */
export function sunPosition({lon,lat}:Centre,season:"summer"|"winter",hour:number) {
  const summer=season==="summer";
  const t=2*Math.PI/365*((summer ? 15 : 196)-1+(hour-12)/24);
  const minutes=229.18*(.000075+.001868*Math.cos(t)-.032077*Math.sin(t)
    -.014615*Math.cos(2*t)-.040849*Math.sin(2*t));
  const decl=.006918-.399912*Math.cos(t)+.070257*Math.sin(t)-.006758*Math.cos(2*t)
    +.000907*Math.sin(2*t)-.002697*Math.cos(3*t)+.00148*Math.sin(3*t);
  const h=((hour-(summer ? 11 : 10))*15+minutes/4+lon-180)*rad;
  const east=-Math.cos(decl)*Math.sin(h);
  const north=Math.sin(decl)*Math.cos(lat*rad)-Math.cos(decl)*Math.sin(lat*rad)*Math.cos(h);
  const up=Math.sin(decl)*Math.sin(lat*rad)+Math.cos(decl)*Math.cos(lat*rad)*Math.cos(h);
  return {azimuth:(Math.atan2(east,north)/rad+360)%360, altitude:Math.asin(up)/rad};
}

/** Seed only from the edge of the surrounding terrain, never the parcel boundary.
 * Four neighbours prevent leaks through diagonal contacts and into closed basins. */
export function connected(field:Field,level:number) {
  const {ground,stride}=field;
  const wet=new Uint8Array(ground.length), queue=new Int32Array(ground.length);
  let end=0;
  function enter(i:number) {
    if (!wet[i] && ground[i]<level) { wet[i]=1; queue[end++]=i; }
  }
  for (let i=0;i<ground.length;i+=stride) { enter(i); enter(i+stride-1); }
  for (let i=0;i<stride;i++) { enter(i); enter(ground.length-i-1); }
  for (let k=0;k<end;k++) {
    const i=queue[k];
    if (i>=stride) enter(i-stride);
    if (i+stride<ground.length) enter(i+stride);
    if (i%stride) enter(i-1);
    if (i%stride<stride-1) enter(i+1);
  }
  return wet;
}

// Traverse every crossed cell once, testing the whole vertical interval of the
// ray in that cell. Sampling just the centre misses high sun and thin crowns.
function beam(field:Field,azimuth:number,altitude:number) {
  const slope=Math.tan(altitude*rad);
  const x=Math.sin(azimuth*rad), y=-Math.cos(azimuth*rad);
  const dx=field.frame.step/Math.abs(x), dy=field.frame.step/Math.abs(y);
  let tx=dx*.5, ty=dy*.5, distance=0, offset=0;
  const steps:{offset:number;lo:number;hi:number}[]=[];
  while (distance<reach) {
    const next=Math.min(tx,ty,reach);
    steps.push({offset,lo:distance*slope,hi:next*slope});
    if (tx<=next+1e-10) { tx+=dx; offset+=Math.sign(x); }
    if (ty<=next+1e-10) { ty+=dy; offset+=Math.sign(y)*field.stride; }
    distance=next;
  }
  // In units of the three crown radii a proposed ellipsoid is a unit
  // sphere. Precompute the unit ray once per direction and tree.
  const crowns=field.proposed?.map(({col,row,mid,radius,halfHeight})=>{
    const u=x/radius,v=y/radius,w=slope/halfHeight;
    const length=Math.hypot(u,v,w);
    return {col,row,mid,scale:field.frame.step/radius,halfHeight,
      dx:u/length,dy:v/length,dz:w/length,end:reach*length};
  });
  return {steps,crowns};
}

/** 0 blocked without trees, 1 blocked by crown only, 2 clear either way. */
function visibility(field:Field,i:number,eye:number,ray:ReturnType<typeof beam>) {
  let result=2;
  for (const {offset,lo,hi} of ray.steps) {
    const j=i+offset;
    if (field.roofs[j]>=eye+lo || field.ground[j]>=eye+lo) return 0;
    const intervals=result===2 && field.foliage.get(j);
    if (intervals) for (let k=0;k<intervals.length;k+=2) {
      if (eye+lo<=intervals[k+1] && eye+hi>=intervals[k]) { result=1; break; }
    }
  }
  if (result===2 && ray.crowns) {
    const col=i%field.stride,row=Math.floor(i/field.stride);
    for (const c of ray.crowns) {
      const x=(col-c.col)*c.scale,y=(row-c.row)*c.scale,z=(eye-c.mid)/c.halfHeight;
      const d=Math.max(0,Math.min(c.end,-(x*c.dx+y*c.dy+z*c.dz)));
      if ((x+c.dx*d)**2+(y+c.dy*d)**2+(z+c.dz*d)**2<=1+1e-12) return 1;
    }
  }
  return result;
}

/** One sky test shared by Sun and shade and the site design comparison.
 * A crown counts only when the slope, ground and roofs leave the ray clear. */
export function sunlight(field:Field,sun:{azimuth:number;altitude:number}) {
  const {frame,ground,stride} = field;
  const ray=beam(field,sun.azimuth,sun.altitude);
  const up=Math.sin(sun.altitude*rad), east=Math.cos(sun.altitude*rad)*Math.sin(sun.azimuth*rad);
  const north=Math.cos(sun.altitude*rad)*Math.cos(sun.azimuth*rad);
  return (i:number)=>{
    const dx=(ground[i+1]-ground[i-1])/(2*frame.step);
    const dy=(ground[i-stride]-ground[i+stride])/(2*frame.step);
    const incidence=Math.max(0,(up-dx*east-dy*north)/Math.hypot(1,dx,dy));
    return {incidence,view:incidence ? visibility(field,i,ground[i]+.05,ray) : 0};
  };
}

export function simulate(field:Field,input:Settings,lowAhd:number):StudyResult|null {
  const {frame,indices,ground,roofs}=field;
  const area=frame.step**2;
  const assumptions=["Areas count cell centres on the lot. Terrain is interpolated from historical mapping."];
  if (input.scenario==="flood") {
    const level=lowAhd+input.rise;
    const wet=connected(field,level);
    let count=0,n=0,max=0;
    const values=indices.map(i=>{
      if (i<0) return null;
      n++;
      if (!wet[i]) return 0;
      count++;
      const depth=positiveCell(level-ground[i]);
      max=Math.max(max,depth);
      return depth;
    });
    assumptions.push("A horizontal water surface enters from the edge of the surrounding terrain. Disconnected depressions stay dry.",
      "Bare ground only, including under buildings. No rainfall, flow, pipes, walls or probability. Never use for flood safety.");
    return {scenario:"flood",grid:{...frame,unit:"m",values},sampleAreaM2:n*area,assumptions,
      levelAhd:Number(level.toFixed(8)),wetM2:count*area,wetPercent:percent(count,n),maxDepth:max};
  }
  const cells=indices.map(i=>i>=0 && !Number.isFinite(roofs[i]) ? i : -1);
  const n=cells.filter(i=>i>=0).length;
  if (!n) return null;
  assumptions.push("Open ground only. Checks the nearest "+reach+" m of terrain and modelled roofs. Tree comparisons use opaque crown volumes. Heights are estimates.");
  const sampleAreaM2=n*area;
  if (input.scenario==="heat") {
    const sun=sunPosition(frame.origin,input.season,input.hour);
    if (sun.altitude<=0) return null;
    const sample=sunlight(field,sun);
    let total=0,shaded=0,added=0;
    const values=cells.map(i=>{
      if (i<0) return null;
      const {incidence,view}=sample(i);
      if (view===1) added++;
      if (!view || (view===1 && input.trees)) { shaded++; return 0; }
      total+=incidence;
      return positiveCell(incidence*100);
    });
    assumptions.push("Direct sun as a share of a surface facing the sun, using slope and shadows. 15 January (AEDT) or 15 July (AEST). No clouds, reflection, materials or air temperature.");
    return {scenario:"heat",grid:{...frame,unit:"%",values},sampleAreaM2,assumptions,
      sun:{azimuth:round(sun.azimuth),altitude:round(sun.altitude)},meanDirectPercent:percent(total,n),
      shadeM2:shaded*area,shadePercent:percent(shaded,n),treeShadeM2:added*area};
  }
  const rays=[-30,-20,-10,0,10,20,30].flatMap(delta=>
    [0,5,10,15].map(e=>beam(field,input.bearing+delta,e)));
  let clear=0,more=0,fullyOpen=0;
  const values=cells.map(i=>{
    if (i<0) return null;
    let open=0;
    for (const ray of rays) {
      const view=visibility(field,i,ground[i]+1.5,ray);
      if (view===1) more++;
      if (view===2 || (!input.trees && view===1)) open++;
    }
    if (open===rays.length) fullyOpen++;
    clear+=open;
    return percent(open,rays.length);
  });
  assumptions.push("Share of 28 unobstructed upwind sightlines from 1.5 m above ground, within ±30° and 0–15° above horizontal. A geometric screen only. No wind speed, turbulence or structural loading.");
  return {scenario:"wind",grid:{...frame,unit:"%",values},sampleAreaM2,assumptions,
    openPercent:percent(clear,n*rays.length),clearM2:fullyOpen*area,
    treeScreenPoints:percent(more,n*rays.length),bearing:input.bearing};
}
