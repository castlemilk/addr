import { localMercator } from "../local-mercator";
import { pointInRoof } from "../roof-annotations";
import type { Item, PropertyData, Shape } from "../explorer/types";
import { historyNote, kinds, type Capture, type Crop, type History, type Kind, type Panel, type SiteFrame, type Spot } from "./types";

export type View={info:Capture;rgb:Uint8Array;valid:Uint8Array};
export type Subject=Pick<PropertyData,"address"|"items">;
type Extent=Crop & {right:number;bottom:number};
const minM2=4, colourThreshold=35;
const square=(n:number)=>n*n;
const two=(value:number)=>Number(value.toFixed(2));

// Keep areas on the source grid. The Mercator scale between this photo and
// the selected address is only needed to position the same pixel on the lot.
function project({west,north,step,scale}:SiteFrame,rings:Shape):Shape {
  const unit=step*scale;
  return rings.map(ring=>ring.map(([x,y])=>[(x-west)/unit,(north-y)/unit]));
}

function extent([outer]:Shape):Extent {
  const x=outer.map(p=>p[0]),y=outer.map(p=>p[1]);
  const left=Math.floor(Math.min(...x)),right=Math.ceil(Math.max(...x));
  const top=Math.floor(Math.min(...y)),bottom=Math.ceil(Math.max(...y));
  return {left,top,width:right-left,height:bottom-top,right,bottom};
}

export function lotFrame(frame:SiteFrame,outline:Shape) {
  const lot=project(frame,outline);
  const bounds=extent(lot);
  if (bounds.right<=0 || bounds.bottom<=0 || bounds.left>=frame.width || bounds.top>=frame.height ||
      !(bounds.width*bounds.height<=4_000_000)) return;
  return {lot,bounds};
}

function contextKind(item:Item):Kind|undefined {
  if (item.shape) return;
  if (item.group==="roofs") return "roof";
  if (item.kind==="tree") return "canopy";
  if (["path","driveway","crossing","footpath","paving"].includes(item.kind)) return "paving";
}

// Fill intervals on a row of pixel centres. Testing every pixel against
// every vertex is expensive on school grounds and long curved boundaries.
// At a centre exactly on an edge (including a hole), use the same picking
// rule as a single point test. The small tolerance only absorbs round trips.
function raster([outer,...holes]:Shape,region:Extent,action:(i:number)=>void) {
  const box=extent([outer]);
  const left=Math.max(region.left,box.left),right=Math.min(region.right,box.right);
  const top=Math.max(region.top,box.top),bottom=Math.min(region.bottom,box.bottom);
  if (left>=right || top>=bottom) return false;
  const line=new Uint8Array(right-left);
  const rings=[outer,...holes];
  const edges=new Set<number>();
  const tolerance=1e-7;
  let touches=false;
  for (let y=top;y<bottom;y++) {
    const cy=y+.5;
    edges.clear();
    line.fill(0);
    for (const ring of rings) {
      const cuts:number[]=[];
      for (let i=0,j=ring.length-1;i<ring.length;j=i++) {
        const [x0,y0]=ring[j],[x1,y1]=ring[i];
        const dx=x1-x0,dy=y1-y0;
        const reach=tolerance+Math.abs(dy)*1e-6;
        if (cy<Math.min(y0,y1)-reach || cy>Math.max(y0,y1)+reach) continue;
        const x=dy ? x0+(cy-y0)*dx/dy : x0;
        if ((y0>cy)!==(y1>cy)) cuts.push(x);
        const radius=dy ? tolerance*Math.hypot(dx,dy)/Math.abs(dy) : Infinity;
        const near=Math.max(left,Math.ceil(Math.max(Math.min(x0,x1)-reach,x-radius)-.5));
        const far=Math.min(right-1,Math.floor(Math.min(Math.max(x0,x1)+reach,x+radius)-.5));
        for (let k=near;k<=far;k++) edges.add(k);
      }
      cuts.sort((a,b)=>a-b);
      for (let i=0;i+1<cuts.length;i+=2) {
        const from=Math.max(0,Math.ceil(cuts[i]-.5)-left);
        const to=Math.min(line.length,Math.ceil(cuts[i+1]-.5)-left);
        if (from<to) line.fill(ring===outer ? 1 : 0,from,to);
      }
    }
    for (const x of edges) line[x-left]=Number(pointInRoof([x+.5,cy],outer,holes,tolerance));
    const offset=(y-region.top)*region.width+left-region.left;
    for (let i=0;i<line.length;i++) if (line[i]) {
      action(offset+i);
      touches=true;
    }
  }
  return touches;
}

function paths(box:Crop,test:(i:number)=>boolean) {
  let d="";
  for (let i=0;i<box.width*box.height;) {
    if (!test(i)) { i++;continue; }
    const start=i++;
    while (i%box.width && test(i)) i++;
    d+="M"+(box.left+start%box.width)+" "+(box.top+Math.floor(start/box.width))+"h"+(i-start)+"v1h-"+(i-start)+"Z";
  }
  return d;
}

function lit(rgb:Uint8Array,i:number) {
  const level=(rgb[3*i]*299+rgb[3*i+1]*587+rgb[3*i+2]*114)/1000;
  return level>=50 && level<=240;
}

/** Estimate a colour offset over the shared neighbourhood, leaving a
 * single changed garden or roof free to differ from the wider scene. */
export function lighting(a:View,b:View) {
  const hist=Array.from({length:3},()=>new Uint32Array(511));
  const quality=new Uint8Array(a.valid.length);
  let count=0;
  for (let i=0;i<a.valid.length;i++) {
    if (!a.valid[i] || !b.valid[i]) continue;
    quality[i]=1;
    if (!lit(a.rgb,i) || !lit(b.rgb,i)) continue;
    quality[i]=2;
    count++;
    for (let k=0;k<3;k++) hist[k][255+a.rgb[i*3+k]-b.rgb[i*3+k]]++;
  }
  const shifts=hist.map(row=>{
    let n=0;
    for (let i=0;i<row.length;i++) if ((n+=row[i])>count/2) return i-255;
    return 0;
  });
  return {quality,shifts};
}

export function compare(frame:SiteFrame,a:View,b:View) {
  const {width,height}=frame;
  const {quality,shifts}=lighting(a,b);
  const radius=Math.max(1,Math.ceil(a.info.residualPx+b.info.residualPx));
  const far=(i:number,j:number)=>{
    const p=i*3,q=j*3;
    return square(a.rgb[p]-b.rgb[q]-shifts[0])+square(a.rgb[p+1]-b.rgb[q+1]-shifts[1])+
      square(a.rgb[p+2]-b.rgb[q+2]-shifts[2])>=3*colourThreshold**2;
  };
  // Match in both directions before flagging. A shifted roof edge may
  // disagree at one coordinate but agree a pixel or two away.
  return {radius,quality,different:(i:number)=>{
    if (!far(i,i)) return false;
    const col=i%width,row=Math.floor(i/width);
    for (let y=Math.max(0,row-radius);y<=Math.min(height-1,row+radius);y++) {
      for (let x=Math.max(0,col-radius);x<=Math.min(width-1,col+radius);x++) {
        const j=y*width+x;
        if (quality[j]===2 && (!far(i,j) || !far(j,i))) return false;
      }
    }
    return true;
  }};
}

function segments(pixels:Uint8Array,context:Uint8Array|undefined,width:number,minCount:number) {
  const groups:{id:number;count:number}[]=[];
  const queue=new Int32Array(pixels.length);
  let end=0;
  function add(j:number,kind:number) {
    if (pixels[j]===1 && (!context || context[j]===kind)) {
      pixels[j]=2;
      queue[end++]=j;
    }
  }
  for (let i=0;i<pixels.length;i++) {
    if (pixels[i]!==1) continue;
    end=0;
    const kind=context?.[i]??0;
    add(i,kind);
    let sx=0,sy=0;
    for (let j=0;j<end;j++) {
      const k=queue[j],x=k%width;
      sx+=x;
      sy+=Math.floor(k/width);
      if (x) add(k-1,kind);
      if (x+1<width) add(k+1,kind);
      add(k-width,kind);
      add(k+width,kind);
    }
    if (end<minCount) {
      for (let j=0;j<end;j++) pixels[queue[j]]=0;
      continue;
    }
    let closest=Infinity,id=i;
    for (let j=0;j<end;j++) {
      const k=queue[j];
      const d=square(k%width-sx/end)+square(Math.floor(k/width)-sy/end);
      if (d<closest) { closest=d;id=k; }
    }
    groups.push({id,count:end});
  }
  return groups.sort((a,b)=>b.count-a.count || a.id-b.id);
}

function season(acquired:string) {
  return ["summer","autumn","winter","spring"][Math.floor(Number(acquired.slice(5,7))%12/3)];
}

// Both district searches and property inspections sample the original
// outline, including holes and the part beyond a capture. No rounded area
// or address pin can change the result of a percentage threshold.
export function photoCoverage(frame:SiteFrame,{lot,bounds}:NonNullable<ReturnType<typeof lotFrame>>,
  quality:Uint8Array,visit?:(i:number,j:number,level:number)=>void) {
  let total=0,shared=0,lit=0;
  raster(lot,bounds,i=>{
    total++;
    const x=bounds.left+i%bounds.width,y=bounds.top+Math.floor(i/bounds.width);
    const j=x>=0 && x<frame.width && y>=0 && y<frame.height ? y*frame.width+x : -1;
    const level=j<0 ? 0 : quality[j];
    if (level) shared++;
    if (level===2) lit++;
    visit?.(i,j,level);
  });
  if (!shared) return;
  const cell=frame.step**2;
  return {coveragePercent:100*shared/total,sampledM2:two(total*cell),sharedM2:two(shared*cell),litM2:two(lit*cell)};
}

// Dividing a connected patch by outline category can only make its
// components smaller. Screen whole lots first, then load the current
// property outlines for every possible match before returning any flags.
export function screenLot(frame:SiteFrame,region:NonNullable<ReturnType<typeof lotFrame>>,
  {quality,different}:ReturnType<typeof compare>) {
  const {width,height}=region.bounds;
  const pixels=new Uint8Array(width*height);
  let count=0;
  const coverage=photoCoverage(frame,region,quality,(i,j,level)=>{
    if (level===2 && different(j)) { pixels[i]=1; count++; }
  });
  const minCount=Math.ceil(minM2/frame.step**2);
  const candidate=count>=minCount && segments(pixels,undefined,width,minCount).length>0;
  return {coverage,candidate};
}

export function measure(subject:Subject,frame:SiteFrame,outline:Shape,dates:[View,View],prepared?:ReturnType<typeof compare>) {
  const region=lotFrame(frame,outline);
  if (!region) return;
  const {lot,bounds}=region;
  const size=bounds.width*bounds.height;
  const category=new Uint8Array(size);
  const context:Panel["context"]={roof:[],canopy:[],paving:[],other:[]};
  const access=new Uint8Array(size),differences=new Uint8Array(size);
  const {west,north,step}=frame;
  const {radius,quality,different}=prepared??compare(frame,dates[0],dates[1]);
  const coverage=photoCoverage(frame,region,quality,(i,j,level)=>{
    category[i]=4;
    access[i]=level;
    if (level===2 && different(j)) differences[i]=1;
  });
  if (!coverage) return;
  // Allocate overlap once. The order is roof, canopy, paving, other.
  for (const item of subject.items) {
    const kind=contextKind(item);
    if (!kind || !item.rings[0]?.length) continue;
    const rings=project(frame,item.rings);
    const code=kinds.indexOf(kind)+1;
    if (raster(rings,bounds,i=>{category[i]=Math.min(category[i],code);})) context[kind].push(rings);
  }
  const xy=(i:number):[number,number]=>[bounds.left+i%bounds.width+.5,bounds.top+Math.floor(i/bounds.width)+.5];
  const cell=step**2;
  const patches=segments(differences,category,bounds.width,Math.ceil(minM2/cell));
  const centres=patches.map(p=>xy(p.id));
  const world=localMercator(subject.address);
  const spots:Spot[]=patches.map(({id,count},i)=>{
    const [x,y]=centres[i];
    const unit=step*frame.scale;
    const [lon,lat]=world.unproject(west+x*unit,north-y*unit);
    return {kind:kinds[category[id]-1],areaM2:two(count*cell),lon,lat};
  });
  let left=bounds.width,top=bounds.height,right=0,bottom=0;
  const counts=["lot",...kinds].map(kind=>({kind,total:0,shared:0,lit:0,flagged:0}));
  for (let i=0;i<size;i++) if (category[i]) {
    if (access[i]) {
      const col=i%bounds.width,row=Math.floor(i/bounds.width);
      left=Math.min(left,col);
      top=Math.min(top,row);
      right=Math.max(right,col+1);
      bottom=Math.max(bottom,row+1);
    }
    for (const sum of [counts[0],counts[category[i]]]) {
      sum.total++;
      if (access[i]>0) sum.shared++;
      if (access[i]>1) sum.lit++;
      if (differences[i]) sum.flagged++;
    }
  }
  const {shared,total,lit}=counts[0];
  const captures=dates.map(d=>d.info);
  const {coveragePercent}=coverage;
  const warnings:string[]=[];
  if (shared!==total) warnings.push("Partial coverage. The result applies only to the part visible on both dates.");
  if (shared>lit) warnings.push("Possible shadows and glare are excluded from the comparison.");
  if (season(captures[0].acquired)!==season(captures[1].acquired)) warnings.push("Different seasons. Vegetation colour and canopy density can vary.");
  warnings.push("Parallax can shift tall trees and roof edges between views. Current outlines only provide context.");
  const history:History={captures,spots,stepM:step,coveragePercent,warnings,note:historyNote,
    areas:counts.map(({kind,total,shared,lit,flagged})=>({kind,sampledM2:two(total*cell),sharedM2:two(shared*cell),
      litM2:two(lit*cell),...(lit>0 && {flaggedM2:two(flagged*cell)})})),
    method:"Count pixel centres within the lot on both registration masks. Exclude brightness outside 50–240 of 255. "+
      "After correcting the median colour offset across the scene, flag connected areas within each outline category of at least "+minM2+" m² with an RGB difference of at least "+
      colourThreshold+" (root mean square) in both directions within "+radius+" pixels. Overlap goes to roof, then canopy, then paving."};
  const overlap={left:bounds.left+left,top:bounds.top+top,width:right-left,height:bottom-top};
  const panel:Panel={frame,bounds,overlap,lot,centres,context,
    mask:paths(bounds,i=>access[i]>0),excluded:paths(bounds,i=>access[i]===1),
    differences:kinds.map((_,kind)=>paths(bounds,i=>category[i]===kind+1 && differences[i]>0))};
  return {history,panel};
}
