import { centre } from "../design/runoff";
import type { Ground } from "../elevation";
import { descent, tie, traceUpstream } from "./upstream";
import { lerp } from "../segment";
import { reach } from "../scenarios/grid";
import { intervals, interior, point, round, type GroundFrame, type Span, type XY } from "./frame";
import type { DrainGrid, Entry, Incoming } from "./types";

// The source grid is about 1.9 m here. Use a consistent 2 m cell and an
// extra ring of neighbours. No water originates on that outer ring.
const step=2, area=step*step;
const collar=-3;

function sampleGrid({bounds,origin,sample}:GroundFrame,eastM:number,northM:number,marginM:number) {
  if(!sample)return;
  const snap=(d:number)=>Math.ceil(d/step)*step+marginM+step;
  const west=-snap(-bounds.west), north=snap(bounds.north);
  const cols=(snap(bounds.east)-west)/step, rows=(north+snap(-bounds.south))/step;
  // Same 192 m lot limit as Explorer's scenario grids.
  if(Math.max(bounds.east-bounds.west,bounds.north-bounds.south)>192)return;
  const frame={cols,west:west+eastM,north:north+northM,step};
  const grid:DrainGrid={origin,west:frame.west,north:frame.north,cols,rows,heightsAhd:[],downstream:[],entryIds:[]};
  for(let i=0;i<cols*rows;i++) {
    const z=sample(...centre(frame,i));
    if(z==null || !Number.isFinite(z))return;
    grid.heightsAhd.push(round(z));
  }
  return grid;
}

// Strict downhill D8. On equal steepest descents do not resolve the tie by
// scan order. Sinks are not filled. The integer millimetres make the result
// reproducible from the returned grid, including ties on shallow slopes.
export function downhillCells(z:number[],cols:number) {
  const mm=z.map(h=>Math.round(h*1000));
  const {next}=descent(cols,i=>mm[i]);
  return mm.map((_,i)=>i<cols || i>=mm.length-cols || i%cols===0 || i%cols===cols-1 ? collar : next(i)!);
}

type Crossing={index:number;run:Span;cells:number;source:number;atEdge:boolean};

// Follow a single representative branch from its furthest source to the
// first entry. Stop at the first building or exit, even between two centres.
function trace(frame:GroundFrame,grid:DrainGrid,xy:XY[],hit:Crossing) {
  const line:XY[]=[];
  const {downstream,entryIds}=grid;
  for(let i=hit.source;i!==hit.index;i=downstream[i])line.push(xy[i]);
  let i=hit.index,j=downstream[i];
  const start=lerp(xy[i],xy[j],hit.run[0]);
  line.push(xy[i],start);
  let a=start,hi=hit.run[1];
  function finish(end:XY,stop:string) {
    line.push(end);
    const coordinates=line.filter(([x,y],i)=>!i || x!==line[i-1][0] || y!==line[i-1][1]).map(frame.world);
    return {entry:point(frame.world(start)),end:point(frame.world(end)),stop,
      trace:coordinates.length>1 ? {type:"LineString" as const,coordinates} : undefined};
  }
  while(j>=0) {
    const b=lerp(xy[i],xy[j],hi);
    const contact=intervals(frame.footprints,a,b)[0];
    if(contact)return finish(lerp(a,b,contact[0]),"building");
    if(hi<1-1e-9 || entryIds[j]!==-1)return finish(b,"exit");
    line.push(b);
    a=xy[j];
    i=j;
    j=downstream[i];
    if(j<0)break;
    const part=intervals(frame.lots,a,xy[j])[0];
    if(!part || part[0]>1e-9)return finish(a,"exit");
    hi=part[1];
  }
  return finish(a,j===tie ? "tie" : "low");
}

function route(frame:GroundFrame,excessMm:number,includeMap:boolean,marginM:number,eastM=0,northM=0,extend?:Ground) {
  const grid=sampleGrid(frame,eastM,northM,marginM);
  if(!grid)return;
  const {heightsAhd:z,west,north,cols,rows}=grid;
  const {lots,bounds}=frame;
  const xy=z.map((_,i)=>centre({west,north,cols,step},i));
  const downstream=grid.downstream=downhillCells(z,cols);
  const near=([x,y]:XY)=>x>=bounds.west-step && x<=bounds.east+step && y>=bounds.south-step && y<=bounds.north+step;
  const ids=grid.entryIds=xy.map<number>((p,i)=>downstream[i]===collar ? -2 : near(p) && interior(lots,p) ? -1 : 0);
  if(!ids.includes(-1))return;
  const hits:Crossing[]=[];
  let leavingCells=0,stoppedCells=0,outsideCells=0;
  const toEdge=new Uint8Array(z.length);
  const length=new Float64Array(z.length);

  // A lower cell is final before any of its upstream neighbours. Count each
  // exterior centre once. Never import a second time after a path exits.
  const order=z.map((_,i)=>i).filter(i=>ids[i]===0).sort((i,j)=>z[i]-z[j]);
  for(const i of order) {
    outsideCells++;
    const j=downstream[i];
    if(j<0){stoppedCells++;continue;}
    const a=xy[i],b=xy[j];
    const run=near(a) ? intervals(lots,a,b)[0] : undefined;
    if(run) {
      hits.push({index:i,run,cells:0,source:i,atEdge:false});
      ids[i]=hits.length;
      length[i]=Math.hypot(a[0]-b[0],a[1]-b[1])*run[0];
    } else if(ids[j]>0) {
      ids[i]=ids[j];
      length[i]=length[j]+Math.hypot(a[0]-b[0],a[1]-b[1]);
    } else if(ids[j]===-2 || toEdge[j]) {
      toEdge[i]=1;
      leavingCells++;
      continue;
    } else {
      stoppedCells++;
      continue;
    }
    const hit=hits[ids[i]-1];
    hit.cells++;
    const col=i%cols,row=Math.floor(i/cols);
    if(col===1 || col===cols-2 || row===1 || row===rows-2)hit.atEdge=true;
    if(length[i]>length[hit.source])hit.source=i;
  }
  const entries:Entry[]=hits.map((hit,i)=>{
    const {trace:geometry,...ends}=trace(frame,grid,xy,hit);
    return {id:i+1,cells:hit.cells,areaM2:hit.cells*area,litres:hit.cells*area*excessMm,atEdge:hit.atEdge,
      ...ends,trace:includeMap ? geometry : undefined};
  });
  const upstream=extend && traceUpstream(grid,step,extend,entries,length,excessMm,frame.footprints.length>0,
    includeMap ? {world:frame.world,tail:(id,join,distance)=>{
      const hit=hits[id-1];
      return distance>length[hit.source] ? trace(frame,grid,xy,{...hit,source:join}).trace?.coordinates ?? [] : [];
    }} : undefined);
  entries.sort((a,b)=>b.cells-a.cells || hits[a.id-1].index-hits[b.id-1].index);
  const contributingCells=entries.reduce((sum,e)=>sum+e.cells,0);
  const buildingCells=entries.reduce((sum,e)=>sum+(e.stop==="building" ? e.cells : 0),0);
  return {marginM,stepM:step,excessMm,outsideCells,leavingCells,stoppedCells,contributingCells,
    contributingM2:contributingCells*area,incomingL:contributingCells*area*excessMm,
    toBuildingL:frame.footprints.length ? buildingCells*area*excessMm : undefined,entries,
    grid:includeMap ? grid : undefined,upstream};
}

export function surroundingRunoff(frame:GroundFrame,excessMm:number,includeMap:boolean,marginM=reach,extend?:Ground):Incoming | undefined {
  // Both windows share the lot centre and cell phase. Padding grows in
  // whole rows and columns. Larger windows never rescale the terrain.
  if(marginM!==reach && marginM!==2*reach)return;
  const base=route(frame,excessMm,includeMap,marginM,0,0,extend);
  if(!base)return;
  const other=route(frame,excessMm,false,marginM===reach ? 2*reach : reach);
  const comparison=other && {marginM:other.marginM,contributingM2:other.contributingM2,
    incomingL:other.incomingL,toBuildingL:other.toBuildingL,atEdge:other.entries.some(e=>e.atEdge)};
  // The four phases of a half-cell shift. This tests one modelling choice,
  // including finite-window truncation. It is not a confidence interval.
  const shifts:Incoming["shifts"]=[];
  const half=step/2;
  for(const [eastM,northM] of [[half,0],[0,half],[half,half]]) {
    const trial=route(frame,0,false,marginM,eastM,northM);
    if(!trial)return {...base,comparison,shifts:[]};
    const toBuildingM2=frame.footprints.length ?
      trial.entries.reduce((n,e)=>n+(e.stop==="building" ? e.areaM2 : 0),0) : undefined;
    shifts.push({eastM,northM,contributingM2:trial.contributingM2,toBuildingM2,atEdge:trial.entries.some(e=>e.atEdge)});
  }
  return {...base,comparison,shifts};
}
