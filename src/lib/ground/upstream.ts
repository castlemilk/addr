import type { Ground } from "../elevation";
import type { GroundFrame, XY } from "./frame";
import type { DrainGrid, Entry, Incoming } from "./types";

export const low=-1,tie=-2;

// Shared by the finite grid and the sparse extension. Squaring positive
// drops in integer millimetres makes diagonal ties reproducible.
export function descent(cols:number,heightMm:(i:number)=>number|null) {
  const offsets=[-cols-1,-cols,-cols+1,-1,1,cols-1,cols,cols+1];
  function next(i:number) {
    const h=heightMm(i);
    if(h==null)return null;
    let winner=low,best=0;
    for(const offset of offsets) {
      const z=heightMm(i+offset);
      if(z==null)return null;
      const drop=h-z;
      if(drop<=0)continue;
      const cardinal=Math.abs(offset)===1 || Math.abs(offset)===cols;
      const score=drop*drop*(cardinal ? 2 : 1);
      if(score>best){best=score;winner=i+offset;}
      else if(score===best)winner=tie;
    }
    return winner;
  }
  return {offsets,next};
}

type Branch={key:number;id:number;join:number;length:number;down?:Branch};
type Extension=NonNullable<Incoming["upstream"]>;

// A 2 m grid extends at most 500 cells each way from an origin within a
// 178-cell window. Allow negative rows/columns and a two-cell sample halo.
// The offset keeps valid IDs distinct from low/tie, even to the north-west.
const stride=2048,inset=768;
const keyAt=(row:number,col:number)=>(row+inset)*stride+col+inset;
const rowOf=(key:number)=>Math.floor(key/stride)-inset;
const colOf=(key:number)=>key%stride-inset;

function groupRows(branches:Branch[]) {
  const runs:Extension["runs"]=[];
  for(const {key,id} of branches.sort((a,b)=>a.key-b.key)) {
    const row=rowOf(key),firstCol=colOf(key);
    const prev=runs.at(-1);
    if(prev && prev.entryId===id && prev.row===row && prev.firstCol+prev.cells===firstCol)prev.cells++;
    else runs.push({row,firstCol,entryId:id,cells:1});
  }
  return runs;
}

// Work backwards only from known first-entry paths at the window boundary.
// An added centre must drain to this exact downstream neighbour. A path can
// leave the window and return before reaching the lot. Count its origin once.
export function traceUpstream(grid:DrainGrid,step:number,sample:Ground,entries:Entry[],length:Float64Array,
  excessMm:number,hasFootprint:boolean,map?:{world:GroundFrame["world"];tail:(id:number,join:number,distance:number)=>number[][]},
  {distanceLimitM=1000,cellLimit=50000}={}):Extension {
  const {cols,rows,west,north,entryIds,heightsAhd}=grid;
  const xy=(k:number):XY=>[west+(colOf(k)+.5)*step,north-(rowOf(k)+.5)*step];
  const index=(k:number)=>{
    const c=colOf(k),r=rowOf(k);
    return c<0 || c>=cols || r<0 || r>=rows ? -1 : r*cols+c;
  };
  const heights=new Map<number,number|null>();
  const mm=(k:number)=>{
    const i=index(k);
    if(i>=0)return Math.round(heightsAhd[i]*1000);
    const cached=heights.get(k);
    if(cached!==undefined)return cached;
    const value=sample(...xy(k));
    const h=value==null || !Number.isFinite(value) ? null : Math.round(value*1000);
    heights.set(k,h);
    return h;
  };
  const {offsets,next}=descent(stride,mm);
  const queue:Branch[]=[],longest=new Map<number,Branch>();
  for(const entry of entries)entry.additionalCells=0;
  for(let i=0;i<entryIds.length;i++) {
    const id=entryIds[i];
    if(id<=0)continue;
    const row=Math.floor(i/cols),col=i%cols;
    if(row===1 || row===rows-2 || col===1 || col===cols-2)
      queue.push({key:keyAt(row,col),id,join:i,length:length[i]});
  }
  const start=queue.length,gaps=new Set<number>(),directions=new Map<number,number|null>();
  let reachedCellLimit=false,reachedDistanceLimit=false,returnedCells=0;
  search: for(let n=0;n<queue.length;n++) {
    const down=queue[n];
    const h=mm(down.key)!;
    for(const offset of offsets) {
      const k=down.key+offset,i=index(k);
      if(i>=0 && entryIds[i]!==-2 && entryIds[i]!==0)continue;
      const z=mm(k);
      if(z!=null && z<=h)continue;
      if(!directions.has(k))directions.set(k,next(k));
      const to=directions.get(k);
      if(to==null){gaps.add(k);continue;}
      if(to!==down.key)continue;
      if(Math.hypot(...xy(k))>distanceLimitM){reachedDistanceLimit=true;continue;}
      if(queue.length-start>=cellLimit){reachedCellLimit=true;break search;}
      const {id,join}=down;
      const distance=step*(Math.abs(offset)===1 || Math.abs(offset)===stride ? 1 : Math.SQRT2);
      const node={key:k,id,join,length:down.length+distance,down};
      queue.push(node);
      if(i>=0 && entryIds[i]===0)returnedCells++;
      const entry=entries[id-1];
      entry.additionalCells!++;
      if(node.length>(longest.get(id)?.length ?? -1))longest.set(id,node);
    }
  }
  if(map)for(const [id,source] of longest) {
    const tail=map.tail(id,source.join,source.length);
    if(!tail.length)continue;
    const coordinates:number[][]=[];
    for(let b=source;b.down;b=b.down)coordinates.push(map.world(xy(b.key)));
    entries[id-1].trace={type:"LineString",coordinates:coordinates.concat(tail)};
  }
  let contributingM2=0,buildingM2=0;
  for(const entry of entries) {
    const area=(entry.cells+entry.additionalCells!)*step*step;
    contributingM2+=area;
    if(entry.stop==="building")buildingM2+=area;
  }
  return {additionalCells:queue.length-start,returnedCells,contributingM2,incomingL:contributingM2*excessMm,
    toBuildingL:hasFootprint ? buildingM2*excessMm : undefined,distanceLimitM,cellLimit,terrainGaps:gaps.size,
    reachedCellLimit,reachedDistanceLimit,runs:map ? groupRows(queue.slice(start)) : []};
}
