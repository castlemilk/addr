import { localMercator } from "../local-mercator";
import { EvidenceError } from "../explorer/evidence-error";
import { VICMAP_TREES } from "../map-estimates/types";
import { pointInRoof } from "../roof-annotations";
import { gridIndex } from "./cartography";
import type { Field } from "./grid";
import { simulate } from "./simulate";
import type { Canopy, TreeInput, TreeSettings } from "./types";

export const maxTrees=8;
const keys=["lon","lat","heightM","diameterM","baseM"] as const;
const invalid=(message:string)=>new EvidenceError(400,message);

export function parsePlanting(raw:string):TreeInput[] {
  let value:unknown;
  try { value=JSON.parse(raw); } catch { throw invalid("Planting needs a JSON list of trees."); }
  if (!Array.isArray(value) || !value.length || value.length>maxTrees) {
    throw invalid("Add between one and "+maxTrees+" proposed trees.");
  }
  return value.map((tree,i)=>{
    const label="Tree "+(i+1);
    if (!tree || typeof tree!=="object" || Object.keys(tree).length!==keys.length ||
        !keys.every(key=>Number.isFinite(tree[key]))) {
      throw invalid(label+" needs numeric lon, lat, heightM, diameterM and baseM.");
    }
    const {lon,lat,heightM,diameterM,baseM}=tree as TreeInput;
    if (Math.abs(lon)>180 || Math.abs(lat)>90) throw invalid(label+" needs WGS84 coordinates.");
    if (heightM<1.5 || heightM>45 || diameterM<2 || diameterM>30) {
      throw invalid(label+" needs a height of 1.5–45 m and crown diameter of 2–30 m.");
    }
    if (baseM<0 || baseM>=heightM) throw invalid(label+" needs a crown base below the top and at or above ground.");
    return {lon,lat,heightM,diameterM,baseM};
  });
}

// Use the same metre frame as the cell export. Coordinates belong to the
// property, so a link for another address cannot move a trial onto that lot.
export function cellPoint({west,north,cols,step}:Field["frame"],cell:number) {
  return [west+(cell%cols+.5)*step,north-(Math.floor(cell/cols)+.5)*step] as const;
}
export function cellPin(frame:Field["frame"],cell:number) {
  const [lon,lat]=localMercator(frame.origin).unproject(...cellPoint(frame,cell));
  return {lon:+lon.toFixed(9),lat:+lat.toFixed(9)};
}

// The ground mask permits a centimetre of edge tolerance for picking. Do
// not snap a trunk to a centre outside the actual ring, even by that margin.
export function insideCell(field:Field,cell:number) {
  const [outer,...holes]=field.lot;
  return field.indices[cell]>=0 && pointInRoof([...cellPoint(field.frame,cell)],outer,holes,1e-9);
}

function locate({lon,lat,...size}:TreeInput,field:Field,number:number) {
  const {frame,lot:[outer,...holes],indices,roofs}=field;
  const [x,y]=localMercator(frame.origin).project(lon,lat);
  const cell=gridIndex(frame,x,y);
  if (cell==null || !insideCell(field,cell) || !pointInRoof([x,y],outer,holes,.0001)) {
    throw invalid("Choose a sampled point inside this lot for tree "+number+".");
  }
  if (Number.isFinite(roofs[indices[cell]])) throw invalid("Tree "+number+" is on a modelled roof. Choose open ground.");
  return {...size,...cellPin(frame,cell),cell};
}

// Only the trunk snaps to the sampled ground. Test a continuous crown so
// changing the width need not add or remove an entire ring of ground cells.
function proposedCrown(field:Field,{cell,heightM,diameterM,baseM}:Canopy["planted"][number]) {
  const root=field.indices[cell];
  return {col:root%field.stride,row:Math.floor(root/field.stride),
    mid:field.ground[root]+(baseM+heightM)/2,radius:diameterM/2,halfHeight:(heightM-baseM)/2};
}

function applySurveyHeights(field:Field):Field {
  const foliage=new Map(field.foliage);
  for (const {estimatedM,historicalM,base,spans} of field.matches) {
    const scale=historicalM/estimatedM;
    for (let n=0;n<spans.length;n+=2) {
      const cell=spans[n],index=spans[n+1];
      const next=foliage.get(cell)!.slice();
      for (const i of [index,index+1]) next[i]=base+(next[i]-base)*scale;
      foliage.set(cell,next);
    }
  }
  return {...field,foliage};
}

export const exampleSize={heightM:8,diameterM:6,baseM:2};

// A reproducible example, not a siting recommendation. Score a bounded
// selection of open cells against the same retained trees for every trial.
export function summerExample(field:Field) {
  const input={scenario:"heat",season:"summer",hour:15,trees:true} as const;
  const cells=field.indices.flatMap((i,cell)=>i>=0 && !Number.isFinite(field.roofs[i]) &&
    !field.foliage.has(i) && insideCell(field,cell) ? [cell] : []);
  let best=-1,location=-1,checked=0;
  const stride=Math.max(1,Math.ceil(cells.length/50));
  for (let j=0;j<cells.length;j+=stride) {
    const cell=cells[j];
    const crown=proposedCrown(field,{cell,...cellPin(field.frame,cell),...exampleSize});
    const sample={...field,proposed:[crown]};
    const result=simulate(sample,input,0);
    if (result?.scenario!=="heat") continue;
    checked++;
    if (result.shadeM2>best) {
      best=result.shadeM2;
      location=cell;
    }
  }
  return location<0 ? undefined : {cell:location,checked};
}

export function canopyTrial(initial:Field,{historicalHeights,planting}:TreeSettings) {
  const matches=initial.matches.map(({ufi,estimatedM,historicalM})=>({ufi,estimatedM,historicalM}));
  if (historicalHeights && !matches.length) throw new EvidenceError(422,"No matching historical heights for this site.");
  const existing=historicalHeights ? applySurveyHeights(initial) : initial;
  const planted=planting ? parsePlanting(planting).map((t,i)=>locate(t,existing,i+1)) : [];
  if (new Set(planted.map(tree=>tree.cell)).size!==planted.length) throw invalid("Place each tree in a different grid cell.");
  const canopy:Canopy={planted,matches,source:VICMAP_TREES,
    note:"Vicmap Tree Urban, © State of Victoria (DTP), CC BY 4.0. Matched 2019 points have 2017–18 LiDAR heights. "+
      (historicalHeights ? "Only matched default heights change. Tree identity remains uncertain." :
        "Historical matches are listed for comparison. The model keeps its original heights.")+
      (planted.length ? " Proposed trees are opaque ellipsoids on open cell centres. No growth or ground clearance checks." : "")};
  if (!planted.length) return {canopy,field:existing};
  const field={...existing,proposed:planted.map(tree=>proposedCrown(existing,tree))};
  return {canopy,field,retained:existing};
}
