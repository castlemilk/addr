import type { Shape } from "../explorer/types";
import { convexIntersection } from "../polygon-clipping";
import { triangulateFootprint } from "../roof-geometry";
import { ringArea } from "../scene-types";
import { shapeArea, worldGeometry, type Frame, type XY, type roofOutlet } from "./geometry";
import type { Calculate } from "./offsets";
import type { Balance, EventInput, GroundInput, Proposal, Rain, SurfaceResult, Terrain } from "./types";

type Patch = XY[];
type Cell = { i: number; area: number; covered: number; patches: Patch[] };
export type Surface = { grid: Terrain; cells: Cell[]; areas: Float64Array };
export type Run = { balance: Balance; flow?: Flow; outlet?: Rain["outlet"] };
export type Flow = {
  east: Float64Array; north: Float64Array; water: Float64Array; leaving: Float64Array;
  edgeL: number; remainingL: number;
};

export function openArea({i,area,covered}:Cell, extra?:Float64Array) {
  return Math.max(0,area-covered-(extra?.[i]??0));
}

export function centre({cols,step,west,north}: Pick<Terrain,"cols"|"step"|"west"|"north">, i:number): XY {
  return [west+(i%cols+.5)*step,north-(Math.floor(i/cols)+.5)*step];
}

/** Clip area at cell edges. A small roof crossing a grid line still contributes
 * its full plan area. Clipping over triangulated patches preserves holes. */
function raster(grid: Terrain, shapes: Shape[], visit: (i:number,patch:Patch,area:number) => void) {
  const {west,north,step,cols,rows} = grid;
  const col = (x:number) => Math.floor((x-west)/step);
  const row = (y:number) => Math.floor((north-y)/step);
  for (const [outer,...holes] of shapes) {
    const {points,triangles} = triangulateFootprint(outer,holes);
    for (const triangle of triangles) {
      const patch = triangle.map(k => points[k]);
      const xs = patch.map(p => col(p[0])), ys = patch.map(p => row(p[1]));
      const right = Math.min(cols-1,Math.max(...xs)), bottom = Math.min(rows-1,Math.max(...ys));
      for (let r=Math.max(0,Math.min(...ys));r<=bottom;r++) {
        const y = north-r*step;
        for (let c=Math.max(0,Math.min(...xs));c<=right;c++) {
          const x = west+c*step;
          const piece = convexIntersection(patch,[[x,y],[x+step,y],[x+step,y-step],[x,y-step]]);
          const area = ringArea(piece);
          if (area>1e-10) visit(r*cols+c,piece,area);
        }
      }
    }
  }
}

// Off-site voids outside the immediate neighbour ring never affect this computation.
export function prepareSurface(frame: Frame, grid?: Terrain): Surface | undefined {
  if (!grid || frame.site.footprintM2==null) return;
  const { cols, rows, values } = grid;
  const areas = new Float64Array(cols*rows);
  raster(grid,frame.lots,(i,_,area) => { areas[i] += area; });
  const cells: Cell[] = [];
  const byIndex = new Map<number,Cell>();
  for (let i=0; i<areas.length; i++) {
    if (!areas[i]) continue;
    const col = i%cols;
    if (col===0 || col===cols-1 || i<cols || i>=cols*(rows-1)) return;
    for (let y=-1;y<=1;y++) for (let x=-1;x<=1;x++) {
      if (!Number.isFinite(values[i+y*cols+x])) return;
    }
    const cell = { i, area:areas[i], covered:0, patches:[] };
    cells.push(cell);
    byIndex.set(i,cell);
  }
  raster(grid,frame.buildings,(i,patch,area) => {
    const cell = byIndex.get(i);
    if (cell) { cell.covered += area; cell.patches.push(patch); }
  });
  const measured = cells.reduce((a,c)=>a+c.area,0), covered = cells.reduce((a,c)=>a+c.covered,0);
  if (Math.abs(measured-frame.site.lotM2)>.001 || Math.abs(covered-frame.site.footprintM2)>.001) return;
  return { grid, cells, areas };
}

export function addedCover(surface: Surface, points: XY[]) {
  const extra = new Float64Array(surface.areas.length);
  const byIndex = new Map(surface.cells.map(c => [c.i,c]));
  raster(surface.grid,[[points]],(i,patch,area) => {
    const cell = byIndex.get(i);
    if (!cell) return;
    const already = cell.patches.reduce((total,roof) => total+ringArea(convexIntersection(patch,roof)),0);
    extra[i] += Math.max(0,area-already);
  });
  return extra;
}

export type GroundArea = {
  drawnM2:number;
  appliedM2:number | null;
  shapes:Shape[];
  byCell?:Float64Array;
};

// Clip the drawn patch once against the union of both roofs. Subtracting
// each one separately would double-count any existing building under a sketch.
export function prepareGround(frame: Frame, surface: Surface | undefined, patch: XY[], roof: XY[],
  calculate:Calculate): GroundArea {
  const drawnM2 = ringArea(patch);
  if (frame.site.footprintM2==null) return {drawnM2,appliedM2:null,shapes:[]};
  const covered = roof.length ? [...frame.buildings,[roof]] : frame.buildings;
  const {remaining:shapes} = calculate([[patch]],[],covered,{setbackM:0,streetSetbackM:0,avoidCodes:[]});
  const measured = shapeArea(shapes);
  const appliedM2 = Math.min(drawnM2,measured);
  const byCell = surface && new Float64Array(surface.areas.length);
  if (surface && byCell) raster(surface.grid,shapes,(i,_,area)=>{byCell[i] += area;});
  return {drawnM2,appliedM2,shapes,byCell};
}

export type GroundChange = Pick<GroundInput,"retentionMm"|"type"> & GroundArea;

function surfaceResult(frame:Frame, patch:GroundChange, event:EventInput, detail:boolean): SurfaceResult {
  const {drawnM2,appliedM2,type,retentionMm,shapes} = patch;
  const {rainMm,lossMm} = event;
  const base = {type,retentionMm,drawnM2,appliedM2};
  if (appliedM2==null) return {...base,excludedM2:null,capacityL:null,retainedL:null,excessL:null,changeL:null};
  const retainedL = appliedM2*Math.min(rainMm,retentionMm);
  return {...base,excludedM2:drawnM2-appliedM2,capacityL:appliedM2*retentionMm,retainedL,
    excessL:Math.max(0,appliedM2*rainMm-retainedL),changeL:appliedM2*Math.min(rainMm,lossMm)-retainedL,
    applied:detail ? worldGeometry(frame,shapes) : undefined};
}

/** Conservative redistribution of an event pulse. Water moves to lower
 * water surfaces, allowing depressions to fill and spill. All transfers in
 * a sweep use the same head. No flow can return from an exterior cell.
 * Sweeps describe numerical relaxation, never elapsed minutes. */
export function route(surface: Surface, input: Float64Array): Flow {
  const { grid:{cols,values}, areas, cells } = surface;
  const water = input.slice(), size = water.length;
  const leaving = new Float64Array(size), east = new Float64Array(size), north = new Float64Array(size);
  const delta = new Float64Array(size), head = Float64Array.from(values,z => (z??0)*1000);
  const bed = head.slice();
  const neighbours = [-cols-1,-cols,-cols+1,-1,1,cols-1,cols,cols+1];
  const dx = [-1,0,1,-1,1,-1,0,1], dy = [1,1,1,0,0,-1,-1,-1];
  const flux = new Float64Array(8);
  let edgeL = 0;
  for (let iteration=0; iteration<192; iteration++) {
    for (const { i,area } of cells) head[i] = bed[i]+water[i]/area;
    delta.fill(0);
    let moved = 0;
    for (const { i,area } of cells) {
      if (water[i]<1e-10) continue;
      let total = 0;
      for (let k=0;k<8;k++) {
        const j = i+neighbours[k], diff = head[i]-head[j];
        // Weight diagonals by inverse squared distance. The conductance sum
        // is at most 0.75, limiting overshoot on shallow, nearly level cells.
        const width = areas[j] ? Math.min(area,areas[j]) : area;
        flux[k] = diff>0 ? diff*width/(dx[k] && dy[k] ? 16 : 8) : 0;
        total += flux[k];
      }
      if (!total) continue;
      const out = Math.min(total,water[i]);
      moved += out;
      delta[i] -= out;
      for (let k=0;k<8;k++) {
        if (!flux[k]) continue;
        const j = i+neighbours[k], litres = out*flux[k]/total;
        east[i] += litres*dx[k];
        north[i] += litres*dy[k];
        if (areas[j]) delta[j] += litres;
        else { leaving[i] += litres; edgeL += litres; }
      }
    }
    for (const {i} of cells) water[i] = Math.max(0,water[i]+delta[i]);
    if (moved<1e-6) break;
  }
  const remainingL = water.reduce((a,v)=>a+v,0);
  return { east,north,water,leaving,edgeL,remainingL };
}

export function runEvent(frame: Frame, surface: Surface | undefined, event: EventInput,
  proposal?: Proposal, extra?: Float64Array, source?: ReturnType<typeof roofOutlet>, patch?: GroundChange): Run | undefined {
  const {lotM2,footprintM2} = frame.site;
  if (footprintM2==null) return;
  const added = proposal?.newCoverM2??0;
  const coveredM2 = Math.min(lotM2,footprintM2+added);
  const {rainMm,lossMm,storageL} = event;
  const loss = Math.min(rainMm,lossMm);
  // Capacity replaces the open-ground loss on the effective area. A patch
  // accepts its own rain only. Excess then enters the same terrain routing.
  const difference = patch ? Math.min(rainMm,patch.retentionMm)-loss : 0;
  const groundLossL = loss*(lotM2-coveredM2)+(patch?.appliedM2??0)*difference;
  const capturedL = Math.min(added*rainMm,storageL);
  const runoffL = Math.max(0,lotM2*rainMm-groundLossL-capturedL);
  const balance: Balance = { coveredM2,groundLossL,capturedL,runoffL,edgeL:null,remainingL:null };
  const placed = proposal && source;
  const releasedL = Math.max(0,added*rainMm-capturedL);
  const [lon,lat] = placed ? frame.world(placed.point) : [0,0];
  const outlet = placed ? {percent:placed.percent,lon,lat,releasedL,routed:false} : undefined;
  if (!surface || (proposal && !extra) || (patch && !patch.byCell)) return { balance,outlet };
  const input = new Float64Array(surface.areas.length);
  let receiver = -1, nearest = Infinity, total = 0;
  for (const cell of surface.cells) {
    const {i,area} = cell;
    const fresh = extra?.[i]??0;
    const open = openArea(cell,extra);
    const treated = Math.min(open,patch?.byCell?.[i]??0);
    const retained = open*loss+treated*difference;
    const distributed = !placed && added>0 ? releasedL*fresh/added : 0;
    input[i] = Math.max(0,(area-fresh)*rainMm-retained+distributed);
    total += input[i];
    if (placed) {
      // Pick an in-lot patch even when the eave runs along a cell or lot
      // boundary. Resolve ties in row order despite WGS84 round-off.
      const [x,y] = centre(surface.grid,i);
      const d = Math.hypot(x-placed.point[0],y-placed.point[1]);
      if (d<nearest-1e-7) { nearest=d; receiver=i; }
    }
  }
  if (placed) {
    if (receiver<0 || nearest>Math.SQRT1_2*surface.grid.step+1e-6) return { balance,outlet };
    input[receiver] += releasedL;
    total += releasedL;
  }
  // Never distribute a mismatched footprint or an unaccounted patch.
  if (Math.abs(total-runoffL)>Math.max(.001,rainMm*.001)) return { balance,outlet };
  if (total) for (const {i} of surface.cells) input[i] *= runoffL/total;
  const flow = route(surface,input);
  if (outlet) outlet.routed = true;
  return { balance:{...balance,edgeL:flow.edgeL,remainingL:flow.remainingL}, flow,outlet };
}

export function rainReport(frame: Frame, event: EventInput, existing?: Run, proposed?: Run,
  patch?:GroundChange, detail=false): Rain {
  const unavailable = !existing ? "No supported building footprint. Only the gross rainfall is known."
    : !existing.flow || (proposed && !proposed.flow) ? "Complete ground and cover are required to trace surface flow. Only volumes are available." : "";
  return { ...event, grossL:frame.site.lotM2*event.rainMm, unavailable,
    surface:patch && surfaceResult(frame,patch,event,detail),
    existing:existing?.balance, proposed:proposed?.balance, outlet:proposed?.outlet,
    changeL:existing && proposed ? proposed.balance.runoffL-existing.balance.runoffL : null };
}
