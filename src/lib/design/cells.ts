import type { RainInput } from "./rainfall";
import { rainFields } from "./gauge-display";
import type { Feature, Point } from "geojson";
import { ELEVATION_CREDIT } from "../elevation";
import type { Release } from "../sites/types";
import { centre, openArea, type Flow, type Run, type Surface } from "./runoff";
import type { Shadow } from "./shadow";
import type { Design, DesignQuery } from "./types";

type Cells = NonNullable<Design["cells"]> & { origin:Surface["grid"]["origin"] };

function flowCells(flow?:Flow) {
  if (!flow) return;
  return {
    east:Array.from(flow.east),north:Array.from(flow.north),
    leavingL:Array.from(flow.leaving),remainingL:Array.from(flow.water),
  };
}

// Retain every positive area and every flow, including amounts too small to
// draw at the current zoom. Cell addresses are those of the terrain grid.
function shadowCells(surface:Surface, shadow:Shadow, extra?:Float64Array) {
  if (shadow.sun.shadowM2==null) return;
  const shadedM2 = Array<number>(surface.areas.length).fill(0);
  const classes = Array<string>(shadedM2.length).fill("-");
  const mask = new Set(shadow.mask);
  for (const cell of surface.cells) {
    if (!mask.has(cell.i)) continue;
    shadedM2[cell.i] = openArea(cell,extra);
    const base = shadow.existing?.[cell.i];
    classes[cell.i] = base==="S" ? "N" : base==="T" || base==="B" ? base : "?";
  }
  return {shadedM2,classes:classes.join("")};
}

export function designCells(release:Pick<Release,"metresLon"|"metresLat"|"credit"|"elevation">,
  surface:Surface, existing:Run|undefined, proposed:Run|undefined, shadow:Shadow, extra?:Float64Array):Cells {
  const {origin,west,north,step,cols,rows} = surface.grid;
  const {metresLon,metresLat,elevation,credit} = release;
  return {
    origin,west,north,step,cols,rows,metresLon,metresLat,elevation:elevation??"",
    areaM2:Array.from(surface.areas),credit:credit+" "+ELEVATION_CREDIT+".",
    existing:flowCells(existing?.flow),proposed:flowCells(proposed?.flow),
    shadow:shadowCells(surface,shadow,extra),
  };
}

const classes:Record<string,string> = { N:"new",T:"treeOnly",B:"terrainOrRoof","?":"baselineUnknown","-":"none" };

// GIS readers can discard collection-level metadata. Keep the release,
// credit and site identifier on every point as well as the grid information
// and exact model inputs on the collection. No source paths or field notes.
export function cellFeatures(cells:Cells, sitePfi:number, query:Omit<DesignQuery,"key">, recorded?:RainInput|null) {
  const {areaM2,existing,proposed,shadow,...grid} = cells;
  const {origin,cols,metresLon,metresLat,credit} = grid;
  const features:Feature<Point>[] = [];
  const rain=rainFields(recorded);
  for (const [i,area] of areaM2.entries()) {
    if (area<=0) continue;
    const [east,north] = centre(grid,i);
    const coordinates = [origin.lon+east/metresLon,origin.lat+north/metresLat];
    features.push({
      type:"Feature",id:i,geometry:{type:"Point",coordinates},
      properties:{
        sitePfi,credit,snapshot:query.snapshot,...(recorded && {rainRecord:recorded.rainRecord,rainCredit:recorded.credit,rainLicence:recorded.licence}),cell:i,row:Math.floor(i/cols),col:i%cols,areaM2:area,
        ...(existing && {existingEast:existing.east[i],existingNorth:existing.north[i],
          existingLeavingL:existing.leavingL[i],existingRemainingL:existing.remainingL[i]}),
        ...(proposed && {proposedEast:proposed.east[i],proposedNorth:proposed.north[i],
          proposedLeavingL:proposed.leavingL[i],proposedRemainingL:proposed.remainingL[i]}),
        ...(shadow && {shadedM2:shadow.shadedM2[i],shade:classes[shadow.classes[i]]}),
      },
    });
  }
  return {type:"FeatureCollection",grid,inputs:query,rain,features,
    note:"North-up cell centres. A centre can lie outside the lot when only part of its cell is inside. "+
      "Area is the clipped weight in square metres. East and north give relative flow direction. "+
      "Leaving and remaining are event volumes in litres. No timing, flow speed or flood depth is inferred."};
}
