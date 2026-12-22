import { ELEVATION_NOTE, ELEVATION_SOURCE, decodeGround, foundation, localGround, type Centre, type Ground } from "../elevation";
import { elevationGrid } from "../elevation-store";
import type { PropertyContext } from "../explorer/property";
import { planModels } from "../map-estimates/plan";
import { DETAIL_RADIUS } from "../map-estimates/types";
import { buildingSurface } from "../roof-surface";
import { treeSurfaces } from "../scene-tree";
import { registration } from "../studio-site";
import { groundField, paint, reach, touches, type Field } from "./grid";
import { comparison, evaluate, withCanopy, type Prepared } from "./packet";
import type { ScenarioReport, Settings } from "./types";
import type { Solid, roofFacets } from "../roof-solid";
import { roofLight, sunStepMinutes } from "./roof-light";

export function groundAt(origin:Centre,version?:string) {
  if (!version) return;
  const raw=elevationGrid(origin,480,version);
  const grid=raw && decodeGround(new Uint8Array(raw).buffer);
  if (grid) return localGround(grid,origin);
}

// Solar analysis needs the continuous roof and crown surfaces. Hand on the
// same placed models used by the ground scenarios, before discarding them.
export type ScreenMesh = {kind:"selected"|"neighbour"|"tree"; base:number; positions:number[]};

function screens(context:PropertyContext,field:Field,ground:Ground,evidence:ScenarioReport["evidence"],meshes?:ScreenMesh[]) {
  const {selected,data:{address},scans,roofs}=context;
  const origin=field.frame.origin;
  // Same precedence and deduplication as the map. Fixtures do not cast shadows here.
  const nearby=roofs.filter(r=>{
    if (r.boundary_source!=="crm") return false;
    const {dx,dy}=registration(r.centroid,origin.lon,origin.lat);
    return Math.hypot(dx,dy)<=DETAIL_RADIUS;
  });
  const plan=planModels(origin,scans && {...scans,objects:scans.objects.filter(o=>o.kind==="tree")},
    selected && {...selected,address,surface:buildingSurface(selected.building)},nearby,false);
  let generic=0,missing=0,buildings=0,crowns=0,missingCrowns=0,patches=0;
  for (const roof of plan.roofs) {
    if (!touches(field,roof.ring)) continue;
    const pad=foundation(ground,roof.ring,roof.building.eaveHeight);
    if (!pad) { missing++; continue; }
    // A small face can miss every ground cell centre and still cast a
    // shadow on a roof. Use all supported triangles in the surface study.
    if (roof.roof.length && (paint(field,roof.roof,pad.base) || meshes)) {
      buildings++;
      meshes?.push({kind:roof.selected?"selected":"neighbour",base:pad.base,positions:roof.roof.concat(roof.wall)});
      if (roof.defaultHeight) generic++;
    }
  }
  for (const {ring,holes,model,footprintOnly,vicmap,canopyPatch} of plan.objects) {
    if (!touches(field,ring)) continue;
    if (canopyPatch) patches++;
    const mesh=!footprintOnly && model.height_m>0 ? treeSurfaces(ring,model,holes,"map") : null;
    const base=mesh && ground(...mesh.anchor);
    const spans=vicmap && !meshes ? [] as number[] : undefined;
    if (mesh?.positions.length && base!=null && (paint(field,mesh.positions,base,true,spans) || meshes)) {
      if (vicmap && spans?.length) {
        field.matches.push({ufi:vicmap.ufi,estimatedM:model.height_m,historicalM:vicmap.height,base,spans});
      }
      crowns++;
      meshes?.push({kind:"tree",base,positions:mesh.positions});
    } else missingCrowns++;
  }
  evidence.roofs=buildings;
  evidence.crowns=crowns;
  evidence.missingCrowns=missingCrowns;
  if (generic) evidence.warnings.push(generic+" roofs use typical heights.");
  if (missing) evidence.warnings.push(missing+" roofs lack a complete ground estimate.");
  if (patches) evidence.warnings.push("Large canopy patches lack individual heights and are excluded. Screening may be underestimated.");
  if (missingCrowns>patches) evidence.warnings.push((missingCrowns-patches)+" partial or unresolved crowns were skipped.");
  evidence.warnings.push("Nearby scans may omit buildings and trees. Crown shape and height are estimates.");
}

export function prepare(context:PropertyContext,includeScreens=true,meshes?:ScreenMesh[]):Prepared {
  const {data:{address:{uuid,lat,lon},items,elevation,warnings,canopy,titles},planning}=context;
  const lots=items.filter(i=>i.group==="lot");
  const evidence:ScenarioReport["evidence"]={terrain:elevation?.version ?? null,terrainNote:ELEVATION_NOTE,terrainSource:ELEVATION_SOURCE,
    roofs:null,crowns:null,missingCrowns:null,radius:reach,warnings:[...warnings]};
  const source={uuid,evidence,planning};
  if (titles.length!==1 || lots.length!==1) return {...source,unavailable:"This scenario needs a single mapped lot."};
  if (!elevation) return {...source,unavailable:"Ground elevation is unavailable for this lot."};
  const origin={lat,lon},lot=lots[0].rings;
  const ground=groundAt(origin,elevation.version);
  const field=ground && groundField(origin,lot,ground);
  if (!field || !ground) return {...source,unavailable:"There is no complete terrain grid for this lot and its surroundings."};
  const ready={...source,field,lowAhd:elevation.low,relief:Number((elevation.high-elevation.low).toFixed(2))};
  if (!includeScreens) return ready;
  if (!context.scans?.captures.length || !canopy?.fullScans) {
    return {...ready,screenIssue:"A full aerial tree scan is unavailable for this lot."};
  }
  if (lot[0].some(([x,y])=>Math.hypot(x,y)+reach>DETAIL_RADIUS)) {
    return {...ready,screenIssue:"The lot extends beyond the available neighbourhood scan."};
  }
  screens(context,field,ground,evidence,meshes);
  if (canopy.crowns && !evidence.crowns) return {...ready,screenIssue:"The mapped tree crowns have no usable heights."};
  if (items.some(i=>i.kind==="building") && !evidence.roofs) return {...ready,screenIssue:"Roof heights are unavailable for this lot."};
  return ready;
}

export function roofExposure(context:PropertyContext,solid:Solid,facets:ReturnType<typeof roofFacets>) {
  const meshes:ScreenMesh[] = [];
  const {field,evidence,unavailable,screenIssue} = prepare(context,true,meshes);
  const {roofs,crowns,missingCrowns,warnings,radius} = evidence;
  const source = {roofs,crowns,missingCrowns,warnings,radiusM:radius,sampleMinutes:sunStepMinutes,
    note:"Direct sun on sloped roof area from 08:00 to 17:00 Melbourne time on 15 January and 15 July. "+
      "Sample interval "+sunStepMinutes+" min, half weight at each end. Mean hours use the full samples. "+
      "Each half-hour band includes its lower bound. The last band is the full nine hours. "+
      "No cloud, fixture, panel fit or electrical output is modelled."};
  const issue = unavailable || screenIssue;
  if (issue || !field || !context.selected) return {...source,facets:[],unavailable:issue || "No roof in the supported area."};
  const {lon,lat} = field.frame.origin;
  const placement = registration(context.selected.building.centroid,lon,lat);
  const result = roofLight(field,meshes,solid,facets,placement);
  return {...source,facets:result??[],unavailable:result ? "" : "The complete roof needs a supported terrain and scan buffer."};
}

export function study(context:PropertyContext,input:Settings,series=false) {
  const prepared=prepare(context,input.scenario!=="flood");
  const source=input.scenario==="flood" ? prepared : withCanopy(prepared,input);
  const report=evaluate(source,input);
  if (series && report.result) return {...report,...comparison(source,input.scenario,
    input.scenario==="heat" ? input.season : undefined,input.scenario!=="flood" && input.trees)};
  return report;
}
