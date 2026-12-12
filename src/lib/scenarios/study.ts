import { ELEVATION_NOTE, ELEVATION_SOURCE, decodeGround, foundation, localGround, type Centre, type Ground } from "../elevation";
import { elevationGrid } from "../elevation-store";
import type { PropertyContext } from "../explorer/property";
import { planModels } from "../map-estimates/plan";
import { DETAIL_RADIUS } from "../map-estimates/types";
import { buildingSurface } from "../roof-surface";
import { treeSurfaces } from "../scene-tree";
import { registration } from "../studio-site";
import { groundField, paint, reach, touches, type Field } from "./grid";
import { compareSettings,evaluate, type Prepared } from "./packet";
import type { ScenarioReport, Settings } from "./types";

export function groundAt(origin:Centre,version?:string) {
  if (!version) return;
  const raw=elevationGrid(origin,480,version);
  const grid=raw && decodeGround(new Uint8Array(raw).buffer);
  if (grid) return localGround(grid,origin);
}

function screens(context:PropertyContext,field:Field,ground:Ground,evidence:ScenarioReport["evidence"]) {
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
  let generic=0,missing=0,buildings=0,crowns=0,missingCrowns=0;
  for (const roof of plan.roofs) {
    if (!touches(field,roof.ring)) continue;
    const pad=foundation(ground,roof.ring,roof.building.eaveHeight);
    if (!pad) { missing++; continue; }
    if (paint(field,roof.roof,pad.base)) {
      buildings++;
      if (roof.defaultHeight) generic++;
    }
  }
  for (const {ring,holes,model,footprintOnly} of plan.objects) {
    if (!touches(field,ring)) continue;
    const mesh=!footprintOnly && model.height_m>0 ? treeSurfaces(ring,model,holes,"map") : null;
    const base=mesh && ground(...mesh.anchor);
    if (mesh && base!=null && paint(field,mesh.positions,base,true)) crowns++;
    else missingCrowns++;
  }
  evidence.roofs=buildings;
  evidence.crowns=crowns;
  evidence.missingCrowns=missingCrowns;
  if (generic) evidence.warnings.push(generic+" roofs use typical heights.");
  if (missing) evidence.warnings.push(missing+" roofs lack a complete ground estimate.");
  if (missingCrowns) evidence.warnings.push(missingCrowns+" partial or unresolved crowns were skipped.");
  evidence.warnings.push("Nearby scans may omit buildings and trees. Crown shape and height are estimates.");
}

export function prepare(context:PropertyContext,includeScreens=true):Prepared {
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
  screens(context,field,ground,evidence);
  if (canopy.crowns && !evidence.crowns) return {...ready,screenIssue:"The mapped tree crowns have no usable heights."};
  if (items.some(i=>i.kind==="building") && !evidence.roofs) return {...ready,screenIssue:"Roof heights are unavailable for this lot."};
  return ready;
}

export function study(context:PropertyContext,input:Settings,series=false) {
  const source=prepare(context,input.scenario!=="flood");
  const report=evaluate(source,input);
  if (series && report.result) report.series=compareSettings(source,input.scenario,
    input.scenario==="heat" ? input.season : undefined,input.scenario!=="flood" && input.trees);
  return report;
}
