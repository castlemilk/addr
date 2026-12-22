import type { Address } from "../geo-engine";
import type { PropertyMapping } from "../property-register";
import { OBJECT_TITLES, type MapObject, type Neighbourhood } from "../map-estimates/types";
import { crownCentre, unmeasuredTree } from "../map-estimates/vicmap";
import { registeredRings } from "../studio-site";
import { replacementTest } from "../roof-surface";
import { areaOf, intersection, localPoint } from "./geometry";
import type { Comparison, Fact, Item, Shape, Study } from "./types";

/** Predictions are valid only for the same unedited image, footprint and baseline. */
export function boundStudy(entry: Comparison | undefined, object: MapObject, address: Address): Study | undefined {
  if (!entry || !unmeasuredTree(object) || object.reviewed || Math.abs(object.model.height_m - entry.prior) > .001) return;
  const [x,y] = crownCentre(object);
  const [u,v] = localPoint(address,entry.centre.lon,entry.centre.lat);
  const radius = Math.sqrt(areaOf([object.ring,...object.holes]) / Math.PI);
  if (Math.hypot(x-u,y-v) > .05 || Math.abs(radius-entry.radius) > .03) return;
  return { one:entry.one, nearby:entry.nearby };
}

const patchNote = "Large canopy patch. Individual heights and trunk positions are unresolved.";

function objectFacts(object: MapObject) {
  const { solar, tree, surface, car, height_source: source, height_verified: verified } = object.model;
  const facts: Fact[] = [];
  if (solar?.tilt_deg != null) facts.push({ name:"Tilt", value:solar.tilt_deg, unit:"°" });
  if (solar?.azimuth_deg != null) facts.push({ name:"Facing", value:solar.azimuth_deg, unit:"°" });
  if (surface?.grade_percent != null) facts.push({ name:"Estimated grade", value:surface.grade_percent, unit:"%" });
  if (car) facts.push({name:"Vehicle profile",value:car.profile});
  if (object.canopyPatch) facts.push({name:"Extent",value:"Canopy patch"});
  else if (tree) facts.push({name:"Crown profile",value:tree.crown_profile});
  if (object.patchHeights) {
    const { count, low, median, high } = object.patchHeights;
    facts.push({name:"2019 positions with heights",value:count},
      {name:"2017–18 LiDAR range",value:`${low.toFixed(2)}–${high.toFixed(2)} m`},
      {name:"Median historical height",value:Number(median.toFixed(2)),unit:"m"});
  }
  if (!object.footprintOnly && object.model.height_m > 0) {
    facts.push({ name:"Height source", value:verified ? "Verified in scene" : source === "class-prior"
      ? object.kind === "tree" ? "Crown size" : "Typical value" : source.replace(/[_-]/g," ") });
  }
  return facts;
}

export function scannedItems(items: Item[], address: Address, mapping: PropertyMapping | null,
  data: Neighbourhood, comparisons: Map<string,Comparison>) {
  const lot = items.filter(item => item.group === "lot");
  const strips = items.filter(item => item.kind === "strip");
  const primary = items.find(item => item.kind === "primary");
  const onLot = intersection(lot.map(item => item.rings));
  const onStreet = intersection(strips.map(item => item.rings));
  const onRoof = intersection(primary ? [primary.rings] : []);
  const occupied = primary && replacementTest(primary.rings[0], primary.rings.slice(1));
  for (const item of items) {
    if (item.group!=="roofs" && item.group!=="trees") continue;
    const area = areaOf(item.rings);
    if (!(area>.01)) continue;
    if (lot.length && item.lotShare==null) item.lotShare=Math.min(1,onLot(item.rings)/area);
    if (strips.length) item.stripShare=Math.min(1,onStreet(item.rings)/area);
  }
  const selectedScan = mapping?.canopy;
  const photo = data.captures.find(c => c.scene === selectedScan?.scene);
  const compatible = selectedScan && photo?.sha === selectedScan.imageSha;
  const registered = new Map(items.filter(item => item.kind==="tree").map(item => [item.scene+"/"+item.object,item]));
  // An explicit lot or strip is required for site attribution. A pin is not a radius of ownership.
  const shares = (rings: Shape) => {
    const area = areaOf(rings);
    if (!(area > .01)) return;
    const a = onLot(rings), b = onStreet(rings);
    if (a+b < Math.min(area*.12, 1) && onRoof(rings) < area*.5) return;
    return { area, lotShare: lot.length ? Math.min(1,a/area) : undefined,
      stripShare: strips.length ? Math.min(1,b/area) : undefined };
  };
  for (const roof of data.roofs) {
    const rings = registeredRings(roof.building,address.lon,address.lat);
    if (occupied?.(rings[0],rings.slice(1))) continue;
    const place = shares(rings);
    if (!place || (place.lotShare ?? 0) < .1) continue;
    items.push({ group:"roofs", key:"roof-"+roof.scene+"-"+roof.id, kind:"structure", rings, ...place,
      source:roof.reviewed ? "Reviewed outline" : "Aerial estimate", scene:roof.scene, object:roof.id,
      label:"Other roof", height:roof.building.ridgeHeight, width:roof.building.widthMeters,
      length:roof.building.depthMeters, notes:"This outline overlaps the site. Its address allocation is unconfirmed." });
  }
  for (const item of data.objects) {
    const { scene, id, kind, footprintOnly, model, reviewed } = item;
    const rings = [item.ring,...item.holes];
    const registeredTree = kind === "tree" ? registered.get(scene+"/"+id) : undefined;
    const where = shares(rings);
    if (!where && !registeredTree) continue;
    if (registeredTree) {
      if (!compatible || !replacementTest(registeredTree.rings[0],registeredTree.rings.slice(1))(item.ring,item.holes)) continue;
      Object.assign(registeredTree,{
        label:item.canopyPatch ? "Canopy patch" : registeredTree.label,
        height:footprintOnly ? undefined : model.height_m, width:model.width_m, length:model.length_m,
        reference:item.vicmap, trial:boundStudy(comparisons.get(id),item,address),
        facts:objectFacts(item),
        notes:item.canopyPatch ? patchNote : footprintOnly ? "Partial crown. Only its visible outline can be assessed." : registeredTree.notes,
      });
      continue;
    }
    if (!where) continue;
    if (kind === "tree" && selectedScan && (where.stripShare ?? 0) < .1) continue;
    const surface = ["road","driveway","footpath","vegetation","pool","water"].includes(kind);
    const type = item.possibleFixture ? "roof_fixture" : kind;
    items.push({ ...where, key:"scan-"+scene+"-"+id, group:kind==="tree" ? "trees" : surface ? "ground" : "objects",
      scene, object:id, label:item.canopyPatch ? "Canopy patch" : OBJECT_TITLES[type], kind:type, rings, source:reviewed ? "Reviewed outline" : "Aerial estimate",
      height:!footprintOnly && model.height_m>0 && (!surface || type==="vegetation") ? model.height_m : undefined,
      width:model.width_m, length:model.length_m, reference:item.vicmap, facts:objectFacts(item),
      trial:kind==="tree" && compatible && scene === selectedScan.scene ? boundStudy(comparisons.get(id), item, address) : undefined,
      notes:item.canopyPatch ? patchNote : footprintOnly ? "Only the visible part is shown." : item.possibleFixture ? "This could be a vent or a small panel."
        : "The full outline is shown. It may extend beyond the site." });
  }
}
