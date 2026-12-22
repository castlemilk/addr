import { current, streetKey } from "../../src/lib/community/model";
import { resolvePlace } from "../../src/lib/community/places";
import { streetLabel } from "../../src/lib/suburbs/format";
import { snapshot } from "../../src/lib/suburbs/database";
import { councilsFor } from "../../src/lib/updates/scope";
import { australian, check, day, type Input } from "./normalize";

const council="LGA:24600";
export const permitTable="https://data.melbourne.vic.gov.au/explore/dataset/building-permits/table/";
export const permitFeed="https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/building-permits/records"+
  "?select=council_ref%2Cissue_date%2Caddress%2Cpermit_certificate_type&order_by=issue_date%20desc%2Ccouncil_ref%20desc&limit=100";

// This register also contains some works outside Melbourne. Require a unique
// locality + postcode inside the council. Never use an occupant, building name,
// free-text description or shared pin to infer an individual unit.
function target(address:string):{key:string;label:string;road?:string}|undefined {
  const match=/^(.+),\s*([^,]+?)\s+VIC\s+(\d{4})$/i.exec(address.trim());
  if (!match) return;
  const [,site,suburb,postcode]=match;
  const {db}=snapshot();
  const places=db.prepare(`SELECT sal FROM locality WHERE name=? AND state='VIC' AND
    EXISTS(SELECT 1 FROM json_each(summary,'$.postcodes') WHERE value=?)`).all(suburb.toLowerCase(),postcode);
  if (places.length!==1) return;
  const sal=String(places[0].sal);
  const {trail}=resolvePlace(sal);
  if (!councilsFor(trail).some(c=>c.scope.key===council)) return;
  const label=current(trail).label;
  const road=/(?:^|[ ,])(\d+[a-z]?(?:-\d+[a-z]?)?)\s+([^,0-9]+)$/i.exec(site.trim());
  if (!road) return {key:sal,label};
  const [,number,name]=road;
  const street=name.trim().toUpperCase();
  const display=/^[A-Z .'-]+ (STREET|ROAD|PLACE|BOULEVARD|LANE|SQUARE|AVENUE|PARADE|ESPLANADE|WAY|DRIVE|TERRACE)$/.test(street)
    ? streetLabel(street) : undefined;
  if (!db.prepare("SELECT 1 FROM address WHERE sal=? AND street=?").get(sal,street)) return {key:sal,label,road:display};
  const key=streetKey(sal,street);
  const unit=/^Unit\s+([A-Z0-9-]+),\s*(?:Level\s+\d+,\s*)?\d+[a-z]?\s+[^,]+$/i.exec(site);
  const plain=/^\d+[a-z]?\s+[^,]+$/i.test(site);
  if (!number.includes("-") && (unit || plain)) {
    const units=db.prepare("SELECT uuid,unit FROM address WHERE sal=? AND street=? AND number=?")
      .all(sal,street,number.toUpperCase());
    const candidates=unit ? units.filter(u=>u.unit===unit[1].toUpperCase()) : units;
    if (candidates.length===1 && (unit || !candidates[0].unit)) return {key:String(candidates[0].uuid),label,road:display};
  }
  return {key,label,road:display};
}

export function permits(body:string,today=australian.format(new Date())) {
  const {results}=JSON.parse(body);
  check(Array.isArray(results) && results.length>0 && results.length<=100,"Invalid building permit records");
  const events=new Map<string,Input>();
  let skipped=0;
  for (const row of results) {
    const {council_ref:reference,issue_date:issued,address,permit_certificate_type:type}=row;
    if (typeof address!=="string" || typeof reference!=="string" || !/^BP-[\d-]+(?:\/\d+)?$/.test(reference) ||
      !["Building Permit","Certificate of Final Inspection","Occupancy Permit"].includes(type) || !issued || day(issued)>today) {
      skipped++;continue;
    }
    const place=target(address);
    if (!place) { skipped++;continue; }
    const id=reference+" "+type;
    const title=type+(place.road ? " on "+place.road : " in "+place.label);
    const prior=events.get(id);
    if (prior) {
      if (prior.issuedOn===issued) {
        if (!prior.places!.includes(place.key)) prior.places!.push(place.key);
        if (prior.title!==title) prior.title=type+" at multiple addresses";
      }
      continue;
    }
    const params=new URLSearchParams({"refine.council_ref":reference,"refine.permit_certificate_type":type});
    events.set(id,{id,reference,title,category:"planning",match:"permit",places:[place.key],
      url:permitTable+"?"+params,issuedOn:issued});
  }
  check(events.size,"No eligible Melbourne permits");
  return {items:[...events.values()],skipped};
}
