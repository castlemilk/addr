import type { AddressEnrichment, EnrichmentStructure } from "../address-enrichment";
import type { SavedFact } from "../explorer/types";
import { fingerprint } from "./identity";

// An earlier scan may contain several garages or covers at the same address.
// Use the source object's identity, never its position, label or measured area.
// Legacy hints without object IDs only have a content fingerprint to fall back on.
export function savedAnalysisFacts(doc:AddressEnrichment):SavedFact[] {
  const facts:SavedFact[] = [];
  if (doc.computed_at) facts.push({recordKey:"saved.analysis-date",name:"Analysis date",value:doc.computed_at.slice(0,10)});
  if (doc.primary_roof?.area_m2 != null) facts.push({recordKey:"saved.saved-scan-roof",name:"Saved scan roof",value:doc.primary_roof.area_m2,unit:"m²"});
  if (doc.solar.count > 0) facts.push(
    {recordKey:"saved.solar-detections",name:"Solar detections",value:doc.solar.count},
    {recordKey:"saved.solar-area",name:"Solar area",value:doc.solar.area_m2,unit:"m²"});
  if (doc.pool.present != null) facts.push({recordKey:"saved.pool-signal",name:"Pool signal",value:doc.pool.present ? "Possible" : "None detected"});

  const groups = new Map<string, {key:string;structure:EnrichmentStructure}[]>();
  const counts = new Map<string,number>();
  for (const structure of doc.structures) {
    const {scene_id,object_id,sub_kind,area_m2} = structure;
    const token = fingerprint(scene_id && object_id ? [scene_id,object_id] : [scene_id,object_id,sub_kind,area_m2]).slice(0,20);
    const repeat = counts.get(token) ?? 0;
    counts.set(token,repeat+1);
    const key = "saved.structure."+token+(repeat ? "."+repeat : "");
    const label = sub_kind.replaceAll("-"," ");
    const group = groups.get(label) ?? [];
    group.push({key,structure});
    groups.set(label,group);
  }
  for (const [label,group] of groups) {
    group.sort((a,b)=>a.key.localeCompare(b.key));
    group.forEach(({key,structure},i)=>{
      const area = structure.area_m2;
      const name = label[0].toUpperCase()+label.slice(1)+(group.length>1 ? " "+(i+1) : "");
      facts.push({recordKey:key,name,value:area ?? "Possible",unit:area!=null ? "m²" : ""});
    });
  }
  return facts;
}
