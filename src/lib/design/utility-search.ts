import { DatabaseSync } from "node:sqlite";
import { propertyOperation } from "../property-links";
import { EvidenceError } from "../explorer/evidence-error";
import { insetGroup, type LineIndex, type LineMatch, type Release, type SiteQuery } from "../sites/types";
import { utilitySitePins, utilitySources, verifiedUtilities } from "./utilities";

type Inventory=NonNullable<Awaited<ReturnType<typeof verifiedUtilities>>>;
type Rows=Map<number,LineMatch>;
type Index={register:string;info:LineIndex;byLayer:Map<string,Rows>};

// The generated catalogue defines which provider line layers are searchable.
// A layer with zero intersections must still appear with its source details.
function load(db:DatabaseSync,inventory:Inventory,register:string,ids:readonly number[]):Index {
  const pins=utilitySitePins(db,register);
  if (pins.size!==ids.length || ids.some(id=>!pins.has(id))) throw Error("Unmatched utility outlines");
  const schema=propertyOperation("sites").parameters.find(p=>p.name==="utilityLayer")?.schema;
  if (!schema || !("enum" in schema) || !schema.enum?.length) throw Error("No utility line catalogue");
  const sources=utilitySources(db);
  const byLayer=new Map<string,Rows>();
  for (const layer of schema.enum) {
    if(typeof layer!=="string")throw Error("Invalid utility layer name");
    byLayer.set(layer,new Map());
  }

  // The exact positive-length intersections and inset tests were done in
  // MGA 2020 zone 55 at import. Never reclassify the simplified preview rings.
  const query=db.prepare(`SELECT layer,site_pfi,source_id,passes_inset FROM site_line_matches
    ORDER BY layer,site_pfi,passes_inset DESC,source_id`);
  for (const row of query.iterate()) {
    const rows=byLayer.get(String(row.layer)),id=Number(row.site_pfi);
    if (!rows || !pins.has(id) || !row.source_id) throw Error("Unknown utility line match");
    const hit=rows.get(id)??{lines:0,insetLines:pins.get(id) ? 0 : null,firstSourceId:String(row.source_id)};
    hit.lines++;
    if (hit.insetLines!=null && row.passes_inset===1) hit.insetLines++;
    rows.set(id,hit);
  }
  const options=Array.from(byLayer,([layer,rows])=>{
    const source=sources.find(s=>s.layer===layer);
    if (!source) throw Error("Unknown utility source");
    const {label,provider,url,sourceDate,credit,reuse,limitations}=source;
    let retainedSites=0,unavailableSites=0;
    for (const row of rows.values()) {
      if (row.insetLines==null) unavailableSites++;
      else if (row.insetLines) retainedSites++;
    }
    return {layer,label,provider,url,sourceDate,credit,reuse,limitations,sites:rows.size,retainedSites,unavailableSites};
  });
  return {register,byLayer,info:{sha256:inventory.digest,retrieved:inventory.retrieved,insetM:2,minLineM:1,options,
    note:"Local review only. Counts include mapped lines with positive length inside the whole site. The inset is a sensitivity check. Verify position, rights, dimensions and connections with the source."}};
}

let cached:Index|undefined;
export async function searchUtilityLines(release:Release,entries:readonly {id:number}[],q:SiteQuery) {
  if (!q.utilityLayer && q.overview!=="map") return;
  let index:Index|undefined;
  try {
    const inventory=await verifiedUtilities();
    if (inventory) {
      if (cached?.register!==release.register || cached.info.sha256!==inventory.digest) {
        const db=new DatabaseSync(inventory.file,{readOnly:true});
        try { cached=load(db,inventory,release.register,entries.map(e=>e.id)); }
        finally { db.close(); }
      }
      index=cached;
    }
  } catch (error) {
    if (q.utilityLayer) console.error("Cannot load the local utility crossings",error);
  }
  const rows=q.utilityLayer ? index?.byLayer.get(q.utilityLayer) : undefined;
  if (q.utilityLayer && !rows) throw new EvidenceError(422,
    "Local utility crossings are unavailable. Clear the utility layer to see other sites.");
  if (q.utilityDigest!=null && q.utilityDigest!==index?.info.sha256) {
    throw new EvidenceError(422,"The local utility file changed. Restart this selection.");
  }
  if (!index) return;
  return {info:index.info,rows:q.utilityInset && rows ? new Map([...rows].filter(([,r])=>insetGroup(r)===q.utilityInset)) : rows};
}
