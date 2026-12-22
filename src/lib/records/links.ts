import { createHash } from "node:crypto";
import { statSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { geoFile, type Address } from "../geo-engine";
import { checkPin } from "../pin-check";
import { localRegisterFile } from "../register-files";
import { fingerprint, siteGroup } from "./identity";
import type { Identity, RecordAddress } from "./types";

// The local register and Vicmap allocate numeric IDs independently. The
// register builder has already rejected ambiguous unit and name matches.
// Revalidate the current records, titles, polygons and both pins on read.
const files = () => [path.resolve("data/property-register/mooroolbark/current.sqlite"),
  localRegisterFile(),geoFile];

export function fileStamp(paths:string[]) {
  return fingerprint(paths.map(file=>{
    const {dev,ino,size,ctimeMs}=statSync(file);
    return [file,dev,ino,size,ctimeMs];
  }));
}

type Candidate = {
  uuid:string; id:number; name:string; lat:number; lon:number; reason:string;
  pfi:number|null; peer:string|null; title:string|null; north:number; east:number;
  uniqueAddress:number; exact:number; geometry:string|null; districtGeometry:string|null;
};

export type LinkEntry = { identity:Identity; address:RecordAddress; surfaceKey?:string };
export type LinkIndex = Map<string,LinkEntry>;

function single(uuid:string,reason:string,state="single"):Identity {
  return {groupId:fingerprint(["address",uuid]),state,reason};
}

function accept(row:Candidate) {
  if (row.reason!=="name_and_property") return row.reason==="linked" ? "source_mismatch" : row.reason;
  if (!row.uniqueAddress) return "ambiguous_link";
  if (!row.exact || !row.peer || !row.title || !row.pfi) return "source_mismatch";
  if (!row.geometry || row.geometry!==row.districtGeometry) return "different_site";
  const site=JSON.parse(row.geometry);
  if (checkPin(row,[site])?.relation!=="inside" ||
    checkPin({lat:row.north,lon:row.east},[site])?.relation!=="inside") return "pin_review";
  return "linked";
}

export function readLinks([district,local,geo]=files()) {
  const db=new DatabaseSync(district,{readOnly:true});
  const result:LinkIndex=new Map();
  try {
    db.prepare("ATTACH DATABASE ? AS local").run(local);
    db.prepare("ATTACH DATABASE ? AS geo").run(geo);
    const candidates = db.prepare(`SELECT k.local_uuid uuid,k.local_id id,k.full_address name,k.lat,k.lon,k.reason,
      o.pfi,r.uuid peer,r.full_address title,r.lat north,r.lon east,s.geometry,t.geometry districtGeometry,
      (SELECT count(*) FROM local_link other WHERE other.pfi=k.pfi)=1 AS uniqueAddress,
      (a.id=k.local_id AND a.full_address=k.full_address AND a.lat=k.lat AND a.lon=k.lon AND
       x.address_id=k.local_id AND x.full_address=k.full_address AND x.lat=k.lat AND x.lon=k.lon AND
       a.state='VIC' AND x.state=a.state AND r.state=a.state AND a.postcode='3138' AND
       a.suburb='MOOROOLBARK' AND x.suburb=a.suburb AND r.suburb=a.suburb AND
       a.number=o.number AND a.street=o.street AND COALESCE(a.unit,'')=COALESCE(o.unit,'') AND
       r.uuid='vicmap-addr-'||o.pfi AND r.full_address=o.title AND o.active AND o.numbered AND o.inside_boundary AND
       json_array_length(x.property_ids)=1 AND json_array_length(r.property_ids)=1 AND
       json_extract(x.property_ids,'$[0]')=o.government_property AND
       json_extract(r.property_ids,'$[0]')=o.government_property) AS exact
      FROM local_link k
      LEFT JOIN geo.addresses a ON a.uuid=k.local_uuid
      LEFT JOIN local.record x ON x.uuid=k.local_uuid
      LEFT JOIN official o ON o.pfi=k.pfi
      LEFT JOIN record r ON r.address_id=o.pfi
      LEFT JOIN local.property p ON p.id=o.government_property LEFT JOIN local.surface s ON s.id=p.surface
      LEFT JOIN property q ON q.id=o.government_property LEFT JOIN surface t ON t.id=q.surface`);
    for (const value of candidates.iterate()) {
      const row=value as unknown as Candidate;
      const {uuid,id,name,lat,lon}=row;
      const address={uuid,id,name,lat,lon,suburb:"MOOROOLBARK",state:"VIC",postcode:"3138"};
      const reason=accept(row);
      if (reason!=="linked") {
        result.set(uuid,{address,identity:single(uuid,reason,"review")});
        continue;
      }
      const peer={...address,uuid:row.peer!,id:row.pfi!,name:row.title!,lat:row.north,lon:row.east};
      const surfaceKey=createHash("sha256").update(row.geometry!).digest("hex");
      const identity={groupId:fingerprint(["matched",uuid,peer.uuid,surfaceKey]),state:"linked",
        reason:row.reason,siteGroup:siteGroup(surfaceKey)};
      result.set(uuid,{address,surfaceKey,identity:{...identity,peer}});
      result.set(peer.uuid,{address:peer,surfaceKey,identity:{...identity,peer:address}});
    }
    return result;
  } finally {db.close();}
}

let cached:{stamp:string;entries:LinkIndex}|undefined;
export function links() {
  const stamp=fileStamp(files());
  if (cached?.stamp===stamp) return cached.entries;
  const entries=readLinks();
  if (stamp!==fileStamp(files())) throw new Error("Address sources changed during comparison.");
  cached={stamp,entries};
  return entries;
}

type IdentityPin=Pick<RecordAddress,"id"|"name"|"lat"|"lon"|"uuid"> & {status?:string};

export function identityFor(a:IdentityPin,entries?:LinkIndex,surfaceKey?:string) {
  const found=entries?.get(a.uuid);
  // The register tests containment against the full original lot. A unique
  // name alone cannot establish which parcel a fieldworker should visit.
  if (a.status==="address_point_outside" && found?.identity.state!=="review") {
    return single(a.uuid,"address_point_outside","review");
  }
  if (!found) return single(a.uuid,"one_register");
  const {identity,address}=found;
  if (a.id!==address.id || a.name!==address.name || a.lat!==address.lat || a.lon!==address.lon ||
    (surfaceKey!==undefined && found.surfaceKey && found.surfaceKey!==surfaceKey)) {
    return single(a.uuid,"source_mismatch","review");
  }
  return identity;
}

export function propertyIdentity(address:Address,surfaceKey?:string,status?:string):Identity {
  let identity:Identity;
  try {
    const index=address.state==="VIC" && address.suburb?.toUpperCase()==="MOOROOLBARK" ? links() : undefined;
    identity=identityFor({...address,name:address.full_address,status},index,surfaceKey ?? "");
  } catch {identity=single(address.uuid,"register_unavailable","unavailable");}
  return {...identity,siteGroup:surfaceKey ? siteGroup(surfaceKey) : undefined};
}
