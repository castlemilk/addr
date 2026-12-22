import { propertyPath } from "../property-links";
import { loadRecord } from "./client";
import { matchedPeer } from "./comparison";
import { matchesSource } from "./snapshot";
import type { Application, FieldCheck, PropertyRecord, Reading } from "./types";

export type XYZ=[number,number,number];
export type ReviewModel={
  uuid:string; source:string; sourceVersion:string; profile:string;
  origin:{lat:number;lon:number}; eaveHeightM:number; trialHeightM?:number;
  points:XYZ[]; groups:{roof:number[];walls:number[];base:number[]};
  measurements:{peakM:number;planM2:number;surfaceM2:number;volumeM3:number;pitchDegrees:number};
};

export async function readModel(uuid:string,field:Reading|undefined,signal:AbortSignal,trial?:number) {
  const params=trial==null ? "original=true" : "trialHeightM="+encodeURIComponent(String(trial));
  const result=await fetch(propertyPath("model",uuid)+"?"+params,{signal,cache:"no-store"});
  if (!result.ok) {
    const reason=await result.json().catch(()=>({}));
    throw new Error(reason.message || "The 3D model could not be loaded.");
  }
  const data:ReviewModel=await result.json();
  if (data.uuid!==uuid || !data.measurements || !data.groups || !data.points?.length ||
    data.points.some(p=>!Array.isArray(p) || p.length!==3 || !p.every(Number.isFinite)) ||
    [data.groups.roof,data.groups.walls,data.groups.base].some(g=>!g?.length || g.length%3 ||
      g.some(i=>!Number.isSafeInteger(i) || i<0 || i>=data.points.length))) {
    throw new Error("No valid closed 3D model was returned.");
  }
  if (field && (data.sourceVersion!==field.version || (trial==null && field.original!=null &&
    Math.abs(data.measurements.peakM-Number(field.original))>1e-6))) {
    throw new Error("The roof changed. Reload the address before comparing.");
  }
  if (trial!=null && (trial!==data.trialHeightM || Math.abs(data.measurements.peakM-trial)>1e-6)) {
    throw new Error("This service did not return the requested height preview.");
  }
  return data;
}

export const heightField=(record:PropertyRecord)=>record.readings.find(row=>row.key==="roof.height");

export async function readPartner(record:PropertyRecord,signal:AbortSignal) {
  const uuid=record.identity?.peer?.uuid;
  if (!uuid) throw new Error("No exact register match.");
  const other=await loadRecord(uuid,signal,false,true,"roofs");
  if (!matchedPeer(record,other)) throw new Error("The register link changed. Reload before comparing.");
  return other;
}

export async function checkApplication(record:PropertyRecord,field:Reading,item:FieldCheck,peer:PropertyRecord|undefined,signal:AbortSignal) {
  const uuid=record.address.uuid;
  const latest=await loadRecord(uuid,signal,false,true,field.dimension);
  const row=latest.readings.find(r=>r.key===field.key && r.version===field.version);
  if (latest.address.uuid!==uuid || !row || !matchesSource(latest.address,row,item.source)) {
    throw new Error("The source changed. Reload the property and compare before applying.");
  }
  if (latest.fieldwork!=="connected" || row.reviewed?.revision!==item.revision || row.applied ||
    row.reviewed.confirmed || row.reviewed.value!==item.metadata.value || row.reviewed.method!==item.metadata.method ||
    row.reviewed.observedOn!==item.metadata.observedOn) {
    throw new Error("addr could not verify this exact shared approval. Refresh both records before applying.");
  }
  const application:Application={approvedRevision:item.revision};
  if (field.key==="roof.height") {
    const value=Number(item.metadata.value);
    await readModel(uuid,row,signal,value);
    if (peer) {
      const other=await readPartner(latest,signal);
      const partner=heightField(other);
      if (peer.address.uuid!==other.address.uuid || peer.identity?.groupId!==other.identity?.groupId ||
        !partner || partner.version!==heightField(peer)?.version || partner.original==null ||
        partner.reviewed || other.fieldwork!=="connected") {
        throw new Error("The linked roof changed or has its own check. Review the two sources separately.");
      }
      await readModel(other.address.uuid,partner,signal,value);
      application.peerUuid=other.address.uuid;
      application.peerVersion=partner.version;
      application.groupId=other.identity!.groupId;
    }
  }
  return application;
}
