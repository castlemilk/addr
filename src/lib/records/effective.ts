import { addressByKey } from "../address-details";
import { mainRoof, propertyContext, type PropertyContext } from "../explorer/property";
import type { Metric } from "../explorer/types";
import type { PropertyRoof } from "../property-roof";
import { applicationEffect, withRoofHeight } from "./application";
import { sourceReadings } from "./fields";
import { featureIdentity } from "./identity";
import { propertyIdentity } from "./links";
import { approvedItems, publicReview } from "./reviews";
import type { Applied, FieldCheck, Identity, Reading, RecordAddress, Review } from "./types";

export function recordAddress({data:{address}}:PropertyContext):RecordAddress {
  const {uuid,id,full_address:name,lon,lat,suburb,state,postcode}=address;
  return {id,uuid,name,lon,lat,suburb:suburb ?? "",state:state ?? "",postcode:postcode ?? ""};
}

type Source={context:PropertyContext; address:RecordAddress; fields:Reading[]};
type Change={row:Reading; applied:Applied; review:Review; roof?:PropertyRoof};

async function linkedSource(primary:Source,identity:Identity,signal:AbortSignal):Promise<Source|undefined> {
  if (identity.state!=="linked" || !identity.peer) return;
  const match=addressByKey(identity.peer.uuid);
  if ("error" in match) return;
  const context=await propertyContext(match.address,signal,match.district);
  const back=propertyIdentity(match.address,context.surfaceKey,context.data.status);
  if (back.state!=="linked" || back.peer?.uuid!==primary.address.uuid || back.groupId!==identity.groupId) return;
  const address=recordAddress(context);
  return {context,address,fields:sourceReadings(address,context)};
}

// Validate both versions in both directions, even on a request for just one
// model. Moving a pin or losing a link must suspend the entire paired change.
function resolveChange(target:Source,item:FieldCheck,identity:Identity,peer?:Source):Change|undefined {
  const app=item.metadata?.application;
  if (!app || !Number.isSafeInteger(app.approvedRevision) || app.approvedRevision<2 ||
    app.approvedRevision>=item.revision || item.metadata.action!=="correct" ||
    !Array.isArray(item.tags) || !item.tags.includes("applied:"+target.address.uuid)) return;
  const sourceUuid=item.source?.uuid;
  const same=target.address.uuid===sourceUuid;
  const from=same ? target : peer;
  if (!from || from.address.uuid!==sourceUuid) return;
  const field=from.fields.find(row=>row.version===item.source.version);
  if (!field) return;
  const review=publicReview(from.address,field,item);
  if (!review) return;
  const {value,revision,method,observedOn}=review;
  const {key,unit,version:sourceVersion}=field;
  const effect=applicationEffect(field,value);
  const paired=Object.keys(app).length!==1;
  let row=field;
  if (paired) {
    const other=same ? peer : target;
    if (!peer || !other || effect!=="roof" || Object.keys(app).length!==4 ||
      identity.groupId!==app.groupId || app.peerUuid!==other.address.uuid ||
      !item.tags.includes("applied:"+app.peerUuid) || !item.tags.includes("applied:"+sourceUuid)) return;
    const partner=other.fields.find(r=>r.key===key && r.version===app.peerVersion);
    if (!partner || partner.reviewed) return;
    if (!same) row=partner;
  } else if (!same) return;
  const applied={key,value,unit,sourceUuid,sourceVersion,revision,method,observedOn,effect};
  if (effect!=="roof") return {row,applied,review};
  function shape(input:Source) {
    const reading=input.fields.find(r=>r.key===key);
    if (!input.context.selected || reading?.original==null || reading.unit!=="m") return;
    return withRoofHeight(input.context.selected,Number(value),Number(reading.original));
  }
  const roof=shape(target);
  if (!roof || (paired && (!peer || !shape(peer)))) return;
  return {row,applied,roof,review:same ? review : {...review,geometry:undefined}};
}

export const offlineWarning="Fieldwork could not be reached. Showing original values.";
export const suspendedWarning="A saved correction could not be matched to current evidence. Its original reading is shown.";

export async function resolveApplications(source:Source,items:FieldCheck[],identity:Identity,signal:AbortSignal) {
  const changes=new Map<string,Change>();
  const refused=new Set<string>();
  const paired=items.some(item=>item.metadata?.application?.peerUuid);
  let peer:Source|undefined;
  if (paired) {
    try {peer=await linkedSource(source,identity,signal);}
    catch {signal.throwIfAborted();}
  }
  for (const item of items) {
    const change=resolveChange(source,item,identity,peer);
    if (!change) continue;
    const {key}=change.row;
    if (changes.has(key)) refused.add(key);
    changes.set(key,change);
  }
  for (const key of refused) changes.delete(key);
  return [...changes.values()];
}

export function changeRoof(input:PropertyContext,roof:PropertyRoof,trial=false):PropertyContext {
  const data={...input.data};
  const updated=mainRoof(data.address,roof)!;
  updated.notes=(trial ? "Preview only. " : "")+"The peak shifts the eaves and roof together. The outline and pitch are unchanged.";
  data.items=data.items.map(i=>i.kind==="primary" ? updated : i);
  if (data.studio) data.studio={...data.studio,site:{...data.studio.site,
    building:roof.building,source:roof.source,aerial:roof.aerial?.building===roof.building ? roof.aerial : undefined}};
  return {...input,data,selected:roof};
}

// The context is request-local. Copy every edited branch to keep source
// snapshots, cached roofs, comparison datasets and subsequent reads pristine.
export async function effectiveContext(input:PropertyContext,signal:AbortSignal):Promise<PropertyContext> {
  const address=recordAddress(input);
  const {state,items}=await approvedItems(address.uuid,signal,"applied");
  if (!items.length && state!=="unavailable") return input;
  const data={...input.data,warnings:[...input.data.warnings],metrics:{...input.data.metrics}};
  const result={...input,data};
  if (state==="unavailable") {
    data.warnings.push(offlineWarning);
    return result;
  }
  const fields=sourceReadings(address,input);
  const identity=propertyIdentity(data.address,input.surfaceKey,data.status);
  // Extended studies and reference readings are record-only. They are bound
  // and exposed by readPropertyRecord, where the complete sources are loaded.
  const relevant=items.filter(i=>fields.some(row=>row.key===i.source?.key));
  const changes=await resolveApplications({context:input,address,fields},relevant,identity,signal);
  if (changes.length!==relevant.length) data.warnings.push(suspendedWarning);
  data.applied=changes.map(c=>c.applied);
  for (const {applied} of changes) {
    const {key,value,effect}=applied;
    if (effect==="metric") {
      data.metrics[key.slice(7) as Metric]=Number(value);
    } else if (effect==="feature") {
      data.items=data.items.map(i=>featureIdentity(i).prefix+".height"===key
        ? {...i,height:Number(value),source:i.source+" · Fieldwork height"} : i);
    }
  }
  const roof=changes.find(change=>change.roof)?.roof;
  return roof ? changeRoof(result,roof) : result;
}
