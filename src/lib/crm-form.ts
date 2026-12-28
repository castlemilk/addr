import type { AddressMeta } from "@/gen/crm/v1/crm_pb";

const names={status:"Status",tags:"Tags",ownerName:"Owner name",ownerPhone:"Owner phone",ownerEmail:"Owner email",notes:"Notes"};
type Field=keyof typeof names;
export type MetaForm=Record<Field,string>;
const fields=Object.keys(names) as Field[];

export const emptyMeta:MetaForm={status:"",tags:"",ownerName:"",ownerPhone:"",ownerEmail:"",notes:""};
export function metaForm(meta?:Partial<AddressMeta>):MetaForm {
  return {status:meta?.status??"",tags:(meta?.tags??[]).join(", "),ownerName:meta?.ownerName??"",ownerPhone:meta?.ownerPhone??"",
    ownerEmail:meta?.ownerEmail??"",notes:meta?.notes??""};
}

/** Put what was typed over a newer copy of the record. `base` is the copy the typing started from. A field nobody typed in
 * takes the newer words. One changed on both sides keeps the typed words, is named, and stays on its old base until it's shown. */
export function rebase(base:MetaForm,typed:MetaForm,latest:MetaForm) {
  const form={...latest},next={...latest},clashes:Field[]=[];
  for (const field of fields) {
    if (typed[field]===base[field] || typed[field]===latest[field]) continue;
    form[field]=typed[field];
    if (latest[field]!==base[field]) { next[field]=base[field];clashes.push(field); }
  }
  return {form,base:next,clashes};
}

/** What closing the panel would lose, named, or nothing. */
export function unsaved(base:MetaForm,typed:MetaForm,place:Record<string,string>,placeBase:Record<string,string>) {
  const lost=[...fields.filter(f=>typed[f]!==base[f]).map(f=>names[f].toLowerCase()),...(Object.keys(place).some(k=>place[k]!==placeBase[k]) ? ["the place you were adding or editing"] : [])];
  return lost.length ? new Intl.ListFormat("en-AU",{type:"conjunction"}).format(lost) : "";
}

export function clashText(clashes:Field[],latest:MetaForm,by="Someone else") {
  return "Not saved. "+by+" changed this since you opened it. "+clashes.map(field=>names[field]+": "+(latest[field] ? "now “"+latest[field]+"”" : "now empty")).join(". ")+
    ". Your words are still here. Save again to replace "+(clashes.length>1 ? "those" : "that")+".";
}

const local=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",year:"numeric",hour:"numeric",minute:"2-digit",timeZone:"Australia/Melbourne"});
/** A saved time as Melbourne reads it. */
export function savedAt(value:string) {
  const at=new Date(value);
  return Number.isNaN(at.getTime()) ? value : local.format(at);
}
