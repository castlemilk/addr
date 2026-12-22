import { matchesSource } from "./snapshot";
import { checkId, type FieldCheck, type PropertyRecord, type Reading } from "./types";

// The queue requests both sides without geometry. A reading's version still
// binds the original shape. In the editor compare the full documents as well.
export function indexChecks(record:PropertyRecord, checks:FieldCheck[]) {
  const fields = new Map(record.readings.map(r=>[checkId(r),r]));
  const current = new Map<string,FieldCheck>();
  const outdated:FieldCheck[] = [];
  const conflicts = new Set<string>();
  for (const check of checks) {
    const reading = fields.get(check.id);
    if (reading && matchesSource(record.address,reading,check.source)) current.set(check.id,check);
    else {
      outdated.push(check);
      if (reading) conflicts.add(check.id);
    }
  }
  return {current,outdated,conflicts};
}

// A zero or a negative answer is a value. An approved flag is still a flag.
// Private human observations count here in Fieldwork, independent of sharing.
export function hasGap(row:Reading, current:Map<string,FieldCheck>) {
  if (row.original != null) return false;
  const check = current.get(checkId(row));
  return check?.status!=="approved" || check.tags.includes("flag");
}

export type AddressCoverage = {
  address:Pick<PropertyRecord["address"],"uuid"|"name">;
  groups:{id:string;name:string;source:number;filled:number;open:number}[];
};

export function addressCoverage(record:PropertyRecord,current:Map<string,FieldCheck>):AddressCoverage {
  const groups = new Map(record.dimensions.map(({id,name})=>[id,{id,name,source:0,filled:0,open:0}]));
  for (const row of record.readings) {
    const group = groups.get(row.dimension);
    if (!group) throw new Error("Unknown dimension in this property record.");
    if (row.original!=null) group.source++;
    else if (hasGap(row,current)) group.open++;
    else group.filled++;
  }
  const {uuid,name} = record.address;
  return {address:{uuid,name},groups:[...groups.values()]};
}

export function coverageTotals(records:AddressCoverage[]) {
  const groups = new Map<string,AddressCoverage["groups"][number] & {addresses:{uuid:string;name:string;count:number}[]}>();
  for (const {address,groups:counts} of records) {
    for (const {id,name,source,filled,open} of counts) {
      if (!groups.has(id)) groups.set(id,{id,name,source:0,filled:0,open:0,addresses:[]});
      const total = groups.get(id)!;
      total.source+=source;
      total.filled+=filled;
      total.open+=open;
      if (open) total.addresses.push({...address,count:open});
    }
  }
  return [...groups.values()].sort((a,b)=>b.open-a.open);
}
