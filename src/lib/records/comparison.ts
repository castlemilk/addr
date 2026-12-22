import type { PropertyRecord, Reading } from "./types";

export function matchedPeer(a:PropertyRecord,b:PropertyRecord) {
  const link=a.identity;
  const back=b.identity;
  return !!link?.groupId && link.state==="linked" && back?.state==="linked" &&
    link.peer?.uuid===b.address.uuid && back.peer?.uuid===a.address.uuid &&
    a.address.uuid!==b.address.uuid && link.groupId===back.groupId &&
    !!link.siteGroup && link.siteGroup===back.siteGroup;
}

export function sameMeasure(a:Reading,b:Reading) {
  return a.key===b.key && a.dimension===b.dimension && a.label===b.label && a.unit===b.unit && a.kind===b.kind;
}

// Match known property fields and opaque feature keys. Two "Garage 1" labels
// alone are never evidence of identity. Limit numeric noise to display precision.
export function compareReadings(a:PropertyRecord,b:PropertyRecord) {
  if (!matchedPeer(a,b)) throw new Error("The address association changed. Reload the property before comparing.");
  const other=new Map(b.readings.map(row=>[row.key,row]));
  return a.readings.flatMap(left=>{
    const right=other.get(left.key);
    if (!right || !sameMeasure(left,right)) return [];
    const both=left.original!=null && right.original!=null;
    const numeric=left.kind==="number" || left.kind==="integer";
    const delta=both && numeric ? Math.abs(Number(left.original)-Number(right.original)) : undefined;
    const difference=both && (delta===undefined ? left.original!==right.original :
      Math.round(Number(left.original)*1000)!==Math.round(Number(right.original)*1000));
    return [{left,right,difference,delta,both}];
  });
}
