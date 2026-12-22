import { createHash } from "node:crypto";
import type { Item } from "../explorer/types";

export function fingerprint(value: unknown) {
  return createHash("sha256").update(JSON.stringify(value)).digest("hex").slice(0,32);
}

// Both registers use a hash of the original outline, including holes and
// detached parts. Never compare their local numeric surface IDs.
export function siteGroup(key:string) {
  return fingerprint(["site",key]);
}

// A label or a row number is not unique for repeated features. Both the
// Explorer inspector and the public record use the same opaque feature key.
export function featureIdentity(item: Item) {
  const dimension = item.kind === "building" ? "buildings" : item.group === "survey" ? "trees" :
    item.group === "lot" ? "land" : item.group;
  const prefix = item.kind === "primary" ? "roof" : dimension+"."+fingerprint([item.group,item.kind,item.key]).slice(0,20);
  return {dimension,prefix} as const;
}
