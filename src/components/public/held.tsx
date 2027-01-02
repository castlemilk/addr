import { useRead } from "../community/client";
import FromAbove from "../above/FromAbove";
import Rungs from "../views/Rungs";
import { SCANNED,ladder } from "@/lib/scan/ladder";

// The parts of the suburb and brief pages that the public site leaves out. A public build swaps in held.public.tsx, so
// none of this code is in it.
export { default as AddressSearch } from "../property/AddressSearch";
export { default as Discuss } from "../community/Discuss";
export { ForSale } from "../homes/Parts";
export { default as Properties } from "../suburbs/Properties";

/** How many posts a place has, once they are read. */
export const usePosts=(place:string)=>useRead<{count:number}>("/api/community?"+new URLSearchParams({count:place})).data?.count;

/** Links up to the street and down to the roof, for the one suburb that has a full scan. */
export const Ladder=({sal}:{sal:string})=>sal===SCANNED ? <Rungs steps={ladder} at={1}/> : null;
export const Above=({sal}:{sal:string})=>sal===SCANNED ? <FromAbove/> : null;
