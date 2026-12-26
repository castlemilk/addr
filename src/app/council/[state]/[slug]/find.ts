import { notFound } from "next/navigation";
import { cache } from "react";
import { council } from "@/lib/council/read";
import { EvidenceError } from "@/lib/explorer/evidence-error";

/** The council at an address, read once for the page and its title. */
export const find=cache((state:string,slug:string)=>{
  try {return council(state,slug);}
  catch (error) {if (error instanceof EvidenceError && error.status===404) notFound();}
});
