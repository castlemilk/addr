import "../../suburbs.css";
import { notFound,redirect } from "next/navigation";
import { cache } from "react";
import { snapshot,suburbByCode,suburbBySlug } from "@/lib/suburbs/database";
import { isSal,locationPath } from "@/lib/suburbs/types";
import { suburbLandscape } from "@/lib/community/landscapes";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { Shell } from "@/components/suburbs/Common";
import PageNote from "@/components/shell/PageNote";
import Profile from "@/components/suburbs/Profile";

export const dynamic="force-dynamic";
type Context={params:Promise<{state:string;slug:string}>};
const find=cache((state:string,slug:string)=>{
  try {return isSal(slug) ? suburbByCode(snapshot().db,slug) : suburbBySlug(state,slug);}
  catch (error) {
    if (!(error instanceof EvidenceError && error.status===404)) return;
    // A saved place or a print can name a suburb this release leaves out. The list says so and has the rest.
    if (isSal(slug)) redirect("/suburbs?q="+slug);
    notFound();
  }
});

export async function generateMetadata({params}:Context) {
  const {state,slug}=await params;
  const s=find(state,slug);
  return {title:s ? s.name+" "+s.state+" · Suburb profile | addr" : "Suburb unavailable | addr"};
}

export default async function SuburbPage({params}:Context) {
  const {state,slug}=await params;
  const s=find(state,slug);
  // A link that only knows the ABS code still ends at the page's one address.
  if (s && isSal(slug)) redirect(locationPath(s));
  return s ? <Profile s={s} scene={suburbLandscape(snapshot().db,s)}/> :
    <Shell><main className="su-width"><PageNote art="map-and-compass" title="This suburb’s profile isn’t here yet" links={[["Find an address","/#search"],["Open the map","/map"],["Community","/community"]]}>
      <p>This copy of addr doesn’t have the national suburb register installed, so it can’t show the people, homes and planning here. The rest of addr works without it.</p></PageNote></main></Shell>;
}
