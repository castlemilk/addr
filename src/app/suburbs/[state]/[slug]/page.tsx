import { notFound } from "next/navigation";
import { cache } from "react";
import { snapshot,suburbBySlug } from "@/lib/suburbs/database";
import { suburbLandscape } from "@/lib/community/landscapes";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { Shell } from "@/components/suburbs/Common";
import PageNote from "@/components/shell/PageNote";
import Profile from "@/components/suburbs/Profile";
import "../../suburbs.css";

export const dynamic="force-dynamic";
type Context={params:Promise<{state:string;slug:string}>};
const find=cache((state:string,slug:string)=>{
  try {return suburbBySlug(state,slug);}
  catch (error) {if (error instanceof EvidenceError && error.status===404) notFound();}
});

export async function generateMetadata({params}:Context) {
  const {state,slug}=await params;
  const s=find(state,slug);
  return {title:s ? s.name+" "+s.state+" · Suburb profile | addr" : "Suburb unavailable | addr"};
}

export default async function SuburbPage({params}:Context) {
  const {state,slug}=await params;
  const s=find(state,slug);
  return s ? <Profile s={s} scene={suburbLandscape(snapshot().db,s)}/> :
    <Shell><main className="su-width"><PageNote art="map-and-compass" title="This suburb’s profile isn’t here yet" links={[["Find an address","/#search"],["Open the map","/map"],["Community","/community"]]}>
      <p>This copy of addr doesn’t have the national suburb register installed, so it can’t show the people, homes and planning here. The rest of addr works without it.</p></PageNote></main></Shell>;
}
