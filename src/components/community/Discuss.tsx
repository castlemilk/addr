"use client";

import Link from "next/link";
import { useId } from "react";
import { MessagesSquare, Newspaper } from "lucide-react";
import { placeUrl, updatesUrl } from "@/lib/community/model";
import BriefLink from "../brief/BriefLink";
import { useRead } from "./client";

// Only a public location key goes into the discussion URL. Keep search terms,
// saved lists, report state and project assumptions on the originating page.
export default function Discuss({place,label,text=label,variant="su-button",requireKnown=false,includeUpdates=false,includeBrief=false}:{
  place:string;label:string;/** Fewer words to show, where the place is named right above. */text?:string;variant?:string;requireKnown?:boolean;includeUpdates?:boolean;includeBrief?:boolean;
}) {
  const {data}=useRead<{count:number}>("/api/community?"+new URLSearchParams({count:place}));
  const description=useId();
  if (requireKnown && !data) return null;
  const total=(data?.count??0).toLocaleString("en-AU");
  const detail=data?.count===1 ? "1 post" : total+" posts";
  return <><Link className={variant} prefetch={false} href={placeUrl(place)} aria-label={label}
    aria-describedby={data?.count ? description : undefined}>
    <MessagesSquare size={16}/>{text}
    {!!data?.count && <>
      <span aria-hidden title={detail}>({total})</span>
      <span id={description} className="sr-only">{detail}</span>
    </>}
  </Link>
  {includeBrief && <BriefLink place={place} className="local-brief-link"/>}
  {includeUpdates && <Link className={variant} prefetch={false} href={updatesUrl(place)}><Newspaper size={16}/>Updates</Link>}
  </>;
}
