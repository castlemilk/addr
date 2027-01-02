"use client";

import type { ReactNode } from "react";
import Link from "next/link";
import { Bookmark,BookmarkCheck,ChevronLeft } from "lucide-react";
import { addressTabs,type AddressTab } from "@/lib/address-links";
import { useEvidence } from "@/lib/evidence-client";
import { addressParts,nice } from "@/lib/explorer/display";
import { returnToSuburb } from "@/lib/suburbs/links";
import type { Suburb } from "@/lib/suburbs/types";
import { useShortlist } from "../suburbs/Saved";
import ui from "./addresstop.module.css";

type Place=Pick<Suburb,"name"|"state"|"slug">;
type Known={id:number;uuid:string;full_address:string;suburb?:string|null;state?:string|null;postcode?:string|null};
type Top={address:Known;locality?:Place};

/** The same top on the report, the map, the street, the photos and the tools of one address, so moving between them is one
 * press and the address never goes. A page that already holds the address passes it. The rest read only its name. */
export default function AddressTop({at,uuid,id,known,suburb,origin,map,slim=false,children}:{
  at:AddressTab;uuid?:string;id?:number|string;known?:Known;suburb?:Place;origin?:string|null;
  /** Where the map opens, when it should open with a layer on. */map?:string;/** Over a map, which needs the room. */slim?:boolean;children?:ReactNode;
}) {
  const ask=new URLSearchParams({...(id!=null && {address:String(id)}),...(uuid && {addressUuid:uuid})});
  const read=useEvidence<Top>(known && suburb || (id==null && !uuid && !known) ? undefined : "/api/address/top?"+(known ? new URLSearchParams({address:String(known.id),addressUuid:known.uuid}) : ask));
  const address=known ?? read.data?.address,locality=suburb ?? read.data?.locality;
  const {street,place}=address ? addressParts(address.full_address) : {street:"",place:""};
  const where=place || [address?.suburb && nice(address.suburb),address?.state,address?.postcode].filter(Boolean).join(" ");
  const key=address?.uuid ?? uuid,number=address?.id ?? (id!=null ? Number(id) : undefined);
  const {items,toggle,error}=useShortlist(),saved=items.some(item=>item.id===key);
  return <header className={"address-top "+ui.top} data-slim={slim}>
    <div className={ui.who}>
      <div className={ui.back}>{locality ? <Link href={returnToSuburb(locality,key!,origin ?? null)} prefetch={false}><ChevronLeft size={17} aria-hidden/>{locality.name}</Link> :
        <Link href="/suburbs" prefetch={false}><ChevronLeft size={17} aria-hidden/>Suburbs</Link>}</div>
      <div className={ui.name} aria-live="polite" aria-atomic="true"><h1 title={address?.full_address}>{street || (read.error ? "Address unavailable" : "Opening the address…")}</h1>{where && <p>{where}</p>}</div>
      {address && <button type="button" className={ui.save} title="Saved only in this browser" aria-pressed={saved} aria-label={saved ? "Saved" : "Save property"}
        onClick={()=>toggle({kind:"address",id:address.uuid,label:street+", "+where})}>
        {saved ? <BookmarkCheck size={19} aria-hidden/> : <Bookmark size={19} aria-hidden/>}<span>{saved ? "Saved" : "Save property"}</span></button>}
      {error && <p role="alert">{error}</p>}
      {children && <div className={ui.more}>{children}</div>}
    </div>
    {key && <nav className={ui.tabs} aria-label="This address">{addressTabs({id:number,uuid:key},origin).map(({tab,name,href})=>
      <Link key={tab} href={tab==="map" && map ? map : href} prefetch={false} aria-current={tab===at ? "page" : undefined}>{name}</Link>)}</nav>}
  </header>;
}
