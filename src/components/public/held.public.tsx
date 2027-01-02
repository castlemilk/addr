import Link from "next/link";
import { Newspaper } from "lucide-react";
import { updatesUrl } from "@/lib/community/model";
import type * as Held from "./held";

export { default as AddressSearch } from "./PlaceSearch";

/** Community is closed on the public site. Its button leads to the news for the same place. */
export const Discuss=({place,variant="su-button"}:Parameters<typeof Held.Discuss>[0])=>
  <Link className={variant} prefetch={false} href={updatesUrl(place)}><Newspaper size={16}/>News</Link>;

export const usePosts:typeof Held.usePosts=()=>undefined;
const nothing=()=>null;
export const ForSale:(props:Parameters<typeof Held.ForSale>[0])=>null=nothing;
export const Properties:(props:Parameters<typeof Held.Properties>[0])=>null=nothing;
export const Ladder:(props:Parameters<typeof Held.Ladder>[0])=>null=nothing;
export const Above:(props:Parameters<typeof Held.Above>[0])=>null=nothing;
