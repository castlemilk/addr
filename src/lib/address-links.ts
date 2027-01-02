import { explorerLink } from "./explorer/street";
import { historyLink } from "./history/links";

export type AddressTab="report"|"map"|"street"|"photos"|"tools";
/** The pages about one address, in the order of their tabs. `origin` is the list someone came from, kept on the way. */
export function addressTabs({id,uuid}:{id?:number;uuid:string},origin?:string|null):{tab:AddressTab;name:string;href:string}[] {
  const from=origin ? "?"+new URLSearchParams({origin}) : "",report="/reports/"+encodeURIComponent(uuid);
  return [{tab:"report",name:"Report",href:report+from},
    ...(id ? [{tab:"map" as const,name:"Map",href:"/map?"+new URLSearchParams({address:String(id),addressUuid:uuid})}] : []),
    {tab:"street",name:"Street",href:report+"/street"+from},
    ...(id ? [{tab:"photos" as const,name:"Photos",href:historyLink({id,uuid},origin)},
      {tab:"tools" as const,name:"Tools",href:explorerLink({id,uuid})+(origin ? "&"+new URLSearchParams({origin}) : "")}] : [])];
}
