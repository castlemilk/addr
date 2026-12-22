import { pinDistance, pinPosition } from "@/lib/address-matches";
import type { ReactNode } from "react";
import { ArrowUpRight, MapPinOff } from "lucide-react";
import { mapLink } from "@/lib/explorer/display";
import { explorerLink } from "@/lib/explorer/street";
import type { Address } from "@/lib/geo-engine";
import type { SitePinCheck } from "@/lib/pin-check";
import type { NearbyComparison } from "@/lib/surroundings";
import { contextStyle, groups } from "@/lib/surroundings-view";
import styles from "./PinCheck.module.css";

export function PinToggle({check,visible,toggle}:{check:SitePinCheck;visible:boolean;toggle:()=>void}) {
  return <label className={styles.toggle}>
    <input type="checkbox" name="pin_distance" checked={visible} onChange={toggle}/>
    {check.relation==="outside" ? check.vicmapAlternative ? "Compare pins" : "Show distance"
      : pinPosition(check)}
  </label>;
}

const columns=[["localOnly","Local only"],["shared","Both"],["vicmapOnly","Vicmap only"]] as const;

function PinSearch({search}:{search:NearbyComparison}) {
  const shared=search.shared.length;
  return <details className={styles.comparison} data-pin-search="">
    <summary>Within {search.radiusM} m · {shared} {shared===1 ? "record" : "records"} in both searches</summary>
    <table>
      <caption>Local pin {search.localOnly.length+shared} · Vicmap pin {search.vicmapOnly.length+shared}</caption>
      <thead><tr><th scope="col">Records</th>
        {columns.map(([key,label])=><th key={key} scope="col">{label}</th>)}
      </tr></thead>
      <tbody>{groups.map(group=>{
        const {name,layer}=contextStyle[group];
        return <tr key={group}><th scope="row">{name}</th>
          {columns.map(([key])=><td key={key}>{search[key].filter(id=>id.startsWith(layer+".")).length}</td>)}
        </tr>;
      })}</tbody>
      <tfoot><tr><th scope="row">Total</th>
        {columns.map(([key])=><td key={key}>{search[key].length}</td>)}
      </tr></tfoot>
    </table>
    <p>Each search starts at its own pin. A shared record can be a long road or a parcel that reaches both circles.</p>
  </details>;
}

export function PinWarning({check,address,map,nearby,compare,toggle}:{
  check?:SitePinCheck;address:Address;map?:boolean;nearby?:boolean;compare?:boolean;toggle?:ReactNode;
}) {
  if (check?.relation!=="outside") return null;
  const other=check.vicmapAlternative;
  const pin=other?.address;
  const link=pin && (map ? mapLink({address:pin})+(compare ? "&surroundings=all" : "")
    : explorerLink(pin)+(nearby ? "&nearby=1&siteOutline=1" : ""));
  return <aside className={styles.warning} aria-label="Address pin position" data-pin-check="outside">
    <MapPinOff size={18} aria-hidden/>
    <div>
      <strong>Address pin is {pinDistance(check.edgeDistanceM)} outside the registered site</strong>
      <p>Nearby searches use this pin.{check.edgeDistanceM<1 && " Small gaps can reflect map precision."}{pin && other && <> Vicmap places the same address {pinDistance(other.edgeDistanceM)} inside the site, {pinDistance(other.separationM)} away.</>}</p>
      {other?.nearby && <PinSearch key={address.uuid} search={other.nearby}/>}
    </div>
    {(toggle || (!map && !nearby) || link) && <div className={styles.actions}>
      {toggle}
      {!map && !nearby && <a href={compare ? explorerLink(address)+"&nearby=1&siteOutline=1" : mapLink({address})+"&pinDistance=1"}>
        {pin ? "Compare pins" : "Compare pin and site"}
      </a>}
      {link && <a data-vicmap-alternative="" href={link}>View Vicmap pin <ArrowUpRight size={15} aria-hidden/></a>}
    </div>}
  </aside>;
}
