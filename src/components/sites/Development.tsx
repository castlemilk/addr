import Link from "next/link";
import { Bookmark,BookmarkCheck,ChevronRight } from "lucide-react";
import { addressParts,format,nice } from "@/lib/explorer/display";
import { districtSal } from "@/lib/sites/screening";
import { developmentFilters,selectionFilters,type SiteQuery,type SiteRecordJson,type SiteResults } from "@/lib/sites/types";
import { useShortlist } from "../suburbs/Saved";
import styles from "./sites.module.css";

const limits={
  minLotM2:["Min. lot","m²"],maxLotM2:["Max. lot","m²"],minFrontageM:["Min. frontage","m"],
  minDepthM:["Min. depth","m"],maxGrade:["Max. slope","%"],maxCoveragePercent:["Max. built","%"],
  minRemainingM2:["Min. remaining","m²"],minCombinedM2:["Min. combined","m²"],
} as const;
type Development=typeof developmentFilters[number];
export function developmentLabel(k:Development,value:string) {
  if (k==="corner") return value==="single" ? "One named road" : "Corner candidate";
  if (k==="heritage") return "Mapped heritage";
  if (k==="zoneCode") return "Zone "+value;
  if (k==="salCode") return "SAL "+value;
  const [text,unit]=limits[k];
  return text+" "+value+(unit==="%" ? "%" : " "+unit);
}
export function DevelopmentFields({query,planning}:{query:SiteQuery;planning:SiteResults["planning"]}) {
  return <details className={styles.development} open={developmentFilters.some(k=>k!=="salCode" && query[k]!=null)}>
    <summary>Land, buildings and adjoining sites</summary>
    <div className={styles.pair}>{(Object.keys(limits) as (keyof typeof limits)[]).map(k=>
      <label key={k}>{limits[k][0]} ({limits[k][1]})
        <input type="number" name={k} defaultValue={query[k]} step="any" min={0} max={k==="maxGrade"?1000:k==="maxCoveragePercent"?100:undefined} placeholder="Any"/>
      </label>)}
    </div>
    <p>Depth uses lot area divided by the longest named frontage. Remaining land excludes the mapped building footprint only.</p>
    <label>Road frontages<select name="corner" defaultValue={query.corner}>
      <option value="">Any</option><option value="candidate">Corner candidate · two or more roads</option><option value="single">One named road</option>
    </select></label>
    <label>Zone<select name="zoneCode" defaultValue={query.zoneCode} disabled={!planning}>
      <option value="">Any zone</option>{planning?.options.filter(v=>v.layer==="plan_zone").map(v=>
        <option value={v.code} key={v.code}>{v.code} · {nice(v.name)}</option>)}
    </select></label>
    <label>Heritage<select name="heritage" defaultValue={query.heritage} disabled={!planning}>
      <option value="">Any</option><option value="mapped">Mapped overlay or heritage register</option>
    </select></label>
    <p>Combined area pairs this lot with one adjoining site. Enter 0 to require a shared edge of at least 2 m. Other filters apply to this lot only.</p>
    <label>District<select name="salCode" defaultValue={query.salCode}>
      <option value="">Installed district</option><option value={districtSal}>Mooroolbark · SAL {districtSal}</option>
    </select></label>
  </details>;
}

export function DevelopmentResult({site,pick}:{site:SiteRecordJson;pick:(id:string)=>void}) {
  const s=site.screening;
  if (!s) return null;
  return <details className={styles.details}>
    <summary>Development screen · {s.adjoining.length} adjoining</summary>
    <dl className={styles.screening}>{[
      ["Longest named frontage",format(s.longestFrontageM,"m")],["Equivalent depth",format(s.depthM,"m")],
      ["Building coverage",format(s.coveragePercent,"%",2)],["Outside footprint",format(s.remainingM2,"m²")],
      ["Named roads",s.cornerCandidate==null?"Unknown":s.cornerCandidate?"Potential corner":"One"],
    ].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <p>Equivalent depth uses area divided by frontage. Remaining area excludes only mapped footprints. Check ownership, planning and access separately.</p>
    <div className={styles.adjoining}>{s.adjoining.map(other=>
      <button key={other.id} onClick={()=>pick("vicmap-addr-"+other.id)}><span>{addressParts(other.label).street} · PFI {other.id}
        <small>{format(other.sharedM,"m")} shared · {format(other.combinedM2,"m²")} combined</small>
      </span><ChevronRight size={14}/></button>)}</div>
    <p>Each combination is a separate pair. Only exact common edges totalling at least 2 m count. Overlapping outlines are excluded.</p>
  </details>;
}

export function SaveSites({query}:{query:SiteQuery}) {
  const {items,toggle,error}=useShortlist();
  const q=selectionFilters(query).toString();
  const id="site:"+q;
  const saved=items.some(item=>item.id===id);
  const label=["Mooroolbark sites",query.streetName&&nice(query.streetName),query.zoneCode,query.planningCode,
    query.minLotM2!=null && "from "+query.minLotM2+" m²",query.flood].filter(Boolean);
  // Two searches on one street would otherwise be saved under the same name.
  const named=["streetName","zoneCode","planningCode","minLotM2","flood"],more=[...new URLSearchParams(q).keys()].filter(k=>!named.includes(k)).length;
  if (more) label.push(more+(more===1 ? " more filter" : " more filters"));
  return <div className={styles.saveSites}><button className="ex-btn" type="button" aria-pressed={saved}
    onClick={()=>toggle({kind:"site",id,label:label.join(" · "),query:q})}>{saved ? <BookmarkCheck size={16}/> : <Bookmark size={16}/>}{saved?"Saved":"Save search"}</button>
    <Link prefetch={false} href="/reports">Saved searches</Link>{error && <p role="alert">{error}</p>}</div>;
}
