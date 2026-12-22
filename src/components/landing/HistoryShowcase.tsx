import Link from "next/link";
import { ArrowUpRight, ChevronLeft, ChevronRight, Images, RotateCcw } from "lucide-react";
import { useEvidence } from "@/lib/evidence-client";
import type { HistoryPacket } from "@/lib/history/types";
import { historyExamples, historyLink } from "@/lib/history/links";
import { format } from "@/lib/explorer/display";
import PhotoPreview from "../explorer/PhotoPreview";
import styles from "./historyShowcase.module.css";

// Only load a dated example when the reader explicitly chooses Photo history.
// No imagery is substituted when the optional archive is missing.
export default function HistoryShowcase({index,select}:{index:number;select:(index:number)=>void}) {
  const site=historyExamples[index];
  const url="/api/explore?"+new URLSearchParams({address:String(site.id),addressUuid:site.uuid,history:"1"});
  const {data,pending,error,retry}=useEvidence<{dates?:HistoryPacket}>(url);
  const {history,panel}=data?.dates??{};
  const count=historyExamples.length;
  return <section className={styles.frame} aria-label="Example photo comparisons">
    <div className={styles.toolbar}>
      <div aria-live="polite"><h2>{site.name}</h2><p>Mooroolbark, VIC <span>· Example {index+1} of {count}</span></p></div>
      <div className={styles.switcher}>
        <button type="button" aria-label="Previous example property" onClick={()=>select((index+count-1)%count)}>
          <ChevronLeft size={19}/>
        </button>
        <button type="button" aria-label="Next example property" onClick={()=>select((index+1)%count)}>
          <ChevronRight size={19}/>
        </button>
      </div>
    </div>
    {panel && history ? <>
      <PhotoPreview key={history.version} panel={panel} history={history}/>
      <div className={styles.caption}>
        <span>{format(history.coveragePercent,"%",2)} visible on both dates</span>
        <Link href={historyLink(site)} prefetch={false}>Open viewer<ArrowUpRight size={16} aria-hidden/></Link>
      </div>
      <p className={styles.sources}>{history.captures.map(c=>c.credit).join(" · ")}</p>
    </> : <div className={styles.status} role={error ? "alert" : "status"}>
      <Images size={26}/>
      <p>{pending ? "Checking both dates…" : error ? "The example couldn’t load." :
        history?.unavailable || "No dated pair for this property."}</p>
      {error ? <button type="button" onClick={retry}><RotateCcw size={15}/>Retry</button> :
        !pending && <Link href={"/reports/"+site.uuid} prefetch={false}>Open the property report<ArrowUpRight size={16}/></Link>}
    </div>}
  </section>;
}
