import { useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowRight, ArrowUpRight, Check, ChevronLeft, ChevronRight, Copy, Download, FileText, Images, Map, MapPin, ScanSearch, X } from "lucide-react";
import { addressParts, changeQuery, download, featureCollection, format } from "@/lib/explorer/display";
import { explorerLink } from "@/lib/explorer/street";
import { historyExamples, historyLink } from "@/lib/history/links";
import type { PropertyData } from "@/lib/explorer/types";
import { dateLabel, names, pointQuery, reviewPoint, type History, type HistoryPacket, type Kind } from "@/lib/history/types";
import DataAccess from "./DataAccess";
import PhotoCompare from "./PhotoCompare";
import { PhotoThumbnail, usePhotoPair, type PhotoView } from "./PhotoImages";
import ui from "./history.module.css";

const label=(kind:string)=>names[kind as Kind|"lot"];
const area=(n?:number)=>n==null ? "—" : format(n,"m²",1);

function savePoints(data:PropertyData,history:History) {
  const {uuid}=data.address;
  const [earlier,later]=history.captures;
  const {spots,...evidence}=history;
  const total=history.areas[0];
  const lot=featureCollection(data,data.items.filter(item=>item.group==="lot"));
  const common={address_uuid:uuid,comparison:history.version,earlier:earlier.acquired,later:later.acquired,
    shared_pct:history.coveragePercent,credit:earlier.credit+" | "+later.credit,note:history.note};
  const features=[
    ...lot.features.map(({geometry})=>({type:"Feature",geometry,properties:{
      ...common,kind:"lot",scope:"Mapped lot boundary. Coverage and lighting can vary within the lot.",
      source:lot.attribution,sampled_m2:total.sampledM2,shared_m2:total.sharedM2,
      compared_m2:total.litM2,flagged_m2:total.flaggedM2,
    }})),
    ...spots.map(reviewPoint).map(point=>({...point,properties:{...common,...point.properties}})),
  ];
  download(JSON.stringify({type:"FeatureCollection",address_uuid:uuid,evidence,features}),
    "addr-photo-history-"+uuid+".geojson","application/geo+json");
}

function Review({history,panel,address}:{history:History;panel:NonNullable<HistoryPacket["panel"]>;address:string}) {
  const pair=usePhotoPair(panel);
  const [focus,choose]=useState<Kind>();
  const params=useSearchParams();
  const requested=params.get("photoSpot");
  const index=Number(requested)-1;
  const point=requested && String(index+1)===requested && history.spots[index] && params.get("photoComparison")===history.version
    ? index : undefined;
  const stale=params.has("photoSpot") && point==null;
  const [view,move]=useState<PhotoView>({zoom:1});
  const [flags,flag]=useState(point!=null);
  const [edges,outline]=useState(point!=null);
  const active=point==null ? focus : history.spots[point].kind as Kind;
  const count=history.spots.length;
  const selected=point!=null ? history.spots[point] : undefined;
  const dates=history.captures.map(c=>dateLabel(c.acquired));
  const credits=<div className={ui.credits}>{history.captures.map((c,i)=>
    <div key={c.acquired}><time dateTime={c.acquired}>{dates[i]}</time><span>{c.credit}</span></div>)}</div>;
  const total=history.areas[0];
  const partial=(history.coveragePercent ?? 0)<100;
  const reset=(next?:number)=>{
    choose(undefined);
    move({zoom:1});
    changeQuery(pointQuery(history.version,next),true);
  };
  const show=(kind?:Kind,i?:number)=>{
    const select=i!=null ? i!==point : !!kind && (point!=null || active!==kind);
    reset(select ? i : undefined);
    if (select && kind) choose(kind);
    flag(true);
    outline(select);
    const viewer=document.querySelector("[data-photo-viewer]");
    if (viewer && !viewer.querySelector("dialog[open]")) {
      requestAnimationFrame(()=>viewer.scrollIntoView({block:"nearest"}));
    }
  };
  return <>
    {stale && <div className={ui.stale} role="alert">
      This link does not match the current comparison. Showing the whole lot.
      <button type="button" onClick={()=>reset()}>Dismiss</button>
    </div>}
    <div className={ui.board} data-history="">
      <div className={ui.viewer} data-photo-viewer="">
        <PhotoCompare panel={panel} dates={dates} address={address} credits={credits} pair={pair} active={active} view={{...view,point}} move={move} reset={reset}
          flags={flags} flag={flag} edges={edges} outline={outline} partial={partial}
          startReview={count && point==null ? ()=>show(undefined,0) : undefined}>
          {point!=null && selected && <div className={ui.steps} role="group" aria-label="Photo review controls">
            {count>1 && <button type="button" aria-label="Previous review point" title="Previous review point"
              onClick={()=>show(undefined,(point+count-1)%count)}><ChevronLeft size={19}/></button>}
            <div role="status">
              <strong>Point {point+1} of {count}</strong>
              <span>{label(selected.kind)} · {area(selected.areaM2)}</span>
            </div>
            {count>1 && <button type="button" aria-label="Next review point" title="Next review point"
              onClick={()=>show(undefined,(point+1)%count)}><ChevronRight size={19}/></button>}
            <button type="button" title="End review" aria-label="End review" onClick={()=>reset()}><X size={17}/></button>
          </div>}
        </PhotoCompare>
      </div>
      <section className={ui.details} aria-label="Photo comparison">
        <div className={ui.coverage}>
          <h2>Photo coverage <strong>{format(history.coveragePercent,"%",2)}</strong></h2>
          <div className={ui.meter} aria-hidden>
            <i style={{width:100*total.litM2/total.sampledM2+"%"}}/>
            <i style={{width:100*(total.sharedM2-total.litM2)/total.sampledM2+"%"}}/>
          </div>
          {partial ? <p className={ui.partial} role="status"><strong>Partial coverage.</strong> Only {area(total.sharedM2)} appears on both dates. The dark grid marks the part we can’t compare.</p>
            : <p>The whole lot is visible on both dates.</p>}
          <dl>
            <div><dt>Compared</dt><dd>{area(total.litM2)}</dd></div>
            {total.sharedM2>total.litM2 && <div data-shade=""><dt>Shadow or glare</dt><dd>{area(total.sharedM2-total.litM2)}</dd></div>}
            {partial && <div><dt>Outside overlap</dt><dd>{area(total.sampledM2-total.sharedM2)}</dd></div>}
          </dl>
        </div>
        <section className={ui.flags} aria-label="Flagged areas">
          {count ? <>
            <h2>{count} {count===1 ? "area" : "areas"} to check</h2>
            <p>{format(100*(total.flaggedM2??0)/total.litM2,"%")} of the area compared differs in colour. Season and light can also explain differences.</p>
            <button className={ui.start} type="button" disabled={pair.state!=="ready"} onClick={()=>point==null ? show(undefined,0) : reset()}>
              {point==null ? <><ScanSearch size={18}/>Start review<ArrowRight size={17}/></> : <><X size={17}/>End review</>}
            </button>
            <div className={ui.spots}>
              {history.spots.map(({kind,areaM2},i)=><button key={i} type="button" onClick={()=>show(undefined,i)}
                data-spot={i+1} aria-pressed={point===i} disabled={pair.state!=="ready"}>
                <span className={ui.crop}>
                  {pair.state==="ready" && <PhotoThumbnail panel={panel} point={i} index={1}/>}
                  <i>{i+1}</i>
                </span>
                {label(kind)}<b>{area(areaM2)}</b><ChevronRight size={16}/>
              </button>)}
            </div>
          </> : <>
            <h2>{total.litM2 ? "No large differences flagged" : "No well-lit overlap"}</h2>
            <p>{total.litM2 ? "Only the compared area was checked. Small changes and changes hidden by shadows can be missed." :
              "The shared pixels are too dark or too bright to assess. You can still inspect both photos."}</p>
          </>}
        </section>
      </section>
    </div>
    <div className={ui.evidence}>
      <section aria-label="Outline comparison">
        <h2>Compare by feature</h2>
        <p>Select a row to see today’s outlines and the differences inside them.</p>
        <div className={ui.zones} role="group" aria-label="Mapped context">
          <div><span>Outlines</span><span>Compared</span><span>Flagged</span></div>
          {history.areas.map(row=>{
            const kind=row.kind==="lot" ? undefined : row.kind as Kind;
            return <button type="button" key={row.kind} data-zone={row.kind} aria-pressed={kind===active}
              disabled={!row.sampledM2 || pair.state!=="ready"} onClick={()=>show(kind)}>
              <span>{label(row.kind)}</span><span>{row.litM2 ? area(row.litM2) : "—"}</span><span>{area(row.flaggedM2)}</span>
            </button>;
          })}
        </div>
        <small>A dash means no usable pixels. The outlines may differ from either photo.</small>
      </section>
      <section>
        <h2>About these photos</h2>
        <p>{area(total.sampledM2)} sampled across the lot. {history.note}</p>
        {credits}
        <details className={ui.method}>
          <summary>Coverage, alignment and limitations</summary>
          <div>
            <div>
              {history.captures.map((c,i)=><p key={c.acquired}>
                <b>{dates[i]} · {c.credit}</b><br/>
                Source resolution {format(c.resolutionM,"m",2)}, reported position accuracy {format(c.reportedAccuracyM,"m",2)}.
                Alignment residual {format(c.residualPx,"px",3)}.
              </p>)}
              <p>Both photos were aligned to the saved image. The grid spacing is {format(history.stepM,"m",3)}.
                Distances and areas are approximate. The saved image has no assumed capture date.</p>
              <p>Current building footprints and aerial traces give roof context. Tree crowns and paved surfaces
                also come from the current map. Other areas have no matching outline.</p>
            </div>
            <div>
              <p>{history.method}</p>
              <p>{history.warnings.join(" ")}</p>
            </div>
          </div>
        </details>
      </section>
    </div>
  </>;
}

export default function PhotoHistory({data,packet,pending}:{data:PropertyData;packet?:HistoryPacket;pending:boolean}) {
  const {address}=data;
  const {street,place}=addressParts(address.full_address);
  const params=useSearchParams();
  const origin=params.get("origin");
  const suffix=origin ? new URLSearchParams({origin}).toString() : "";
  const property=explorerLink(address)+(suffix ? "&"+suffix : "");
  const report="/reports/"+address.uuid+(suffix ? "?"+suffix : "");
  const [copied,setCopied]=useState("");
  const copy=async()=>{
    try { await navigator.clipboard.writeText(location.href);setCopied("Copied"); }
    catch { setCopied("Use address bar"); }
    setTimeout(()=>setCopied(""),2200);
  };
  const history=packet?.history;
  return <div className={ui.view}>
    <div className="ex-title">
      <div>
        <h1>{street}</h1>
        <p><MapPin size={15} aria-hidden/>{place}<span>Photo history</span></p>
      </div>
      <div className="ex-actions">
        <Link className="ex-btn" href={property}><ArrowLeft size={16}/>Property</Link>
        <Link className="ex-btn" href={report} prefetch={false}><FileText size={16}/>Report</Link>
        <button type="button" className="ex-btn" onClick={copy}>
          {copied==="Copied" ? <Check size={16}/> : <Copy size={16}/>}{copied || "Copy link"}
        </button>
      </div>
    </div>
    {pending ? <div className={ui.wait} role="status"><Images size={28}/>Checking registered photo dates…</div> : history && <>
      {packet?.panel ? <Review key={history.version} history={history} panel={packet.panel} address={street}/> :
        <div className={ui.empty} role="status">
          <Images size={32}/><h2>Photo comparison unavailable</h2>
          <p>{history.unavailable}</p>
          <Link href={property}>Inspect the property <ArrowRight size={16}/></Link>
        </div>}
      <div className={ui.exports}>
        {packet?.panel && <button type="button" className="ex-btn" onClick={()=>savePoints(data,history)}>
          <Download size={16}/>{history.spots.length ? "Review GeoJSON" : "Coverage GeoJSON"}</button>}
        <DataAccess uuid={address.uuid} history/>
      </div>
      {packet?.installed && <section className={ui.examples}>
        <h2>Explore photo coverage</h2>
        <div>
          <Link href="/explore?view=sites&theme=photos&minPhotoPercent=0&panel=results">
            <Map size={20}/><span>Find sites with both dates<small>District map</small></span><ArrowUpRight size={16}/>
          </Link>
          <Link href="/explore?view=sites&theme=photos&photoReview=flagged&panel=results">
            <ScanSearch size={20}/><span>Find flagged areas<small>Filter by outline</small></span><ArrowUpRight size={16}/>
          </Link>
          {historyExamples.filter(site=>site.uuid!==address.uuid).map(site=>
            <Link href={historyLink(site)} key={site.uuid} prefetch={false}>
              <Images size={19}/><span>{site.name}<small>{site.description} · Mooroolbark</small></span><ArrowUpRight size={16}/>
            </Link>)}
        </div>
      </section>}
    </>}
  </div>;
}
