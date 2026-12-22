import { useEffect, useRef, useState, type ReactNode } from "react";
import { Download, X } from "lucide-react";
import { ELEVATION_CREDIT, ELEVATION_NOTE } from "@/lib/elevation";
import { download, format } from "@/lib/explorer/display";
import { drawScene, type Drawing } from "@/lib/design/render";
import { home, projection, scaleBarMetres } from "@/lib/design/scene";
import type { Flow } from "@/lib/design/runoff";
import { clock, distance, gaugeRange } from "@/lib/design/gauge-display";
import type { DesignDetail, DesignQuery, Envelope, Proposal, Rain } from "@/lib/design/types";
import { reportStyle } from "./report-style";
import styles from "./design.module.css";

type Input = Pick<Drawing,"scene"|"shadow"|"surface"|"ground"|"outlet"> & {
  data:DesignDetail; street:string; place:string; points:Drawing["footprint"];
  query:Omit<DesignQuery,"key">; rain:Rain; proposal?:Proposal; envelope:Envelope;
  existing?:Flow; proposed?:Flow; sketch?:unknown; stale?:boolean;
};

const litres = (n?:number|null)=>n==null ? "Unknown" : n>0 && n<.05 ? "<0.05 L" : format(n,"L",1);
const area = (n?:number|null)=>n==null ? "Unknown" : format(n,"m²",1);
const headline = (rain:Rain,changed:boolean)=>{
  if (!rain.existing) return litres(rain.grossL)+" of rain on the lot";
  if (!changed || rain.changeL==null) return litres(rain.existing.runoffL)+" of surface runoff";
  if (rain.changeL===0) return "No change in surface runoff";
  if (Math.abs(rain.changeL)<.05) return "Runoff changes by less than 0.05 L";
  return litres(Math.abs(rain.changeL))+(rain.changeL<0?" less":" more")+" surface runoff";
};

// Render the same before and after at one scale, independent of the current
// viewing angle, zoom and layer switches. Never capture a screenshot of local
// evidence, utility paths, the user's other tabs or their site observations.
function maps(input:Input) {
  const {scene,points,ground,shadow,surface,existing,proposed,outlet} = input;
  const camera = projection(scene,{width:500,height:360},home(scene,"plan"));
  const metres = scaleBarMetres(camera.scale);
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Cannot draw report plans");
  const render = (after:boolean,shade=false)=>{
    drawScene(canvas,{
      scene,camera,surface,shadow,report:true,footprint:after ? points : [],height:shadow.sun.heightM,
      ground:after && !shade ? ground : undefined, outlet:after && !shade ? outlet : undefined,
      panel:shade ? "proposal" : "rain", flow:after ? proposed : existing,
      hidden:["street","planning","study","trees","roof"],records:[],nearby:false,
      contacts:[],crowns:[],roofs:[],invalid:false,
    });
    const length = metres*camera.scale;
    ctx.save();
    ctx.translate(17,camera.size.height-15);
    ctx.fillStyle = "#163437";
    ctx.fillRect(0,-1,length,2);
    for (const x of [0,length]) ctx.fillRect(x,-6,2,7);
    ctx.font = "bold 14px sans-serif";
    ctx.fillText(metres+" m",length+9,4);
    ctx.restore();
    return canvas.toDataURL("image/png");
  };
  const before = render(false);
  const after = (points.length || ground) ? render(true) : undefined;
  const shade = shadow.sun.shadowM2!=null ? render(true,true) : undefined;
  return {before,after,shade};
}

function Plan({image,label}:{image:string; label:string}) {
  return <figure>
    <figcaption>{label}</figcaption>
    {/* A data URL must travel with the document and work without the app. */}
    {/* eslint-disable-next-line @next/next/no-img-element */}
    <img width="1000" height="720" src={image} alt={label+" · north up"}/>
  </figure>;
}

function Balance({rain,changed}:{rain:Rain; changed:boolean}) {
  const {existing,proposed} = rain;
  const metrics = [
    ["Retained on ground","groundLossL"],["Captured by tank","capturedL"],
    ["Surface runoff","runoffL"],["Leaving the site","edgeL"],["Left on the grid","remainingL"],
  ] as const;
  return <>
    {existing && <table aria-label="Rainfall balance">
      <thead><tr><th scope="col">Event balance</th><th scope="col">Existing</th>
        {changed && <th scope="col">Proposed</th>}</tr></thead>
      <tbody>{metrics.map(([label,key])=><tr key={key} className={key==="runoffL"?"total":undefined}>
        <th scope="row">{label}</th><td>{litres(existing[key])}</td>{changed && <td>{litres(proposed?.[key])}</td>}
      </tr>)}</tbody>
    </table>}
    {rain.unavailable && <p className="gap">{rain.unavailable}</p>}
  </>;
}

function Review({title,file,close,children}:{title:string;file:string;close:()=>void;children:ReactNode}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const sheet = useRef<HTMLElement>(null);
  const [failed,setFailed] = useState(false);
  useEffect(()=>{
    const node = dialog.current!;
    node.showModal();
    return ()=>node.close();
  },[]);
  function save() {
    if (!sheet.current) return;
    try {
      const doc = document.implementation.createHTMLDocument(title);
      doc.documentElement.lang = "en-AU";
      const charset = doc.createElement("meta");
      charset.setAttribute("charset","utf-8");
      const policy = doc.createElement("meta");
      policy.httpEquiv = "Content-Security-Policy";
      policy.content = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
      const viewport = doc.createElement("meta");
      viewport.name = "viewport";
      viewport.content = "width=device-width,initial-scale=1";
      const css = doc.createElement("style");
      css.textContent = "body{margin:0}"+reportStyle;
      doc.head.prepend(charset,policy,viewport,css);
      const article = doc.importNode(sheet.current,true);
      article.querySelector("details")?.removeAttribute("open");
      doc.body.append(article);
      download("<!doctype html>\n"+doc.documentElement.outerHTML,file,"text/html;charset=utf-8");
      setFailed(false);
    } catch { setFailed(true); }
  }
  return <dialog className={styles.report} aria-label="Site report" ref={dialog} onCancel={close}>
    <header>
      <strong>Site report</strong>
      <button onClick={save}><Download size={15}/>Save HTML</button>
      <button onClick={close} aria-label="Close report"><X size={18}/></button>
    </header>
    {failed && <p role="alert">Could not prepare the file. Your draft is unchanged.</p>}
    <style>{reportStyle}</style>
    <article className="addr-report" ref={sheet}>{children}</article>
  </dialog>;
}

// Freeze the inputs, plans and reported numbers together when Report is
// selected. Only the address, model settings, safe results and user-drawn
// geometries enter the replay record. No live links or executable content.
export async function siteReport(input:Input,close:()=>void) {
  const {data,street,place,query,proposal,rain,shadow:{sun},envelope,sketch,stale} = input;
  const {sitePfi,uuid,planning,assessment:{site,release}} = data;
  const {surface,outlet,existing} = rain;
  const {before,after,shade} = maps(input);
  const local = !!release.study || data.utilities.available;
  const created = new Date();
  const showSettings = envelope.setbackM>0 || envelope.streetSetbackM>0 || envelope.avoidCodes.length>0;
  const credits = [release.credit,release.elevation && ELEVATION_CREDIT+".",showSettings && planning.credit,
    rain.recorded && rain.recorded.credit+" (hourly sums, "+rain.recorded.licence+")."].filter(Boolean).join(" ");
  const baseline = input.shadow.existing;
  const evidence = sun.impact && data.shade?.evidence;
  const digest = baseline && globalThis.crypto?.subtle
    ? await crypto.subtle.digest("SHA-256",new TextEncoder().encode(baseline)) : undefined;
  const maskSha256 = digest && Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,"0")).join("");
  const record = {
    format:"addr.site-report.v1", created:created.toISOString(), sitePfi, local, credits,
    request:{key:uuid,...query}, elevation:release.elevation, register:release.register,
    shade:proposal && data.shade ? {uuid:data.shade.uuid,evidence,maskSha256,unavailable:data.shade.unavailable} : undefined,
    results:{lotM2:site.lotM2,gradePercent:site.gradePercent,rain,sun,
      proposal:proposal && {areaM2:proposal.areaM2,buildingM2:proposal.buildingM2,newCoverM2:proposal.newCoverM2},
      envelope:showSettings ? {remainingM2:envelope.remainingM2,proposalOutsideM2:envelope.proposalOutsideM2} : undefined},
    sketch,
  };
  const date = created.toLocaleDateString("en-AU",{timeZone:"Australia/Melbourne",day:"numeric",month:"short",year:"numeric"});
  const mark = local ? "Private local review" : "Site comparison";
  return <Review title={street+" · addr site report"} file={"addr-"+sitePfi+"-report.html"} close={close}>
    <section>
      <div className="mast"><b>addr</b><span>{mark} · {date}</span></div>
      <h2>{street}</h2>
      <p>{place} · {area(site.lotM2)} lot · {site.gradePercent!=null?format(site.gradePercent,"%",2)+" grade":"Grade unknown"}</p>
      <h3>{headline(rain,!!after)}</h3>
      <p>{rain.rainMm} mm of rain gives {litres(rain.grossL)} on this lot.
        {" "}Open ground retains up to {rain.lossMm} mm.
        {proposal && (rain.storageL ? <> The tank has {litres(rain.storageL)} free for rain from new roof cover.</> :
          " No tank storage is available.")}</p>
      {rain.recorded && <p className="caption">
        Recorded at {rain.recorded.name} ({rain.recorded.gauge}), {distance(rain.recorded.distanceM)} from the address.
        {" "}{clock(rain.recorded.start,true)} to {clock(rain.recorded.end,true)} AEST.
        The model applies that amount uniformly. Actual rain at this site may differ.
        {rain.recorded.comparisons.length>1 && " The "+rain.recorded.comparisons.length+
          " checked gauges recorded "+gaugeRange(rain.recorded.comparisons)+" over this interval."}
      </p>}
      <div className="plans">
        <Plan image={before} label="Existing site"/>
        {after ? <Plan image={after} label="With proposal"/> :
          <div><h4>Existing conditions</h4><p>No roof or surface change selected.</p>
            <p>Mapped building area {area(site.footprintM2)}.</p></div>}
      </div>
      <p className="caption">North up.{site.footprintM2!=null && site.footprintM2>0 && " Grey shows mapped buildings."}
        {input.existing && " Blue arrows show surface flow, dots show major exits and blue shading shows water left on the grid."}
        {proposal && " Orange marks the proposed roof."}{surface && " The dashed outline marks the selected surface."}</p>
      <Balance rain={rain} changed={!!after}/>
      <p className="caption">Figures are rounded independently. The event excludes incoming water, pipe capacity and elapsed time. Water left on the grid cannot predict flood depth.</p>
    </section>
    <section>
      <div className="mast"><b>addr</b><span>{street} · PFI {sitePfi}</span></div>
      <h3>{after ? "Design assumptions" : "Model assumptions"}</h3>
      {proposal && <div className="plans">
        {shade && <Plan image={shade} label="Proposal shadow · north up"/>}
        <div>
          <h4>{area(proposal.areaM2)} roof · {sun.heightM} m high</h4>
          <p>New cover {area(proposal.newCoverM2)}. Existing building overlap {area(proposal.buildingM2)}.</p>
          <p>At {sun.hour}:00 Melbourne time on 15 {sun.season==="winter" ? "July" : "January"}, the proposal shades
            {" "}{sun.shadowM2==null ? "an unknown area" : area(sun.shadowM2)} of open ground.</p>
          {sun.impact ? <p>Purple shows {area(sun.impact.addedM2)} of new shade. Blue-grey shows {area(sun.impact.overlapM2)} already shaded, including {area(sun.impact.treeM2)} shaded by trees alone.</p>
            : <p className="gap">New shade is unknown. {data.shade?.unavailable || "The complete site and surrounding model is unavailable."}</p>}
        </div>
      </div>}
      {proposal && <p>{outlet ? <>The assumed outlet at {outlet.percent}% around the roof releases {litres(outlet.releasedL)}.
          {outlet.routed ? " The water starts at the nearest supported grid cell." : " Its route is unknown."}</> :
          query.outletPercent!=null ? "The assumed outlet discharge is unknown." : "New roof overflow is distributed under the new cover."}
        {" "}No drainage connection is assumed.</p>}
      {surface && <>
        <h4>{surface.type==="garden"?"Rain garden":"Permeable paving"} · {surface.retentionMm} mm storage</h4>
        {surface.appliedM2==null ? <p>The {area(surface.drawnM2)} outline may overlap a building. The exposed area, retention and excess are unknown.</p> :
          <p>Of {area(surface.drawnM2)} drawn, {area(surface.appliedM2)} is exposed. This patch retains {litres(surface.retainedL)} of direct rain
            {" "}and releases {litres(surface.excessL)}. Its setting replaces ordinary ground retention.</p>}
      </>}
      {showSettings && <>
        <h4>Personal setbacks and exclusions</h4>
        <p>{envelope.setbackM} m from every edge and {envelope.streetSetbackM} m from the street.
          {envelope.avoidCodes.length>0 && " Excluded codes are "+envelope.avoidCodes.join(", ")+". "}
          {" "}{area(envelope.remainingM2)} remains, including existing buildings.
          {proposal && " Outside the remaining area, the proposal covers "+area(envelope.proposalOutsideM2)+"."}</p>
      </>}
      {stale && <p className="gap">Previous setback choices are out of date and were dropped.</p>}
      <h4>Evidence and limits</h4>
      <p>{existing ? "Runoff uses the mapped building footprint. " : "Building coverage is unknown. "}
        {input.scene.grid ? "Ground elevations · "+ELEVATION_NOTE : "This site lacks a complete terrain grid."}</p>
      {proposal && <p>Shade uses a flat roof and sampled open ground inside this lot. Nearby roofs and trees can change between scans.</p>}
      {evidence && <p>{evidence.roofs!=null && evidence.crowns!=null &&
        <>The {evidence.radius} m check includes {evidence.roofs} roofs and {evidence.crowns} tree crowns. </>}{evidence.warnings.join(" ")}</p>}
      <p>This comparison excludes utility records, private flood study overlays and field notes. It cannot establish boundaries, service clearance, flood safety or approval.</p>
      <footer>
        <p>District {data.snapshot} · Elevation {release.elevation||"unavailable"} · Planning {planning.version||"unavailable"}</p>
        <p>{credits}</p>
      </footer>
      <details>
        <summary>Inputs, results and sketch geometry</summary>
        <p>Send the request object to GetSiteDesign on the matching release. The sketch uses WGS84 longitude and latitude. Keep this file with your original results.</p>
        <pre id="addr-site-data">{JSON.stringify(record,null,2)}</pre>
      </details>
    </section>
  </Review>;
}
