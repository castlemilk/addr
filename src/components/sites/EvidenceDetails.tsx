import Link from "next/link";
import { ArrowUpRight, Download } from "lucide-react";
import { download, format, nice } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { terrainGeoJson, type Terrain } from "@/lib/sites/export";
import type { SiteRecordJson } from "@/lib/sites/types";
import { metres } from "./FloodMeasures";
import styles from "./sites.module.css";

export function GroundDownload({terrain}:{terrain:Terrain}) {
  const {uuid}=terrain;
  return <>
      <p>{format(terrain.grid.values.filter(v=>v!=null).length)} sample centres · {terrain.grid.step} m grid.
        {" "}Historical ground estimates. Verify levels on site.</p>
      {!terrain.buffered && <p className={styles.notice}>Ground on the lot is available. The surrounding terrain is incomplete, so the water scenario is unavailable.</p>}
      <div className={styles.inlineLinks}>
        <button onClick={()=>download(JSON.stringify(terrainGeoJson(terrain)),"addr-ground-"+uuid+".geojson","application/geo+json")}>
          <Download size={14}/>Ground GeoJSON</button>
        <a href={propertyPath("terrain",uuid)+"?scope=lot"}>Terrain API</a>
      </div>
    </>;
}

export function StreetMeasures({site:s}:{site:SiteRecordJson}) {
  return <>
    <div className={styles.values}>
      <span>Canopy<b>{format(s.canopyPercent,"%")}</b></span>
      <span>Survey trees<b>{format(s.surveyTrees)}</b></span>
      <span>Strip trees<b>{format(s.streetTrees)}</b></span>
    </div>
    {s.checks.includes("trees") && <p className={styles.notice}>No detected canopy and {s.surveyTrees} older survey points. Check dates and imagery before drawing conclusions.</p>}
    {s.frontages.length>0 ? <>
      <h3>Street frontage · {format(s.frontageM,"m")}</h3>
      {s.measuredSides>0 && s.measuredSides<s.frontages.length &&
        <p className={styles.notice}>Partial estimate across {s.measuredSides} of {s.frontages.length} frontage segments.</p>}
      {s.stripM2!=null && <>
        {s.stripComparison && s.stripWidthM!=null && <>
          <p>Estimated width <strong>{format(s.stripWidthM,"m",2)}</strong>. The district median is {format(s.stripComparison.medianM,"m",2)}
            {" "}across {format(s.stripComparison.measuredSites)} measured sites.</p>
          <div className={styles.inlineLinks}>
            <Link prefetch={false} href={"/explore?view=sites&detail=street&theme=strip&panel=results&minStripWidth="+s.stripWidthM}>
              {format(s.stripComparison.atLeastAsWide)} district {s.stripComparison.atLeastAsWide===1 ? "site" : "sites"} this wide or wider <ArrowUpRight size={14}/>
            </Link>
          </div>
        </>}
        <p>{metres(s.stripM2)} of estimated nature strip outside the lot. About {metres(s.pavingM2)} of that area is possible paving.
          {s.trailM!=null && s.trailM>0 && " A mapped trail runs "+format(s.trailM,"m")+" through the strip."}</p>
        <p>{format(s.reservePercent,"%")} inside the mapped road reserve · {format(s.crossings)} possible crossings.</p>
      </>}
      <div className={styles.sideList}>{s.frontages.map((side,i)=><details className={styles.details} key={i}>
        <summary>{nice(side.road)} · {format(side.lengthM,"m")} · {side.widthM==null ? "Unmeasured" : format(side.widthM,"m",2)+" wide"}</summary>
        <p>{side.areaM2!=null ? metres(side.areaM2)+" estimated strip. "+format((side.support??0)*100,"%")+" of transects support the road edge." :
          "The imagery does not confirm the road edge."} Road {side.roadId} · Reserve {side.reserveIds.join(", ")}.</p>
      </details>)}</div>
    </> : <p>No mapped frontage segments are available.</p>}
  </>;
}
