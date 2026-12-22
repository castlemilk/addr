import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import type { Layer, PropertyData } from "@/lib/explorer/types";
import { mapLink } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { scenarioLink } from "@/lib/scenarios/types";
import { siteAddress, useAssessment, useEvidence, type RoofPlan } from "@/lib/sites/client";
import { designLink, sitesLink } from "@/lib/explorer/street";
import type { Terrain } from "@/lib/sites/export";
import FloodMeasures from "../sites/FloodMeasures";
import { GroundDownload, StreetMeasures } from "../sites/EvidenceDetails";
import { HeatLink } from "../sites/NeighbourhoodHeat";
import { RoofRain } from "../sites/RoofRain";

const panels={
  overview:["Flood maps","Compare each mapped area with the lot and the supported building footprint. Roof overhangs are excluded."],
  elevation:["Ground inside the lot","Export sample centres inside the property boundary. Ground heights are interpolated from historical contours and spot heights."],
  street:["Along the street","Check which road edges have enough evidence and how far paths extend through the estimated strip."],
  trees:["Trees and shade","Compare aerial canopy with older survey points, then see when the modelled crowns shade open ground."],
  roofs:["Rain and sunlight on the roof","Select a roof facet to estimate rainfall on its horizontal area or compare direct sun across its sloped surface in January and July."],
};

/** Extend the existing layer with a decision and its underlying evidence.
 * The lot grid is independent of both district coverage and simulation readiness. */
export default function PropertyEvidence({data,layer,roof}:{data:PropertyData;layer:Layer;roof:RoofPlan}) {
  const {address}=data;
  const district=siteAddress(data);
  const mapped=layer==="overview" || layer==="street" || layer==="trees";
  const assessment=useAssessment(mapped ? district : undefined);
  const ground=useEvidence<Terrain>(layer==="elevation" && data.elevation ? propertyPath("terrain",address.uuid)+"?scope=lot" : undefined);
  if ((!mapped || !district) && !(layer==="elevation" && data.elevation) &&
      !(layer==="roofs" && data.items.some(i=>i.kind==="primary"))) return null;
  const evidence=layer==="elevation" ? ground : assessment;
  const [title,description]=panels[layer as keyof typeof panels];
  const tab=layer==="overview" ? "flood" : layer==="elevation" ? "terrain" : layer==="roofs" ? "roof" : "street";
  const siteUrl=sitesLink(address.uuid,tab)+(tab==="flood" ? "&clips=1" : tab==="street" ? "&theme=strip&clips=1" : tab==="terrain" ? "&theme=grade" : roof.link);
  const heat=tab==="street";
  return <><section className="ex-evidence" data-property-evidence={tab} data-sun-study={tab==="roof" && roof.study.sun || undefined} aria-label={title}>
    <div>
      <h2>{title}</h2>
      <p>{description}</p>
      <div className="ex-evidence-links">
        {district && <Link href={siteUrl}>View in site explorer <ArrowUpRight size={15}/></Link>}
        {tab==="flood" && !address.uuid.startsWith("vicmap-addr-") && <Link href={mapLink(data)+"&flood=1"}>See on 3D map <ArrowUpRight size={15}/></Link>}
        {tab!=="roof" && <Link href={scenarioLink(address,heat ? "heat" : "flood")+(heat ? "&daylight=addedShade" : "")}>
          {heat ? "Tree shade hours" : "Water scenario"}<ArrowUpRight size={15}/></Link>}
        {heat && assessment.data && <HeatLink compact assessment={assessment.data}/>}
        {heat && <Link href={scenarioLink(address,"wind")}>Wind exposure <ArrowUpRight size={15}/></Link>}
      </div>
    </div>
    <div>
      {evidence.pending && <p role="status">Checking available evidence…</p>}
      {evidence.error && <p role="status">{evidence.error} <button type="button" onClick={evidence.retry}>Retry</button></p>}
      {ground.data && <GroundDownload terrain={ground.data}/>}
      {layer==="roofs" && <RoofRain result={roof} design={district ? designLink(address) : undefined}/>}
      {assessment.data && (layer==="overview" ? <FloodMeasures assessment={assessment.data}/> :
        <StreetMeasures site={assessment.data.site}/>)}
    </div>
  </section>
    {layer==="overview" && assessment.data && <HeatLink assessment={assessment.data}/>}
  </>;
}
