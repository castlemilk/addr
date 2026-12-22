import { ELEVATION_NOTE } from "../elevation";
import { EvidenceError } from "../explorer/evidence-error";
import type { PropertyContext } from "../explorer/property";
import { siteAssessment, siteScaleNote } from "../sites/read";
import { RegionError } from "../sites/region";
import { readPlanning, requestedSetbacks, summarisePlanning } from "./constraints";
import { loadOffsets } from "./offsets";
import { checkSketch, planArea } from "./planning";
import { designCells } from "./cells";
import { existingShade } from "./daylight";
import { footprint, roofOutlet, screenProposal, siteFrame } from "./geometry";
import { addedCover, prepareGround, prepareSurface, rainReport, runEvent } from "./runoff";
import { proposalShadow } from "./shadow";
import { designTerrain } from "./terrain";
import type { Design, DesignQuery, RecordLine } from "./types";
import { readUtilities } from "./utilities";
import { resolveRainRecord } from "./rain-reader";
import { recordedRain } from "./rainfall";
import { siteWater } from "./water";
import { hydroMap, readHydro } from "./hydro";

const withoutPaths = (record:RecordLine) => ({...record,paths:[]});

export async function siteDesign(context: PropertyContext, q: DesignQuery, signal: AbortSignal): Promise<Design> {
  const assessment = await siteAssessment(context,q.snapshot);
  const recorded = q.rainRecord ? await resolveRainRecord(assessment,q.rainRecord) : undefined;
  const frame = siteFrame(assessment);
  let points, patchPoints;
  try {
    points = footprint(frame,q.polygon);
    patchPoints = footprint(frame,q.surfacePolygon,"surface");
  }
  catch (error) {
    if (error instanceof RegionError) throw new EvidenceError(400,error.message);
    throw error;
  }
  const evidence = readPlanning(assessment);
  const settings = requestedSetbacks(evidence,q);
  const calculate = patchPoints || settings.setbackM || settings.streetSetbackM || settings.avoidCodes.length ?
    (await loadOffsets()).calculate : undefined;
  const area = planArea(frame,evidence,settings,calculate);
  const {planning,envelope} = checkSketch(frame,evidence,area,points??[]);
  const utilities = await readUtilities(frame,assessment);
  const proposal = points && screenProposal(frame,utilities,points);
  const terrain = designTerrain(frame,assessment);
  const surface = prepareSurface(frame,terrain);
  // The service fills omitted values from the protobuf annotations.
  const event = { rainMm:recorded?.rainMm??Number(q.rainMm), lossMm:Number(q.lossMm), storageL:Number(q.storageL) };
  const existing = runEvent(frame,surface,event);
  const extra = surface && points ? addedCover(surface,points) : undefined;
  const patch = patchPoints && calculate ? {
    ...prepareGround(frame,surface,patchPoints,points??[],calculate),
    type:q.surfaceType as "paving"|"garden", retentionMm:Number(q.surfaceRetentionMm),
  } : undefined;
  const proposed = (points || patch) && runEvent(frame,surface,event,proposal,extra,
    points && roofOutlet(points,q.outletPercent),patch);
  const time = {heightM:Number(q.heightM),season:String(q.season),hour:Number(q.hour)};
  const shade = surface && (q.detail || points)
    ? await existingShade(context,assessment,frame,surface,time,!!q.detail,signal) : undefined;
  const shadow = proposalShadow(frame,terrain,surface,points??[],extra,time,shade);
  const rain = rainReport(frame,event,existing,proposed,patch,!!q.detail);
  if (recorded) rain.recorded=recordedRain(recorded,frame,event,proposal,patch);
  const { site,release,uuid } = assessment;
  const scale = siteScaleNote(release);
  const hydro=await readHydro(release,q.waterContext==="hydro",q.hydroVersion);
  const water=q.waterContext==="hydro" && hydro ? await hydroMap(site,uuid,hydro) :
    q.waterContext ? await siteWater(assessment,utilities.available,q.waterContext==="map") : undefined;
  return {
    uuid,sitePfi:site.addresses[0].id,snapshot:release.version,lotM2:site.lotM2,proposal,rain,sun:shadow.sun,
    water,hydroVersion:hydro?.info.version,
    cells:q.includeCells && surface ? designCells(release,surface,existing,proposed,shadow,extra) : undefined,
    planning:{...(q.detail ? planning : summarisePlanning(planning)),note:planning.note+" "+scale},
    envelope:q.detail ? envelope : {...envelope,remaining:undefined},
    shade:shade && !q.detail ? {...shade,samples:[]} : shade,
    utilities:q.detail ? utilities : {...utilities,records:utilities.records.map(withoutPaths),
      observations:utilities.observations.map(withoutPaths)},
    assessment:q.detail ? assessment : undefined, terrain:q.detail ? terrain : undefined,
    notes:[
      scale,
      "Uniform rainfall on the site. Supported building plans and new cover shed rain. Exposed ground retains the selected loss. A drawn surface uses its own storage depth instead. The tank receives rain only from additional roof cover.",
      "Uncaptured rain starts below each patch. An optional outlet sends only new roof overflow to the ground cell at the selected eave. The assumed outlet has no network connection.",
      "Water moves downhill for up to 192 redistribution steps. Remaining water is a model residual. No elapsed time, kerbs, imported flows or drainage capacity are modelled.",
      "The proposed flat roof shades sampled open ground at Melbourne civil time on 15 January or 15 July. Added shade excludes ground already shaded by modelled terrain, roofs or opaque crowns within 40 m. Coverage can be incomplete.",
      ELEVATION_NOTE,
      "Mapped flood controls and study extents are independent of this event. Geometry checks do not establish clearance, planning approval or flood safety.",
    ],
  };
}
