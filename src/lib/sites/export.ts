import { validHydroRecord } from "../design/hydro-record";
import { localMercator } from "../local-mercator";
import { reviewPoint } from "../history/types";
import { csv } from "../explorer/display";
import { requestEvidence, siteUrl } from "./client";
import { byDrainage, byHeat, category, insetGroup, meetsCatchments, meetsHeat, matchingAddress, streetLabel, type Assessment, type SiteQuery, type SiteRecordJson, type SiteResults } from "./types";
import { daylightGrid, plantingChange, type DaylightLayer } from "../scenarios/cartography";
import type { Canopy, ScenarioReport, Settings } from "../scenarios/types";
import type { PlainMessage } from "@bufbuild/protobuf";
import type { GetPropertyTerrainResponse } from "../../gen/property/v1/evidence_pb";

export type Terrain=Omit<PlainMessage<GetPropertyTerrainResponse>,"grid"> & {
  grid:{origin:{lon:number;lat:number};cols:number;rows:number;west:number;north:number;step:number;values:(number|null)[]};
};

function gridPoints(grid:Terrain["grid"],fields:(value:number,index:number)=>Record<string,unknown>) {
  const {cols,origin,west,north,step}=grid;
  const frame=localMercator(origin);
  return grid.values.flatMap((height,i)=>{
    if (height==null) return [];
    const row=Math.floor(i/cols),col=i%cols;
    const coordinates=frame.unproject(west+(col+.5)*step,north-(row+.5)*step);
    return [{type:"Feature",geometry:{type:"Point",coordinates},
      properties:{row,col,step_m:step,...fields(height,i)}}];
  });
}

export function terrainGeoJson({uuid,version,grid,buffered,source,credit,notes}:Terrain) {
  return {type:"FeatureCollection",source,credit,notes,features:gridPoints(grid,height=>({
    address_uuid:uuid,version,elevation_m_ahd:height,buffered,method:"interpolated",
  }))};
}

function plantingSource(input:Settings,canopy?:Canopy) {
  if (input.scenario==="flood" || !canopy) return {};
  const {planted,matches,source,note}=canopy;
  return {canopy:{planted,matches,source,note,historicalHeights:!!input.historicalHeights}};
}

/** Keep tree centres and before/after samples as separate point types so a
 * planting inside a cell is never double counted as another observation. */
export function plantingGeoJson({uuid,input,evidence,result,canopy}:ScenarioReport) {
  if (!canopy?.impact || !result || input.scenario==="flood") throw Error("No planting comparison to export.");
  const {retainedGrid,...impact}=canopy.impact;
  const changes=plantingChange(result,retainedGrid);
  const common={address_uuid:uuid,method:"modelled",scenario:input.scenario,historical_heights:!!input.historicalHeights,
    ...(input.scenario==="heat" ? {date:input.season==="summer" ? "15 Jan" : "15 Jul",melbourne_hour:input.hour}
      : {from_degrees:input.bearing})};
  const pins=canopy.planted.map(({lon,lat,heightM,diameterM,baseM,cell},i)=>({
    type:"Feature",geometry:{type:"Point",coordinates:[lon,lat]},
    properties:{...common,kind:"proposed_tree",tree:i+1,cell,height_m:heightM,diameter_m:diameterM,base_m:baseM},
  }));
  const samples=gridPoints(result.grid,(after,i)=>({...common,kind:"sample",cell:i,
    ...(input.scenario==="heat" ? {existing_sun_pct:retainedGrid.values[i],proposed_sun_pct:after,new_shade:changes[i]===100}
      : {existing_open_pct:retainedGrid.values[i],proposed_open_pct:after,screened_pp:changes[i]})}));
  return {type:"FeatureCollection",evidence,assumptions:result.assumptions,...plantingSource(input,canopy),
    impact,features:[...pins,...samples]};
}

export function daylightGeoJson({uuid,input,evidence,result,canopy}:ScenarioReport,{kind,duration}:DaylightLayer) {
  if (input.scenario!=="heat" || !result) throw Error("No daylight simulation to export.");
  const {season,trees}=input;
  return {type:"FeatureCollection",evidence,assumptions:result.assumptions,notes:duration.note,...plantingSource(input,canopy),
    features:gridPoints(daylightGrid({kind,duration}),hours=>({address_uuid:uuid,season,hours,measure:kind,
      crowns:kind==="newShade" ? "proposed vs existing" : kind==="addedShade" ? "paired" : trees ? "included" : "excluded",
      date:season==="summer" ? "15 Jan" : "15 Jul",window:"08:00–17:00 Melbourne",method:"modelled"}))};
}

const unique=(values:(string|number|null|undefined)[])=>[...new Set(values.filter(v=>v!=null))].join(" | ");
function attributes(s:SiteRecordJson,{release:r,salCode,planning,photoArchive,sewerArchive,sewerMatches,sewerReview,
  heatIndex,hydroIndex,hydroMatches,maxHydroDistanceM,drainageIndex,drainageMatches,catchmentCode,catchmentSplit,waterLayer,maxWaterDistanceM,
  utilityIndex,utilityMatches,utilityLayer,utilityInset,streetName}:ExportData) {
  const first=s.addresses[0];
  const heat=s.heat;
  const pin=heat && s.addresses.find(a=>a.id===heat.addressId);
  const streetAddress=streetName ? matchingAddress(s,streetName) : undefined;
  const hydro=hydroMatches?.[first.id];
  const hydroSource=hydroIndex?.sources.find(s=>s.layer===hydro?.layer);
  const water=drainageMatches?.[first.id];
  const sources=drainageIndex?.sources.filter(s=>s.layer==="mw_drain_catchments" ||
    waterLayer==="any" || waterLayer===s.layer);
  const sewer=sewerMatches?.[first.id];
  const crossing=utilityMatches?.[first.id];
  const line=utilityIndex?.options.find(o=>o.layer===utilityLayer);
  const photo=s.photoCoverage;
  const review=photo?.review;
  const match=s.planningMatch;
  const option=match && planning?.options.find(o=>o.code===match.code);
  const source=option && planning?.sources.find(o=>o.layer===option.layer);
  return {
    site_key:s.key,representative_uuid:first.uuid,address:first.name,addresses:s.addresses.length,
    ...(streetAddress && {matched_street:streetAddress.streetName,matched_address:streetAddress.name,matched_uuid:streetAddress.uuid}),
    ...(heat && heatIndex && {
      heat_version:heatIndex.version,heat_layer_year:heatIndex.year,heat_pin_pfi:heat.addressId,
      heat_pin_address:pin?.name??null,heat_pin_status:heat.pinStatus,
      heat_block_code:heat.block?.code??null,heat_block_source_id:heat.block?.sourceId??null,
      heat_block_excess_c:heat.block?.excessC??null,heat_block_trees_pct:heat.block?.treePercent??null,
      heat_block_vegetation_pct:heat.block?.vegetationPercent??null,heat_block_grass_pct:heat.block?.grassPercent??null,
      heat_block_shrubs_pct:heat.block?.shrubPercent??null,heat_block_trees_3_10m_pct:heat.block?.smallTreePercent??null,
      heat_block_trees_10_15m_pct:heat.block?.mediumTreePercent??null,heat_block_trees_15m_plus_pct:heat.block?.largeTreePercent??null,
      heat_suburb:heat.suburb?.code??null,heat_suburb_status:heat.suburbStatus,heat_suburb_source_id:heat.suburb?.sourceId??null,
      heat_suburb_excess_c:heat.suburb?.excessC??null,heat_suburb_trees_pct:heat.suburb?.treePercent??null,
      heat_coverage_pct:heat.coveragePercent,heat_lot_blocks:heat.shares.map(p=>p.block?.code).join(" | "),
      heat_lot_shares_pct:heat.shares.map(p=>p.percent).join(" | "),
      heat_lot_block_excess_c:heat.shares.map(p=>p.block?.excessC).join(" | "),
      heat_block_sha256:heatIndex.blockSource?.sha256,heat_suburb_sha256:heatIndex.suburbSource?.sha256,
      heat_source:heatIndex.url,heat_credit:heatIndex.credit,heat_block_licence:heatIndex.blockLicence,
      heat_note:heatIndex.note,heat_timing:heatIndex.timing,
    }),
    ...(hydro && hydro.vicmap && hydroIndex && hydroSource && {
      hydro_version:hydroIndex.version,hydro_layer:hydro.layer,hydro_max_m:maxHydroDistanceM??hydroIndex.radiusM,
      hydro_features:hydro.count,hydro_nearest_m:hydro.distanceM,hydro_nearest_id:hydro.sourceId,
      ...(hydro.hydroArea && {hydro_overlapping_features:hydro.hydroArea.features,
        hydro_site_m2:hydro.hydroArea.areaM2,hydro_site_pct:hydro.hydroArea.percent}),
      hydro_ufi:hydro.vicmap.ufi,hydro_pfi:hydro.vicmap.pfi,hydro_code:hydro.vicmap.code,
      hydro_quality_id:hydro.vicmap.qualityId,hydro_record_created:hydro.vicmap.created,
      hydro_source:hydroSource.url,hydro_sha256:hydroSource.sha256,hydro_retrieved:hydroIndex.retrieved,
      hydro_note:hydroIndex.note,hydro_credit:hydroIndex.credit,hydro_reuse:hydroIndex.reuse,
    }),
    ...(water && drainageIndex && sources && {
      drainage_version:drainageIndex.version,drainage_filter_code:catchmentCode??null,drainage_split:catchmentSplit??null,
      drainage_count:water.catchments.length,drainage_codes:water.catchments.map(c=>c.code).join(" | "),
      drainage_shares_pct:water.catchments.map(c=>c.percent).join(" | "),
      drainage_names:water.catchments.map(c=>drainageIndex.catchments.find(o=>o.code===c.code)?.name).join(" | "),
      drainage_selected_pct:water.catchments.find(c=>c.code===catchmentCode)?.percent??null,
      drainage_provider:drainageIndex.provider,drainage_retrieved:drainageIndex.retrieved,
      drainage_sources:sources.map(s=>s.layer+" "+s.sourceDate+" "+s.url+" "+s.sha256).join(" | "),
      drainage_note:drainageIndex.note,drainage_credit:drainageIndex.credit,drainage_reuse:drainageIndex.reuse,
      ...(water.nearby && {drainage_filter_layer:waterLayer,drainage_max_m:maxWaterDistanceM??drainageIndex.radiusM,
        drainage_features:water.nearby.count,drainage_nearest_layer:water.nearby.layer,
        drainage_nearest_id:water.nearby.sourceId,drainage_nearest_m:water.nearby.distanceM}),
    }),
    ...(line && utilityIndex && crossing && {
      utility_layer:line.layer,utility_label:line.label,utility_filter:utilityInset??"any",
      utility_lines:crossing.lines,utility_inset_lines:crossing.insetLines??null,utility_inset_status:insetGroup(crossing),
      utility_first_id:crossing.firstSourceId,utility_inset_m:utilityIndex.insetM,utility_min_line_m:utilityIndex.minLineM,
      utility_sha256:utilityIndex.sha256,utility_retrieved:utilityIndex.retrieved,utility_provider:line.provider,
      utility_source_date:line.sourceDate,utility_url:line.url,utility_credit:line.credit,utility_reuse:line.reuse,
      utility_limitations:line.limitations,utility_note:utilityIndex.note,
    }),
    ...(sewer && sewerArchive && {sewer_review:sewerReview,sewer_version:sewerArchive.version,
      sewer_inside:sewer.inside,sewer_boundary:sewer.boundary,sewer_nearby:sewer.nearby,
      sewer_first_layer:sewer.firstLayer,sewer_first_id:sewer.firstSourceId,
      sewer_provider:sewerArchive.provider,sewer_retrieved:sewerArchive.retrieved,sewer_source:sewerArchive.sourceUrl,
      sewer_sha256:sewerArchive.sha256,sewer_note:sewerArchive.note}),
    ...(photo && {photo_version:photoArchive?.version,photo_earlier:photo.captures[0].acquired,photo_later:photo.captures[1].acquired,
      photo_overlap_pct:photo.coveragePercent,photo_sampled_m2:photo.sampledM2,photo_shared_m2:photo.sharedM2,
      photo_compared_m2:photo.litM2,photo_credits:unique(photo.captures.map(c=>c.credit))}),
    ...(review && {photo_review_uuid:review.addressUuid,photo_comparison:review.version,
      photo_flagged_m2:review.flaggedM2,photo_flag_count:review.spots.length,
      photo_contexts:unique(review.spots.map(s=>s.kind)),photo_note:"Colour differences only. Check both dates."}),
    ...(match && {matched_code:match.code,matched_m2:match.areaM2,matched_site_pct:match.percent,
      matched_under_1_pct:Number(match.small),matched_repaired_ids:unique(match.repairedSourceIds??[]),
      matched_name:option?.name,matched_release:planning?.version,
      matched_source:source?.url,matched_retrieved:source?.retrieved,matched_credit:planning?.credit}),
    ...(s.within && {within_lot_m2:s.within.lotM2,within_planning_m2:s.within.planningM2,
      within_study_m2:s.within.studyM2,within_either_m2:s.within.eitherM2,within_footprint_m2:s.within.footprintM2,
      within_strip_m2:s.within.stripM2,within_paving_m2:s.within.pavingM2}),
    linked_uuids:unique(s.addresses.map(a=>a.uuid)),linked_addresses:unique(s.addresses.map(a=>a.name)),
    linked_streets:unique(s.addresses.map(a=>a.streetName)),
    search_uuids:unique(s.addresses.map(a=>a.local?.uuid)),geometry:s.lot?.type,status:s.status,
    sal_code:salCode,lot_m2:s.lotM2,equivalent_depth_m:s.screening?.depthM,
    longest_named_frontage_m:s.screening?.longestFrontageM,building_coverage_percent:s.screening?.coveragePercent,
    outside_footprint_m2:s.screening?.remainingM2,corner_candidate:s.screening?.cornerCandidate?.toString(),
    adjoining_pfis:unique(s.screening?.adjoining.map(v=>v.id)??[]),largest_pair_m2:s.screening?.adjoining[0]?.combinedM2,overlapping_pfis:unique(s.overlappingIds),checks:unique(s.checks),
    layers:category(s.planningM2,s.studyM2),planning_m2:s.planningM2,planning_codes:unique(s.controls.map(c=>c.code)),
    planning_ufis:unique(s.controls.map(c=>c.ufi)),study_m2:s.studyM2,study_ids:unique(s.studies.map(c=>c.studyId)),
    study_features:unique(s.studies.map(c=>c.objectId)),study_names:unique(s.studies.map(c=>c.name)),
    study_dates:unique(s.studies.map(c=>c.date)),accepted_dates:unique(s.studies.map(c=>c.accepted)),
    study_sources:unique(s.studies.map(c=>c.source)),common_m2:s.commonM2,either_m2:s.eitherM2,
    footprint_m2:s.footprintM2,footprint_ids:unique(s.footprintIds),
    planning_building_m2:s.planningBuildingM2,study_building_m2:s.studyBuildingM2,
    unconfirmed_candidate_study_m2:s.candidateStudyM2,grade_pct:s.gradePercent,elevation_m_ahd:s.elevationAhd,
    ground_coverage:s.groundCoverage,ground_samples:s.groundSamples,ground_step_m:s.groundStepM,
    relief_m:s.reliefM,downhill_deg:s.downhillBearing,canopy_pct:s.canopyPercent,crown_centres:s.crowns,survey_trees:s.surveyTrees,
    frontage_m:s.frontageM,frontage_segments:s.frontages.length,estimated_segments:s.measuredSides,
    road_pfis:unique(s.frontages.map(x=>x.roadId)),reserve_pfis:unique(s.frontages.flatMap(x=>x.reserveIds)),
    strip_district_median_m:s.stripComparison?.medianM,strip_district_count:s.stripComparison?.measuredSites,
    strip_district_at_least_as_wide:s.stripComparison?.atLeastAsWide,
    roads:unique(s.frontages.map(x=>x.road)),strip_width_m:s.stripWidthM,strip_m2:s.stripM2,strip_support_min:s.support,
    strip_in_reserve_pct:s.reservePercent,mapped_trail_m:s.trailM,strip_paving_m2:s.pavingM2,
    crossings:s.crossings,street_trees:s.streetTrees,green_m2:s.greenM2,dark_m2:s.darkM2,
    snapshot:r.version,register:r.register,planning_release:r.planning,planning_retrieved:r.planningDate,
    study_sha256:r.study,study_url:r.studyUrl,study_event:r.study ? "1% AEP, existing condition" : "",
    elevation_release:r.elevation,street_release:r.streets,street_retrieved:r.streetDate,
    sources:unique(r.sources.map(v=>v.name+" "+v.date)),credit:r.credit,
  };
}

type ExportData=Pick<SiteResults,"release"|"salCode"|"note"|"results"|"planning"|"photoArchive"|"sewerArchive"> &
  Partial<Pick<SiteResults,"heatIndex"|"hydroIndex"|"hydroMatches"|"sewerMatches"|"utilityIndex"|"utilityMatches"|"totals"|"drainageMatches"|"drainageIndex">> &
  Pick<SiteQuery,"sewerReview"|"utilityLayer"|"utilityInset"|"streetName"|"maxHydroDistanceM"|"catchmentCode"|"catchmentSplit"|"waterLayer"|"maxWaterDistanceM">;

export function siteCsv(data:ExportData,header=true) {
  const rows=data.results.map(site=>attributes(site,data));
  return rows.length ? csv([...(header ? [Object.keys(rows[0])] : []),...rows.map(row=>Object.values(row))]) : "";
}

/** Site exports have exactly one lot per record. Evidence exports explicitly
 * identify the geometry kind so a path or building cannot be counted as land. */
export function siteGeoJson(data:ExportData,layers=false) {
  const {release,results,totals,note}=data;
  return {type:"FeatureCollection",release,totals,note,heatIndex:data.heatIndex??undefined,features:results.flatMap(site=>{
    if (!site.lot) throw Error("Site geometry is missing. Retry the export.");
    const properties=attributes(site,data);
    const items=[{kind:"lot",geometry:site.lot},...(layers ? [
      ...site.layers,...site.trails.map(geometry=>({kind:"trail",geometry})),
    ] : [])];
    const shapes=items.map(({kind,geometry})=>({type:"Feature",geometry,properties:{...properties,kind,geometry:geometry.type}}));
    const review=site.photoCoverage?.review;
    if (!layers || !review) return shapes;
    const points=review.spots.map(reviewPoint).map(p=>({...p,properties:{...properties,geometry:p.geometry.type,...p.properties}}));
    return [...shapes,...points];
  })};
}

export function assessmentGeoJson({release,site,note,heatIndex}:Assessment) {
  return siteGeoJson({release,results:[site],note,heatIndex},true);
}

function validHeat(page:SiteResults,query:SiteQuery) {
  if (!page.heatIndex || page.heatIndex.version!==query.heatVersion) return false;
  return page.results.every(site=>{
    const h=site.heat;
    if (!h || h.addressId!==matchingAddress(site,query.streetName).id || !meetsHeat(h,query) ||
        !!h.block!==(h.pinStatus==="mapped") || !!h.suburb!==(h.suburbStatus==="mapped")) return false;
    const sums=h.shares.reduce((n,p)=>n+p.percent,0);
    return h.coveragePercent>=0 && h.coveragePercent<=100 && Math.abs(sums-h.coveragePercent)<1e-7 &&
      h.shares.every(p=>p.block?.code && p.percent>0);
  });
}

function validHydro(page:SiteResults,query:SiteQuery) {
  const index=page.hydroIndex;
  if (!index || index.version!==query.hydroVersion ||
      !index.sources.some(s=>s.available && s.layer===query.hydroLayer)) return false;
  return page.results.every(site=>{
    const m=page.hydroMatches?.[site.addresses[0].id];
    const area=m?.hydroArea;
    if (query.hydroLayer==="waterbodies" && (!area || !Number.isFinite(area.areaM2) || area.areaM2<0 ||
        !Number.isFinite(area.percent) || area.percent<0 || area.percent>100 ||
        !Number.isInteger(area.features) || area.features<0 || area.features>m.count ||
        (area.features>0)!==(area.areaM2>0) || (area.percent>0)!==(area.areaM2>0) ||
        (area.areaM2>0 && m.distanceM!==0))) return false;
    if (area && query.hydroLayer!=="waterbodies") return false;
    return m && m.layer===query.hydroLayer && validHydroRecord(m.layer,m.sourceId,m.vicmap) &&
      Number.isInteger(m.count) && m.count>0 && Number.isFinite(m.distanceM) &&
      m.distanceM>=0 && m.distanceM<=(query.maxHydroDistanceM??index.radiusM);
  });
}

function validDrainage(page:SiteResults,query:SiteQuery) {
  const index=page.drainageIndex;
  if (!index || index.version!==query.drainageVersion) return false;
  const codes=new Set(index.catchments.map(c=>c.code));
  return page.results.every(site=>{
    const match=page.drainageMatches?.[site.addresses[0].id];
    if (!match?.catchments.length || !meetsCatchments(match.catchments,query)) return false;
    const {catchments,nearby}=match;
    if (catchments.some((p,i)=>!codes.has(p.code) || !(p.percent>0 && p.percent<=100) ||
        (i>0 && p.percent>catchments[i-1].percent)) ||
        Math.abs(catchments.reduce((sum,p)=>sum+p.percent,0)-100)>1e-5) return false;
    if (!query.waterLayer) return !nearby;
    return !!nearby?.sourceId && Number.isInteger(nearby.count) && nearby.count>0 &&
      index.sources.some(s=>s.available && s.layer===nearby.layer && s.layer!=="mw_drain_catchments") &&
      (query.waterLayer==="any" || query.waterLayer===nearby.layer) &&
      Number.isFinite(nearby.distanceM) && nearby.distanceM>=0 && nearby.distanceM<=(query.maxWaterDistanceM??index.radiusM);
  });
}

export async function selectionExport(query:SiteQuery,selection:SiteResults,signal:AbortSignal,
  progress:(count:number)=>void,format:"csv"|"geojson"|"layers") {
  const {release,totals,note,photoArchive,sewerArchive}=selection;
  const {sewerReview,utilityLayer,utilityInset,streetName}=query;
  const heatIndex=byHeat(query) ? selection.heatIndex : undefined;
  if ((byHeat(query) || query.heatVersion) &&
      (!heatIndex?.version || (query.heatVersion && query.heatVersion!==heatIndex.version))) {
    throw Error("Check the heat layer before exporting.");
  }
  const hydroIndex=query.hydroLayer ? selection.hydroIndex : undefined;
  if ((query.hydroLayer || query.hydroVersion || query.maxHydroDistanceM!=null) &&
    (!hydroIndex?.version || (query.hydroVersion && query.hydroVersion!==hydroIndex.version))) {
    throw Error("Check the Vicmap Hydro snapshot before exporting.");
  }
  const drainageIndex=byDrainage(query) ? selection.drainageIndex : undefined;
  if ((byDrainage(query) || query.drainageVersion || query.maxWaterDistanceM!=null) &&
    (!drainageIndex?.version || (query.drainageVersion && query.drainageVersion!==drainageIndex.version))) {
    throw Error("Check the drainage map before exporting.");
  }
  const utilityIndex=utilityLayer ? selection.utilityIndex : undefined;
  const line=utilityIndex?.options.find(o=>o.layer===utilityLayer);
  if ((utilityLayer || utilityInset || query.utilityDigest) &&
      (!line || !utilityIndex?.sha256 || (query.utilityDigest && query.utilityDigest!==utilityIndex.sha256))) {
    throw Error("Check the local service crossing before exporting.");
  }
  if (!!sewerReview!==!!sewerArchive) throw Error("Check the local sewer filter before exporting.");
  if ((query.minPhotoPercent!=null || query.photoReview) && !photoArchive) throw Error("No verified photo pairs for this selection.");
  const pinned={...query,hydroVersion:hydroIndex?.version,heatVersion:heatIndex?.version,drainageVersion:drainageIndex?.version,utilityDigest:utilityIndex?.sha256,photoVersion:photoArchive?.version,sewerVersion:sewerArchive?.version};
  const checkPlanning=query.planningCode || query.heritage || query.zoneCode;
  const planning=checkPlanning ? selection.planning : undefined;
  if (checkPlanning && !planning) throw Error("No verified planning coverage for this selection.");
  // Materialise a page at a time. A district export can contain tens of
  // thousands of features, much larger than the map data kept in memory.
  const parts:BlobPart[]=[];
  const seen=new Set<string>();
  const expected=selection.matchedIds.length ? new Set(selection.matchedIds) : undefined;
  if (format!=="csv") {
    const meta=JSON.stringify({type:"FeatureCollection",release,totals,note,planning,photoArchive:photoArchive??undefined,sewerArchive:sewerArchive??undefined,
      heatIndex,hydroIndex,drainageIndex,utilityIndex:line ? {...utilityIndex,options:[line]} : undefined,selection:pinned});
    parts.push(meta.slice(0,-1)+',"features":[');
  }
  let cursor:string|undefined;
  do {
    const url=siteUrl({...pinned,cursor,snapshot:release.version,planningVersion:planning?.version??query.planningVersion,overview:undefined,limit:250,
      geometry:format==="layers" ? "all" : "lot"});
    const page:SiteResults=await requestEvidence(url,signal);
    if (page.release.version!==release.version || page.totals.sites!==totals.sites || !page.results.length ||
        (heatIndex && !validHeat(page,pinned)) ||
        (hydroIndex && !validHydro(page,pinned)) ||
        (drainageIndex && !validDrainage(page,pinned)) ||
        (utilityIndex && (page.utilityIndex?.sha256!==utilityIndex.sha256 ||
          !page.utilityIndex.options.some(o=>o.layer===utilityLayer) || page.results.some(r=>{
            const m=page.utilityMatches?.[r.addresses[0].id];
            return !m?.firstSourceId || !Number.isInteger(m.lines) || m.lines<1 || m.insetLines===undefined ||
              (m.insetLines!==null && (!Number.isInteger(m.insetLines) || m.insetLines<0 || m.insetLines>m.lines)) ||
              (utilityInset && insetGroup(m)!==utilityInset);
          }))) ||
        page.sewerArchive?.version!==sewerArchive?.version ||
        (sewerArchive && page.results.some(r=>{
          const match=page.sewerMatches?.[r.addresses[0].id];
          return !match?.firstSourceId || !match.firstLayer || match.inside+match.boundary+match.nearby<1 ||
            (sewerReview==="inside" && !match.inside) || (sewerReview==="outside" && match.inside>0);
        })) ||
        page.photoArchive?.version!==photoArchive?.version ||
        (photoArchive && page.results.some(r=>r.photoCoverage?.captures.length!==2)) ||
        (query.photoReview && page.results.some(r=>!r.photoCoverage?.review?.spots.some(p=>query.photoReview==="flagged" || p.kind===query.photoReview))) ||
        (planning && (planning.version!==page.planning?.version || query.planningCode && page.results.some(r=>r.planningMatch?.code!==query.planningCode)))) {
      throw Error("The selection changed. Restart the export.");
    }
    const first=seen.size===0;
    for (const row of page.results) {
      if (streetName) {
        const match=matchingAddress(row,streetName);
        const pin=page.streetMatches?.[row.addresses[0].id]??row.addresses[0];
        if (!match.streetName || match.id!==pin.id || match.uuid!==pin.uuid ||
            match.streetName!==streetLabel(streetName)) throw Error("The matching address changed. Restart the export.");
      }
      if (!row.lot || seen.has(row.key) || (expected && !expected.delete(row.addresses[0].id))) {
        throw Error("A site was duplicated, missing or outside the selection.");
      }
      seen.add(row.key);
    }
    const data={...page,maxHydroDistanceM:query.maxHydroDistanceM,sewerReview,utilityLayer,utilityInset,streetName,catchmentCode:query.catchmentCode,
      catchmentSplit:query.catchmentSplit,waterLayer:query.waterLayer,maxWaterDistanceM:query.maxWaterDistanceM};
    if (format==="csv") parts.push(new Blob([siteCsv(data,first)]));
    else {
      const features=siteGeoJson(data,format==="layers").features;
      parts.push(new Blob([first ? "" : ",",JSON.stringify(features).slice(1,-1)]));
    }
    progress(seen.size);
    cursor=page.nextCursor??undefined;
  } while (cursor);
  if (seen.size!==totals.sites || expected?.size) throw Error("The export was incomplete. Retry the export.");
  if (format!=="csv") parts.push("]}");
  return new Blob(parts,{type:format==="csv" ? "text/csv;charset=utf-8" : "application/geo+json"});
}
