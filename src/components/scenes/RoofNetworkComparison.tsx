"use client";

import { useState } from "react";
import { scenePathData, type SceneModelSnapshot, type SceneObject } from "@/lib/scene-types";
import { ROOF_LINE_COLORS } from "@/lib/scene-roof-lines";
import { roofPhotoReviews } from "@/lib/roof-photo-reviews";
import { isShapeDrawing, type DrawingChoice, type RoofFace, type RoofNetworkView, type TerraceStep, type ValleyModel, type WingSuggestion } from "./useSceneRoofNetwork";
const statusText: Record<string, string> = {
  original: "No junction had enough independent image evidence to move.",
  optical_fit: "The aerial supports a junction adjustment.",
  image_reviewed: "AI retraced the visible folds. Dashed white lines mark seams whose type needs a human check.",
  topology_guard: "Moving these lines would break the roof geometry. The earlier fit is shown.",
  needs_wider_image: "The roof is cut by the frame. A wider aerial is needed.",
  unresolved_form: "The roof form needs a human check.",
  flat_model: "The model identified a flat roof.",
  below_fit_area: "This outline encloses less than one square metre. Check whether it belongs to a roof.",
  invalid_outline: "The roof outline needs repair before checking the folds.",
  excluded_structure: "This object is outside automatic roof-line review.",
  needs_longer_fit: "This roof needs a longer fitting pass.",
  needs_geometry_review: "The roof could not be fitted consistently. Check the outline and roof form.",
};

const faceColors = ["#51b4d5", "#e7b65f", "#80c292", "#bba2dc", "#e69887", "#79bcc1"];
const eaveCornerStyles = {
  corrected: { fill: "#ffae65", title: "Roof corner moved to the visible eave above the shadow" },
  inferred: { fill: "#9cffcb", title: "Estimated corner where two eaves meet beneath foliage" },
  visible: { fill: "#d2fffb", title: "Roof corner supported by both eaves" },
  uncertain: { fill: "#31525d", title: "Roof corner needs a clearer view" },
};

export function EaveCornerMarks({ network, radius }: { network: RoofNetworkView; radius: number }) {
  const evidence = network.eaveKeypoints;
  return <>
    {evidence?.applied && evidence.inferredSpans?.map(([a, b], i) =>
      <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#9cffcb" strokeDasharray="6 4"
        strokeWidth={2.3} vectorEffect="non-scaling-stroke"><title>Eave projected beneath foliage</title></line>
    )}
    {evidence?.corners?.map(corner => {
      const corrected = evidence.applied && corner.status === "shadow-correction";
      const inferred = evidence.applied && corner.status === "inferred";
      const [x, y] = corrected || inferred ? corner.point : corner.original;
      const state = corrected ? "corrected" : inferred ? "inferred" : corner.status === "visible" ? "visible" : "uncertain";
      const { fill, title } = eaveCornerStyles[state];
      return <rect key={corner.vertex} data-eave-corner={corner.vertex} data-eave-state={state}
        x={x-radius} y={y-radius} width={2*radius} height={2*radius}
        fill={fill} stroke="#132b38"
        strokeWidth={1.1} vectorEffect="non-scaling-stroke">
        <title>{title}</title>
      </rect>;
    })}
    {network.wingJunctions?.map(j => <circle key={j.id} data-wing-junction={j.id} cx={j.point[0]} cy={j.point[1]}
      r={radius} fill="#ffe59a" stroke="#382e1c" strokeWidth={1.1} vectorEffect="non-scaling-stroke"><title>Junction of pitched wings</title></circle>)}
    {network.fittedCrests?.flatMap(crest => crest.after.map(([x, y], end) => (
      <circle key={crest.ridge + "-" + end} data-crest-contact={crest.ridge} cx={x} cy={y}
        r={radius * 0.8} fill="#ffe59a" stroke="#382e1c" strokeWidth={1.1} vectorEffect="non-scaling-stroke">
        <title>Ridge meets a visible diagonal fold here</title>
      </circle>
    )))}
    {network.lines?.filter(line => line.inferredFromJunctions).flatMap(line =>
      line.points.map(([x, y], end) => (
        <circle key={line.id + "-return-" + end} data-valley-junction={line.id} cx={x} cy={y}
          r={radius} fill="none" stroke="#ffe59a" strokeWidth={1.4} vectorEffect="non-scaling-stroke">
          <title>Short valley meets the adjoining folds here</title>
        </circle>
      ))
    )}
  </>;
}

export function RoofFaceMarks({ faces }: { faces?: RoofFace[] }) {
  return faces?.map((face, index) => <path key={face.id} data-roof-face={face.id}
    d={[face.ring, ...face.holes].map(ring => `M${ring.map(p => p.join(",")).join("L")}Z`).join(" ")}
    fill={faceColors[index % faceColors.length]} fillOpacity={0.19} fillRule="evenodd" pointerEvents="none">
    <title>Estimated roof face · {face.areaM2.toFixed(1)} m² in plan{face.slopeDeg != null && ` · estimated pitch ${face.slopeDeg.toFixed(1)}°`}</title></path>);
}

export function TerraceStepMarks({ steps, review = false }: { steps?: TerraceStep[]; review?: boolean }) {
  return steps?.map(({ id, points }) => <g key={id} data-terrace-step={id}>
    <title>{review ? "Possible terrace boundary for review" : "Estimated terrace boundary"}</title>
    <polyline points={points.map(p => p.join(",")).join(" ")} fill="none" stroke="#3d2d1b" strokeWidth={3.8} vectorEffect="non-scaling-stroke"/>
    <polyline points={points.map(p => p.join(",")).join(" ")} fill="none" stroke="#ffba52" strokeWidth={2} strokeDasharray={review ? "3 4" : undefined} vectorEffect="non-scaling-stroke"/>
  </g>);
}

export function RoofFaceSummary({ network }: { network: RoofNetworkView }) {
  const count = network.roofFaces?.length ?? 0, uncertain = network.faceAudit?.uncertainBoundaries ?? 0;
  if (network.wingJunctions?.length) {
    const valleys = network.lines?.filter(line => line.kind === "valley").length ?? 0;
    return <span data-pitched-wing-count={network.wingJunctions.length}>Intersecting pitched wings · {network.wingJunctions.length} photographed junctions · {valleys} estimated valleys · faces under review</span>;
  }
  const open = network.faceAudit?.openFolds ?? 0;
  const paths = network.drawing?.modelRetrace?.missingValleyPaths?.length;
  const lighting = network.drawing?.modelRetrace?.lightingReview;
  const steps = network.drawing?.modelRetrace?.raisedStepChecks?.length ?? 0;
  const contacts = network.drawing?.modelRetrace?.valleyContactCheck?.checks;
  const sideEdges = contacts?.filter(c => c.decision === "withheld").length ?? 0;
  const shortReturns = network.drawing?.modelRetrace?.intersectingPitchModel?.shortReturnsForReview.length ?? 0;
  const sideReview = sideEdges > 0 && <span data-eave-side-review={sideEdges}> · {sideEdges} possible roof-level {sideEdges === 1 ? "change" : "changes"}{shortReturns > 0 && ` and ${shortReturns} short ${shortReturns === 1 ? "return" : "returns"} at a ridge tip`} under Unclassified seams</span>;
  const ends = network.lines?.some(line => line.inferredUnderCanopy)
    ? network.drawing?.modelRetrace?.canopyCompletion?.ends.length ?? 0
    : 0;
  const covers = network.roofAttachments?.length ?? 0;
  const boundaries = network.terraceSteps?.length ?? 0;
  const boundaryLabel = `${boundaries} estimated terrace ${boundaries === 1 ? "boundary" : "boundaries"}`;
  const openSteps = network.faceAudit?.openTerraceSteps ?? 0;
  const localSteps = boundaries > 0 && <span data-local-terrace-count={boundaries}> · {boundaryLabel}{openSteps > 0 && ` · ${openSteps} awaiting region closure`}</span>;
  if (network.roofForm?.branch === "panel-covered surface")
    return <span data-roof-form="obscured">Roof surface obscured by panels · review needed</span>;
  if (network.roofForm?.branch === "continuous main surface")
    return <span data-roof-form="main-surface">One main roof face · {covers} attached {covers === 1 ? "cover" : "covers"} · pitch unmeasured</span>;
  if (network.roofForm?.branch === "main roof under review")
    return <span data-roof-form="unresolved">Main roof under review · {network.lines?.length ?? 0} remaining fold proposals</span>;
  if (network.roofForm?.branch === "single continuous surface" && count === 1)
    return <span data-roof-form="single-surface">One continuous roof face · pitch unmeasured</span>;
  if (network.roofForm?.family === "low-slope") {
    return <span data-roof-form="low-slope">Likely low-slope roof · {count} {count === 1 ? "region" : "regions"} · {boundaryLabel}{openSteps > 0 && ` · ${openSteps} awaiting region closure`}{!!network.terraceReview?.length && ` · ${network.terraceReview.length} for review`}</span>;
  }
  if (network.roofForm?.family === "mixed" || network.roofForm?.family === "unresolved")
    return <span data-roof-form={network.roofForm.family}>{network.roofForm.family === "mixed" ? "Likely mixed roof" : "Roof form uncertain"} · {network.lines?.length ?? 0} image-supported folds{localSteps}{sideReview}</span>;
  if (!count && paths === undefined && !ends && !covers && !boundaries) return null;
  return <span>{count === 0 ? (paths !== undefined ? "Valley review" : "Roof lines") : count === 1 ? "One region · internal divisions unconfirmed" : `${count} estimated faces`}
    {localSteps}{sideReview}
    {ends > 0 && <span data-inferred-roof-ends={ends}> · {ends === 1 ? "One triangular roof end inferred" : `${ends} triangular roof ends inferred`} near tree cover</span>}
    {covers > 0 && <span data-single-plane-cover-count={covers}> · {covers === 1 ? "Likely single-plane cover" : `${covers} likely single-plane covers`} · pitch unmeasured</span>}
    {!!network.endpointChecks?.length && <span data-endpoint-check> · a possible duplicate valley needs review</span>}
    {open > 0 && ` · ${open} ${open === 1 ? "fold has" : "folds have"} an unresolved face connection`}
    {paths !== undefined && <span data-missing-path-count={paths}> · {paths === 0 ? "No additional valley suggested" : `${paths} additional ${paths === 1 ? "valley" : "valleys"} suggested for review`}</span>}
    {lighting?.usedAlternate && <span data-valley-lighting="alternate"> · Valley review uses the clearer aligned aerial.</span>}
    {lighting && !lighting.usedAlternate && lighting.lowLightShare >= 0.14 && <span data-valley-lighting="low">{lighting.paired
      ? " · Part of the first aerial is dark. Check valley endpoints against the second capture."
      : " · Part of the roof is dark in the only aligned aerial. Check valley endpoints here."}</span>}
    {steps > 0 && ` · check ${steps} possible raised ${steps === 1 ? "step" : "steps"} marked with amber circles`}
    {uncertain > 0 && ` · ${uncertain} ${uncertain === 1 ? "boundary needs" : "boundaries need"} a fold type`}</span>;
}

export function RaisedStepMarks({ network, radius }: { network?: RoofNetworkView; radius: number }) {
  return network?.drawing?.modelRetrace?.raisedStepChecks?.map(({ id, points: [a, b] }) =>
    <circle key={id} data-raised-step={id} cx={(a[0] + b[0]) / 2} cy={(a[1] + b[1]) / 2} r={radius}
      fill="none" stroke="#ffb85a" strokeWidth={1.8} vectorEffect="non-scaling-stroke">
      <title>Possible raised step. Check the level on each side.</title>
    </circle>);
}

export function FieldworkEave({ network }: { network: RoofNetworkView }) {
  const basis = network.drawing?.outlineBasis;
  const automatic = network.drawing?.automaticEave;
  if (!basis && !automatic) return null;
  return <div className="scene-outline-version" role="status" data-fieldwork-eave={basis?.state}>
    {automatic && <span data-automatic-eave-legend>Dashed gold shows the automatic eave from the {automatic.source}. {basis?.ring && "The roof lines use the saved Fieldwork outline."}</span>}
    {basis && <><span>{basis.message}</span>
    <a href={basis.url} target="_blank" rel="noreferrer">Edit eave in Fieldwork</a>
    <button type="button" className="review-button" onClick={network.refresh}>Refresh outline</button>
    {basis.revision != null && <small>Fieldwork revision {basis.revision}</small>}</>}
  </div>;
}

export function WingReviewToggle({ network }: { network: RoofNetworkView }) {
  const count = network.wingSuggestions?.length ?? 0;
  if (!count) return null;
  return <label><input type="checkbox" data-wing-review checked={network.showWingSuggestions}
    onChange={e => network.setWingSuggestions(e.target.checked)}/> Show {count} {(network.view === "firstvalley" || network.view === "selectedvalleys" || network.view === "valleyforks" || network.view === "valleyoutlets" || network.view === "shadoweaves" || network.view === "layeredpitches" || network.view === "sidepitches" || network.view === "jointpitches" || network.view === "branchplanes" || network.view === "shadowplanes" || network.view === "planeintersections" || network.view === "valleystops" || network.view === "pitchmeetings" || network.view === "valleyrelease" || network.view === "valleylayouts" || network.view === "valleychoices") ? "possible first valleys" : network.view === "pairedvalleys" ? "possible paired valleys" : "whole-wing suggestions"} for review</label>;
}

export function WingReviewMarks({ suggestions, radius }: { suggestions?: WingSuggestion[]; radius: number }) {
  return suggestions?.map(s => s.kind === "apex"
    ? <circle key={s.id} data-wing-suggestion={s.kind} cx={s.point[0]} cy={s.point[1]} r={radius}
        fill="none" stroke="#ffae57" strokeWidth={1.8} strokeDasharray="2 2" vectorEffect="non-scaling-stroke"><title>Possible apex · for review</title></circle>
    : <polyline key={s.id} data-wing-suggestion={s.kind} points={s.points.map(p => p.join(",")).join(" ")}
        fill="none" stroke="#ffae57" strokeWidth={2} strokeDasharray="5 4" vectorEffect="non-scaling-stroke"><title>{s.source === "checkAdjacentCrestOrValley" ? "Check adjacent ridge or valley" : `Possible ${s.kind} · for review`}</title></polyline>);
}

export function ParallelFoldMarks({ pairs, size }: { pairs: RoofNetworkView["parallelChecks"]; size: number }) {
  return pairs.map(({lines, point: [x, y], gapM, kinds}) => <path key={lines.join("/")} data-parallel-folds data-parallel-valleys={(!kinds || kinds.every(k => k === "valley")) || undefined}
    transform={`translate(${x} ${y})`} d={`M 0 ${-size} L ${size} 0 L 0 ${size} L ${-size} 0 Z`}
    fill="none" stroke="#ffac5e" strokeWidth={2} vectorEffect="non-scaling-stroke">
    <title>{kinds ? kinds.join(" / ") : "Valley pair"} · {gapM.toFixed(2)} m apart</title></path>);
}

export function GableJoinMarks({ joins }: { joins: RoofNetworkView["gableJoins"] }) {
  return joins.map(join => <polyline key={join.ridges.join("/")} data-gable-join
    points={join.visibleJoinPoints.map(point => point.join(",")).join(" ")} fill="none" stroke="#f1f2ec"
    strokeWidth={2} strokeDasharray="2 2" vectorEffect="non-scaling-stroke">
    <title>{join.evidence === "aerial_review" ? "Possible gable abutment · review aerial" : "Gable abutment · height step measured"}</title>
  </polyline>);
}

export function RoofDrawingOptions({ network, label }: { network: RoofNetworkView; label: string }) {
  if (!network.canCompare) return null;
  const options: [DrawingChoice, string][] = [["shadoweaves", "Shadowed eaves (trial)"], ["layeredpitches", "One-sided gables (trial)"], ["sidepitches", "Side extensions (trial)"], ["jointpitches", "Intersecting gables (trial)"], ["branchplanes", "Interior valley junctions (trial)"], ["shadowplanes", "Shadow edges and connected roof planes (trial)"], ["planeintersections", "Intersecting planes and photo alignment (trial)"], ["valleystops", "Valley ends and roof junctions (trial)"], ["pitchmeetings", "Where roof pitches meet (trial)"], ["valleyrelease", "Valleys fitted to aerial edges (trial)"], ["valleylayouts", "Joint ridge, hip and valley fit (trial)"], ["valleychoices", "Valley selection and inferred corners (trial)"], ["valleyoutlets", "Interior valleys and stepped eaves (trial)"], ["valleyforks", "Two valleys meeting at a junction (trial)"], ["selectedvalleys", "Repeated valleys and canopy-covered eaves (trial)"], ["firstvalley", "First valley from a photographed eave (trial)"], ["pairedvalleys", "Check valley outlets and paired branches (trial)"], ["valleyplanes", "Check adjoining roof planes (trial)"], ["colourspans", "Valleys fitted to the visible crease (trial)"], ["colourjunctions", "Valleys fitted to both ends of a colour edge (trial)"], ["wingjunctions", "Valleys aligned to photographed junctions (trial)"], ["wingvalleys", "Valleys where roof pitches meet (trial)"], ["endpointchoice", "Valleys to roof junctions (automatic trial)"], ["endpointreview", "Valleys to roof junctions with review suggestions"], ["pitchjunctions", "Small-pitch junctions (automatic trial)"], ["pitchreview", "Small-pitch junctions with review suggestions"], ["linecheck", "Roof lines with extra checks"], ["linefield", "Wider roof-line candidates"], ["eavepaths", "Review possible missing valleys"], ["drainageseams", "Review valley runs and raised steps"], ["steppedeaves", "Review stepped eaves and valleys"], ["smallreturns", "Review small eave returns"], ["connectedpitches", "Connected pitched faces (v50.1)"], ["pitchstudy", "Inspect possible pitched faces (v50.1)"], ["filtervalleys", "Filter weak valleys (v48.1 drawing)"], ["nativevalleys", "Native aerial valleys (v49.1 trial)"], ["aerialbranches", "Aerial valleys (v49 trial)"], ["confirmedchannels", "Valleys with a second check (v48.1 trial)"], ["wingchannels", "Valleys at roof wings (v48 trial)"], ["checkedshapes", "Roof shapes with valley checks (v47.1)"], ["roofshapes", "Roof shapes and intersecting wings (v47)"], ["foldrefinement", "Roof junctions and upper eaves (v46.1)"], ["continuousvalleys", "Connected hips, ridges and valleys (v45)"], ["continuousv44", "Continuous straight valleys (v44)"], ["gablelength", "Cross-gables and valley length (v43.1 trial)"], ["simplegables", "Straight ridges and cross-gable valleys (v43 trial)"], ["bendguard", "Ridge bends and protected valleys (v42.1 trial)"], ["bendvalleys", "Ridge bends and checked valleys (v42 trial)"], ["crestrepair", "Wing ridges and apexes (v41 trial)"], ["crestproposal", "Full gable proposal for review (v41)"], ["jointroof", "Connected roof faces, folds and apexes (v40 trial)"], ["facequality", "Valleys checked against the aerial (v39.1 trial)"], ["facevalleys", "Valleys between roof faces (v39 aerial trial)"], ["creaseroles", "Slope-checked roof joins (v38.2 trial)"], ["roofjoins", "Connected roof faces (v38.1 trial)"], ["roofgeometry", "Whole roof geometry (v38 trial)"], ["missingvalleys", "New valley branches (v37 trial)"], ["missingvalleywide", "More valley branches (v37 wider trial)"], ["valleycoverage", "Valley coverage (v36.1 trial)"], ["valleyedges", "Valleys to roof edges and junctions (v36 trial)"], ["valleyguard", "Protected valley lines (v35.1 trial)"], ["valleyspan", "Full valley lines (v35 trial)"], ["valleyjoins", "Checked valley endpoints (v34.2 trial)"], ["valleyends", "Valley endpoints (v34.1 trial)"], ["wingguard", "Whole-wing ridges (v33.2)"], ["segments", "Roof segments (v32.1)"], ["faces", "Face comparison (v32)"], ["structure", "Automatic valleys and apexes (v31)"], ["seams", "Photographed valley seams (v30.1)"], ["aerial", "Aerial valley junctions (v29.1)"], ["placement", "Valley placement (v28.1)"], ["gables", "Gable junctions (v23.1)"], ["weighted", "Learned valleys (v24)"], ["steps", "Stepped roof ridges (v19)"], ["axes", "Single ridge and valley lines (v18)"], ["guarded", "Check nearby lines (v17.1)"], ["distinct", "Parallel-line review (v15)"], ["saved", "Earlier model"]];
  if (network.view === "wingaxes") options.splice(1, 0, ["wingaxes", "Ridge and apex trial (v33)"]);
  if (network.view === "wingridges") options.splice(1, 0, ["wingridges", "Whole-wing comparison (v33.1)"]);
  if (network.view === "consensus") options.push(["consensus", "Parallel-line trial (v17)"]);
  if (network.view === "endpoints") options.push(["endpoints", "Endpoint trial (v16)"]);
  if (network.hasModel) options.push(["model", "AI model"]);
  if (network.hasProposal) options.push(["proposal", network.reviewedProposal ? "AI retrace" : "Optical proposal"]);
  options.push(["direct", "Direct valleys (v8)"], ["crests", "Ridges, hips and apexes (v9)"], ["detail", "Detailed ridges and apexes (v10)"], ["wings", "Roof wing ridges (v11)"], ["continuity", "Ridges and valleys (v13)"], ["recovery", "Ridges and valleys (v14)"]);
  return <div className="review-view-switch" role="group" aria-label={label}>
    {options.map(([view, title]) => <button key={view} type="button" data-view={view}
      aria-pressed={network.view === view} onClick={() => network.setView(view)}>{title}</button>)}
  </div>;
}

export default function RoofNetworkComparison({ scene, roof, image, network }: {
  scene: SceneModelSnapshot; roof: SceneObject; image: string; network: RoofNetworkView;
}) {
  const [open, setOpen] = useState(false);
  const [showHips, setShowHips] = useState(false);
  const [showChannelChecks, setShowChannelChecks] = useState(false);
  const { drawing, error, view, lines } = network;
  const channelChecks = view === "confirmedchannels" ? drawing?.modelRetrace?.wingChannelReview ?? [] : [];
  const crossings = view === "structure" || view === "continuity" || view === "recovery" || view === "distinct" || view === "endpoints" || view === "consensus" || view === "guarded" || view === "axes" || view === "steps" || view === "weighted" || view === "gables" || view === "placement" || view === "aerial" || view === "seams"
    ? drawing?.ridgeCrossingsForReview?.[network.reviewingCrests ? "review" : "automatic"] ?? []
    : [];
  const proposal = view === "proposal";
  const direct = view === "direct" || network.crests;
  const eave = drawing?.outlineBasis;
  const fittedEave = network.eaveKeypoints?.applied ? network.eaveKeypoints : undefined;
  const ring = eave?.ring ?? fittedEave?.ring ?? drawing?.automaticEave?.ring ?? roof.ring;
  const xs = ring.map(p => p[0]), ys = ring.map(p => p[1]);
  const x = Math.max(0, Math.floor(Math.min(...xs) - 8)), y = Math.max(0, Math.floor(Math.min(...ys) - 8));
  const w = Math.max(1, Math.min(scene.image_width, Math.ceil(Math.max(...xs) + 8)) - x);
  const h = Math.max(1, Math.min(scene.image_height, Math.ceil(Math.max(...ys) + 8)) - y);
  const seeded = drawing?.input === "aerial_seed";
  const photoReviews = roofPhotoReviews.filter(entry =>
    entry.scene === scene.id && entry.object === roof.id && entry.sourceSha256 === scene.image_sha256);
  const hips = [...(drawing?.hipCandidates ?? []), ...(drawing?.hipAlternatives ?? [])];
  return <details data-daylight="night" className="scene-network" onToggle={event => { setOpen(event.currentTarget.open); if (event.currentTarget.open) network.request(); }}>
    <summary>Compare ridge and valley drawings</summary>
    {open && photoReviews.map(review => <p key={review.slug}><a className="review-button" href={`/scenes/photo-review/${review.slug}`} target="_blank" rel="noreferrer">{review.label}</a></p>)}
    {open && (error ? <><p role="alert">{error}</p><RoofDrawingOptions network={network} label="Roof drawing"/>{network.valleyModel !== "current" && <button type="button" onClick={() => network.setValleyModel("current")}>Use current ranking</button>}</> : !drawing ? <p role="status">Checking the original aerial…</p> : <>
      {!direct && view !== "model" && <p>{drawing.status === "optical_fit" && drawing.foldAudit?.needsRetrace
        ? "The adjustment leaves a junction unresolved." : statusText[drawing.status]} {drawing.status === "optical_fit" && `Largest movement ${drawing.maximumMoveM?.toFixed(2)} m.`}</p>}
      {!direct && view !== "model" && drawing.foldAudit?.needsRetrace && <p>Several long branches at one junction have weak image support, and other visible seams are missing. This roof needs a fresh trace.</p>}
      {drawing.reviewStatus === "needs_recheck" && <p>The earlier trace needs another image check.</p>}
      {(view === "valleyplanes" || view === "pairedvalleys") && !!drawing.modelRetrace?.valleyPlaneContext?.ambiguousReturns.length && <p data-parallel-rim-review>The aerial shows two parallel edges along a short roof line. Check whether it is a raised step or a valley.</p>}
      {view === "missingvalleys" && drawing.modelRetrace?.heightSource && <p>Roof faces measured on a {drawing.modelRetrace.heightSource.cellMetres.toFixed(2)} m height grid (v37.1).</p>}
      {view === "direct" && <p>{lines?.length
        ? `The direct model found ${lines.length} possible ${lines.length === 1 ? "valley" : "valleys"} on this roof.`
        : "The direct model found no valley above its review threshold."}</p>}
      {(isShapeDrawing(view) || view === "continuousv44" || view === "continuousvalleys" || view === "gablelength" || view === "simplegables" || view === "bendguard" || view === "bendvalleys" || view === "crestproposal" || view === "crestrepair" || view === "jointroof" || view === "facequality" || view === "facevalleys" || view === "creaseroles" || view === "roofjoins" || view === "roofgeometry" || view === "missingvalleywide" || view === "missingvalleys" || view === "valleycoverage" || view === "valleyedges" || view === "valleyguard" || view === "valleyspan" || view === "valleyjoins" || view === "valleyends" || view === "wingguard" || view === "wingridges" || view === "wingaxes" || view === "segments" || view === "faces") && <RoofFaceSummary network={network}/>}
      {(view === "endpointchoice" || view === "endpointreview") && drawing.modelRetrace && <p data-roof-line-field>
        {drawing.modelRetrace.lines.filter(line => line.kind === "valley" && !line.reviewOnly).length} automatic valleys.
        {view === "endpointreview" && <span> {drawing.modelRetrace.reviewCount ?? 0} dashed lines for review.</span>}
      </p>}
      {(view === "pitchjunctions" || view === "pitchreview") && drawing.modelRetrace && <p data-roof-line-field>
        Compared with the wider drawing, {drawing.modelRetrace.addedToWider ?? 0} new automatic lines and {drawing.modelRetrace.deferred ?? 0} earlier lines withheld.
        {view === "pitchreview" && <span> {drawing.modelRetrace.reviewCount ?? 0} dashed suggestions for review.</span>}
      </p>}
      {(view === "linefield" || view === "linecheck") && drawing.modelRetrace && <p data-roof-line-field>{lines?.filter(l => l.kind === "ridge").length ?? 0} ridges · {lines?.filter(l => l.kind === "hip").length ?? 0} hips · {lines?.filter(l => l.kind === "valley").length ?? 0} valleys. {drawing.modelRetrace.added ?? 0} added to the previous drawing. {view === "linecheck" && !!drawing.modelRetrace.deferred && <button type="button" className="review-button" onClick={() => network.setView("linefield")}>Show {drawing.modelRetrace.deferred} more for review</button>}</p>}
      {network.crests && view !== "endpointchoice" && view !== "endpointreview" && view !== "pitchreview" && view !== "pitchjunctions" && view !== "linefield" && view !== "linecheck" && <p>{(isShapeDrawing(view) || view === "continuousv44" || view === "continuousvalleys" || view === "gablelength" || view === "simplegables" || view === "bendguard" || view === "bendvalleys" || view === "crestproposal" || view === "crestrepair" || view === "jointroof" || view === "facequality" || view === "facevalleys" || view === "creaseroles" || view === "roofjoins" || view === "roofgeometry") && drawing.modelRetrace?.source === "registered heights and aerial" ? "Predicted from the aerial and measured heights" : "Predicted from this aerial"} · {lines?.filter(l=>l.kind==="ridge").length ?? 0} ridges · {lines?.filter(l=>l.kind==="hip").length ?? 0} hips · {network.apexes?.length ?? 0} apex points · {lines?.filter(l=>l.kind==="valley").length ?? 0} valleys.</p>}
      {view === "crestproposal" && drawing.modelRetrace && <p>{drawing.modelRetrace.status === "No separate gable proposal" ? "This roof has no separate gable proposal. The automatic drawing is shown." : "This proposal shows the complete gable layout for human review."}</p>}
      {(isShapeDrawing(view) || view === "continuousv44" || view === "continuousvalleys" || view === "gablelength" || view === "simplegables" || view === "bendguard" || view === "bendvalleys" || view === "crestrepair" || view === "jointroof") && drawing.modelRetrace?.jointLayout && <p>{({
        image_fitted_gable: "The ridge follows the crest between the two gable ends.",
        image_fitted_hips: "The roof faces meet along the hips, ridges and valleys fitted to this aerial.",
        previous: "The model kept the earlier face boundaries and fold lines.",
        earlier: "The model restored an earlier aerial drawing with a continuous valley.",
        "valley-repair": "The model reconnected earlier valley proposals to the adjoining roof faces.",
      } as Record<string, string>)[drawing.modelRetrace.jointLayout] ?? "The model fitted the roof faces, fold lines and high points together."}</p>}
      {(view === "simplegables" || isShapeDrawing(view) || view === "continuousv44" || view === "continuousvalleys" || view === "gablelength") && drawing.modelRetrace?.wingRepair?.some(repair => repair.ridge) && <p>The smaller gable’s ridge meets its two valleys at a shared junction.</p>}
      {(view === "roofshapes" || view === "checkedshapes") && drawing.modelRetrace?.source === "aerial" && drawing.modelRetrace.fittedShape === null &&
        <p>This aerial uses the v46.1 roof drawing.</p>}
      <FieldworkEave network={network}/>
      {view === "model" && network.roofForm && network.roofForm.family !== "pitched" && <p><RoofFaceSummary network={network}/></p>}
      {(view === "connectedpitches" || view === "pitchstudy") && drawing.modelRetrace && (!network.roofForm || network.roofForm.family === "pitched") && <p data-connected-pitch-result>
        {drawing.modelRetrace?.aerialValleyChanges?.some(q => q.action === "connected pitches")
          ? view === "pitchstudy" ? "Possible pitched layout for review. The aerial alone may support other roof shapes." : "The model traced the adjoining pitched faces as one connected roof."
          : drawing.modelRetrace?.aerialValleyChanges?.some(q => q.action === "add")
            ? "The model traced a valley between adjacent roof faces."
          : drawing.modelRetrace?.aerialValleyChanges?.some(q => q.action === "withhold")
            ? "Two valleys shared one eave outlet. The competing line moved to review."
            : "The model kept the v49.1 drawing for this roof."}
        {view === "pitchstudy" && <button type="button" className="review-button" onClick={() => network.setView("eavepaths")}>Check valleys across aerials</button>}
      </p>}
      {(view === "filtervalleys" || view === "nativevalleys" || view === "aerialbranches") && drawing.modelRetrace?.aerialValleyChanges && <p data-aerial-valley-result>
        {drawing.modelRetrace.aerialValleyChanges.length === 0 ? "The aerial check kept the v48.1 valleys."
          : `${drawing.modelRetrace.aerialValleyChanges.filter(q => q.action === "add").length} added · ${drawing.modelRetrace.aerialValleyChanges.filter(q => q.action === "relabel").length} reclassified · ${drawing.modelRetrace.aerialValleyChanges.filter(q => q.action === "withhold").length} moved to review.`}
      </p>}
      {(view === "wingchannels" || view === "confirmedchannels") && drawing.modelRetrace?.wingChannels && <p>
        {drawing.modelRetrace.wingChannels.includes("gable")
          ? "Two valleys meet the projecting gable’s ridge at one junction."
          : drawing.modelRetrace.wingChannels.length === 0
            ? "The wing check kept the v47 drawing for this roof."
            : "The wing check revised the valley lines against the roof faces."}
      </p>}
      {view === "checkedshapes" && drawing.modelRetrace?.shapeValleyCheck && <p>
        {drawing.modelRetrace.shapeValleyCheck === "kept earlier valleys"
          ? "Measured slopes support a valley in the earlier drawing, so the model kept that drawing."
          : "Some proposed valleys have weak height evidence and need review."}
      </p>}
      {view === "facequality" && (drawing.modelRetrace?.deferredValleys ?? 0) > 0 && <p>{drawing.modelRetrace?.deferredValleys} {drawing.modelRetrace?.deferredValleys === 1 ? "face boundary needs" : "face boundaries need"} a human check for the valley label.</p>}
      {view === "model" && <p>{network.priorityOnly ? "The combined roof drawing shows the next valley checks in amber." : drawing.modelDrawing?.strategy === "augmented"
        ? `The model added ${drawing.modelDrawing.added} image-supported fold ${drawing.modelDrawing.added === 1 ? "segment" : "segments"} to the earlier geometry.`
        : drawing.modelDrawing?.strategy === "geometry" ? "The combined model kept the earlier geometry. This is its image-only comparison."
        : `The model traced ${lines?.length} visible fold segments from this aerial.`} Gaps and valley types still need review.</p>}
      {network.valleyCheckCount > 0 && <p>Dashed amber lines mark {network.valleyCheckCount} possible {network.valleyCheckCount === 1 ? "valley" : "valleys"} for review.</p>}
      {drawing.modelStatus && <p>The trained fold drawing is unavailable for this roof.</p>}
      {!direct && drawing.modelRetrace?.status === "no_supported_lines" && <p>The AI model found insufficient evidence to draw a fold.</p>}
      {network.canCompare ? <>
        <RoofDrawingOptions network={network} label="Roof drawing"/>
        <WingReviewToggle network={network}/>
        {channelChecks.length > 0 && <label><input type="checkbox" data-channel-review checked={showChannelChecks}
          onChange={e=>setShowChannelChecks(e.target.checked)}/> Highlight {channelChecks.length} proposed valley {channelChecks.length === 1 ? "change" : "changes"} for review</label>}
        {network.hasCrestReview && <label><input type="checkbox" data-crest-review checked={network.reviewingCrests}
          onChange={e=>network.setReviewingCrests(e.target.checked)}/> Include lower-confidence candidates</label>}
        <svg viewBox={[x, y, w, h].join(" ")} role="img" aria-label={network.crests ? "Predicted roof crests and apexes on the original aerial" : direct ? "Direct valley detections on the original aerial" : view === "model" ? "AI model roof lines on the original aerial"
          : proposal ? "Proposed roof lines on the original aerial" : "Earlier roof drawing on the original aerial"}
          style={{ width: "100%", maxHeight: 420, margin: "8px 0", background: "#192623" }}>
          <image href={image} x={0} y={0} width={scene.image_width} height={scene.image_height}/>
          {fittedEave && <path d={scenePathData(fittedEave)} fill="none" stroke="#65cfda" strokeWidth={1.8} vectorEffect="non-scaling-stroke"/>}
          {drawing.automaticEave && <path d={scenePathData(drawing.automaticEave)} fill="none" stroke="#ffcd65"
            strokeWidth={1.8} strokeDasharray="5 4" vectorEffect="non-scaling-stroke"/>}
          {eave && <path d={scenePathData({ ring, holes: eave.holes ?? roof.holes })} fill="none"
            stroke="#65cfad" strokeWidth={1.8} vectorEffect="non-scaling-stroke"><title>Roof eave under review</title></path>}
          <RoofFaceMarks faces={network.roofFaces}/>
          <TerraceStepMarks steps={network.terraceSteps}/>
          <TerraceStepMarks steps={network.terraceReview} review/>
          <RaisedStepMarks network={network} radius={Math.max(w, h) / 64}/>
          {lines?.map(line => <polyline key={line.id} points={line.points.map(p => p.join(",")).join(" ")}
            fill="none" stroke={ROOF_LINE_COLORS[line.kind]} strokeDasharray={line.reviewOnly ? "3 4" : line.kind === "valley" && !isShapeDrawing(view) && view !== "continuousv44" && view !== "continuousvalleys" ? "5 3" : undefined}
            vectorEffect="non-scaling-stroke" strokeWidth={1.8} data-fold-id={line.id} data-fold-kind={line.kind} data-review-only={line.reviewOnly || undefined} data-open-fold={line.faces?.length === 0 || undefined}>
            <title>{line.reviewOnly && "Review suggestion · "}{line.kind === "valley" ? "Valley / saddle line" : line.kind === "ridge" ? "Ridge" : "Hip"}</title></polyline>)}
          <EaveCornerMarks network={network} radius={Math.max(w,h)/110}/>
          {network.seams?.map(seam => <polyline key={seam.id} points={seam.points.map(p => p.join(",")).join(" ")}
            fill="none" stroke={seam.possibleKind === "valley" ? "#ffb85a" : "#f0f1f3"} data-possible-valley={seam.possibleKind === "valley" || undefined} strokeDasharray="3 3" vectorEffect="non-scaling-stroke" strokeWidth={1.6}>
            {seam.reviewReason && <title>{seam.reviewReason}</title>}</polyline>)}
          {proposal && drawing.junctions?.map(([cx, cy], i) => <circle key={i} cx={cx} cy={cy} r={Math.max(w,h)/100}
            fill="white" stroke="#202a26" strokeWidth={1} vectorEffect="non-scaling-stroke"/>)}
          {network.apexes?.map(p => <circle key={p.id} data-apex-id={p.id} cx={p.point[0]} cy={p.point[1]} r={Math.max(w,h)/105}
            fill="#ffd65a" stroke="#24221b" strokeWidth={1.2} vectorEffect="non-scaling-stroke"><title>Predicted roof apex</title></circle>)}
          {network.showWingSuggestions && <WingReviewMarks suggestions={network.wingSuggestions} radius={Math.max(w,h)/85}/>}
          {crossings.map(c => <circle key={c.lines.join("/")} data-ridge-crossing
            cx={c.point[0]} cy={c.point[1]} r={Math.max(w, h) / 55} fill="none" stroke="#ffac5e"
            strokeWidth={2} vectorEffect="non-scaling-stroke"><title>Ridge crossing to review</title></circle>)}
          {showChannelChecks && channelChecks.map(check => <polyline key={check.action + check.points.flat().join("/")} data-channel-review-line={check.action}
            points={check.points.map(p=>p.join(",")).join(" ")} fill="none" stroke="#ffbd70" strokeDasharray="4 3" strokeWidth={3} vectorEffect="non-scaling-stroke">
            <title>{check.action === "withhold" ? "Existing valley retained for review" : "Proposed valley awaiting review"}</title>
          </polyline>)}
          <GableJoinMarks joins={network.gableJoins}/>
          <ParallelFoldMarks pairs={network.parallelChecks} size={Math.max(w,h)/45}/>
          {proposal && showHips && hips.map(line => <polyline key={line.id} points={line.points.map(p => p.join(",")).join(" ")}
            fill="none" stroke={ROOF_LINE_COLORS.hip} strokeDasharray="4 3" strokeWidth={2} vectorEffect="non-scaling-stroke"/>)}
        </svg>
        <small>{network.crests ? "Green ridges · Blue hips · Yellow apex points · Purple valleys" : direct ? "Purple lines mark predicted valleys" : "Green ridges · Purple valleys · Blue hips · White junctions"}</small>
        {crossings.length > 0 && <p>{crossings.length === 1 ? "The amber ring marks a ridge crossing to review." : `Amber rings mark ${crossings.length} ridge crossings to review.`}</p>}
        {network.gableJoins.length > 0 && <p>The dotted white line marks a visible join between gabled roof sections. Aerial-only joins need review.</p>}
        {network.withdrawnCount > 0 && <p data-fold-withdrawals={network.withdrawnCount}>{network.withdrawnCount === 1 ? "One competing line was removed" : `${network.withdrawnCount} competing lines were removed`} from this drawing.</p>}
        {network.disputedCount > 0 && <p>{network.disputedCount === 1 ? "One pair has competing endpoint evidence." : `${network.disputedCount} pairs have competing endpoint evidence.`} Both traces are visible for review.</p>}
        {network.parallelChecks.length > 0 && <p>Each amber diamond marks two nearby lines. Check the original aerial for a separate fold at each line.</p>}
        {view === "model" && network.priorityCount > 0 && <label><input type="checkbox" data-priority-checks checked={network.priorityOnly}
          onChange={e => network.setPriorityOnly(e.target.checked)}/> Show the first {network.priorityCount} valley {network.priorityCount === 1 ? "check" : "checks"}</label>}
        {network.priorityOnly && <label>Valley model <select data-valley-model value={network.valleyModel}
          onChange={e => network.setValleyModel(e.target.value as ValleyModel)}>
          <option value="current">Current model (v5)</option>
          <option value="experimental">Experimental ranking (v6)</option>
          <option value="traces">Experimental traces and endpoints (v7)</option>
        </select></label>}
        {!!network.availableSeams?.length && <label><input type="checkbox" checked={network.showSeams}
          onChange={e => network.setShowSeams(e.target.checked)}/> {network.competingTraces ? "Show competing review traces" : "Show unclassified seams"}</label>}
        {proposal && drawing.beforeAudit && drawing.foldAudit && drawing.status === "image_reviewed" && <p>
          Line length aligned with visible seams on the original aerial rose from {Math.round(drawing.beforeAudit.supportedShare * 100)}% to {Math.round(drawing.foldAudit.supportedShare * 100)}%.
        </p>}
        {proposal && !!drawing.humanChecks?.length && <><strong>Human checks</strong><ul>{drawing.humanChecks.map(note => <li key={note}>{note}</li>)}</ul></>}
        {proposal && !!drawing.reviewSources?.length && <p>{drawing.reviewSources.map((s,i)=><span key={s.url}>
          {i>0 && " · "}<a href={s.url} target="_blank" rel="noreferrer">{s.provider==="esri" ? "Esri" : s.provider==="google" ? "Google" : s.provider} aerial</a>
        </span>)}</p>}
        {seeded && <p>The saved outline had no fold drawing. This proposal starts from the original aerial.</p>}
        {proposal && hips.length > 0 && <label><input type="checkbox" checked={showHips} onChange={e => setShowHips(e.target.checked)}/>
          Show {hips.length} possible hip{hips.length === 1 ? "" : "s"} for review</label>}
      </> : null}
      {!!drawing.contextDecisions?.length && <p>Addressed plan and exterior photo identify a gable end.</p>}
      {drawing.contextStatus === "evidence_needs_review" && <p>The document evidence needs a human check. This drawing uses the original aerial.</p>}
    </>)}
  </details>;
}
