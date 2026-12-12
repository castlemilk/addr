"use client";

import { useCallback, useEffect, useState } from "react";
import type { RoofLineKind } from "@/lib/scene-roof-lines";
import type { ScenePoint } from "@/lib/scene-types";

export type Seam = { id: string; points: [ScenePoint, ScenePoint]; possibleKind?: "valley"; reviewReason?: string };
type Fold = Seam & { reviewOnly?: boolean; inferredUnderCanopy?: boolean; inferredFromJunctions?: boolean; kind: RoofLineKind; faces?: string[]; faceSpans?: (Seam & { faces: string[] })[] };
export type RoofFace = { id: string; ring: ScenePoint[]; holes: ScenePoint[][]; areaM2: number; slopeDeg?: number };
export type TerraceStep = { id: string; points: [ScenePoint, ScenePoint]; score: number };
type RoofAttachment = { id: string; form: "likely-single-plane"; ring: ScenePoint[]; areaM2: number };
type Summit = { id: string; point: ScenePoint; score: number };
export type EaveKeypoints = {
  applied: boolean; ring: ScenePoint[]; holes: ScenePoint[][];
  corners?: { vertex: number; point: ScenePoint; original: ScenePoint; kind: "inside" | "outside"; status: "visible" | "uncertain" | "shadow-correction" | "inferred" }[];
  inferredSpans?: [ScenePoint, ScenePoint][];
  moved?: { edge: number; inwardM: number; support: number }[];
};
export type WingSuggestion = (Fold & { kind: "ridge" | "valley"; score: number; source?: string }) | (Summit & { kind: "apex" });
const directModels = ["direct", "crests", "detail", "wings", "continuity", "recovery", "distinct", "endpoints", "consensus", "guarded", "axes", "steps", "weighted", "gables", "placement", "aerial", "seams", "structure", "faces", "segments", "wingaxes", "wingridges", "wingguard", "valleyends", "valleyjoins", "valleyspan", "valleyguard", "valleyedges", "valleycoverage", "missingvalleys", "missingvalleywide", "roofgeometry", "roofjoins", "creaseroles", "facevalleys", "facequality", "jointroof", "crestrepair", "crestproposal", "bendvalleys", "bendguard", "simplegables", "gablelength", "continuousv44", "continuousvalleys", "foldrefinement", "roofshapes", "checkedshapes", "wingchannels", "confirmedchannels", "aerialbranches", "nativevalleys", "filtervalleys", "connectedpitches", "pitchstudy", "colourjunctions", "wingjunctions", "wingvalleys", "smallreturns", "steppedeaves", "drainageseams", "eavepaths", "linefield", "linecheck", "pitchjunctions", "pitchreview", "endpointchoice", "endpointreview", "colourspans", "valleyplanes", "pairedvalleys", "firstvalley", "selectedvalleys", "valleyforks", "valleyoutlets", "valleychoices", "valleylayouts", "valleyrelease", "pitchmeetings", "valleystops", "planeintersections", "shadowplanes", "branchplanes", "jointpitches", "sidepitches", "layeredpitches", "shadoweaves"] as const;
export type DirectModel = typeof directModels[number];
export function isDirectModel(value: string | null): value is DirectModel {
  return directModels.some(model => model === value);
}
export function supportsCrestReview(model: DirectModel | null) {
  return model === "wingguard" || model === "wingridges" || model === "wingaxes" || model === "detail" || model === "wings" || model === "continuity" || model === "recovery" || model === "distinct" || model === "endpoints" || model === "consensus" || model === "guarded" || model === "axes" || model === "steps" || model === "weighted" || model === "gables" || model === "placement" || model === "aerial" || model === "seams";
}
export function isShapeDrawing(view?: string | null) {
  return view === "shadoweaves" || view === "layeredpitches" || view === "sidepitches" || view === "jointpitches" || view === "branchplanes" || view === "shadowplanes" || view === "planeintersections" || view === "valleystops" || view === "pitchmeetings" || view === "valleyrelease" || view === "valleylayouts" || view === "valleychoices" || view === "valleyoutlets" || view === "valleyforks" || view === "selectedvalleys" || view === "firstvalley" || view === "pairedvalleys" || view === "valleyplanes" || view === "colourspans" || view === "colourjunctions" || view === "wingjunctions" || view === "wingvalleys" || view === "endpointchoice" || view === "endpointreview" || view === "pitchreview" || view === "pitchjunctions" || view === "linecheck" || view === "linefield" || view === "eavepaths" || view === "drainageseams" || view === "steppedeaves" || view === "smallreturns" || view === "connectedpitches" || view === "pitchstudy" || view === "filtervalleys" || view === "nativevalleys" || view === "aerialbranches" || view === "confirmedchannels" || view === "wingchannels" || view === "checkedshapes" || view === "roofshapes" || view === "foldrefinement";
}

export type DrawingChoice = "saved" | "model" | "proposal" | DirectModel;
export type ValleyModel = "current" | "experimental" | "traces";
type Audit = { supportedShare: number; supportedM: number; measuredM: number; needsRetrace: boolean;
  weakJunctions: { weakLines: string[] }[]; unexplained: [ScenePoint, ScenePoint][] };
type FoldPair = { lines: [string, string]; point: ScenePoint };
type ParallelCheck = FoldPair & { gapM: number; kinds?: [RoofLineKind, RoofLineKind] };
type ParallelAudit = { disputedPairs?: ParallelCheck[]; parallelChecks?: ParallelCheck[]; parallelResolutions?: { kept: string; withdrawn: string }[] };
type GableJoin = { ridges: [string, string]; visibleJoinPoints: [ScenePoint, ScenePoint]; evidence: "aerial_review" | "aerial_and_heights" };
type Drawing = {
  automaticEave?: { ring: ScenePoint[]; holes: ScenePoint[][]; method: string; source: string };
  outlineBasis?: { state: "pending" | "draft" | "approved" | "invalid" | "unavailable" | "unfitted";
    url: string; revision?: number; message: string; ring?: ScenePoint[]; holes?: ScenePoint[][] };
  ridgeCrossingsForReview?: { automatic: FoldPair[]; review: FoldPair[] };
  parallelValleysForReview?: Record<"automatic" | "review", ParallelCheck[]>;
  status: string; input?: string; before?: Fold[]; revised?: Fold[]; junctions?: ScenePoint[];
  maximumMoveM?: number; hipCandidates?: Fold[]; hipAlternatives?: Fold[];
  contextDecisions?: { interpretation: string }[]; contextStatus?: string;
  foldAudit?: Audit; beforeAudit?: Audit; fitAudit?: Audit; reviewStatus?: string;
  modelStatus?: "unavailable" | "invalid_geometry";
  modelDrawing?: { strategy: "image" | "augmented" | "geometry"; lines: Fold[]; added: number; reviewQueue?: Seam[] };
  modelRetrace?: ParallelAudit & { gableAbutments?: GableJoin[]; status: string; version: string; lines: Fold[]; visibleSeams: Seam[];
    interiorValleys?: { added: Seam[]; check: { points: [ScenePoint, ScenePoint]; score: number }[] };
    firstValleyJunction?: { nomination?: { points: [ScenePoint, ScenePoint]; score: number }; review: { points: [ScenePoint, ScenePoint]; score: number }[] };
    pairedValleyJunctions?: { review: { seed: string; head: number; points: [ScenePoint, ScenePoint]; score: number }[] };
    valleyPlaneContext?: { changes: { line: string; support: number }[]; ambiguousReturns: { line: string; witnesses: { capture: number; widthM: number; overlapM: number }[] }[] };
    planeIntersections?: { alignment?: { offset: ScenePoint; metres: ScenePoint } | null };
    eaveKeypoints?: EaveKeypoints;
    shadowEave?: { mainM2: number; priorM2: number; reviewOnly: true };
    wingJunctionRouting?: { junctions: { id: string; point: ScenePoint }[] };
    crestContacts?: { ridges: { ridge: string; after: [ScenePoint, ScenePoint] }[] };
    canopyCompletion?: { version: string; ends: { junction: ScenePoint; hips: string[] }[] };
    roofAttachments?: RoofAttachment[];
    terraceSteps?: TerraceStep[];
    terraceReview?: TerraceStep[];
    terraceRimReview?: TerraceStep[];
    roofForm?: { family: "low-slope" | "pitched" | "mixed" | "unresolved"; branch: string };
    missingValleyPaths?: Seam[]; added?: number; deferred?: number; addedToWider?: number; reviewCount?: number;
    lightingReview?: { paired: boolean; usedAlternate: boolean; lowLightShare: number };
    raisedStepChecks?: { id: string; points: [ScenePoint, ScenePoint] }[];
    valleyContactCheck?: { checks: { lineId: string; decision: "withheld" | "review" }[] };
    intersectingPitchModel?: { shortReturnsForReview: string[] };
    source?: string; jointLayout?: string; fittedShape?: string | null;
    aerialValleyChanges?: { action: "add" | "relabel" | "withhold" | "connected pitches"; lineId?: string; mergedFaces?: boolean }[];
    wingChannelReview?: { action: "add" | "relabel" | "withhold"; points: [ScenePoint, ScenePoint]; lineId?: string | null }[];
    wingChannels?: ("add" | "relabel" | "withhold" | "gable")[];
    shapeValleyCheck?: "kept earlier valleys" | "withheld weak valleys" | null;
    deferredValleys?: number; wingRepair?: { ridge?: string }[];
    heightSource?: { source: string; sha256: string; cellMetres: number } | null;
    endpointChecks?: { proposal: string; neighbour: string; points: [ScenePoint, ScenePoint]; separationM: number }[];
    wingReview?: WingSuggestion[]; roofFaces?: RoofFace[]; faceAudit?: { uncertainBoundaries: number; openFolds: number; openTerraceSteps?: number; status: "segmented" | "single_region" | "candidate" | "needs review" };
    apexes?: Summit[]; reviewCrests?: ParallelAudit & { aerialAlternatives?: Seam[]; gableAbutments?: GableJoin[]; lines: Fold[]; apexes: Summit[] } };
  visibleSeams?: Seam[]; humanChecks?: string[]; reviewSources?: { provider: string; url: string }[];
};

function useDrawing(requestKey: string, enabled: boolean) {
  const [refreshId, setRefreshId] = useState(0);
  const refresh = useCallback(() => setRefreshId(value => value + 1), []);
  const [loaded, setLoaded] = useState<{ key: string; refreshId: number; drawing?: Drawing; error?: string } | null>(null);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    fetch("/api/scenes/roof-network?" + requestKey, { signal: controller.signal })
      .then(async response => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.error || "Drawing unavailable.");
        if (!controller.signal.aborted) setLoaded({ key: requestKey, refreshId, drawing: body });
      })
      .catch(error => { if (!controller.signal.aborted) setLoaded({ key: requestKey, refreshId, error: error.message }); });
    return () => controller.abort();
  }, [requestKey, enabled, refreshId]);
  const hasFieldworkItem = enabled && loaded?.key === requestKey && !!loaded.drawing?.outlineBasis;
  useEffect(() => {
    if (!hasFieldworkItem) return;
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, [hasFieldworkItem, refresh]);
  const current = loaded?.key === requestKey && loaded.refreshId === refreshId ? loaded : null;
  return { drawing: current?.drawing, error: current?.error, refresh };
}

export function useSceneRoofNetwork(scene: string | undefined, roof: string | undefined, version: string | undefined, automatic: boolean, direct: DirectModel | null, includeReview: boolean, selectDirect: (value: DirectModel | null, review: boolean) => void) {
  const key = scene && roof && version ? new URLSearchParams({ id: scene, object: roof, version }).toString() : "";
  const [valleyChoice, chooseValleys] = useState<{ key: string; model: ValleyModel } | null>(null);
  const valleyModel = valleyChoice?.key === key ? valleyChoice.model : "current";
  const requestKey = valleyModel === "current" ? key : key + "&valleyChecks=" + valleyModel;
  const [requested, request] = useState("");
  const [choice, choose] = useState<{ key: string; view: DrawingChoice } | null>(null);
  const [hiddenSeams, hideSeams] = useState("");
  const [competingSelection, showCompeting] = useState("");
  const [focusedQueue, focusQueue] = useState("");
  const enabled = !!key && (automatic || requested === key);
  const base = useDrawing(requestKey, enabled && !direct);
  const independent = useDrawing(key + "&valleyChecks=" + direct, enabled && !!direct);
  const { drawing, error, refresh } = direct ? independent : base;
  const combined = base.drawing?.modelDrawing;
  const valleyChecks = base.drawing?.modelRetrace?.visibleSeams.filter(seam => seam.possibleKind === "valley");
  const hasModel = !!base.drawing?.modelRetrace?.roofForm || !!base.drawing?.modelRetrace?.lines.length || !!valleyChecks?.length || !!combined?.reviewQueue?.length;
  const hasProposal = !!base.drawing?.revised?.length || (base.drawing?.input === "aerial_seed" && !!base.drawing.before?.length);
  const preferred: DrawingChoice = drawing?.status === "image_reviewed" ? "proposal"
    : hasModel && combined && combined.strategy !== "geometry" ? "model"
    : hasProposal && !drawing?.foldAudit?.needsRetrace ? "proposal" : "saved";
  const view = direct ?? (choice?.key === key ? choice.view : preferred);
  const reviewQueue = combined?.reviewQueue;
  const priorityOnly = view === "model" && !!reviewQueue?.length && focusedQueue === key;
  const modelLines = combined && (priorityOnly || combined.strategy === "augmented") ? combined.lines : drawing?.modelRetrace?.lines;
  const supportsReview = supportsCrestReview(direct);
  const wingView = direct === "shadoweaves" || direct === "layeredpitches" || direct === "sidepitches" || direct === "jointpitches" || direct === "branchplanes" || direct === "shadowplanes" || direct === "planeintersections" || direct === "valleystops" || direct === "pitchmeetings" || direct === "valleyrelease" || direct === "valleylayouts" || direct === "valleychoices" || direct === "valleyoutlets" || direct === "valleyforks" || direct === "selectedvalleys" || direct === "firstvalley" || direct === "pairedvalleys" || direct === "wingguard" || direct === "wingridges" || direct === "wingaxes";
  const wholeGeometry = isShapeDrawing(direct) || direct === "continuousv44" || direct === "continuousvalleys" || direct === "gablelength" || direct === "simplegables" || direct === "bendguard" || direct === "bendvalleys" || direct === "crestproposal" || direct === "crestrepair" || direct === "jointroof" || direct === "facequality" || direct === "facevalleys" || direct === "creaseroles" || direct === "roofjoins" || direct === "roofgeometry";
  const faceView = wholeGeometry || direct === "missingvalleywide" || direct === "missingvalleys" || direct === "valleycoverage" || direct === "valleyedges" || direct === "valleyguard" || direct === "valleyspan" || direct === "valleyjoins" || direct === "valleyends" || wingView || direct === "segments" || direct === "faces";
  const crestView = faceView || direct === "structure" || direct === "crests" || supportsReview;
  const reviewCrests = supportsReview && includeReview ? drawing?.modelRetrace?.reviewCrests : undefined;
  const displayed = reviewCrests ?? drawing?.modelRetrace;
  const comparesPairs = direct === "structure" || direct === "seams" || direct === "aerial" || direct === "placement" || direct === "gables" || direct === "weighted" || direct === "steps" || direct === "axes" || direct === "guarded" || direct === "consensus" || direct === "endpoints" || direct === "distinct";
  const parallelChecks = comparesPairs ? displayed?.parallelChecks ?? [] : direct === "recovery"
    ? drawing?.parallelValleysForReview?.[reviewCrests ? "review" : "automatic"] ?? [] : [];
  const lines = direct ? (reviewCrests?.lines ?? drawing?.modelRetrace?.lines ?? []) : view === "model" ? modelLines
    : view === "proposal" ? (drawing?.revised?.length ? drawing.revised : drawing?.before)
    : drawing?.input === "aerial_seed" ? [] : drawing?.before;
  const competingTraces = (direct === "aerial" || direct === "seams") && !!reviewCrests?.aerialAlternatives?.length;
  const retrace = drawing?.modelRetrace;
  const singleSurface = ["single continuous surface", "continuous main surface", "main roof under review"].includes(retrace?.roofForm?.branch ?? "");
  const faceSeams = direct === "eavepaths" && retrace?.missingValleyPaths?.length
    ? [...retrace.visibleSeams, ...retrace.missingValleyPaths] : retrace?.visibleSeams;
  const deferredValleys = (direct === "facequality" || direct === "bendvalleys" || direct === "bendguard" || direct === "simplegables" || isShapeDrawing(direct) || direct === "continuousv44" || direct === "continuousvalleys" || direct === "gablelength") ? drawing?.modelRetrace?.deferredValleys ?? 0 : 0;
  // The checker appends newly deferred valley labels after the original unclassified edges.
  const reviewableFaces = faceSeams && deferredValleys > 0
    ? faceSeams.map((seam, i) => i >= faceSeams.length - deferredValleys ? { ...seam, possibleKind: "valley" as const } : seam)
    : faceSeams;
  const availableSeams = faceView ? reviewableFaces : competingTraces ? reviewCrests.aerialAlternatives : priorityOnly ? reviewQueue : view === "model" ? (combined?.strategy === "augmented" ? valleyChecks : drawing?.modelRetrace?.visibleSeams) : view === "proposal" ? drawing?.visibleSeams : undefined;
  const reviewOnlySeams = competingTraces || (wholeGeometry && direct !== "eavepaths" && direct !== "drainageseams" && direct !== "steppedeaves" && direct !== "smallreturns");
  const seamSelection = wholeGeometry ? key + "&drawing=" + direct : key;
  const showSeams = reviewOnlySeams ? competingSelection === seamSelection : hiddenSeams !== key;
  const first = retrace?.firstValleyJunction;
  const outletCheck = direct === "shadoweaves" || direct === "layeredpitches" || direct === "sidepitches" || direct === "jointpitches" || direct === "branchplanes" || direct === "shadowplanes" || direct === "planeintersections" || direct === "valleystops" || direct === "pitchmeetings" || direct === "valleyrelease" || direct === "valleylayouts" || direct === "valleychoices" || direct === "valleyoutlets" ? retrace?.interiorValleys : undefined;
  const firstReview = outletCheck ? outletCheck.check : first?.nomination ? [first.nomination, ...first.review.filter(q => JSON.stringify(q.points) !== JSON.stringify(first.nomination?.points))] : first?.review;
  return { drawing, error, refresh, view, hasModel, hasProposal, reviewedProposal: base.drawing?.status === "image_reviewed", canCompare: !!key, lines,
    endpointChecks: direct === "valleyjoins" ? drawing?.modelRetrace?.endpointChecks : undefined,
    wingSuggestions: (direct === "shadoweaves" || direct === "layeredpitches" || direct === "sidepitches" || direct === "jointpitches" || direct === "branchplanes" || direct === "shadowplanes" || direct === "planeintersections" || direct === "valleystops" || direct === "pitchmeetings" || direct === "valleyrelease" || direct === "valleylayouts" || direct === "valleychoices" || direct === "valleyoutlets" || direct === "valleyforks" || direct === "selectedvalleys" || direct === "firstvalley") ? firstReview?.map((item, i): WingSuggestion => ({
      id: `first-valley-${i}`, kind: "valley", points: item.points, score: item.score, source: "aerial valley candidate",
    })) : direct === "pairedvalleys" ? drawing?.modelRetrace?.pairedValleyJunctions?.review.map((item): WingSuggestion => ({
      id: `paired-${item.seed}-${item.head}`, kind: "valley", points: item.points, score: item.score, source: "paired valley",
    })) : wingView ? drawing?.modelRetrace?.wingReview : undefined,
    showWingSuggestions: wingView && includeReview,
    setWingSuggestions: (on: boolean) => selectDirect(direct, wingView && on),
    roofFaces: faceView || (view === "model" && (retrace?.roofForm?.family === "low-slope" || singleSurface)) ? retrace?.roofFaces : undefined,
    terraceSteps: direct || view === "model" ? retrace?.terraceSteps : undefined,
    terraceReview: direct === "pitchreview" && retrace?.terraceRimReview?.length
      ? [...(retrace.terraceReview ?? []), ...retrace.terraceRimReview]
      : direct === "pitchstudy" || direct === "pitchreview" || direct === "endpointreview" ? retrace?.terraceReview : undefined,
    roofForm: direct || view === "model" ? retrace?.roofForm : undefined,
    roofAttachments: direct || view === "model" ? drawing?.modelRetrace?.roofAttachments : undefined,
    faceAudit: faceView || ((direct || view === "model") && (singleSurface || !!retrace?.terraceSteps?.length)) ? retrace?.faceAudit : undefined,
    crests: crestView, parallelChecks, gableJoins: displayed?.gableAbutments ?? [], disputedCount: (direct === "structure" || direct === "guarded" || direct === "axes" || direct === "steps" || direct === "weighted" || direct === "gables" || direct === "placement" || direct === "aerial" || direct === "seams") ? displayed?.disputedPairs?.length ?? 0 : 0, withdrawnCount: comparesPairs ? displayed?.parallelResolutions?.length ?? 0 : 0,
    apexes: crestView ? (reviewCrests?.apexes ?? drawing?.modelRetrace?.apexes) : undefined,
    shadowEave: view === "shadoweaves" ? retrace?.shadowEave : undefined,
    eaveKeypoints: direct || view === "model" ? retrace?.eaveKeypoints : undefined,
    wingJunctions: direct || view === "model" ? retrace?.wingJunctionRouting?.junctions : undefined,
    fittedCrests: direct || view === "model" ? retrace?.crestContacts?.ridges : undefined,
    hasCrestReview: supportsReview && !!drawing?.modelRetrace?.reviewCrests,
    reviewingCrests: !!reviewCrests, setReviewingCrests: (on: boolean) => selectDirect(direct, on && supportsReview),
    valleyCheckCount: deferredValleys && showSeams ? deferredValleys : priorityOnly ? reviewQueue.length : view === "model" ? valleyChecks?.length ?? 0 : 0,
    valleyModel, setValleyModel: (model: ValleyModel) => chooseValleys({ key, model }),
    priorityOnly, priorityCount: reviewQueue?.length ?? 0,
    setPriorityOnly: (value: boolean) => { focusQueue(value ? key : ""); if (value) hideSeams(""); else chooseValleys(null); },
    availableSeams, showSeams, competingTraces, seams: showSeams ? availableSeams : undefined, loading: enabled && !drawing && !error,
    request: () => request(key), setView: (view: DrawingChoice) => {
      if (isDirectModel(view)) selectDirect(view, supportsCrestReview(view) && includeReview);
      else { selectDirect(null, false); choose({ key, view }); }
      request(key);
    },
    setShowSeams: (value: boolean) => reviewOnlySeams ? showCompeting(value ? seamSelection : "") : hideSeams(value ? "" : key) };
}

export type RoofNetworkView = ReturnType<typeof useSceneRoofNetwork>;
