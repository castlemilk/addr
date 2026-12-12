import { execFile } from "node:child_process";
import path from "node:path";
import { promisify } from "node:util";
import { NextRequest, NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import { scenePath } from "@/lib/scene-store";
import type { SceneModelSnapshot } from "@/lib/scene-types";

const execute = promisify(execFile);

export async function GET(request: NextRequest) {
  const params = request.nextUrl.searchParams;
  const id = params.get("id") ?? "", object = params.get("object") ?? "", version = params.get("version") ?? "";
  if (![id, object].every(v => /^[\w-]{1,100}$/.test(v)) || !/^[a-f0-9]{64}$/.test(version))
    return NextResponse.json({ error: "Invalid roof selection." }, { status: 400 });

  const ranking = params.get("valleyChecks");
  const modes: Record<string, string> = { shadoweaves: "--pitch-study", layeredpitches: "--pitch-study", sidepitches: "--pitch-study", jointpitches: "--pitch-study", branchplanes: "--pitch-study", shadowplanes: "--pitch-study", planeintersections: "--pitch-study", valleystops: "--pitch-study", pitchmeetings: "--pitch-study", valleyrelease: "--pitch-study", valleylayouts: "--pitch-study", valleychoices: "--pitch-study", valleyoutlets: "--pitch-study", valleyforks: "--pitch-study", selectedvalleys: "--pitch-study", firstvalley: "--pitch-study", pairedvalleys: "--pitch-study", valleyplanes: "--pitch-study", colourspans: "--pitch-study", colourjunctions: "--pitch-study", wingjunctions: "--pitch-study", wingvalleys: "--pitch-study", connectedpitches: "--connected-pitches", pitchstudy: "--pitch-study", filtervalleys: "--filter-valleys", nativevalleys: "--native-valleys", aerialbranches: "--aerial-branches", confirmedchannels: "--confirmed-channels", wingchannels: "--wing-channels", checkedshapes: "--checked-shapes", roofshapes: "--roof-shapes", foldrefinement: "--fold-refinement", continuousvalleys: "--junction-completion", continuousv44: "--continuous-valleys", gablelength: "--gable-length", simplegables: "--simple-gables", bendguard: "--protected-bends", bendvalleys: "--bend-valleys", crestproposal: "--crest-repair", crestrepair: "--crest-repair", jointroof: "--joint-roof", facequality: "--valley-quality", facevalleys: "--valley-face-cuts", creaseroles: "--crease-roles", roofjoins: "--supported-joins", roofgeometry: "--roof-geometry", missingvalleywide: "--wide-missing-valleys", missingvalleys: "--missing-valleys", valleycoverage: "--coverage-valleys", valleyedges: "--edge-junction-valleys", valleyguard: "--protected-valleys", valleyspan: "--full-valleys", valleyjoins: "--checked-endpoints", valleyends: "--learned-endpoints", wingguard: "--guarded-wings", wingridges: "--wing-release", wingaxes: "--wing-axes", segments: "--face-release", faces: "--roof-faces", structure: "--automatic-roof", seams: "--seam-valleys", aerial: "--aerial-valleys", placement: "--placed-valleys", gables: "--gable-junctions", weighted: "--weighted-valleys", steps: "--stepped-ridges", axes: "--single-axes", guarded: "--guarded-folds", consensus: "--consensus-folds", endpoints: "--endpoint-folds", distinct: "--distinct-folds", recovery: "--recover-valleys", continuity: "--continuous-folds", wings: "--wing-ridges", detail: "--detailed-crests", crests: "--direct-crests", direct: "--direct-valleys", traces: "--trace-valleys", experimental: "--experimental-valleys" };
  const endpointMode = ranking === "endpointchoice" || ranking === "endpointreview";
  const wholeField = endpointMode || ranking === "linefield" || ranking === "linecheck" || ranking === "pitchjunctions" || ranking === "pitchreview";
  const smallReturns = ranking === "smallreturns" || ranking === "steppedeaves" || ranking === "drainageseams" || ranking === "eavepaths";
  if (ranking !== null && !wholeField && !smallReturns && !Object.hasOwn(modes, ranking))
    return NextResponse.json({ error: "Unknown roof model." }, { status: 400 });

  let scene: SceneModelSnapshot;
  try {
    scene = JSON.parse(await readFile(path.join(scenePath(id), "latest.json"), "utf8"));
  } catch {
    return NextResponse.json({ error: "Scene unavailable." }, { status: 404 });
  }
  if (scene.model_signature !== version)
    return NextResponse.json({ error: "The model changed. Reload the scene." }, { status: 409 });
  if (!scene.objects.some(o => o.id === object && o.kind === "building"))
    return NextResponse.json({ error: "Roof unavailable." }, { status: 404 });
  try {
    const wingModes: Record<string, string> = {
      shadoweaves: "--shadow-eaves", layeredpitches: "--layered-pitches", sidepitches: "--side-pitches", jointpitches: "--joint-pitches", branchplanes: "--branch-planes", shadowplanes: "--shadow-planes", planeintersections: "--plane-intersections", valleystops: "--valley-stops", pitchmeetings: "--pitch-meetings", valleyrelease: "--valley-release", valleylayouts: "--valley-layouts", valleychoices: "--valley-choices", valleyoutlets: "--valley-outlets", valleyforks: "--valley-forks", selectedvalleys: "--selected-valleys", firstvalley: "--first-valleys", pairedvalleys: "--paired-valleys", valleyplanes: "--valley-planes", colourspans: "--colour-spans", colourjunctions: "--colour-junctions", wingjunctions: "--wing-junctions", wingvalleys: "--wing-spans",
    };
    const wingMode = ranking && wingModes[ranking];
    const wingTrial = Boolean(wingMode);
    const wholeRoof = wholeField || smallReturns || wingTrial || ranking === "connectedpitches" || ranking === "pitchstudy" || ranking === "filtervalleys" || ranking === "nativevalleys" || ranking === "aerialbranches" || ranking === "confirmedchannels" || ranking === "wingchannels" || ranking === "checkedshapes" || ranking === "roofshapes" || ranking === "foldrefinement" || ranking === "continuousvalleys" || ranking === "continuousv44" || ranking === "gablelength" || ranking === "simplegables" || ranking === "bendguard" || ranking === "bendvalleys" || ranking === "crestproposal" || ranking === "crestrepair" || ranking === "jointroof" || ranking === "facequality" || ranking === "facevalleys" || ranking === "creaseroles" || ranking === "roofjoins" || ranking === "roofgeometry";
    const endpointTrial = wholeRoof || ranking === "missingvalleywide" || ranking === "missingvalleys" || ranking === "valleycoverage" || ranking === "valleyedges" || ranking === "valleyguard";
    const { stdout } = await execute(path.join(process.cwd(), "scripts/ml/.venv/bin/python"),
      ["-m", wholeField ? "scripts.ml.query_roof_line_field" : smallReturns ? "scripts.ml.query_small_eaves" : "scripts.ml.query_scene_folds", id, object, version,
        ...(ranking === "connectedpitches" || ranking === "pitchstudy" || wingTrial ? ["--fieldwork-outline"] : []),
        ...(wingMode ? [wingMode] : []),
        ...(ranking === "linecheck" ? ["--confirmed"] : []),
        ...(ranking === "endpointchoice" ? ["--endpoint-choice"] : ranking === "endpointreview" ? ["--endpoint-review"] : ranking === "pitchjunctions" ? ["--pitch-junctions"] : ranking === "pitchreview" ? ["--pitch-review"] : []),
        ...(ranking === "eavepaths" ? ["--guarded-paths"] : ranking === "drainageseams" ? ["--drainage"] : ranking === "steppedeaves" ? ["--stepped"] : []),
        ...(ranking === null || smallReturns || wholeField ? [] : [modes[ranking]])],
      {
        timeout: wholeRoof ? 180000 : endpointTrial ? 90000 : 45000,
        maxBuffer: 2 * 1024 * 1024,
        signal: request.signal,
        env: endpointTrial
          ? { ...process.env, OPENBLAS_NUM_THREADS: "1", OMP_NUM_THREADS: "1", VECLIB_MAXIMUM_THREADS: "1" }
          : process.env,
      });
    const result = JSON.parse(stdout);
    if (ranking === "crestproposal" && result.modelRetrace) {
      const proposal = result.modelRetrace.crestReview;
      result.modelRetrace = proposal ?? { ...result.modelRetrace, status: "No separate gable proposal" };
    }
    return NextResponse.json(result, { headers: { "Cache-Control": "private, no-store" } });
  } catch (error) {
    if (error instanceof Error && "killed" in error && error.killed === true)
      return NextResponse.json({ error: "The roof drawing timed out. Reload the scene to try again." }, { status: 504 });
    if (error instanceof Error) {
      const reason = "stderr" in error ? String(error.stderr).trim().split("\n").at(-1) : error.name;
      console.error("Roof drawing failed", { model: ranking, reason: reason?.slice(0, 240), code: "code" in error ? error.code : undefined, signal: "signal" in error ? error.signal : undefined });
    }
    return NextResponse.json({ error: "The drawing could not be verified against the saved aerial." }, { status: 422 });
  }
}
