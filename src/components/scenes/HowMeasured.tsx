import type { ReactNode } from "react";
import { CLASS_NAMES, type SceneModelSnapshot, type SceneObject } from "@/lib/scene-types";
import { hasConventionalRoof } from "@/lib/scene-structure";
import { REVIEW_STATUS_LABELS } from "@/lib/scene-queue";
import { reviewLabels, type ProcessingRoofRow } from "@/lib/scene-processing";

/** A step the evidence doesn't cover keeps its place and says so. It never shows a zero. */
export type MeasureStep = { name: string; value?: string | null; note?: string; state?: "checked" | "open" };

const some = (n: number, one: string, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const SCORE_NOTE = "The score puts guesses in order. It isn’t the chance of being right.";

/** Every reading a processing row holds about one roof, in the order the model worked them out. */
export function roofSteps({ properties: p }: Pick<ProcessingRoofRow, "properties">): MeasureStep[] {
  const checked = p.review_status === "confirmed";
  return [
    { name: "Photo", value: p.capture_title, note: p.clipped ? "The edge of the photo cuts this roof off." : undefined },
    { name: "Shape found", value: p.detector_score == null ? null : `Scored ${p.detector_score.toFixed(2)}`, note: p.detector_score == null ? undefined : SCORE_NOTE },
    { name: "Outline", value: Number.isFinite(p.area_m2) ? `${Math.round(p.area_m2)} m²` : null,
      note: p.geometry_passed === undefined ? undefined : p.geometry_passed ? "Its shape passed the geometry checks." : "Its shape needs another look." },
    { name: "Roof lines", value: p.observed_segments == null ? null : p.observed_segments ? some(p.observed_segments, "line") + " seen in the photo" : "None seen in the photo",
      note: p.image_line_mismatch_display == null ? undefined : `${p.image_line_mismatch_display.toFixed(2)} m from the lines in the photo.` },
    { name: "How much backs it up", value: p.band_label || null, note: "Evidence, not accuracy." },
    { name: "Checked by a person", value: checked ? "Yes" : p.review_status === "candidate" ? "Not yet" : reviewLabels[p.review_status] || null, state: checked ? "checked" : "open" },
  ];
}

/** The same steps for any object in a scene, from the object as it stands in the review. */
export function objectSteps(object: SceneObject, scene: Pick<SceneModelSnapshot, "image_width" | "image_height">): MeasureStep[] {
  const { model } = object, checked = object.status === "confirmed", corners = object.ring.length;
  const steps: MeasureStep[] = [
    { name: "Photo", value: `${scene.image_width} × ${scene.image_height} pixels`, note: object.clipped_by_frame ? "An earlier, smaller photo cut this outline off." : undefined },
    { name: "Shape found", value: CLASS_NAMES[object.kind], note: object.score == null ? "No score recorded." : `Scored ${object.score.toFixed(2)}. ${SCORE_NOTE}` },
    { name: "Outline", value: `${some(corners, "corner")}, ${model.area_m2.toFixed(1)} m²` },
  ];
  if (hasConventionalRoof(object)) {
    const faces = object.roof_parts?.length ?? 0;
    const kinds = ["ridge", "hip", "valley"].map(kind => [kind, object.roof_lines?.filter(line => line.kind === kind).length ?? 0] as const);
    steps.push({ name: "Roof faces", value: faces ? some(faces, "face") : null, note: kinds.filter(([, n]) => n).map(([kind, n]) => some(n, kind)).join(", ") || undefined });
  }
  steps.push({ name: "Height", value: model.height_m > 0 ? `${model.height_m.toFixed(1)} m` : null, note: model.height_m > 0 ? "An estimate, not a measurement." : undefined },
    { name: "Checked by a person", value: checked ? "Yes" : object.status === "candidate" ? "Not yet" : REVIEW_STATUS_LABELS[object.status], state: checked ? "checked" : "open" });
  return steps;
}

export default function HowMeasured({ steps, children }: { steps: MeasureStep[]; children?: ReactNode }) {
  return <section className="how-measured" aria-labelledby="how-measured">
    <h3 id="how-measured">From photo to figures</h3>
    <ol>{steps.map(step => <li key={step.name} data-state={step.value ? step.state ?? "found" : "missing"}>
      <span>{step.name}</span><strong>{step.value || "Not available"}</strong>{step.value && step.note && <small>{step.note}</small>}
    </li>)}</ol>
    {children}
  </section>;
}
