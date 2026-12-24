/** What the running addr says about itself, in the few numbers an admin acts on. Every figure is read from a route the
 *  workbench already uses. A missing one stays missing: nothing here turns an absent count into a zero. */
type Loose = Record<string, unknown>;
const group = (value: unknown): Loose => value && typeof value === "object" && !Array.isArray(value) ? value as Loose : {};
const whole = (value: unknown) => typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : undefined;
const words = (value: unknown) => typeof value === "string" && value.trim() ? value.trim() : undefined;
const total = (value: unknown) => {
  const parts = Object.values(group(value)).map(whole);
  return parts.length && parts.every(part => part !== undefined) ? parts.reduce<number>((sum, part) => sum + part!, 0) : undefined;
};
export const amount = (value: number) => value.toLocaleString("en-AU");

export const STANDING = {
  waiting: "/api/queues/summary", scan: "/api/scenes/processing?part=summary",
  missing: "/api/suburbs/quality?measure=population&queue=coverage", training: "/api/scenes/training",
} as const;
export type Part = keyof typeof STANDING;

export async function readStanding(part: Part, signal: AbortSignal): Promise<unknown> {
  const response = await fetch(STANDING[part], { cache: "no-store", signal });
  // A crashed route or a proxy can answer with a page. That reads as "not available", never as a parser's message.
  const body: unknown = await response.json().catch(() => null);
  const problem = words(group(body).error) ?? words(group(group(body).error).message);
  if (!response.ok || problem || !body || typeof body !== "object") throw new Error(problem ?? "This part of addr didn’t answer.");
  return body;
}

export type Waiting = { id: "sample" | "training" | "hidden" | "ready" | "evidence"; label: string; left: number; of?: number; href: string };
/** Work only a person can do, from the review queues. Finished queues drop out. */
export function waiting(body: unknown): { rows: Waiting[]; latest?: { title: string; href: string; at?: string } } {
  const { calibration, roof_review, hidden, self_review, checkpoints } = group(body);
  const sampled = total(group(calibration).groups_total_by_band), sampleDone = total(group(calibration).groups_reviewed_by_band);
  const roofs = whole(group(roof_review).total), roofsDone = whole(group(roof_review).reviewed), outcomes = group(group(self_review).outcomes);
  const rows: (Omit<Waiting, "left"> & { left?: number })[] = [
    { id: "sample", label: "Calibration sample", of: sampled, left: sampled !== undefined && sampleDone !== undefined ? sampled - sampleDone : undefined, href: "/queues#queues-calibration" },
    { id: "training", label: "Roof training review", of: roofs, left: roofs !== undefined && roofsDone !== undefined ? roofs - roofsDone : undefined, href: "/reviews?cohort=roof_training_250" },
    { id: "hidden", label: "Low roofs hidden under a better photo", left: whole(group(hidden).count), href: "/queues#hidden" },
    { id: "ready", label: "Self-review proposals to look at", left: whole(outcomes.candidate_ready), href: "/scenes/processing?view=self-review" },
    { id: "evidence", label: "Self-review roofs short of evidence", left: whole(outcomes.needs_evidence), href: "/scenes/processing?view=self-review" },
  ];
  const first = group(Array.isArray(checkpoints) ? checkpoints[0] : undefined), id = words(first.id), title = words(first.title);
  return { rows: rows.filter((row): row is Waiting => !!row.left && row.left > 0),
    latest: id && title ? { title, href: "/queues/checkpoints/" + encodeURIComponent(id), at: words(first.created_at) } : undefined };
}

export type Scan = { run?: string; status?: string; done: number; total: number; share: number; trouble: number; queued: number; running: number; roofs?: number; low?: number };
/** The suburb scan. Undefined when no suburb run has been prepared. */
export function scan(body: unknown): Scan | undefined {
  const { suburb, objects, counts } = group(body), all = whole(group(suburb).total), tiles = group(group(suburb).counts);
  if (!all) return undefined;
  const done = whole(tiles.complete) ?? 0;
  return { run: words(group(suburb).run), status: words(group(suburb).status), done, total: all, share: Math.min(100, done / all * 100),
    trouble: (whole(tiles.failed) ?? 0) + (whole(tiles.interrupted) ?? 0), queued: whole(tiles.pending) ?? 0, running: whole(tiles.running) ?? 0,
    roofs: whole(group(objects).building), low: whole(group(counts).low) };
}

const READINGS: [string, string][] = [["population", "People living there"], ["income", "Household income"], ["rent", "Rent"], ["price", "House price"],
  ["elevation", "Ground height"], ["flood", "Flood planning area"], ["bushfire", "Bushfire-prone area"], ["planning", "Planning zones"]];
export type Missing = { of: number; released?: string; failed?: string; rows: { id: string; label: string; missing: number; share: number }[] };
/** Suburbs without each reading, most missing first. */
export function missing(body: unknown): Missing | undefined {
  const { release, refresh } = group(body), of = whole(group(release).geographicLocalities), coverage = group(group(release).coverage);
  if (!of) return undefined;
  const rows = READINGS.flatMap(([id, label]) => {
    const have = whole(coverage[id]);
    return have === undefined ? [] : [{ id, label, missing: Math.max(0, of - have), share: Math.max(0, of - have) / of * 100 }];
  }).sort((a, b) => b.missing - a.missing);
  return { of, released: words(group(release).createdAt), failed: group(refresh).success === false ? words(group(refresh).action) ?? "refresh" : undefined, rows };
}

export type Training = { scenes?: number; confirmed?: number; current: boolean; rows: { kind: string; images: number; pending: number; withheld: number }[] };
/** How much each kind of object has to learn from, thinnest first. */
export function training(body: unknown): Training | undefined {
  const { classes, scenes, reviewed_objects, export_current } = group(body);
  if (!Array.isArray(classes)) return undefined;
  const rows = classes.flatMap(entry => {
    const { kind, splits, pending, withheld } = group(entry), name = words(kind);
    const images = Object.values(group(splits)).map(split => whole(group(split).images));
    return !name || !images.length || images.some(count => count === undefined) ? [] :
      [{ kind: name, images: images.reduce<number>((sum, count) => sum + count!, 0), pending: whole(pending) ?? 0, withheld: whole(withheld) ?? 0 }];
  }).sort((a, b) => a.images - b.images);
  return { scenes: whole(scenes), confirmed: whole(reviewed_objects), current: export_current === true, rows };
}
