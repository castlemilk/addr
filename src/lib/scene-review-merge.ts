import type { SceneObject, SceneReview } from "./scene-types";

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const byId = <T extends { id: string }>(rows: T[]) => new Map(rows.map(row => [row.id, row]));

/** Put this page's unsaved draft over what another session has saved since. `base` is the review the draft started from, on the
 *  same model snapshot. An object only one side touched keeps that side's work. One both touched keeps the draft, which is still
 *  unsaved and can be discarded, and is named: the other version stays in the saved review. */
export function mergeSceneReview(base: SceneReview, draft: SceneReview, latest: SceneReview) {
  const was = byId(base.objects), mine = byId(draft.objects), theirs = byId(latest.objects);
  const clashes: string[] = [], mineKinds = new Set<string>(), theirKinds = new Set<string>();
  const kindsOf = (set: Set<string>, ...objects: (SceneObject | undefined)[]) => { for (const o of objects) if (o) set.add(o.kind); };
  const objects: SceneObject[] = [];
  for (const id of new Set([...theirs.keys(), ...mine.keys()])) {
    const before = was.get(id), ours = mine.get(id), other = theirs.get(id);
    const edited = !same(before, ours), changed = !same(before, other);
    if (edited) kindsOf(mineKinds, before, ours);
    if (changed) kindsOf(theirKinds, before, other);
    if (edited && changed && !same(ours, other)) clashes.push((ours ?? other)!.label);
    const kept = edited ? ours : other;
    if (kept) objects.push(kept);
  }
  const groups = [...byId([...latest.groups, ...draft.groups.filter(g => !same(g, base.groups.find(b => b.id === g.id)))]).values()];
  // A finished layer stays finished only where the other side left that kind of object alone.
  const reviewed = new Set([...latest.reviewed_classes.filter(k => !mineKinds.has(k)), ...draft.reviewed_classes.filter(k => !theirKinds.has(k))]);
  const review: SceneReview = { ...latest, objects, groups, reviewed_classes: [...reviewed] };
  return { review, clashes };
}
