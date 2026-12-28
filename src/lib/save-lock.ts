import { mkdir, open, rename, rm, stat } from "node:fs/promises";
import { randomUUID } from "node:crypto";

/** How old a scene's `review.lock` has to be before it counts as left behind by a save that never finished. The tools in
 *  scripts/ml/review_lock.py and internal/annotation/push use the same limit. */
export const SCENE_LOCK_LEFT_MS = 15 * 60_000;

export type Held = { mine: () => Promise<boolean>; release: () => Promise<void> };

// Shared between bundles, because each route can hold its own copy of this file.
const store = globalThis as typeof globalThis & { addrHeldLocks?: Set<string> };
const holding = store.addrHeldLocks ??= new Set<string>();

const age = (folder: string) => stat(folder).then(info => Date.now() - info.mtimeMs, () => null);

/** Whether a save is running. A lock that was left behind isn't one. */
export async function saving(lock: string, leftMs: number) {
  const old = await age(lock);
  return old !== null && (holding.has(lock) || old < leftMs);
}

/** Takes a lock folder, or gives nothing when another save has it. A running save keeps touching its lock, so only one whose
 *  program stopped grows old enough to clear. Ask `mine` right before writing: a computer that slept halfway through a save can
 *  wake to find its lock was cleared, and then it has to give up and not write over the save that came after it. */
export async function takeLock(lock: string, leftMs: number): Promise<Held | undefined> {
  for (let left = 1; ; left--) {
    if (await mkdir(lock).then(() => true, error => { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; return false; })) break;
    if (!left || await saving(lock, leftMs)) return;
    // Moving it is one step, so only one save can clear the old lock. Another may have cleared it and started since.
    const old = `${lock}.${randomUUID()}`;
    if (!await rename(lock, old).then(() => true, () => false)) continue;
    if ((await age(old) ?? leftMs) < leftMs) { await rename(old, lock).catch(() => {}); continue; }
    await rm(old, { recursive: true, force: true });
  }
  // Held open, so no later lock can be mistaken for this one.
  const folder = await open(lock, "r"), { ino } = await folder.stat({ bigint: true });
  holding.add(lock);
  const beat = setInterval(() => { const now = new Date(); void folder.utimes(now, now).catch(() => {}); }, leftMs / 5);
  beat.unref();
  const mine = () => stat(lock, { bigint: true }).then(info => info.ino === ino, () => false);
  return { mine, async release() {
    clearInterval(beat);
    holding.delete(lock);
    if (await mine()) await rm(lock, { recursive: true, force: true });
    await folder.close();
  } };
}
