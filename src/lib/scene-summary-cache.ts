import { stat } from "node:fs/promises";
import path from "node:path";
import type { SceneQueueFilter, SceneSummary } from "./scene-queue";

type Entry = { version: string; value: Promise<SceneSummary> };
const entries = new Map<string, Entry>();

export async function snapshotVersion(directory: string) {
  const snapshots = [path.join(directory, "latest.json"), path.join(directory, "review.json")];
  const files = await Promise.all(snapshots.map(async file => {
    try {
      // Snapshots live in the runtime data directory, outside Next's build output.
      const info = await stat(/* turbopackIgnore: true */ file, { bigint: true });
      return [info.dev, info.ino, info.size, info.ctimeNs, info.mtimeNs].join("/");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return "missing";
      throw error;
    }
  }));
  return files.join("|");
}

async function fingerprint(directory: string, filter: SceneQueueFilter) {
  return JSON.stringify([filter, await snapshotVersion(directory)]);
}

/** Address search needs only summaries for ranking. Share concurrent reads and discard
 * changed or failed entries. No snapshot, imagery or editable review lives in this cache. */
export async function cachedSceneSummary(
  directory: string,
  filter: SceneQueueFilter,
  read: () => Promise<{ summary: SceneSummary; reusable: boolean }>,
): Promise<SceneSummary> {
  const version = await fingerprint(directory, filter);
  const entry = entries.get(directory);
  if (entry?.version === version) return entry.value;

  const discard = () => {
    if (entries.get(directory)?.value === value) entries.delete(directory);
  };
  const value: Promise<SceneSummary> = read().then(async ({ summary, reusable }) => {
    if (!reusable || version !== await fingerprint(directory, filter)) discard();
    return summary;
  }).catch(error => {
    discard();
    throw error;
  });
  if (entries.size >= 4096) entries.delete(entries.keys().next().value!);
  entries.set(directory, { version, value });
  return value;
}
