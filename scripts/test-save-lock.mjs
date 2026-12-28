// A save that was cut off must not lock a scene for good, and a save that is still running must never lose its turn.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, rm, utimes } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { saving, takeLock } from "../src/lib/save-lock.ts";

const folder = await mkdtemp(path.join(tmpdir(), "addr-lock-")), lock = path.join(folder, "review.lock"), left = 15 * 60_000;
const age = minutes => utimes(lock, new Date(Date.now() - minutes * 60_000), new Date(Date.now() - minutes * 60_000));
try {
  const first = await takeLock(lock, left);
  assert(first && await first.mine() && await saving(lock, left));
  assert.equal(await takeLock(lock, left), undefined, "one save at a time");
  await age(60);
  assert(await saving(lock, left));
  assert.equal(await takeLock(lock, left), undefined, "a save still going here keeps its turn, however old its lock looks");
  await first.release();
  assert(!existsSync(lock) && !await saving(lock, left));

  // Another program's lock: young ones are respected, old ones are cleared, once.
  await mkdir(lock);
  assert.equal(await takeLock(lock, left), undefined);
  await age(14);
  assert.equal(await takeLock(lock, left), undefined);
  await age(16);
  assert.equal(await saving(lock, left), false);
  const turns = (await Promise.all(Array.from({ length: 8 }, () => takeLock(lock, left)))).filter(Boolean);
  assert.equal(turns.length, 1);
  assert.deepEqual(await readdir(folder), ["review.lock"], "nothing is left lying about");

  // The computer slept through this save, and another program cleared its lock and started. The first one finds out before it writes,
  // and letting go doesn't take the other's lock with it.
  await rm(lock, { recursive: true });
  await mkdir(lock);
  assert.equal(await turns[0].mine(), false);
  await turns[0].release();
  assert(existsSync(lock));
  await rm(lock, { recursive: true });

  // A running save keeps its lock young, so other programs leave it alone.
  const beating = await takeLock(lock, 250);
  await new Promise(done => setTimeout(done, 700));
  const { stat } = await import("node:fs/promises");
  assert(Date.now() - (await stat(lock)).mtimeMs < 250, "touched while it runs");
  await beating.release();
  assert.deepEqual(await readdir(folder), []);
  console.log("Save lock: a running save keeps its turn, a cut-off one is cleared, and a save that lost its turn never writes.");
} finally { await rm(folder, { recursive: true, force: true }); }
