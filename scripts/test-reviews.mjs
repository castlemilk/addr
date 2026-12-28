import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, utimes, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import ts from "typescript";

// Compile the small server-owned store in isolation; never touch live reviews.
const dir = await mkdtemp(path.join(tmpdir(), "addr-review-test-"));
try {
  for (const name of ["roof-annotations", "review-types", "save-lock", "review-feedback"]) {
    const source = await readFile(`src/lib/${name}.ts`, "utf8");
    const code = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText.replace('"./review-types"', '"./review-types.mjs"').replace('"./roof-annotations"', '"./roof-annotations.mjs"').replace('"./save-lock"', '"./save-lock.mjs"');
    await writeFile(path.join(dir, `${name}.mjs`), code);
  }
  const { ReviewError, jsonBody, fromThisApp, parseFeedback, saveFeedback, readFeedback, feedbackFor, validCohort } = await import(pathToFileURL(path.join(dir, "review-feedback.mjs")));
  const file = path.join(dir, "feedback.json");
  assert.deepEqual(await jsonBody(new Request("http://x", { method: "POST", body: '{"id":"a"}' })), { id: "a" });
  const asked = (origin, here = "http://localhost:3008") => fromThisApp({ headers: new Headers(origin ? { origin } : {}), nextUrl: { origin: here } });
  for (const origin of ["", "http://localhost:3008", "http://127.0.0.1:3008", "http://[::1]:3008"]) assert(asked(origin), `${origin} is this app`);
  for (const origin of ["null", "http://127.0.0.1:3009", "https://127.0.0.1:3008", "http://127.0.0.1.example.test:3008", "http://example.test:3008", "http://127.0.0.1@example.test:3008"]) assert(!asked(origin), `${origin} isn't`);
  assert(!asked("http://127.0.0.1:3008", "https://addr.example.test"));
  for (const body of ["", "{", "null", "[]", '"text"', "3"])
    await assert.rejects(jsonBody(new Request("http://x", { method: "POST", body })), e => e instanceof ReviewError && e.status === 400, body);
  const cut = [[0, 0], [8, 0]];
  const input = { status: "needs_adjustment", notes: "Ridge intersects canopy", issues: ["apex"], boundary_verified: true, rejected_cuts: [cut], revision: 0 };
  assert.equal(validCohort("../../private"), false);
  assert.throws(() => parseFeedback({ ...input, status: "approved" }));
  assert.throws(() => parseFeedback({ ...input, rejected_cuts: [[[Infinity, 0], [1, 1]]] }));
  assert.throws(() => parseFeedback({ ...input, notes: "x".repeat(5001) }));
  const saved = await saveFeedback(file, "benchmark", 27, parseFeedback(input), "reviewer");
  assert.equal(saved.revision, 1);
  assert.equal(saved.updated_by, "reviewer");
  assert.deepEqual((await readFeedback(file))["benchmark:27"].rejected_cuts, [cut]);
  await assert.rejects(saveFeedback(file, "benchmark", 27, parseFeedback(input), "stale-reviewer"), e => e.status === 409);
  const restored = await saveFeedback(file, "benchmark", 27, parseFeedback({ ...input, rejected_cuts: [], revision: 1 }), "reviewer");
  assert.deepEqual(restored.rejected_cuts, []);
  assert.equal(restored.history.length, 1);
  assert.deepEqual(restored.history[0].rejected_cuts, [cut]);
  await saveFeedback(file, "another", 27, parseFeedback(input), "other");
  assert.equal(feedbackFor(await readFeedback(file), "benchmark", 27).revision, 2);
  assert.equal(feedbackFor(await readFeedback(file), "another", 27).revision, 1);
  assert.equal(feedbackFor({ 27: input }, "suburban_benchmark", 27), input);
  assert.equal(feedbackFor({ 27: input }, "another", 27), undefined);
  const approved = parseFeedback({ ...input, status: "approved", issues: [], rejected_cuts: [] });
  assert.equal(approved.status, "approved");
  // A save that is still going keeps its turn. One that never finished doesn't block every later review.
  await mkdir(`${file}.lock`);
  await assert.rejects(saveFeedback(file, "third", 27, parseFeedback(input), "reviewer"), e => e.status === 503);
  await utimes(`${file}.lock`, new Date(Date.now() - 3600e3), new Date(Date.now() - 3600e3));
  const turns = await Promise.allSettled(Array.from({ length: 5 }, () => saveFeedback(file, "third", 27, parseFeedback(input), "reviewer")));
  assert.equal(turns.filter(turn => turn.status === "fulfilled").length, 1, "one save gets the turn, once");
  assert.equal((await readFeedback(file))["third:27"].revision, 1);
  await writeFile(file, "invalid-json");
  await assert.rejects(saveFeedback(file, "benchmark", 27, input, "reviewer"), e => e.status === 503);
  assert.equal(await readFile(file, "utf8"), "invalid-json");
  console.log("Review storage: validation, cuts round-trip, restore, revisions, cohort isolation, approval gate and corruption preservation passed.");
} finally { await rm(dir, { recursive: true, force: true }); }
