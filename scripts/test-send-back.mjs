// "Send back" in Fieldwork: who is offered it, what the editor reads, and what Today counts. No server, no browser.
// The rules themselves are the server's: internal/annotation/property_sendback_test.go.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";
import { createElement as h } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { load as cheerio } from "cheerio";

// One bundle, so the editor and the test share the same team context.
const bytes = buildSync({ stdin: { resolveDir: process.cwd(), loader: "ts", contents: `
  export { default as CheckEditor } from "./src/components/annotations/records/CheckEditor";
  export { AccountContext } from "./src/components/annotations/Teams";
  export * from "./src/lib/records/checks";
  export * from "./src/lib/annotations/admin";` },
  platform: "node", format: "cjs", bundle: true, packages: "external", write: false, jsx: "automatic", loader: { ".css": "empty" } }).outputFiles[0].text;
const bundled = { exports: {} };
new Function("module", "exports", "require", bytes)(bundled, bundled.exports, createRequire(import.meta.url));
const { AccountContext, CheckEditor, clearSentBack, decisions, handedOut, markSentBack, readerFor, sentBack, shownStatus, statusLabel, today } = bundled.exports;

const kept = { getItem: () => null, setItem() {}, removeItem() {}, key: () => null, length: 0 };
Object.assign(globalThis, { localStorage: kept, sessionStorage: kept });
globalThis.window = { location: { search: "", pathname: "/annotations", hostname: "localhost", origin: "http://localhost" }, localStorage: kept, sessionStorage: kept, addEventListener() {}, removeEventListener() {} };

const version = "c".repeat(32), uuid = "example-pin";
const field = { key: "roof.height", label: "Roof height", dimension: "roofs", subject: "House", kind: "number", unit: "m", original: "3", source: "Synthetic ground", version };
const address = { uuid, name: "Example property, Sampleton, VIC 3000", lat: -37.8, lon: 145.3, state: "VIC", suburb: "SAMPLETON", postcode: "3000" };
const check = change => ({ id: "fact-" + version, adapter: "addr-fact", projectId: "property-data", title: "Example property · roof height", revision: 2, status: "in_review", notes: "",
  source: { uuid, address: address.name, center: [145.3, -37.8], ...field }, tags: ["address:" + uuid, "correct", "owner:Rae"], annotations: [], updatedAt: "2026-12-22T00:00:00Z",
  metadata: { action: "correct", value: "3.5", method: "site", share: false, observedOn: "2025-01-01", evidence: "Synthetic tape check" }, ...change });
const back = check({ notes: "Measure to the gutter", tags: markSentBack(check()) });

assert.deepEqual([sentBack(back), shownStatus(back), statusLabel(back.status, back.tags)], [true, "sent_back", "Sent back"]);
assert.deepEqual([sentBack(check()), shownStatus(check()), statusLabel("in_review", check().tags), statusLabel("in_review")], [false, "in_review", "In review", "In review"]);
assert.equal(markSentBack(back).filter(tag => tag.includes("sent-back")).length, 1); assert.deepEqual(clearSentBack(back), check().tags);
for (const status of ["approved", "rejected", "unreviewed"]) assert(!sentBack({ ...back, status }), status + " is never sent back, whatever its tags say");

// Today: the editor's first job, and no longer the reviewer's.
const reader = (role, name) => readerFor(role, { teams: [{ id: "t", memberName: name }], members: [], events: [] }, "t");
const list = [back, { ...check(), id: "waiting" }];
const seen = (role, name) => Object.fromEntries(today(list, reader(role, name)).groups.map(group => [group.id, group.items.map(item => item.id)]));
assert.deepEqual(seen("editor", "Rae"), { back: [back.id], waiting: ["waiting"] });
assert.deepEqual(seen("editor", "Jo"), {}, "nobody else is told it’s theirs");
assert.deepEqual(seen("reviewer", "Sam"), { decide: ["waiting"] });
assert.deepEqual(seen("viewer", "Rae"), {});
assert.equal(today(list, reader("editor", "Rae")).needs, 1); assert.equal(decisions(list, reader("reviewer", "Sam")), 1);
assert.deepEqual(handedOut(list), [{ name: "Rae", count: 2 }], "a returned check is still open work");

// The check itself, by role.
const account = role => role && { uid: "u", refreshMembers: async () => {}, workspace: { id: "t", name: "Field team", role },
  data: { teams: [{ id: "t", memberName: "Rae" }], members: [{ name: "Rae", role: "editor" }], events: [] } };
const draw = (role, saved) => {
  const noop = () => {};
  const $ = cheerio(renderToStaticMarkup(h(AccountContext.Provider, { value: account(role) }, h(CheckEditor, { record: { address, dimensions: [], readings: [field] }, field, saved, previous: [], dimension: "Roofs", live: false,
    blocked: false, onDirty: noop, onBusy: noop, onSave: noop, onSelect: noop, onArchive: noop, reload: noop, onStale: noop }))));
  return { $, buttons: $(".pr-buttons button").map((_, button) => $(button).text()).get(), text: $(".pr-editor").text() };
};
for (const role of ["reviewer", "owner"]) {
  assert.deepEqual(draw(role, check()).buttons, ["Edit", "Send back", "Reject", "Approve"], role);
  assert.deepEqual(draw(role, back).buttons, ["Change it", "Take it back"], role);
}
assert.deepEqual(draw("editor", check()).buttons, ["Edit"], "an editor can’t send a check back");
const theirs = draw("editor", back);
assert.deepEqual(theirs.buttons, ["Change it"]); assert.match(theirs.text, /Sent back to Rae.*Measure to the gutter.*goes back to a reviewer/s);
assert.equal(theirs.$(".pr-editor-head .pr-status").attr("data-status"), "sent_back");
const reading = draw("viewer", back);
assert.deepEqual(reading.buttons, []); assert.match(reading.text, /Measure to the gutter.*An editor can change it/s);
assert.deepEqual(draw(undefined, check()).buttons, ["Edit", "Reject", "Approve"], "a personal space has nobody to send it to");
const heldOut = check(); heldOut.metadata.independent = true;
assert(!draw("reviewer", heldOut).buttons.includes("Send back"), "a held-out measurement isn’t redone after a reviewer saw it");
const applied = check({ status: "approved", metadata: { ...check().metadata, share: true, application: { approvedRevision: 1 } } });
assert.deepEqual(draw("reviewer", applied).buttons, ["Edit", "Reopen review"], "an applied reading is reopened on purpose first");
console.log("PASS Send back by role, what the editor reads, and what Today counts");
