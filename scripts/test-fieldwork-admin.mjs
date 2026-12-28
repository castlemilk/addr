// Which page a Fieldwork link opens, and what Today says is waiting on each role. No server, no browser.
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { load as cheerio } from "cheerio";
import { load } from "./property-layer-fixtures.mjs";

const { correctionGroups, effectIn, adminView, adminHref, ADMIN_VIEWS, decisions, dueLabel, handedOut, readerFor, today } = load("src/lib/annotations/admin.ts");

// Links people already have keep their meaning.
for (const [search, view] of [["", "today"], ["?view=today", "today"], ["?properties=1&addressUuid=a", "readings"], ["?properties=1&view=people", "readings"],
  ["?project=p&item=i", "photos"], ["?tag=x", "photos"], ["?view=photos", "photos"], ["?view=people", "people"], ["?view=exports", "exports"], ["?view=nope", "today"],
  ["?view=addr", "addr"], ["?view=reports", "reports"], ["?properties=1&quality=1&suburb=KILSYTH", "gaps"], ["?properties=1&suburbs=1", "gaps"], ["?properties=1&benchmark=1", "gaps"]]) {
  assert.equal(adminView(search), view, search || "no query");
}
for (const view of ADMIN_VIEWS) assert.equal(adminView(adminHref(view)), view, "every menu link opens its own page");

// The addr group is there only when Fieldwork opens inside addr.
const { adminMenu } = load("src/components/annotations/admin/menu.ts");
const labels = inside => adminMenu(inside).flatMap(group => group.entries.map(entry => entry.label));
assert.deepEqual(labels(false), ["Today", "Readings", "Photos", "Corrections", "People", "Exports and connections"]);
assert.deepEqual(labels(true).filter(label => !labels(false).includes(label)), ["Where addr stands", "Review queues", "Scene review", "Processing", "Data gaps", "Training"]);

assert.deepEqual(labels(true).includes("Reported posts"), false, "reported posts isn't in the menu until its own link opens it");
assert.equal(adminMenu(true, true).flatMap(group => group.entries).filter(entry => entry.label === "Reported posts").length, 1);
assert.deepEqual(adminMenu(false, true), adminMenu(false), "and never in Fieldwork on its own");

// The reports link: only this computer's names, only a whole link, and never left in the address bar.
const { onThisComputer, reports, reportsLink, reportsOn, takeReports } = load("src/lib/annotations/reports.ts");
for (const host of ["127.0.0.1", "localhost"]) assert(onThisComputer(host));
for (const host of ["addr.example.test", "localhost.example.test", "192.168.1.20", "0.0.0.0", ""]) assert(!onThisComputer(host), host);
const link = "49152." + "k".repeat(43);
assert.equal(reportsLink("#reports=" + link), link);
for (const hash of ["", "#reports=", "#reports=49152.short", "#reports=" + link + "x", "#reports=example.test/" + link, "#other=" + link]) assert.equal(reportsLink(hash), undefined, hash);
const tab = hostname => {
  const kept = new Map(), shown = [];
  globalThis.window = { location: { hostname, hash: "#reports=" + link, pathname: "/annotations", search: "?view=reports" }, history: { replaceState: (...args) => shown.push(args[2]) },
    sessionStorage: { getItem: key => kept.get(key) ?? null, setItem: (key, value) => kept.set(key, value) } };
  takeReports();
  return { kept, shown };
};
const away = tab("addr.example.test");
assert.deepEqual([[...away.kept], away.shown, reportsOn()], [[], ["/annotations?view=reports"], false], "the public site drops the key");
await assert.rejects(reports(), { off: true });
assert.deepEqual([tab("localhost").shown, reportsOn()], [["/annotations?view=reports"], true]);
const sent = [];
globalThis.fetch = async (url, options) => { sent.push([url, options]); return { ok: true, status: 200, json: async () => ({ pending: [], hidden: [] }) }; };
await reports(undefined, { action: "hide", id: 4 });
assert.equal(sent[0][0], "http://localhost:49152/reports", "it asks this computer and nothing else, with no key in the address");
assert.deepEqual([sent[0][1].method, sent[0][1].credentials, sent[0][1].redirect, sent[0][1].headers.Authorization, sent[0][1].body], ["POST", "omit", "error", "Bearer " + "k".repeat(43), '{"action":"hide","id":4}']);
globalThis.fetch = async () => { throw new TypeError("refused"); };
await assert.rejects(reports(), { off: true }, "a stopped service reads as off");
globalThis.fetch = async () => ({ ok: false, status: 409, json: async () => ({ error: "Message missing or deleted by its author." }) });
await assert.rejects(reports(), { off: false, message: "Message missing or deleted by its author." });
delete globalThis.window; delete globalThis.fetch;

// Where addr stands repeats addr's own counts. An absent count is left out, never shown as nothing.
const { missing, scan, training, waiting } = load("src/lib/annotations/standing.ts");
const queues = { calibration: { plan_id: "p", groups_total_by_band: { low: 9, high: 6 }, groups_reviewed_by_band: { low: 4, high: 6 } }, hidden: { count: null },
  self_review: { outcomes: { candidate_ready: 0, needs_evidence: 7 } }, roof_review: { reviewed: 3, total: 11 }, checkpoints: [{ id: "CP 2", title: "Second pass", created_at: "2026-12-01" }] };
assert.deepEqual(waiting(queues).rows.map(row => [row.id, row.left, row.of]), [["sample", 5, 15], ["training", 8, 11], ["evidence", 7, undefined]], "finished and unknown queues drop out");
assert.equal(waiting(queues).latest.href, "/queues/checkpoints/CP%202");
assert.deepEqual(waiting({ ...queues, calibration: null, roof_review: {} }).rows.map(row => row.id), ["evidence"]);
for (const broken of [undefined, null, "down", []]) assert.deepEqual([waiting(broken), scan(broken), missing(broken), training(broken)], [{ rows: [], latest: undefined }, undefined, undefined, undefined]);
const tiles = scan({ suburb: { run: "r", status: "running", total: 40, counts: { complete: 30, failed: 1, interrupted: 2, pending: 6, running: 1 } }, objects: { building: 90 }, counts: { low: 12 } });
assert.deepEqual([tiles.done, tiles.total, tiles.share, tiles.trouble, tiles.queued, tiles.running, tiles.roofs, tiles.low], [30, 40, 75, 3, 6, 1, 90, 12]);
assert.equal(scan({ suburb: null, objects: {}, counts: {} }), undefined);
const holes = missing({ release: { geographicLocalities: 200, createdAt: "2026-12-01", coverage: { population: 190, price: 50, flood: 200 } }, refresh: { success: false, action: "export" } });
assert.deepEqual(holes.rows.map(row => [row.id, row.missing, row.share]), [["price", 150, 75], ["population", 10, 5], ["flood", 0, 0]], "a reading addr never listed isn't called missing");
assert.equal(holes.failed, "export");
const kind = (name, train, validation) => ({ kind: name, pending: 1, withheld: 0, splits: { train: { images: train }, validation: { images: validation } } });
assert.deepEqual(training({ classes: [kind("tree", 5, 2), kind("skylight", 1, 0), { kind: "car", splits: { train: {} } }], export_current: false }).rows.map(row => [row.kind, row.images]), [["skylight", 1], ["tree", 7]]);

const now = new Date("2026-12-23T10:00:00");
const check = (id, status, tags = [], updatedAt = "2026-12-22T00:00:00Z") => ({ id, status, tags, updatedAt });
const checks = [
  check("late", "unreviewed", ["owner:Jo", "due:2026-12-20"]),
  check("soon", "unreviewed", ["owner:Rae", "due:2026-12-24"]),
  check("shut", "unreviewed", ["owner:Jo", "closed", "due:2026-12-01"]),
  check("decide", "in_review", ["owner:Rae", "due:2026-12-23"]),
  check("other", "in_review", ["owner:Lee"]),
  check("done", "approved", ["owner:Jo"]),
  check("no", "rejected", ["owner:Rae"]),
  check("old-no", "rejected", ["owner:Rae"], "2026-10-01T00:00:00Z"),
];
const reader = (role, name) => readerFor(role, { teams: [{ id: "t", memberName: name }], members: [], events: [] }, "t");
const seen = (role, name) => Object.fromEntries(today(checks, reader(role, name), now).groups.map(group => [group.id, group.items.map(item => item.id)]));

assert.deepEqual(seen("owner", "Jo"), { measure: ["late"], decide: ["decide", "other"] });
assert.deepEqual(seen("reviewer", "Kit"), { decide: ["decide", "other"] });
assert.deepEqual(seen("editor", "Rae"), { measure: ["soon"], refused: ["no"], waiting: ["decide"] }, "an editor never gets a decision to make");
assert.deepEqual(seen("viewer", "Rae"), {}, "nothing is asked of a viewer, even one whose name is on a check");
assert.deepEqual(seen(undefined, undefined), { measure: ["late", "soon"], decide: ["decide", "other"] }, "everything in a personal space is its owner's");
assert.deepEqual(seen("editor", undefined), {}, "a member with no name is never handed somebody else's checks");
const owner = today(checks, reader("owner", "Jo"), now);
assert.equal(owner.needs, 3); assert.equal(owner.dueNow, 2, "late and due today, not tomorrow");
assert.equal(today(checks, reader("editor", "Rae"), now).needs, 1, "a check with a reviewer needs nothing from its author");
assert.equal(decisions(checks, reader("reviewer", "Kit")), 2); assert.equal(decisions(checks, reader("editor", "Rae")), 0);
assert.deepEqual(handedOut(checks), [{ name: "Rae", count: 2 }, { name: "Jo", count: 1 }, { name: "Lee", count: 1 }], "decided and closed checks aren't open");
const say = day => dueLabel(check("x", "unreviewed", day ? ["due:" + day] : []), now);
assert.equal(say("2028-01-09"), "Due 9 January 2028", "a day more than a year off names its year");
assert.deepEqual([say("2026-12-23"), say("2026-12-22"), say("2026-12-20"), say("2026-12-24"), say("2027-01-09"), say(""), say("soon")],
  ["Due today", "1 day late", "3 days late", "Due tomorrow", "Due 9 January", "", ""]);

// Only an approved reading that differs, and was set to be shared, is ready for addr.
const correction = (id, metadata, status = "approved") => ({ id, status, tags: [], source: { original: "5.9" }, metadata: { action: "correct", value: "5.4", share: true, ...metadata } });
assert.deepEqual(correctionGroups([correction("ready", {}), correction("used", { application: { approvedRevision: 2 } }), correction("private", { share: false }),
  correction("same", { value: "5.9" }), correction("flag", { action: "flag", value: "" }), correction("test", { independent: true }), correction("waiting", {}, "in_review")])
  .map(group => [group.id, group.items.map(item => item.id)]), [["ready", ["ready"]], ["used", ["used"]], ["held", ["private"]]]);

// addr stops using a correction when its own reading changes. The approval stays as it was, so only addr's record can tell.
const bound = (id, version, metadata, revision = 3) => ({ ...correction(id, metadata), revision, source: { original: "5.9", version } });
const applied = bound("used", "v1", { application: { approvedRevision: 2 } });
const row = { version: "v1", applied: { sourceVersion: "v1", revision: 3 } };
assert.equal(effectIn({ fieldwork: "connected", readings: [row] }, applied), "used");
assert.equal(effectIn({ fieldwork: "connected", readings: [{ version: "v1" }] }, applied), "current", "an application addr passed over is not in use");
assert.equal(effectIn({ fieldwork: "connected", readings: [{ version: "v2" }] }, applied), "changed");
assert.equal(effectIn({ fieldwork: "unavailable", readings: [{ version: "v1" }] }, applied), undefined, "no answer is not a no");
assert.deepEqual(correctionGroups([bound("old", "v0", { application: { approvedRevision: 2 } }), bound("late", "v0", {}), bound("used", "v1", { application: { approvedRevision: 2 } }), bound("mine", "v0", { share: false })],
  { old: "changed", late: "changed", used: "used", mine: "changed" }).map(group => [group.id, group.items.map(item => item.id)]), [["used", ["used"]], ["changed", ["old", "late"]], ["held", ["mine"]]]);

// Two readings share one scale, from zero.
const { comparison } = load("src/components/annotations/records/Compare.tsx");
const number = { kind: "number", original: "5.9" };
assert.deepEqual(comparison(number, "11.8"), { source: 50, seen: 100, gap: 5.9 });
assert.equal(comparison(number, "5.4").gap, -0.5);
for (const [field, value] of [[number, ""], [number, undefined], [number, "-2"], [{ kind: "text", original: "Tile" }, "Metal"], [{ kind: "number" }, "4"], [{ kind: "number", original: "0" }, "0"]])
  assert.equal(comparison(field, value), undefined, "no bars without two amounts to compare");

// The menu itself.
globalThis.window = { location: { search: "" }, addEventListener() {}, removeEventListener() {} };
const Frame = load("src/components/annotations/admin/AdminFrame.tsx").default;
const draw = props => cheerio(renderToStaticMarkup(createElement(Frame, { view: "readings", go() {}, counts: { readings: 3 }, ...props }, "page")));
const team = { uid: "u", workspace: { id: "t", name: "Field team", role: "editor" }, data: { teams: [{ id: "t", memberName: "Rae" }], members: [], events: [] } };
let $ = draw({ account: team, mapHref: "/map" });
assert.deepEqual($(".fa-rail nav a").map((_, a) => $(a).attr("title")).get(), [...labels(true), "Open the map"]);
assert.equal($(".fa-rail .fa-light").text(), "Night colours", "it opens in day, with night one press away");
assert.equal($(".fa-rail nav a[aria-current=page]").text(), "Readings3");
assert.match($(".fa-rail .fa-card").text(), /Field team.*Rae, editor/);
assert.equal($(".fa-tabs > *").length, 5); assert.equal($(".fa-menu").length, 0);
$ = draw({});
assert.match($(".fa-rail .fa-card").text(), /My own space.*Only you/);
assert.equal($(".fa-map").length, 0, "standalone Fieldwork has no map to open");
console.log("PASS Fieldwork links, Today by role, due dates, addr's own counts, the reports link and the menu");
