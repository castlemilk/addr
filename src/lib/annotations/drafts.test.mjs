import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { listDrafts, readDraft, reconcileDraft, unreadableDraft, writeDraft } from "./drafts.ts";

const records = new Map();
globalThis.window = { location: { origin: "https://fieldwork.example" } };
globalThis.localStorage = {
  get length() {return records.size;},
  key: i => [...records.keys()][i] ?? null,
  getItem: (key) => records.get(key) ?? null,
  setItem: (key, value) => records.set(key, value),
  removeItem: (key) => records.delete(key),
};
globalThis.sessionStorage = globalThis.localStorage;
const saved = { id: "item-1", revision: 4, notes: "", annotations: [] };
const edited = { ...saved, notes: "Review the path" };
beforeEach(() => records.clear());

test("undoing back to the saved item removes the previous unsaved recovery copy", () => {
  reconcileDraft(edited, true, false);
  assert.equal(readDraft(saved.id).item.notes, edited.notes);
  reconcileDraft(saved, false, false);
  assert.equal(readDraft(saved.id), null);
});

test("loading a clean server copy preserves the recovery draft until the user decides", () => {
  writeDraft(edited, saved.revision);
  reconcileDraft(saved, false, true);
  assert.equal(readDraft(saved.id).item.notes, edited.notes);
  assert.equal(readDraft(saved.id).baseRevision, 4);
});

test("the same item id at another service cannot recover or delete a different service's draft", () => {
  reconcileDraft(edited, true, false);
  localStorage.setItem("fieldwork.api.url", "https://another.example");
  assert.equal(readDraft(saved.id), null);
  reconcileDraft(saved, false, false);
  localStorage.removeItem("fieldwork.api.url");
  assert.equal(readDraft(saved.id).item.notes, edited.notes);
});

test("shared user drafts with identical IDs never recover or delete another workspace",()=>{
  sessionStorage.setItem("fieldwork.draft.workspace","ws_"+"a".repeat(32));writeDraft(edited,saved.revision);
  sessionStorage.setItem("fieldwork.draft.workspace","ws_"+"b".repeat(32));assert.equal(readDraft(saved.id),null);reconcileDraft(saved,false,false);
  sessionStorage.setItem("fieldwork.draft.workspace","legacy");assert.equal(readDraft(saved.id),null);
  sessionStorage.setItem("fieldwork.draft.workspace","ws_"+"a".repeat(32));assert.equal(readDraft(saved.id).item.notes,edited.notes);
 });

test("the private draft list is scoped by service, workspace and item prefix",()=>{
  const fact = {...edited,id:"fact-"+"a".repeat(32)};
  sessionStorage.setItem("fieldwork.default.server","http://127.0.0.1:18238");
  writeDraft(fact,0);
  writeDraft(edited,4);
  const first = listDrafts("fact-");
  assert.equal(first.length,1);
  assert.equal(first[0].item.id,fact.id);
  sessionStorage.setItem("fieldwork.draft.workspace","ws_"+"1".repeat(32));
  assert.deepEqual(listDrafts("fact-"),[]);
  writeDraft({...fact,notes:"shared service, other workspace"},0);
  assert.equal(listDrafts("fact-")[0].item.notes,"shared service, other workspace");
  sessionStorage.setItem("fieldwork.draft.workspace","legacy");
  assert.deepEqual(listDrafts("fact-"),first);
  assert.deepEqual(listDrafts("").map(d=>d.item.id).sort(),[fact.id,edited.id]);
  localStorage.setItem("fieldwork.api.url","https://other.example");
  assert.deepEqual(listDrafts("fact-"),[]);
});

test("a copy no editor can open is kept as it is, and a good one is not called damaged", () => {
  const whole = { ...edited, title: "A photo", status: "unreviewed", source: { url: "/a.png" }, tags: [], annotations: [{ id: "a", labelId: "", geometry: { type: "Point", coordinates: [0.1, 0.2] } }] };
  writeDraft(whole, 4);
  assert.equal(unreadableDraft(whole.id), null);
  const key = [...records.keys()].find(name => name.endsWith(whole.id));
  for (const raw of ["{", JSON.stringify({ item: { ...whole, annotations: [null] }, baseRevision: 4 }), JSON.stringify({ item: { ...whole, source: undefined }, baseRevision: 4 })]) {
    records.set(key, raw);
    assert.equal(unreadableDraft(whole.id), raw);
    assert.equal(records.get(key), raw);
  }
  records.clear();
  assert.equal(unreadableDraft(whole.id), null);
});
