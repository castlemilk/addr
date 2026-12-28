import type { Item } from "./model";

export interface LocalDraft { item: Item; baseRevision: number; savedAt: string }
const prefix = "fieldwork.draft.v1.";
export function draftKey(id: string) {
  const server = localStorage.getItem("fieldwork.api.url") || (typeof sessionStorage !== "undefined" && sessionStorage.getItem("fieldwork.default.server")) || window.location.origin;
  const workspace=typeof sessionStorage!=="undefined"?sessionStorage.getItem("fieldwork.draft.workspace"):null;
  // Existing private/local installations retain their draft keys. Hosted user
  // workspaces never read the old unscoped key as a recovery fallback.
  const scope=workspace && workspace!=="legacy"?encodeURIComponent(workspace)+".":"";
  return prefix + encodeURIComponent(server.replace(/\/$/, "")) + "." + scope + id;
}
export function decodeDraft(id:string,raw:string):LocalDraft {
  const value = JSON.parse(raw) as LocalDraft;
  if (value.item?.id !== id || !Array.isArray(value.item.annotations) || !Number.isFinite(value.baseRevision)) {
    throw new Error("The saved draft is incomplete.");
  }
  return value;
}
export function readDraft(id: string): LocalDraft | null {
  try {
    const raw = localStorage.getItem(draftKey(id));
    return raw ? decodeDraft(id,raw) : null;
  } catch { return null; }
}
const drawable = (item: Item) => !!item.source && typeof item.source === "object" && typeof item.title === "string" && typeof item.status === "string" &&
  typeof item.notes === "string" && Array.isArray(item.tags) && item.tags.every(tag => typeof tag === "string") &&
  item.annotations.every(mark => typeof mark?.id === "string" && Array.isArray(mark.geometry?.coordinates));
/** What this browser kept for an item when no editor can open it. It stays where it is until the person decides. */
export function unreadableDraft(id: string): string | null {
  try {
    const raw = localStorage.getItem(draftKey(id));
    if (!raw) return null;
    try { return drawable(decodeDraft(id,raw).item) ? null : raw; } catch { return raw; }
  } catch { return null; }
}
/** Only index drafts in this workspace. A legacy prefix also prefixes scoped
 * keys, so require a bare item ID immediately after the prefix. */
export function listDrafts(idPrefix: string): LocalDraft[] {
  const result:LocalDraft[] = [];
  try {
    const root = draftKey("");
    for (let i=0; i<localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(root+idPrefix)) continue;
      const id = key.slice(root.length);
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/.test(id)) continue;
      const draft = readDraft(id);
      if (draft && typeof draft.savedAt === "string" && Number.isFinite(Date.parse(draft.savedAt))) result.push(draft);
    }
  } catch { /* Storage can be unavailable in a private browser. */ }
  return result.sort((a,b)=>b.savedAt.localeCompare(a.savedAt));
}
export function writeDraft(item: Item, baseRevision: number) {
  const raw=JSON.stringify({ item, baseRevision, savedAt: new Date().toISOString() });
  localStorage.setItem(draftKey(item.id),raw);
  return raw;
}
export function removeDraft(id: string) { localStorage.removeItem(draftKey(id)); }
/** A clean undo must remove its former draft; an offered recovery copy stays intact. */
export function reconcileDraft(item: Item, dirty: boolean, recoveryPending: boolean) {
  if (recoveryPending) return;
  if (dirty) writeDraft(item, item.revision);
  else removeDraft(item.id);
}
export function downloadJson(value: unknown, name: string) {
  downloadText(JSON.stringify(value, null, 2),name,"application/json");
}
export function downloadText(content: string, name: string, type = "text/plain") {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
