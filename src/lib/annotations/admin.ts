import { localDay, tagValue } from "../records/checks";
import type { FieldCheck } from "../records/types";
import type { TeamList, TeamRole } from "./api";

/** Fieldwork's pages. Each has its own address, so a link or a reload returns to it. */
export const ADMIN_VIEWS = ["today", "readings", "photos", "corrections", "people", "exports"] as const;
export type AdminView = typeof ADMIN_VIEWS[number];

/** The page a query string asks for. Older links keep their meaning: ?properties opens Readings, and a
 *  queue link (?project=&item=&q=&tag=) opens Photos. Nothing at all opens Today. */
export function adminView(search: string): AdminView {
  const params = new URLSearchParams(search);
  if (params.has("properties")) return "readings";
  const view = params.get("view");
  if ((ADMIN_VIEWS as readonly (string | null)[]).includes(view)) return view as AdminView;
  return ["project", "item", "q", "tag"].some(key => params.get(key)) ? "photos" : "today";
}
/** Relative, because Fieldwork opens at /annotations in addr and at / on its own. */
export const adminHref = (view: AdminView) => view === "readings" ? "?properties=1" : "?view=" + view;

export type Reader = { role?: TeamRole; name?: string; review: boolean };
/** The name a member's checks are handed to. A personal workspace has none, and everything in it is theirs. */
export function readerFor(role: TeamRole | undefined, teams: TeamList | undefined, id: string | undefined): Reader {
  return { role, name: role ? teams?.teams.find(team => team.id === id)?.memberName : undefined,
    review: !role || role === "owner" || role === "reviewer" };
}

const DAY = 86_400_000;
const shut = (item: FieldCheck) => item.tags.includes("closed");
const due = (item: FieldCheck) => shut(item) ? "" : tagValue(item, "due");
const soonest = (a: FieldCheck, b: FieldCheck) => (due(a) || "z").localeCompare(due(b) || "z") ||
  (b.updatedAt ?? "").localeCompare(a.updatedAt ?? "");

export type TodayGroup = { id: "measure" | "decide" | "refused" | "waiting"; items: FieldCheck[] };
export type Today = { groups: TodayGroup[]; needs: number; dueNow: number };
/** What waits on this reader. A check carries an owner tag, so "yours" means the tag matches the name the team uses. */
export function today(checks: FieldCheck[], reader: Reader, now = new Date()): Today {
  const mine = (item: FieldCheck) => !reader.role || (!!reader.name && tagValue(item, "owner") === reader.name);
  const recent = (item: FieldCheck) => now.getTime() - Date.parse(item.updatedAt ?? "") < 14 * DAY;
  const edits = reader.role !== "viewer";
  const groups: TodayGroup[] = [
    { id: "measure", items: edits ? checks.filter(c => c.status === "unreviewed" && !shut(c) && mine(c)) : [] },
    { id: "decide", items: reader.review ? checks.filter(c => c.status === "in_review") : [] },
    { id: "refused", items: reader.role && edits ? checks.filter(c => c.status === "rejected" && mine(c) && recent(c)) : [] },
    { id: "waiting", items: edits && !reader.review ? checks.filter(c => c.status === "in_review" && mine(c)) : [] },
  ];
  for (const group of groups) group.items.sort(soonest);
  const own = groups.filter(group => group.id === "measure" || group.id === "decide").flatMap(group => group.items);
  const day = localDay(now);
  return { groups: groups.filter(group => group.items.length), needs: own.length,
    dueNow: own.filter(item => !!due(item) && due(item) <= day).length };
}
export const decisions = (checks: FieldCheck[], reader: Reader) =>
  reader.review ? checks.filter(check => check.status === "in_review").length : 0;

/** Open checks by the name they were handed to, most first. */
export function handedOut(checks: FieldCheck[]) {
  const counts = new Map<string, number>();
  for (const check of checks) {
    const owner = tagValue(check, "owner");
    if (!owner || shut(check) || (check.status !== "unreviewed" && check.status !== "in_review")) continue;
    counts.set(owner, (counts.get(owner) ?? 0) + 1);
  }
  return [...counts].map(([name, count]) => ({ name, count })).sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
}

const at = (day: string) => new Date(day + "T00:00:00");
/** "Due today", "2 days late", "Due 9 January". */
export function dueLabel(item: FieldCheck, now = new Date()) {
  const day = due(item);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return "";
  const days = Math.round((at(day).getTime() - at(localDay(now)).getTime()) / DAY);
  if (days === 0) return "Due today";
  if (days < 0) return `${-days} ${days === -1 ? "day" : "days"} late`;
  if (days === 1) return "Due tomorrow";
  return "Due " + at(day).toLocaleDateString("en-AU", { day: "numeric", month: "long" });
}

export type CorrectionGroup = { id: "ready" | "used" | "held"; items: FieldCheck[] };
/** Approved readings that differ from addr's. Only a shared one can be applied; a private one is listed so nobody hunts for it. */
export function correctionGroups(checks: FieldCheck[]): CorrectionGroup[] {
  const real = checks.filter(check => check.status === "approved" && check.metadata.action === "correct" && !check.metadata.independent &&
    check.metadata.value !== "" && check.metadata.value !== check.source.original);
  const groups: CorrectionGroup[] = [
    { id: "ready", items: real.filter(check => check.metadata.share && !check.metadata.application) },
    { id: "used", items: real.filter(check => !!check.metadata.application) },
    { id: "held", items: real.filter(check => !check.metadata.share && !check.metadata.application) },
  ];
  return groups.filter(group => group.items.length);
}
