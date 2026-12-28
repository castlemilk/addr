import { localDay, sentBack, tagValue } from "../records/checks";
import type { FieldCheck, PropertyRecord } from "../records/types";
import type { TeamList, TeamRole } from "./api";

export { ADMIN_VIEWS, RUNNING_VIEWS, adminHref, adminView, type AdminView } from "./admin-views";

export type Reader = { role?: TeamRole; name?: string; review: boolean };
/** The name a member's checks are handed to. A personal workspace has none, and everything in it is theirs. */
export function readerFor(role: TeamRole | undefined, teams: TeamList | undefined, id: string | undefined): Reader {
  return { role, name: role ? teams?.teams.find(team => team.id === id)?.memberName : undefined,
    review: !role || role === "owner" || role === "reviewer" };
}

const DAY = 86_400_000;
/** In review, and not waiting for the person it was sent back to. */
const undecided = (item: FieldCheck) => item.status === "in_review" && !sentBack(item);
const shut = (item: FieldCheck) => item.tags.includes("closed");
const due = (item: FieldCheck) => shut(item) ? "" : tagValue(item, "due");
const soonest = (a: FieldCheck, b: FieldCheck) => (due(a) || "z").localeCompare(due(b) || "z") ||
  (b.updatedAt ?? "").localeCompare(a.updatedAt ?? "");

export type TodayGroup = { id: "back" | "measure" | "decide" | "refused" | "waiting"; items: FieldCheck[] };
export type Today = { groups: TodayGroup[]; needs: number; dueNow: number };
/** What waits on this reader. A check carries an owner tag, so "yours" means the tag matches the name the team uses. */
export function today(checks: FieldCheck[], reader: Reader, now = new Date()): Today {
  const mine = (item: FieldCheck) => !reader.role || (!!reader.name && tagValue(item, "owner") === reader.name);
  const recent = (item: FieldCheck) => now.getTime() - Date.parse(item.updatedAt ?? "") < 14 * DAY;
  const edits = reader.role !== "viewer";
  const groups: TodayGroup[] = [
    { id: "back", items: reader.role && edits ? checks.filter(c => sentBack(c) && mine(c)) : [] },
    { id: "measure", items: edits ? checks.filter(c => c.status === "unreviewed" && !shut(c) && mine(c)) : [] },
    { id: "decide", items: reader.review ? checks.filter(undecided) : [] },
    { id: "refused", items: reader.role && edits ? checks.filter(c => c.status === "rejected" && mine(c) && recent(c)) : [] },
    { id: "waiting", items: edits && !reader.review ? checks.filter(c => undecided(c) && mine(c)) : [] },
  ];
  for (const group of groups) group.items.sort(soonest);
  const own = groups.filter(group => group.id === "back" || group.id === "measure" || group.id === "decide").flatMap(group => group.items);
  const day = localDay(now);
  return { groups: groups.filter(group => group.items.length), needs: own.length,
    dueNow: own.filter(item => !!due(item) && due(item) <= day).length };
}
export const decisions = (checks: FieldCheck[], reader: Reader) =>
  reader.review ? checks.filter(undecided).length : 0;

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
/** "Due today", "2 days late", "Due 9 January", and the year once the month alone could be this one or the next. */
export function dueLabel(item: FieldCheck, now = new Date()) {
  const day = due(item);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return "";
  const days = Math.round((at(day).getTime() - at(localDay(now)).getTime()) / DAY);
  if (days === 0) return "Due today";
  if (days < 0) return `${-days} ${days === -1 ? "day" : "days"} late`;
  if (days === 1) return "Due tomorrow";
  return "Due " + at(day).toLocaleDateString("en-AU", { day: "numeric", month: "long", ...(days > 300 && { year: "numeric" }) });
}

/** What addr's own record says about an approved reading: "current" it can be used, "used" it is, "changed" addr has a newer
 *  reading and shows its own number again. Nothing at all when addr couldn't be asked. */
export type Effect = "current" | "used" | "changed";
export const effectIn = (record: Pick<PropertyRecord, "readings" | "fieldwork">, item: FieldCheck): Effect | undefined => {
  const row = record.readings.find(reading => reading.version === item.source.version);
  return !row ? "changed" : record.fieldwork !== "connected" ? undefined : row.applied?.sourceVersion === row.version && row.applied.revision === item.revision ? "used" : "current";
};

export type CorrectionGroup = { id: "ready" | "used" | "changed" | "held"; items: FieldCheck[] };
/** Approved readings that differ from addr's. Only a shared one can be applied; a private one is listed so nobody hunts for it.
 *  `effects` moves out the ones addr no longer uses, or can't, because its own reading has changed. */
export function correctionGroups(checks: FieldCheck[], effects: Record<string, Effect | undefined> = {}): CorrectionGroup[] {
  const real = checks.filter(check => check.status === "approved" && check.metadata.action === "correct" && !check.metadata.independent &&
    check.metadata.value !== "" && check.metadata.value !== check.source.original);
  const changed = (check: FieldCheck) => effects[check.id] === "changed" && (check.metadata.share || !!check.metadata.application);
  const groups: CorrectionGroup[] = [
    { id: "ready", items: real.filter(check => check.metadata.share && !check.metadata.application && !changed(check)) },
    { id: "used", items: real.filter(check => !!check.metadata.application && !changed(check)) },
    { id: "changed", items: real.filter(changed) },
    { id: "held", items: real.filter(check => !check.metadata.share && !check.metadata.application) },
  ];
  return groups.filter(group => group.items.length);
}
