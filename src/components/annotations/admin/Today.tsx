"use client";

import { useEffect, useMemo, useState } from "react";
import { Check, ChevronRight, Clock3, CornerUpLeft, Images, Lock, PencilLine, RotateCw, Ruler, TriangleAlert, Undo2, type LucideIcon } from "lucide-react";
import { api } from "../../../lib/annotations/api";
import { currentAgentReview, latestAgentReviews } from "../../../lib/annotations/agent-reviews";
import { dueLabel, handedOut, today, type Reader, type TodayGroup } from "../../../lib/annotations/admin";
import { listDrafts } from "../../../lib/annotations/drafts";
import type { Project } from "../../../lib/annotations/model";
import { statusLabel, tagValue } from "../../../lib/records/checks";
import { StandingBrief } from "./Standing";
import { recordQuery } from "../../../lib/records/client";
import { factAdapter, factProject, formatReading, type FieldCheck } from "../../../lib/records/types";

const GROUPS: Record<TodayGroup["id"], { title: string; act: string; Icon: LucideIcon }> = {
  back: { title: "Sent back to you", act: "Change it", Icon: CornerUpLeft },
  measure: { title: "To measure", act: "Open", Icon: Ruler },
  decide: { title: "Waiting for a decision", act: "Decide", Icon: Check },
  refused: { title: "Turned down, with a reason", act: "See why", Icon: Undo2 },
  waiting: { title: "With a reviewer", act: "See it", Icon: Clock3 },
};
const STANDING = {
  own: "This is your own space. You can record, approve and roll back.",
  owner: "You can do everything here, and choose who’s in the team.",
  reviewer: "You can record, approve, send back, turn down and roll back.",
  editor: "You can record and hand out checks. A reviewer decides.",
  viewer: "You can open every check, its evidence and its history. An owner can change your role.",
};
const SHOWN = 6;
const place = (item: FieldCheck) => item.source.address.split(",")[0];
const checkHref = (item: FieldCheck) => "?" + new URLSearchParams({ properties: "1", check: item.id });

/** One line under a check. The list has no observation in it, so this waits for the full item and says less without it. */
function told(id: TodayGroup["id"], item: FieldCheck, full?: FieldCheck) {
  const source = item.source.original == null ? "addr has no reading." : `addr says ${formatReading(item.source)}.`;
  if (id === "measure") return full?.metadata.brief || source;
  if (id === "back") return full?.notes || "A reviewer wants something changed.";
  if (id === "refused") return full?.notes || "A reviewer turned this down.";
  if (!full) return source;
  if (full.metadata.action === "flag") return "Flagged. " + (full.metadata.evidence || source);
  if (full.metadata.action === "confirm") return `Recorded the same as addr, ${formatReading(item.source)}.`;
  return `${formatReading(item.source, full.metadata.value)} recorded. ${source}`;
}

export default function Today({ checks, error, reader, projects, live, retry, openProject }: {
  checks?: FieldCheck[]; error?: string; reader: Reader; projects: Project[]; live: boolean;
  retry: () => void; openProject: (id: string) => void;
}) {
  const [full, setFull] = useState<Record<string, FieldCheck>>({});
  const [all, setAll] = useState<Partial<Record<TodayGroup["id"], boolean>>>({});
  const [drafts] = useState(() => listDrafts(""));
  const { groups, needs, dueNow } = useMemo(() => today(checks ?? [], reader), [checks, reader]);
  const lately = (checks ?? []).slice(0, 6);
  const people = reader.role === "owner" ? handedOut(checks ?? []) : [];
  const wanted = groups.flatMap(group => group.items.slice(0, all[group.id] ? 40 : SHOWN)).map(item => item.id).join(" ");
  useEffect(() => {
    // The list leaves out what was recorded. Read it for the checks on screen, and keep the page usable when a read fails.
    let current = true;
    for (const id of wanted.split(" ").filter(Boolean)) {
      if (full[id]) continue;
      api.item(id).then(({ item }) => {
        if (current && item.adapter === factAdapter && item.projectId === factProject) setFull(seen => ({ ...seen, [id]: item as FieldCheck }));
      }, () => {});
    }
    return () => { current = false; };
    // `full` only grows from these reads, so it must not restart them.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted]);

  const title = !checks ? error ? "Today isn’t available" : "Opening today…" :
    needs ? `${needs} ${needs === 1 ? "reading needs" : "readings need"} you` : reader.role === "viewer" ? "You’re reading along" : "No reading needs you";
  return <main className="fa-page"><header className="fa-head"><div><h1>{title}</h1>
    <p>{!!needs && (dueNow ? `${dueNow} ${dueNow === 1 ? "is" : "are"} due now. ` : "None is due yet. ")}{STANDING[reader.role ?? "own"]}</p></div>
    {reader.role !== "viewer" && live && <a className="fa-button" href={recordQuery()}>Find an address</a>}</header>
    {error && <div className="fa-note" role="alert"><p>{error}</p><button type="button" className="fa-button" onClick={retry}><RotateCw size={15} />Try again</button></div>}
    <div className="fa-two"><div>
      {groups.map(({ id, items }) => { const { title, act, Icon } = GROUPS[id]; const rows = items.slice(0, all[id] ? 40 : SHOWN);
        return <section key={id} className="fa-group" data-group={id}><h2><Icon size={17} aria-hidden="true" />{title}<span>{items.length}</span></h2>
          <ul>{rows.map(item => { const label = dueLabel(item), seen = full[item.id];
            const doubt = id === "decide" && seen && latestAgentReviews(seen).some(review => currentAgentReview(review, seen) && ["rejected", "needs_adjustment"].includes(review.decision));
            return <li key={item.id}><a href={checkHref(item)}><span><b>{item.source.label}, {place(item)}</b><small>{told(id, item, seen)}</small>
              {doubt && <small className="fa-doubt"><TriangleAlert size={14} aria-hidden="true" />An assistant’s second look disagrees</small>}</span>
              <em data-now={/today|late/.test(label) || undefined}>{label}</em><strong>{act}<ChevronRight size={16} aria-hidden="true" /></strong></a></li>; })}</ul>
          {items.length > rows.length && (all[id] ? <a className="fa-more" href={recordQuery()}>See the rest in Readings</a> :
            <button type="button" className="fa-more" onClick={() => setAll({ ...all, [id]: true })}>Show {Math.min(40, items.length) - rows.length} more</button>)}
        </section>; })}
      {!!checks && !groups.length && <section className="fa-group"><h2>Nothing is waiting on you</h2>
        <p>{checks.length ? "Every saved check has been decided, or belongs to someone else." : live ? "No checks are saved yet. Find an address to record the first one." : "No checks are saved yet. Open a property record in Readings to record the first one."}</p></section>}
      {!!drafts.length && <section className="fa-group"><h2><PencilLine size={17} aria-hidden="true" />Not finished on this device<span>{drafts.length}</span></h2>
        <ul>{drafts.slice(0, SHOWN).map(({ item, savedAt }) => { const fact = item.adapter === factAdapter;
          return <li key={item.id}><a href={fact ? recordQuery(String(item.source.uuid), String(item.source.key)) + "&item=" + encodeURIComponent(item.id) : "?" + new URLSearchParams({ project: item.projectId, item: item.id })}>
            <span><b>{item.title}</b><small>Only in this browser, from {new Date(savedAt).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}.</small></span>
            <em /><strong>Carry on<ChevronRight size={16} aria-hidden="true" /></strong></a></li>; })}</ul></section>}
      {reader.role === "viewer" && <section className="fa-group"><h2><Lock size={17} aria-hidden="true" />To record or decide something</h2>
        <p>An owner has to change your role. Nothing you press here changes a check.</p></section>}
    </div><aside>
      {live && <StandingBrief />}
      {!!lately.length && <section><h2>Changed lately</h2><ol className="fa-log">{lately.map(item => <li key={item.id}>
        <a href={checkHref(item)}><b>{item.source.label}</b>, {place(item)}<small>{statusLabel(item.status, item.tags)}{tagValue(item, "owner") && ", " + tagValue(item, "owner")}</small></a>
        {item.updatedAt && <time dateTime={item.updatedAt}>{new Date(item.updatedAt).toLocaleDateString("en-AU", { day: "numeric", month: "short" })}</time>}</li>)}</ol></section>}
      {!!people.length && <section><h2>Who has what</h2><ul className="fa-bars">{people.slice(0, 8).map(({ name, count }) => <li key={name}><span>{name}</span>
        <i style={{ width: `${Math.max(4, count / people[0].count * 100)}%` }} aria-hidden="true" /><b>{count}</b></li>)}</ul><p>Open checks, by the name they were handed to.</p></section>}
      {!!projects.length && <section><h2>Photo projects</h2><ul className="fa-links">{projects.slice(0, 5).map(project => <li key={project.id}>
        <button type="button" onClick={() => openProject(project.id)}><Images size={16} aria-hidden="true" /><span>{project.name}</span><ChevronRight size={16} aria-hidden="true" /></button></li>)}</ul></section>}
    </aside></div>
  </main>;
}
