"use client";

import { useEffect, useState } from "react";
import { ArrowRight, ChevronRight, Lock, RotateCw } from "lucide-react";
import { apiError } from "../../../lib/annotations/api";
import { applicationEffect, effects as changes } from "../../../lib/records/application";
import { correctionGroups, effectIn, type Effect } from "../../../lib/annotations/admin";
import { loadApproved, tagValue } from "../../../lib/records/checks";
import { loadRecord } from "../../../lib/records/client";
import { formatReading, type FieldCheck } from "../../../lib/records/types";

const place = (item: FieldCheck) => item.source.address.split(",")[0];
const TITLES = { ready: "Approved, not used yet", used: "In use", changed: "Not in use, addr’s reading has changed", held: "Approved, and kept private" };

/** Asks addr's own record about each shared reading, one address at a time. The approval alone can't say whether it's still in use. */
function useEffects(items: FieldCheck[] | undefined, live: boolean) {
  const [effects, setEffects] = useState<Record<string, Effect | undefined>>();
  useEffect(() => {
    if (!live || !items) return;
    const controller = new AbortController(), { signal } = controller;
    const asked = items.filter(item => item.metadata.application || (item.metadata.share && item.metadata.action === "correct"));
    const homes = [...new Set(asked.map(item => item.source.uuid))], found: Record<string, Effect | undefined> = {};
    const read = async () => {
      for (let uuid; (uuid = homes.shift()) && !signal.aborted;) {
        const record = await loadRecord(uuid, signal, false, false).catch(() => undefined);
        for (const item of asked) if (item.source.uuid === uuid) found[item.id] = record && effectIn(record, item);
      }
    };
    void Promise.all([read(), read(), read()]).then(() => { if (!signal.aborted) setEffects(found); });
    return () => controller.abort();
  }, [items, live]);
  return effects;
}

/** Approved readings that can replace addr's own, and the ones that already do. Applying and rolling back stay in the check. */
export default function Corrections({ enabled, review, team, live }: { enabled: boolean; review: boolean; team: boolean; live: boolean }) {
  const [items, setItems] = useState<FieldCheck[] | undefined>(enabled ? undefined : []);
  const [error, setError] = useState("");
  const [round, setRound] = useState(0);
  const [picked, setPicked] = useState("");
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    loadApproved(controller.signal).then(list => { if (!controller.signal.aborted) { setItems(list); setError(""); } },
      failure => { if (!controller.signal.aborted) setError(apiError(failure, "read")); });
    return () => controller.abort();
  }, [enabled, round]);
  const effects = useEffects(items, live);
  const groups = correctionGroups(items ?? [], effects);
  const item = items?.find(entry => entry.id === picked) ?? groups[0]?.items[0];
  const changed = groups.some(group => group.id === "changed" && group.items.includes(item!));
  const used = !!item?.metadata.application && !changed;
  // Until addr answers, nothing here says a reading is in use.
  const asking = live && !effects;
  const unsure = groups.find(group => group.id === "used")?.items.filter(entry => effects && effects[entry.id] !== "used").length ?? 0;
  const act = !live || changed ? "See the check" : !review ? "See the check" : used ? "Review and roll back" : item?.metadata.share ? "Preview and apply" : "Open the check";
  return <main className="fa-page"><header className="fa-head"><div><h1>Corrections</h1>
    <p>An approved reading can replace addr’s own number. It can be rolled back at any time, and it stops by itself if addr’s reading changes.</p></div></header>
    {error && <div className="fa-note" role="alert"><p>{error}</p><button type="button" className="fa-button" onClick={() => { setError(""); setRound(round + 1); }}><RotateCw size={15} />Try again</button></div>}
    {asking && !!groups.length && <p role="status">Checking these against addr…</p>}
    {!!unsure && <p role="status">addr couldn’t confirm {unsure === 1 ? "one" : unsure} of the readings under “In use”. Open {unsure === 1 ? "it" : "them"} to see what addr shows now.</p>}
    {!items ? !error && <p role="status">Reading the approved checks…</p> : !groups.length ? <section className="fa-group"><h2>No corrections yet</h2>
      <p>When a reviewer approves a reading that differs from addr’s, it appears here.</p></section> :
      <div className="fa-two"><div>{groups.map(group => <section key={group.id} className="fa-group"><h2>{asking && group.id === "used" ? "Applied, being checked" : TITLES[group.id]}<span>{group.items.length}</span></h2>
        <ul>{group.items.map(entry => <li key={entry.id}><button type="button" aria-current={entry.id === item?.id || undefined} onClick={() => {
            setPicked(entry.id);
            // On a narrow screen the details sit under the list.
            requestAnimationFrame(() => document.getElementById("fa-picked")?.scrollIntoView({ block: "nearest" }));
          }}>
          <span><b>{entry.source.label}, {place(entry)}</b><small>{formatReading(entry.source)} to {formatReading(entry.source, entry.metadata.value)}</small></span>
          <em>{entry.updatedAt && new Date(entry.updatedAt).toLocaleDateString("en-AU", { day: "numeric", month: "short" })}</em><ChevronRight size={16} aria-hidden="true" /></button></li>)}</ul></section>)}</div>
        {item && <aside id="fa-picked" aria-label="What it changes"><section><h2>{item.source.label}, {place(item)}</h2>
          <div className="fa-change"><div><small>addr</small><b>{formatReading(item.source)}</b></div><ArrowRight size={20} aria-hidden="true" />
            <div><small>{used && !asking ? "In use" : "Approved"}</small><b>{formatReading(item.source, item.metadata.value)}</b></div></div>
          <h3>What it changes</h3><p>{changed ? "Nothing now. addr’s reading has changed since this was approved, so addr shows its own number. The figure above is the one this was checked against." : changes[applicationEffect(item.source, item.metadata.value)]}</p>
          {used && !asking && item.metadata.application?.peerUuid && <p>It’s in use on both address registers, and rolls back on both.</p>}
          <h3>Why</h3><p>{item.metadata.evidence}{tagValue(item, "owner") && ` (${tagValue(item, "owner")})`}</p>
          {!item.metadata.share && <p>It isn’t set to be shared with addr, so it can’t be used there yet.</p>}
          {!live && <p>Corrections are used and rolled back from Fieldwork inside addr.</p>}
          {live && !review && !changed && <p className="fa-lock"><Lock size={15} aria-hidden="true" />A reviewer or an owner can {used ? "roll this back" : "use this"}.</p>}
          {team && live && <p>addr reads corrections from the Fieldwork service on its own computer. A team on another service keeps its corrections to itself.</p>}
          <a className="fa-button" href={"?" + new URLSearchParams({ properties: "1", check: item.id })}>{act}</a></section></aside>}
      </div>}
  </main>;
}
