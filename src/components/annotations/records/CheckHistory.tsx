"use client";

import { useState } from "react";
import { Download, History } from "lucide-react";
import { api, apiError } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import { statusLabel, tagValue } from "../../../lib/records/checks";
import { formatReading, methods, type FieldCheck } from "../../../lib/records/types";

export default function CheckHistory({item,restore}:{item:FieldCheck;restore?:(prior:FieldCheck)=>void}) {
  const [rows,setRows] = useState<Awaited<ReturnType<typeof api.history>>["changes"]>([]);
  const [cursor,setCursor] = useState("0");
  const [error,setError] = useState("");
  const [busy,setBusy] = useState(false);
  async function load() {
    if (busy || !cursor) return;
    setBusy(true);setError("");
    try {
      const result = await api.history(item.projectId,item.id,cursor);
      if (result.hasMore && (!result.nextCursor || result.nextCursor === cursor)) throw new Error("Incomplete history.");
      setRows(before => [...result.changes.filter(c => c.kind === "item" && c.id === item.id && c.document).reverse(),...before]);
      setCursor(result.hasMore ? result.nextCursor : "");
    } catch (err) {setError(apiError(err,"read"));} finally {setBusy(false);}
  }
  return <details className="pr-history" onToggle={e => {if (e.currentTarget.open && cursor === "0") void load();}}>
    <summary><History size={14}/>Revision history ({item.revision})</summary>
    {error && <p role="alert" className="pr-error">{error}</p>}
    {cursor && <button className="fw-button" disabled={busy} onClick={load}>{busy ? "Loading…" : "Load revisions"}</button>}
    {rows.map((c,index) => {
      const doc = c.document as FieldCheck;
      const m = doc.metadata;
      const before=(rows[index+1]?.document as FieldCheck|undefined)?.metadata?.application;
      return <article key={c.revision}>
        <button type="button" className="fw-icon-button" aria-label={"Download revision "+c.revision}
          onClick={()=>downloadJson(doc,doc.id+"-r"+c.revision+".json")}><Download size={14}/></button>
        <strong>r{c.revision} · {statusLabel(doc.status,doc.tags)} · {m.action === "plan" ? "Assignment" : m.action === "flag" ? "Flagged" : formatReading(doc.source,m.value)}</strong>
        {m.application && <p>{before ? "Active" : "Applied"} · {m.application.peerUuid ? "both registers" : "one source"} · approval r{m.application.approvedRevision}</p>}
        {before && !m.application && <p>Rolled back · approval r{before.approvedRevision}</p>}
        {restore && c.revision!==item.revision && <button type="button" className="fw-text-button" onClick={()=>restore(doc)}>Restore r{c.revision} as draft</button>}
        <small>{new Date(c.timestamp).toLocaleString("en-AU")} · {c.actorName && c.actorName!==c.actor ? `${c.actorName} (${c.actor})` : c.actor}</small>
        {m.action === "plan" ? <p>{m.brief}</p> : <>
          <p>{m.method && methods[m.method]} on {m.observedOn} · {m.share ? "Sharing selected" : "Private"}</p>
          <p>{m.evidence}</p>
        </>}
        {(tagValue(doc,"owner") || tagValue(doc,"due")) && <p>{tagValue(doc,"owner") || "Unassigned"} · {tagValue(doc,"due") || "No date"}</p>}
        {doc.notes && <p>Review · {doc.notes}</p>}
      </article>;
    })}
  </details>;
}
