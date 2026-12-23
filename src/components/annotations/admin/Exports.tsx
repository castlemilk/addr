"use client";

import { useState } from "react";
import { Download } from "lucide-react";
import { api, apiError, connectionSettings } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import type { Project } from "../../../lib/annotations/model";
import { factProject, suburbProject } from "../../../lib/records/types";
import type { Account } from "../Teams";

const FILES: Record<string, string> = { [factProject]: "fieldwork-private-checks.json" };
const ABOUT: Record<string, string> = {
  [factProject]: "Every reading checked against an address, with what was recorded and who decided.",
  [suburbProject]: "Suburb figures checked against the release they came from.",
};

/** Every project this workspace can read, and where the workspace itself is saved. */
export default function Exports({ projects, account, live, connect }: { projects: Project[]; account?: Account; live: boolean; connect: () => void }) {
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [done, setDone] = useState("");
  const [url] = useState(() => connectionSettings().url);
  const team = account?.workspace.role;
  async function download(project: Project) {
    setBusy(project.id); setError(""); setDone("");
    try {
      downloadJson(await api.exportProject(project.id), FILES[project.id] ?? `${project.name.replace(/[^a-z0-9]/gi, "-")}.json`);
      setDone(`${project.name} downloaded.`);
    } catch (failure) { setError(apiError(failure, "read")); }
    finally { setBusy(""); }
  }
  return <main className="fa-page"><header className="fa-head"><div><h1>Exports and connections</h1>
    <p>What leaves this {team ? "team" : "space"}, and where it’s saved.</p></div></header>
    {error && <div className="fa-note" role="alert"><p>{error}</p></div>}
    <div className="fa-two"><section className="fa-group"><h2>Download a project</h2>
      {projects.length ? <ul>{projects.map(project => <li key={project.id} className="fa-row"><span><b>{project.name}</b><small>{ABOUT[project.id] ?? project.description}</small></span>
        <button type="button" className="fa-button" disabled={!!busy} aria-label={"Download " + project.name} onClick={() => void download(project)}><Download size={15} aria-hidden="true" />{busy === project.id ? "Preparing…" : "Download"}</button></li>)}</ul>
        : <p>There’s nothing to download yet. A project appears here once it’s saved.</p>}
      <p role="status">{done}</p>
      <p>{team ? "Everyone in the team can download, viewers included. " : ""}A file holds private notes and evidence, and one you’ve sent on can’t be called back.</p>
    </section><aside>
      <section><h2>Where this saves</h2><dl className="fa-facts"><div><dt>Fieldwork service</dt><dd>{url ? new URL(url, window.location.origin).host : "This site"}</dd></div>
        <div><dt>Workspace</dt><dd>{team ? account?.workspace.name : "My own space"}</dd></div>
        <div><dt>addr’s own data</dt><dd>{live ? "Available here" : "Only in addr"}</dd></div></dl>
        <button type="button" className="fa-button" onClick={connect}>Change the connection</button></section>
      <section><h2>Assistants that read this</h2><p>An assistant can be allowed to read your own space, from its side. It can’t edit or approve. Fieldwork can’t list them yet.</p></section>
    </aside></div>
  </main>;
}
