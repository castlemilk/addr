"use client";

import { useEffect, useState } from "react";
import { EyeOff, Flag, Laptop, RotateCw, Undo2 } from "lucide-react";
import { reports, ReportsError, type HiddenPost, type ReportAction, type Reported, type Reports as Queue } from "../../../lib/annotations/reports";

const DONE: Record<ReportAction, string> = { hide: "Hidden. You can put it back below.", restore: "Back where it was.", dismiss: "Left up. Its reports are marked as looked at." };
/** "Spam, Spam, Harassment" as one line, most given first. */
function given(reasons: string) {
  const counts = new Map<string, number>();
  for (const reason of reasons.split(", ")) counts.set(reason, (counts.get(reason) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1]).map(([reason, count]) => count > 1 ? `${reason} (${count})` : reason).join(", ");
}
const Words = ({ post }: { post: Reported | HiddenPost }) => <>{post.title && <b>{post.title}</b>}<p>{post.body}</p></>;

/** Reports from the neighbourhood pages, for whoever runs addr on this computer. Hiding is the strongest thing here, and it can be undone. */
export default function Reports() {
  const [queue, setQueue] = useState<Queue>();
  const [problem, setProblem] = useState<{ text: string; off: boolean }>();
  const [busy, setBusy] = useState<number>();
  const [said, setSaid] = useState("");
  const [reads, setReads] = useState(0);
  const failed = (error: unknown) => setProblem({ text: error instanceof Error ? error.message : "The reports couldn’t be read.", off: error instanceof ReportsError && error.off });
  useEffect(() => {
    const control = new AbortController();
    reports(control.signal).then(value => { if (!control.signal.aborted) { setQueue(value); setProblem(undefined); } }, error => { if (!control.signal.aborted) failed(error); });
    return () => control.abort();
  }, [reads]);
  async function change(action: ReportAction, id: number) {
    setBusy(id); setSaid("");
    try { setQueue(await reports(undefined, { action, id })); setProblem(undefined); setSaid(DONE[action]); }
    catch (error) { failed(error); }
    finally { setBusy(undefined); }
  }
  if (problem?.off) return <main className="fa-page"><header className="fa-head"><div><h1>Reported posts are off</h1><p>{problem.text}</p></div></header>
    <section className="fa-group"><h2><Laptop size={17} aria-hidden="true" />To turn them on</h2>
      <p>On the computer that runs addr, run this in addr’s folder and open the link it prints. Nobody can reach the page from anywhere else, and it goes off when you stop the command or leave it for an hour.</p>
      <pre className="fa-code"><code>task community:reports</code></pre></section></main>;
  return <main className="fa-page"><header className="fa-head"><div><h1>{!queue ? problem ? "Reports aren’t available" : "Opening reports…" :
    queue.pending.length ? `${queue.pending.length} reported ${queue.pending.length === 1 ? "post" : "posts"} to look at` : "No reports to look at"}</h1>
    <p>Only on this computer, and only while the command is running. Reporters’ names aren’t shown here.</p></div>
    <button type="button" className="fa-button" onClick={() => setReads(value => value + 1)}><RotateCw size={15} aria-hidden="true" />Look again</button></header>
    {problem && <div className="fa-note" role="alert"><p>{problem.text}</p></div>}
    <p className="fa-said" role="status">{said}</p>
    {queue && <><section className="fa-group"><h2><Flag size={17} aria-hidden="true" />Reported<span>{queue.pending.length}</span></h2>
      {queue.pending.length ? <ul className="fa-posts">{queue.pending.map(post => <li key={post.id}><div><Words post={post} />
        <small>{post.id === post.thread ? "A thread" : "A reply"}, reported {post.reports === 1 ? "once" : `${post.reports} times`}: {given(post.reasons)}</small></div>
        <div><button type="button" className="fa-button fa-primary" disabled={busy !== undefined} onClick={() => void change("hide", post.id)}><EyeOff size={15} aria-hidden="true" />{post.id === post.thread ? "Hide the thread" : "Hide the reply"}</button>
          <button type="button" className="fa-button" disabled={busy !== undefined} onClick={() => void change("dismiss", post.id)}>Leave it up</button></div></li>)}</ul>
        : <p>When a neighbour reports something, it shows here.</p>}</section>
      {!!queue.hidden.length && <section className="fa-group"><h2><EyeOff size={17} aria-hidden="true" />Hidden<span>{queue.hidden.length}</span></h2>
        <ul className="fa-posts">{queue.hidden.map(post => <li key={post.id}><div><Words post={post} />
          <small>Hidden {new Date(post.hidden).toLocaleDateString("en-AU", { day: "numeric", month: "long", year: "numeric" })}</small></div>
          <div><button type="button" className="fa-button" disabled={busy !== undefined} onClick={() => void change("restore", post.id)}><Undo2 size={15} aria-hidden="true" />Put it back</button></div></li>)}</ul></section>}</>}
  </main>;
}
