"use client";

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronRight, RotateCw } from "lucide-react";
import { adminHref } from "../../../lib/annotations/admin";
import { amount, missing, readStanding, scan, training, waiting, type Part } from "../../../lib/annotations/standing";
import { CLASS_NAMES, type SceneKind } from "../../../lib/scene-types";

type Loaded = { body?: unknown; error?: string; busy: boolean };
/** One read of the running addr. `wait` leaves a slow one until it is asked for. */
function useStanding(part: Part, wait = false): [Loaded, () => void] {
  const [state, setState] = useState<Loaded>({ busy: !wait });
  const job = useRef<AbortController | null>(null);
  const read = useCallback(() => {
    job.current?.abort();
    const control = new AbortController(); job.current = control;
    readStanding(part, control.signal).then(body => { if (!control.signal.aborted) setState({ body, busy: false }); },
      (failure: unknown) => { if (!control.signal.aborted) setState(old => ({ ...old, busy: false, error: failure instanceof Error ? failure.message : "This part of addr didn’t answer." })); });
  }, [part]);
  useEffect(() => { if (!wait) read(); return () => job.current?.abort(); }, [read, wait]);
  return [state, () => { setState(old => ({ body: old.body, busy: true })); read(); }];
}

function Part({ title, href, act, state, retry, reading, children }: { title: string; href: string; act: string; state: Loaded; retry: () => void; reading: string; children: ReactNode }) {
  return <section className="fa-part" aria-busy={state.busy}><h2>{title}</h2>
    {state.error && <div className="fa-note" role="alert"><p>{state.error}{!!state.body && " These are the last counts it gave."}</p>
      <button type="button" className="fa-button" onClick={retry}><RotateCw size={15} />Try again</button></div>}
    {state.busy && !state.body ? <p role="status">{reading}</p> : children}
    <a className="fa-more" href={href}>{act}</a></section>;
}
const when = (value?: string) => value && Number.isFinite(Date.parse(value)) ? new Date(value).toLocaleDateString("en-AU", { day: "numeric", month: "long", year: "numeric" }) : undefined;
const Rows = ({ rows }: { rows: ReturnType<typeof waiting>["rows"] }) => <ul className="fa-lines">{rows.map(({ id, label, left, of, href }) =>
  <li key={id}><a href={href}><span>{label}</span><b>{of === undefined ? amount(left) : `${amount(left)} of ${amount(of)} left`}</b><ChevronRight size={16} aria-hidden="true" /></a></li>)}</ul>;

/** The short version on Today: only what waits on a person, and nothing at all when addr can't say. */
export function StandingBrief() {
  const [state] = useStanding("waiting");
  const { rows } = waiting(state.body);
  if (!state.body) return null;
  return <section><h2>addr itself</h2>{rows.length ? <Rows rows={rows.slice(0, 3)} /> : <p>No roof queue is waiting on a person.</p>}
    <a className="fa-more" href={adminHref("addr")}>See where addr stands</a></section>;
}

export default function Standing() {
  const [people, readPeople] = useStanding("waiting"), [tiles, readTiles] = useStanding("scan"), [gaps, readGaps] = useStanding("missing"), [learn, readLearn] = useStanding("training", true);
  const queue = waiting(people.body), run = scan(tiles.body), holes = missing(gaps.body), lessons = training(learn.body);
  return <main className="fa-page"><header className="fa-head"><div><h1>Where addr stands</h1>
    <p>What’s been scanned, what waits on a person, and what addr still doesn’t know. These are addr’s own counts, read just now.</p></div></header>
    <div className="fa-parts">
      <Part title="Waiting on a person" href="/queues" act="Open the review queues" state={people} retry={readPeople} reading="Reading the review queues…">
        {!!people.body && (queue.rows.length ? <Rows rows={queue.rows} /> : <p>No roof queue is waiting on a person.</p>)}
        {queue.latest && <p>Latest checkpoint: <a href={queue.latest.href}>{queue.latest.title}</a>{when(queue.latest.at) && `, ${when(queue.latest.at)}`}.</p>}
      </Part>
      <Part title="The suburb scan" href="/scenes/processing" act="Open processing" state={tiles} retry={readTiles} reading="Reading the scan. This can take most of a minute…">
        {run ? <><p className="fa-big"><b>{amount(run.done)}</b> of {amount(run.total)} squares scanned</p>
          <div className="fa-meter" role="img" aria-label={`${Math.round(run.share)}% scanned`}><i style={{ width: `${run.share}%` }} /></div>
          <p>{[run.running ? `${amount(run.running)} running` : "", `${amount(run.queued)} still to do`, run.trouble ? `${amount(run.trouble)} need another try` : "none failed"].filter(Boolean).join(", ")}.
            {run.roofs !== undefined && ` ${amount(run.roofs)} roofs found so far${run.low !== undefined ? `, ${amount(run.low)} of them on thin evidence` : ""}.`}</p></>
          : !!tiles.body && <p>No suburb scan has been prepared yet. A prepared batch shows here once it starts.</p>}
      </Part>
      <Part title="What’s missing" href={adminHref("gaps")} act="Open data gaps" state={gaps} retry={readGaps} reading="Reading the suburb data…">
        {holes ? <><p>Suburbs without each reading, out of {amount(holes.of)}{when(holes.released) && `, in the release from ${when(holes.released)}`}.</p>
          {holes.failed && <p className="fa-doubt" role="alert">The last {holes.failed} failed, so this release is still the one in use.</p>}
          <ul className="fa-bars fa-wide">{holes.rows.map(({ id, label, missing: count, share }) => <li key={id}><span>{label}</span>
            <u aria-hidden="true"><i style={{ width: `${count ? Math.max(1, share) : 0}%` }} /></u><b>{amount(count)}</b></li>)}</ul></>
          : !!gaps.body && <p>No suburb release is installed on this computer.</p>}
      </Part>
      <Part title="What the model learns from" href="/scenes/training" act="Open training" state={learn} retry={readLearn} reading="Counting every saved outline. This can take most of a minute…">
        {lessons ? <><p>Photos checked right through, by what’s in them. The thinnest come first.</p>
          <ul className="fa-bars fa-wide">{lessons.rows.map(({ kind, images }) => <li key={kind}><span>{CLASS_NAMES[kind as SceneKind] ?? kind}</span>
            <u aria-hidden="true"><i style={{ width: `${images / Math.max(1, ...lessons.rows.map(row => row.images)) * 100}%` }} /></u><b>{amount(images)}</b></li>)}</ul>
          <p>{lessons.current ? "The last export matches these reviews." : "Reviews have changed since the last export."}</p></>
          : learn.body ? <p>addr gave no training counts.</p> : !learn.error && <><p>Counting reads every saved review, so it waits until you ask.</p>
            <button type="button" className="fa-button" onClick={readLearn}>Count them now</button></>}
      </Part>
    </div>
  </main>;
}
