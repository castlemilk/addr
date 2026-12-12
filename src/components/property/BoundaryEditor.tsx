"use client";

import { useCallback, useEffect, useEffectEvent, useMemo, useReducer, useRef, useState } from "react";
import { Map as MapIcon, Plus, Redo2, Satellite, Trash2, Undo2 } from "lucide-react";
import { LngLatBounds, type Map as PropertyMap } from "maplibre-gl";
import { boundaryIssue, exportBoundary, readBoundary, replaceRing, type Boundary, type Point } from "@/lib/crm-boundary";
import { nearestHandle } from "@/lib/annotations/nearest-handle";

type Props = {
  map: PropertyMap;
  geojson: string;
  aerial: boolean;
  toggleAerial: () => void;
  onSave: (geometry: string) => Promise<void>;
  onCancel: () => void;
};
type Location = { part: number; ring: number };
type Draft = Location & { boundary: Boundary };
type Drag = { id: number; index: number; x: number; y: number };

export default function BoundaryEditor({ geojson, ...props }: Props) {
  const original = useMemo(() => readBoundary(geojson), [geojson]);
  if (!original) return <div className="map-edit-toolbar">
    <p role="alert">This boundary needs a complete 2D polygon. The original is unchanged.</p>
    <button onClick={props.onCancel}>Return to CRM</button>
  </div>;
  return <Editor original={original} {...props} />;
}

function Editor({ original, map, onSave, onCancel, aerial, toggleAerial }: Omit<Props, "geojson"> & { original: Boundary }) {
  const [draft, setDraft] = useState<Draft>({ boundary: original, part: 0, ring: 0 });
  const { boundary, part, ring } = draft;
  const [undo, setUndo] = useState<Draft[]>([]);
  const [redo, setRedo] = useState<Draft[]>([]);
  const [selected, select] = useState<number | null>(null);
  const [preview, setPreview] = useState<Point[] | null>(null);
  const drag = useRef<Drag | null>(null);
  const [discard, setDiscard] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [, redraw] = useReducer(n => n + 1, 0);
  const busy = useRef(false);
  const points = boundary.parts[part][ring];
  const changed = boundary !== original;
  const issue = useMemo(() => boundaryIssue(boundary), [boundary]);
  const locked = saving || discard;
  const rings = boundary.parts.flatMap((polygon, p) => polygon.map((_, r) => ({
    part: p, ring: r, label: (boundary.parts.length > 1 ? `Part ${p + 1} · ` : "") + (r === 0 ? "Outside" : `Gap ${r}`),
  })));

  useEffect(() => {
    const camera = { center: map.getCenter(), pitch: map.getPitch(), bearing: map.getBearing(), zoom: map.getZoom() };
    const { clientWidth: w, clientHeight: h } = map.getContainer();
    const bounds = new LngLatBounds();
    for (const part of original.parts) for (const path of part) for (const point of path) bounds.extend(point);
    const pad = Math.min(w * .12, h * .12, 100);
    map.on("move", redraw);
    map.on("resize", redraw);
    map.fitBounds(bounds, {
      pitch: 0, bearing: 0, maxZoom: 22, duration: 320,
      padding: { top: Math.min(h * .38, w < 560 ? 160 : 115), bottom: pad, left: pad, right: pad },
    });
    return () => {
      map.off("move", redraw);
      map.off("resize", redraw);
      if (map.getCanvas()?.isConnected) map.jumpTo(camera);
    };
  }, [map, original]);

  const stopDrag = useCallback(() => { drag.current = null; setPreview(null); }, []);
  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => {
      if (changed || drag.current) { event.preventDefault(); event.returnValue = ""; }
    };
    window.addEventListener("beforeunload", warn);
    window.addEventListener("blur", stopDrag);
    return () => {
      window.removeEventListener("beforeunload", warn);
      window.removeEventListener("blur", stopDrag);
    };
  }, [changed, stopDrag]);

  function commit(next: Point[], index: number | null) {
    if (locked || next.length < 3) return;
    setUndo(history => [...history.slice(-99), draft]);
    setRedo([]);
    setError("");
    setDraft({ part, ring, boundary: replaceRing(boundary, part, ring, next) });
    select(index);
  }
  function step(back: boolean) {
    const from = back ? undo : redo;
    if (!from.length || locked || drag.current) return;
    (back ? setUndo : setRedo)(from.slice(0, -1));
    (back ? setRedo : setUndo)(stack => [...stack, draft]);
    setDraft(from[from.length - 1]);
    select(null);
    setError("");
  }
  function remove(index: number) {
    if (points.length > 3) commit(points.filter((_, i) => i !== index), null);
  }
  function insert(index: number, fraction = .5) {
    const [x, y] = points[index], end = points[(index + 1) % points.length];
    const next = points.slice();
    next.splice(index + 1, 0, [x + (end[0] - x) * fraction, y + (end[1] - y) * fraction]);
    commit(next, index + 1);
  }
  function offsetPoint(index: number, dx: number, dy: number) {
    const next = points.slice();
    const { x, y } = map.project(points[index]);
    const { lng, lat } = map.unproject([x + dx, y + dy]);
    next[index] = [lng, lat];
    return next;
  }
  function movePointer(event: React.PointerEvent) {
    const start = drag.current;
    if (!start || start.id !== event.pointerId) return null;
    const dx = event.clientX - start.x, dy = event.clientY - start.y;
    return Math.hypot(dx, dy) > 2 ? offsetPoint(start.index, dx, dy) : null;
  }
  async function save() {
    if (busy.current || drag.current || !changed || issue || discard) return;
    busy.current = true;
    setSaving(true);
    setError("");
    try {
      await onSave(JSON.stringify(exportBoundary(boundary)));
    } catch {
      setSaving(false);
      setError("Save failed. Your draft is still here. Check the connection or access and retry.");
    } finally {
      busy.current = false;
    }
  }
  function cancel() {
    if (busy.current) return;
    if (drag.current) stopDrag();
    else if (changed) setDiscard(!discard);
    else onCancel();
  }

  const shortcut = useEffectEvent((event: KeyboardEvent) => {
    if (event.defaultPrevented || (event.target as HTMLElement)?.closest?.("input,textarea,select")) return;
    if (event.key === "Escape") cancel();
    else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") step(!event.shiftKey);
    else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") void save();
    else if (event.key === "Enter" && !(event.target as HTMLElement)?.closest?.("button,a")) void save();
    else return;
    event.preventDefault();
  });
  useEffect(() => {
    const listener = (event: KeyboardEvent) => shortcut(event);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  const projected = boundary.parts.map((polygon, p) => polygon.map((path, r) =>
    (p === part && r === ring && preview ? preview : path).map(v => map.project(v))));
  const active = projected[part][ring];
  return <>
    <div className="boundary-layer" data-aerial={aerial} role="group" aria-label="Boundary vertices" inert={locked}>
      <svg aria-hidden="true" width="100%" height="100%">
        {projected.map((polygon, p) => <path key={p} fillRule="evenodd" d={polygon.map(path =>
          "M" + path.map(({ x, y }) => `${x},${y}`).join(" ") + "Z").join(" ")} />)}
        {active.map(({ x, y }, i) => {
          const end = active[(i + 1) % active.length];
          return <line key={i} x1={x} y1={y} x2={end.x} y2={end.y} onClick={event => {
            const bounds = event.currentTarget.ownerSVGElement!.getBoundingClientRect();
            const dx = end.x - x, dy = end.y - y;
            const t = ((event.clientX - bounds.left - x) * dx + (event.clientY - bounds.top - y) * dy) / (dx * dx + dy * dy || 1);
            if (t > 0 && t < 1) insert(i, t);
          }} />;
        })}
      </svg>
      {active.map(({ x, y }, i) => <button key={i} data-crm-vertex={i} data-point-index={i} aria-label={`Boundary point ${i+1}`}
        aria-pressed={selected === i} style={{ left: x, top: y }} onFocus={() => select(i)}
        onPointerDown={event => {
          if (drag.current || !event.isPrimary || event.button !== 0) return;
          event.preventDefault();
          const { handle, index } = nearestHandle(event);
          event.currentTarget.setPointerCapture(event.pointerId);
          drag.current = { id: event.pointerId, index, x: event.clientX, y: event.clientY };
          handle.focus({ preventScroll: true });
          select(index);
        }}
        onPointerMove={event => { if (drag.current?.id === event.pointerId) setPreview(movePointer(event)); }}
        onPointerUp={event => {
          if (drag.current?.id !== event.pointerId) return;
          const { index } = drag.current;
          const next = movePointer(event);
          stopDrag();
          if (next) commit(next, index);
        }}
        onPointerCancel={stopDrag}
        onLostPointerCapture={stopDrag}
        onContextMenu={event => {
          event.preventDefault();
          if (!drag.current && event.button === 2 && (!("pointerType" in event.nativeEvent) || event.nativeEvent.pointerType !== "touch")) remove(nearestHandle(event).index);
        }}
        onKeyDown={event => {
          const deltas: Record<string, Point> = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
          const delta = deltas[event.key];
          if (delta) {
            const step = event.shiftKey ? 10 : 1;
            commit(offsetPoint(i, delta[0] * step, delta[1] * step), i);
          } else if (event.key === "Delete" || event.key === "Backspace") remove(i);
          else if (event.key === "Insert") insert(i);
          else return;
          event.preventDefault();
        }} />)}
    </div>
    <section className="map-edit-toolbar boundary-tools" aria-label="Editing boundary">
      {discard ? <>
        <p>Discard boundary changes?</p>
        <button onClick={() => setDiscard(false)}>Keep editing</button>
        <button onClick={onCancel}>Discard</button>
      </> : <>
        <div className="boundary-info">
          <strong>Editing boundary</strong>
          {rings.length > 1 && <select aria-label="Boundary ring" disabled={saving} value={rings.findIndex(i => i.part === part && i.ring === ring)}
            onChange={event => {
              const target = rings[Number(event.currentTarget.value)];
              setDraft({ boundary, part: target.part, ring: target.ring });
              select(null);
            }}>
            {rings.map(({ label }, i) => <option key={i} value={i}>{label}</option>)}
          </select>}
          <span>{points.length} vertices</span>
        </div>
        <button aria-pressed={aerial} aria-label="Aerial background" title={aerial ? "Show map" : "Show aerial"} onClick={toggleAerial}>
          {aerial ? <MapIcon size={16}/> : <Satellite size={16}/>}
        </button>
        <button disabled={saving || !undo.length} aria-label="Undo boundary edit" title="Undo" onClick={() => step(true)}><Undo2 size={16}/></button>
        <button disabled={saving || !redo.length} aria-label="Redo boundary edit" title="Redo" onClick={() => step(false)}><Redo2 size={16}/></button>
        <button disabled={saving || selected === null} aria-label="Add point after selection" title="Add point after selection" onClick={() => insert(selected!)}><Plus size={17}/></button>
        <button disabled={saving || selected === null || points.length <= 3} aria-label="Remove selected point" title="Remove selected point" onClick={() => remove(selected!)}><Trash2 size={15}/></button>
        <button disabled={saving} onClick={cancel}>Cancel</button>
        <button disabled={saving || !changed || !!issue} className="boundary-save" onClick={save}>{saving ? "Saving…" : "Save edit"}</button>
        {issue || error ? <p role="alert">{issue || error}</p> :
          <p>Drag a point or nudge with arrow keys. Select an edge to add a point.</p>}
      </>}
    </section>
  </>;
}
