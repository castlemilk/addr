import { ArrowUpRight, CornerRightUp, Move, RotateCcw } from "lucide-react";
import Image from "next/image";
import { useRef, useState } from "react";
import { FIELDWORK_URL } from "@/lib/fieldwork-url";
import styles from "./showcase.module.css";

type Point = [number, number];
const initial: Point = [1028, 396];
const target: Point = [1131, 325];
const box = { x: 387, y: 218, width: 844, height: 511 };
function outline(corner: Point): Point[] {
  return [[478,329], corner, [1144,540], [961,542], [964,595], [832,596], [832,625], [661,625], [661,596], [478,597]];
}
function area(corner: Point) {
  const ring = outline(corner);
  return Math.abs(ring.reduce((sum, [x,y], i) => {
    const [u,v] = ring[(i + 1) % ring.length];
    return sum + x*v - y*u;
  }, 0)) / 2;
}
const arrows: Record<string, Point> = { ArrowUp:[0,-1], ArrowDown:[0,1], ArrowLeft:[-1,0], ArrowRight:[1,0] };

export function FieldworkPreview() {
  return <svg viewBox="0 0 1536 1024" aria-hidden preserveAspectRatio="xMidYMid slice">
    <polygon points={outline(initial).join(" ")} fill="#ffd21f44" stroke="#ffd21f" strokeWidth="9"/>
    {outline(initial).map(([x,y],i) => <circle key={i} cx={x} cy={y} r={i===1 ? 28 : 12}
      fill={i===1 ? "#e2583a" : "#1c1a45"} stroke="#fff" strokeWidth="6"/>)}
  </svg>;
}

export default function FieldworkShowcase() {
  const [corner, setCorner] = useState(initial);
  const drag = useRef<{ pointer: number; start: Point; corner: Point; moved: boolean } | null>(null);
  const [x,y] = corner;
  const change = (area(corner)/area(initial)-1)*100;
  const changed = x !== initial[0] || y !== initial[1];
  const aligned = x === target[0] && y === target[1];

  function move(x: number, y: number) {
    setCorner([Math.round(Math.max(974, Math.min(1188, x))), Math.round(Math.max(269, Math.min(456, y)))]);
  }

  return <section className={styles.fieldwork} aria-labelledby="edit-heading" id="fieldwork">
    <div className={styles.layout}>
      <div className={styles.description}>
        <h2 id="edit-heading">Catch a missed corner</h2>
        <p>One corner cuts across the tiles. Drag the handle to the top right of the roof and watch the footprint change.</p>
        <p>In Fieldwork, you can trace missing structures, leave notes for a reviewer and revisit earlier versions.</p>
        <a className={styles.action} href={FIELDWORK_URL}>Open Fieldwork <ArrowUpRight size={18} aria-hidden/></a>
        <small>Try it on this illustration. Edits stay on this page.</small>
      </div>
      <figure className={styles.editor}>
        <div className={styles.editPhoto}>
          <Image src="/addr/aerial.webp" width={1536} height={1024} alt="Roof detail on the illustrated lot, with a solar array to the left of the adjustable corner"
            sizes="(max-width:860px) 94vw, 54vw"/>
          <svg viewBox={`${box.x} ${box.y} ${box.width} ${box.height}`} aria-hidden fill="none" strokeLinejoin="round">
            {changed && <polygon points={outline(initial).join(" ")} strokeDasharray="7 7" stroke="white" strokeWidth="2"/>}
            <polygon points={outline(corner).join(" ")} fill="#ffd21f33" stroke="#ffd21f" strokeWidth="4"/>
            {outline(corner).map(([u,v],i) => i !== 1 && <circle key={i} cx={u} cy={v} r="5" fill="#1c1a45" stroke="#ffffff" strokeWidth="2.5"/>)}
            {!aligned && <circle cx={target[0]} cy={target[1]} r="13" stroke="#fff" strokeWidth="3" strokeDasharray="5 4"/>}
          </svg>
          <button className={styles.corner} type="button" aria-label="Adjust the roof corner with the arrow keys or press Enter to fit it"
            style={{ left: (x - box.x) / box.width * 100 + "%", top: (y - box.y) / box.height * 100 + "%" }}
            onPointerDown={event => {
              if (!event.isPrimary || event.button !== 0) return;
              event.currentTarget.setPointerCapture(event.pointerId);
              drag.current = { pointer: event.pointerId, start: [event.clientX,event.clientY], corner, moved: false };
            }}
            onPointerMove={event => {
              const handle = drag.current;
              if (handle?.pointer !== event.pointerId || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
              const dx = event.clientX-handle.start[0], dy = event.clientY-handle.start[1];
              if (!handle.moved && Math.hypot(dx, dy) < 3) return;
              handle.moved = true;
              const rect = event.currentTarget.parentElement!.getBoundingClientRect();
              move(handle.corner[0] + dx/rect.width*box.width, handle.corner[1] + dy/rect.height*box.height);
            }}
            onPointerUp={event => {
              if (drag.current?.pointer !== event.pointerId) return;
              if (Math.hypot(x - target[0], y - target[1]) < 18) setCorner(target);
              if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
            }}
            onClick={event => { if (event.detail === 0 || !drag.current?.moved) setCorner(target); }}
            onKeyDown={event => {
              const vector = arrows[event.key];
              if (!vector) return;
              event.preventDefault();
              const step = event.shiftKey ? 1 : 8;
              move(x+vector[0]*step, y+vector[1]*step);
            }}><Move size={20} aria-hidden/></button>
        </div>
        <figcaption>
          <output aria-live="polite">Area change <strong>{change > 0 ? "+" : ""}{change.toFixed(1)}%</strong></output>
          <button disabled={aligned} onClick={() => setCorner(target)}><CornerRightUp size={16} aria-hidden/>Fit corner</button>
          <button disabled={!changed} onClick={() => setCorner(initial)}><RotateCcw size={16} aria-hidden/>Reset</button>
        </figcaption>
      </figure>
    </div>
  </section>;
}
