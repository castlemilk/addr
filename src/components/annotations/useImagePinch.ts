import { useRef, type PointerEvent } from "react";
import type { Position } from "../../lib/annotations/model";
import { keepVisible, zoomAt, type ViewBox } from "../../lib/annotations/viewport";

type Touch = PointerEvent<SVGSVGElement>;
type Pinch = { centre: Position; anchor: Position; distance: number; view: ViewBox; scale: number };

function measure([a,b]: Position[]) {
  const centre: Position = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  return { centre, distance: Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])) };
}

/** Observe touches before an individual handle consumes them. A second contact
 * turns the whole gesture into navigation, even if it started as an insertion. */
export function useImagePinch(enabled: boolean, view: ViewBox, bounds: ViewBox, scale: number,
  setView: (next: ViewBox) => void, cancelPointer: () => void) {
  const contacts = useRef(new Map<number, Position>());
  const pinch = useRef<Pinch | null>(null);

  function start(event: Touch) {
    if (!enabled || event.pointerType !== "touch") return;
    if (event.isPrimary) {
      contacts.current.clear();
      pinch.current = null;
    }
    contacts.current.set(event.pointerId, [event.clientX, event.clientY]);
    event.currentTarget.setPointerCapture(event.pointerId);
    if (contacts.current.size < 2) return;
    event.stopPropagation();
    cancelPointer();
    if (contacts.current.size !== 2) return;
    const matrix = event.currentTarget.getScreenCTM();
    if (!matrix) return;
    const { centre, distance } = measure([...contacts.current.values()]);
    const anchor = new DOMPoint(...centre).matrixTransform(matrix.inverse());
    pinch.current = { centre, distance, view, scale, anchor: [anchor.x, anchor.y] };
  }

  function move(event: Touch) {
    if (!contacts.current.has(event.pointerId)) return;
    contacts.current.set(event.pointerId, [event.clientX, event.clientY]);
    const initial = pinch.current;
    if (!initial) return;
    event.stopPropagation();
    if (!enabled || contacts.current.size !== 2) return;
    const { centre, distance } = measure([...contacts.current.values()]);
    const next = zoomAt(initial.view, initial.distance / distance, bounds, initial.anchor);
    const units = initial.scale * next.width / initial.view.width;
    setView(keepVisible({
      ...next,
      x: next.x - (centre[0] - initial.centre[0]) * units,
      y: next.y - (centre[1] - initial.centre[1]) * units,
    }, bounds));
  }

  function end(event: Touch) {
    if (!contacts.current.delete(event.pointerId) || !pinch.current) return;
    event.stopPropagation();
    if (!contacts.current.size) pinch.current = null;
  }

  return {
    onPointerDownCapture: start, onPointerMoveCapture: move,
    onPointerUpCapture: end, onPointerCancelCapture: end,
    onLostPointerCaptureCapture: (event: Touch) => { if (event.target === event.currentTarget) end(event); },
  };
}
