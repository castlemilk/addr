import type { Position } from "./model";

export type ViewBox = { x: number; y: number; width: number; height: number };

/** Keep at least a strip of the source reachable after a pan, including on a cropped image. */
export function keepVisible(view: ViewBox, bounds: ViewBox): ViewBox {
  function clamp(start: number, size: number, min: number, extent: number) {
    const margin = Math.min(size, extent) * .12;
    return Math.max(min - size + margin, Math.min(start, min + extent - margin));
  }
  return { ...view, x: clamp(view.x, view.width, bounds.x, bounds.width), y: clamp(view.y, view.height, bounds.y, bounds.height) };
}

/** Zoom about an image pixel, with no change to the item's normalised coordinates. */
export function zoomAt(view: ViewBox, factor: number, bounds: ViewBox, anchor?: Position): ViewBox {
  const [x, y] = anchor ?? [view.x + view.width / 2, view.y + view.height / 2];
  const width = Math.min(bounds.width * 3, Math.max(bounds.width / 64, view.width * factor));
  const ratio = width / view.width;
  return keepVisible({
    x: x + (view.x - x) * ratio, y: y + (view.y - y) * ratio,
    width, height: view.height * ratio,
  }, bounds);
}

/** Fit all outer vertices with room for their handles. The input points are in original pixels. */
export function focusView(pixels: Position[], bounds: ViewBox): ViewBox {
  if (!pixels.length) return bounds;
  const xs = pixels.map(([x]) => x), ys = pixels.map(([, y]) => y);
  const left = Math.min(...xs), top = Math.min(...ys);
  const right = Math.max(...xs), bottom = Math.max(...ys);
  const ratio = Math.max(.08, (right - left) / bounds.width * 1.5, (bottom - top) / bounds.height * 1.5);
  const width = bounds.width * ratio, height = bounds.height * ratio;
  return keepVisible({ x: (left + right - width) / 2, y: (top + bottom - height) / 2, width, height }, bounds);
}
