import { overlapArea, planArea } from "../roof-surface";
import type { Footprint } from "./types";

/** A close centre is insufficient to match buildings on small lots, and a
 * large aggregate prediction can contain several smaller footprints. Index
 * by extent, then compare actual area, including both sets of courtyards. */
export function extent({ ring }: Footprint) {
  const x = ring.map(p => p[0]), y = ring.map(p => p[1]);
  const left = Math.min(...x), right = Math.max(...x), bottom = Math.min(...y), top = Math.max(...y);
  return { left, right, top, bottom, x: (left + right) / 2, y: (top + bottom) / 2 };
}
type Entry<T> = {
  shape: T;
  box: ReturnType<typeof extent>;
  area: number;
  overlap?: ReturnType<typeof overlapArea>;
};

export class Footprints<T extends Footprint> {
  private entries: Entry<T>[] = [];

  add(shape: T) {
    this.entries.push({ shape, box: extent(shape), area: planArea(shape.ring, shape.holes) });
  }

  match(other: Footprint, fraction = .5, eligible?: (shape: T) => boolean): T | undefined {
    const b = extent(other);
    const area = planArea(other.ring, other.holes);
    for (const entry of this.entries) {
      const a = entry.box;
      const width = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      if (width <= 0) continue;
      const height = Math.min(a.top, b.top) - Math.max(a.bottom, b.bottom);
      const threshold = Math.min(entry.area, area) * fraction;
      if (threshold <= 0 || width * height < threshold || (eligible && !eligible(entry.shape))) continue;
      entry.overlap ??= overlapArea(entry.shape.ring, entry.shape.holes);
      if (entry.overlap(other.ring, other.holes, threshold) >= threshold) return entry.shape;
    }
  }
}
