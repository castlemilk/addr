import { createHash } from "node:crypto";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { Frontage } from "./street";

/** An index for a previous parcel, even one with the same title, cannot supply a strip. */
export function streetForGeometry(geometry: string, register: string): Frontage[] | undefined {
  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(path.join(path.dirname(register), "street-frontages.sqlite"), { readOnly: true });
    if (db.prepare("PRAGMA user_version").get()?.user_version !== 1) return;
    const key = createHash("sha256").update(geometry).digest("hex");
    const row = db.prepare("SELECT details FROM street WHERE key=?").get(key);
    if (!row) return;
    const result = JSON.parse(String(row.details)) as Frontage[];
    if (Array.isArray(result) && result.length && result.every(s => s.length > 0 && s.front?.length === 2 &&
      (!s.strip || (s.strip.width > 0 && s.strip.outline.length >= 4 && Array.isArray(s.strip.crossingOutlines))))) return result;
  } catch {
    // Optional local index. A failed read never removes independent property data.
  } finally {
    db?.close();
  }
}
