import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

export function updatesFile() {
  const directory=resolve(/*turbopackIgnore: true*/ process.env.ADDR_UPDATES_DIR || "data/updates");
  return resolve(directory,"updates.sqlite");
}

// A reader never creates a database or fetches a publisher. Pin a single WAL
// snapshot for the count, source health and page, even during a refresh.
export function withReader<T>(read:(db:DatabaseSync|null)=>T) {
  const file=updatesFile();
  if (!existsSync(file)) return read(null);
  const db=new DatabaseSync(file,{readOnly:true});
  try {
    db.exec("PRAGMA busy_timeout=1500; BEGIN");
    if (db.prepare("PRAGMA user_version").get()?.user_version!==1) throw new Error("Unsupported updates database");
    return read(db);
  } finally {
    db.close();
  }
}
