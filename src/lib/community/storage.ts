import { closeSync, mkdirSync, openSync } from "node:fs";
import { resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

// The register is replaced during a refresh. Keep member writes off that
// connection and outside both the public evidence and private Fieldwork trees.
const schema = `
CREATE TABLE members(
  id INTEGER PRIMARY KEY,
  name TEXT COLLATE NOCASE NOT NULL UNIQUE,
  avatar TEXT NOT NULL,
  salt TEXT NOT NULL,
  digest TEXT NOT NULL,
  read_through INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE sessions(
  digest TEXT PRIMARY KEY,
  member INTEGER NOT NULL REFERENCES members,
  expires INTEGER NOT NULL
);
CREATE INDEX session_expiry ON sessions(expires);
CREATE TABLE limits(
  bucket TEXT PRIMARY KEY,
  hits INTEGER NOT NULL,
  expiry INTEGER NOT NULL
);
CREATE INDEX limit_expiry ON limits(expiry);
CREATE TABLE posts(
  id INTEGER PRIMARY KEY,
  member INTEGER NOT NULL REFERENCES members,
  nonce TEXT NOT NULL,
  thread INTEGER REFERENCES posts,
  parent INTEGER REFERENCES posts,
  place TEXT, trail TEXT, topic TEXT, title TEXT,
  body TEXT NOT NULL,
  created INTEGER NOT NULL,
  edited INTEGER,
  deleted INTEGER,
  hidden INTEGER,
  UNIQUE(member,nonce),
  CHECK ((thread IS NULL AND parent IS NULL AND place IS NOT NULL AND trail IS NOT NULL AND title IS NOT NULL AND topic IS NOT NULL)
    OR (thread IS NOT NULL AND parent IS NOT NULL AND place IS NULL AND trail IS NULL AND title IS NULL AND topic IS NULL))
);
CREATE INDEX thread_replies ON posts(thread,id);
CREATE INDEX child_replies ON posts(parent);
CREATE INDEX activity ON posts(member,id);
CREATE INDEX exact_place ON posts(place,id);
CREATE TABLE areas(
  place TEXT NOT NULL,
  thread INTEGER NOT NULL REFERENCES posts,
  PRIMARY KEY(place,thread)
) WITHOUT ROWID;
CREATE TABLE follows(
  member INTEGER NOT NULL REFERENCES members,
  place TEXT NOT NULL,
  label TEXT NOT NULL,
  level TEXT NOT NULL,
  PRIMARY KEY(member,place)
) WITHOUT ROWID;
CREATE TABLE votes(
  post INTEGER NOT NULL REFERENCES posts,
  member INTEGER NOT NULL REFERENCES members,
  value INTEGER NOT NULL CHECK(value IN (-1,1)),
  PRIMARY KEY(post,member)
) WITHOUT ROWID;
CREATE TABLE reports(
  post INTEGER NOT NULL REFERENCES posts,
  member INTEGER NOT NULL REFERENCES members,
  reason TEXT NOT NULL,
  created INTEGER NOT NULL,
  reviewed INTEGER,
  PRIMARY KEY(post,member)
) WITHOUT ROWID;
CREATE INDEX pending_reports ON reports(reviewed,post);
PRAGMA user_version=1;`;

const citations=`
CREATE TABLE citations(
  thread INTEGER NOT NULL REFERENCES posts,
  position INTEGER NOT NULL,
  item TEXT NOT NULL,
  url TEXT NOT NULL,
  revision INTEGER NOT NULL,
  document TEXT NOT NULL,
  PRIMARY KEY(thread,position)
) WITHOUT ROWID;
CREATE INDEX cited_item ON citations(item,thread);
CREATE INDEX cited_link ON citations(url,thread);
PRAGMA user_version=2;`;

const personas=`
ALTER TABLE posts ADD COLUMN persona TEXT;
PRAGMA user_version=3;`;

// Which hour of the day a thread is about. An addition beside the numbered schema, so an earlier
// copy of the app can still open this database.
const hours=`CREATE TABLE IF NOT EXISTS hours(
  thread INTEGER PRIMARY KEY REFERENCES posts,
  hour INTEGER NOT NULL CHECK(hour BETWEEN 0 AND 23)
);`;

// All callbacks here are synchronous. No authentication work or network
// requests should hold the SQLite writer lock.
export function transaction<T>(db:DatabaseSync, run:()=>T):T {
  db.exec("BEGIN IMMEDIATE");
  try {
    const result=run();
    db.exec("COMMIT");
    return result;
  } catch (error) {
    db.exec("ROLLBACK");
    throw error;
  }
}

let connection:{file:string;db:DatabaseSync}|undefined;
export function communityDirectory() {
  return resolve(/*turbopackIgnore: true*/ process.env.ADDR_COMMUNITY_DIR || "data/community");
}
export const communityFile=()=>resolve(communityDirectory(),"community.sqlite");
export const voiceSocket=(id:number)=>resolve(communityDirectory(),"voices-"+id+".sock");

export function database() {
  const directory=communityDirectory();
  const file=communityFile();
  if (connection?.file===file) return connection.db;
  mkdirSync(directory,{recursive:true,mode:0o700});
  // A configured volume may already exist with broader permissions. Set a
  // private mode at creation, before SQLite creates the WAL and shared memory.
  closeSync(openSync(file,"a",0o600));
  const db=new DatabaseSync(file);
  try {
    db.exec("PRAGMA busy_timeout=3000; PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL");
    transaction(db,()=>{
      const version=db.prepare("PRAGMA user_version").get()?.user_version;
      if (version===0) db.exec(schema);
      if (version===0 || version===1) db.exec(citations);
      if (version===0 || version===1 || version===2) db.exec(personas);
      else if (version!==3) throw new Error("Unsupported community database");
      db.exec(hours);
    });
    // SQLite only lowers A to Z, so "École" would never match a search for "école".
    db.function("lowered",{deterministic:true},text=>String(text).toLowerCase());
    connection?.db.close();
    connection={file,db};
    return db;
  } catch (error) {
    db.close();
    throw error;
  }
}
