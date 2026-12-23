// What an operator can do with a reported message. Shared by the moderation command and the optional
// reports page, so both keep the same records. Nothing here deletes a message, and every hide can be undone.
import { existsSync } from "node:fs";
import { communityFile, database, transaction } from "../../src/lib/community/storage.ts";

export const ACTIONS=["hide","restore","dismiss"];
export const validId=id=>Number.isSafeInteger(id) && id>0;

/** Opens the existing database. Looking for reports never creates one. */
export function open() {
  if (!existsSync(communityFile())) throw new Error("No community database here. Check ADDR_COMMUNITY_DIR.");
  return database();
}

/** Messages with reports nobody has looked at, most reported first. */
export const pending=db=>db.prepare(`SELECT p.id,coalesce(p.thread,p.id) AS thread,p.title,p.body,
  group_concat(r.reason,', ') AS reasons,count(*) AS reports
  FROM reports r JOIN posts p ON p.id=r.post WHERE r.reviewed IS NULL AND p.deleted IS NULL
  GROUP BY p.id ORDER BY reports DESC,p.id LIMIT 100`).all();

/** Messages an operator has hidden, latest first, so each can be put back. */
export const hidden=db=>db.prepare(`SELECT p.id,coalesce(p.thread,p.id) AS thread,p.title,p.body,p.hidden
  FROM posts p WHERE p.hidden IS NOT NULL AND p.deleted IS NULL ORDER BY p.hidden DESC,p.id DESC LIMIT 100`).all();

/** Hides, restores or leaves a message, and marks its open reports reviewed in the same step. */
export function act(db,action,id) {
  if (!ACTIONS.includes(action) || !validId(id)) throw new Error("Use hide, restore or dismiss with a message ID.");
  transaction(db,()=>{
    const post=db.prepare("SELECT id FROM posts WHERE id=? AND deleted IS NULL").get(id);
    if (!post) throw new Error("Message missing or deleted by its author.");
    if (action!=="dismiss") db.prepare("UPDATE posts SET hidden=? WHERE id=?").run(action==="hide" ? Date.now() : null,id);
    db.prepare("UPDATE reports SET reviewed=? WHERE post=? AND reviewed IS NULL").run(Date.now(),id);
  });
  return {action,id};
}
