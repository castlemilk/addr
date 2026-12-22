// Operator only. Run against the community data directory, never via HTTP.
import { existsSync } from "node:fs";
import { communityFile, database, transaction } from "../src/lib/community/storage.ts";

const [action,raw,...rest]=process.argv.slice(2);
const id=Number(raw);
if (rest.length || (action==="list" ? raw!==undefined :
    !["hide","restore","dismiss"].includes(action) || !Number.isSafeInteger(id) || id<1)) {
  throw new Error("Use list, hide ID, restore ID or dismiss ID.");
}
if (!existsSync(communityFile())) {
  throw new Error("No community database here. Check ADDR_COMMUNITY_DIR.");
}
const db=database();
if (action==="list") {
  const items=db.prepare(`SELECT p.id,coalesce(p.thread,p.id) AS thread,p.title,p.body,
    group_concat(r.reason,', ') AS reasons,count(*) AS reports
    FROM reports r JOIN posts p ON p.id=r.post WHERE r.reviewed IS NULL AND p.deleted IS NULL
    GROUP BY p.id ORDER BY reports DESC,p.id LIMIT 100`).all();
  console.log(JSON.stringify(items,null,2));
} else {
  transaction(db,()=>{
    const post=db.prepare("SELECT id FROM posts WHERE id=? AND deleted IS NULL").get(id);
    if (!post) throw new Error("Message missing or deleted by its author.");
    if (action!=="dismiss") db.prepare("UPDATE posts SET hidden=? WHERE id=?").run(action==="hide" ? Date.now() : null,id);
    db.prepare("UPDATE reports SET reviewed=? WHERE post=? AND reviewed IS NULL").run(Date.now(),id);
  });
  console.log(JSON.stringify({action,id}));
}
