// Operator only. Run against the community data directory. The web app has no route for any of this.
// scripts/serve-reports.mjs offers the same actions to a page on this computer, and only while it is running.
import { act, ACTIONS, open, pending, validId } from "./community/moderation.mjs";

const [action,raw,...rest]=process.argv.slice(2);
const id=Number(raw);
if (rest.length || (action==="list" ? raw!==undefined : !ACTIONS.includes(action) || !validId(id))) {
  throw new Error("Use list, hide ID, restore ID or dismiss ID.");
}
const db=open();
console.log(action==="list" ? JSON.stringify(pending(db),null,2) : JSON.stringify(act(db,action,id)));
