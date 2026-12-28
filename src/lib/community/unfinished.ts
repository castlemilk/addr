import type { PostDraft } from "@/components/community/Compose";

/** A post someone started and closed. It stays in this tab, under the member who wrote it, until it's published or started again.
 *  `slot` is the title of the suggestion it began from, or empty for a blank post, so one never replaces the other. */
export type Unfinished=PostDraft & {place:string;nonce:string};
const key="addr:private:post:1";
type Kept={by:string;posts:Record<string,Unfinished>};

function read(by:string):Kept {
  try {
    const kept=JSON.parse(sessionStorage.getItem(key)??"null");
    if (kept?.by===by && kept.posts && typeof kept.posts==="object") return kept;
  } catch {
    // Nothing readable was kept.
  }
  return {by,posts:{}};
}
export function unfinishedPost(by:string,slot:string):Unfinished|undefined {
  const {posts}=read(by),post=Object.hasOwn(posts,slot) ? posts[slot] : undefined;
  return post && typeof post.title==="string" && typeof post.body==="string" && typeof post.nonce==="string" && Array.isArray(post.sources) ? post : undefined;
}
/** Says whether it was kept. A browser can refuse. */
export function keepPost(by:string,slot:string,post?:Unfinished) {
  const kept=read(by);
  if (post) kept.posts[slot]=post; else delete kept.posts[slot];
  try {
    if (Object.keys(kept.posts).length) sessionStorage.setItem(key,JSON.stringify(kept)); else sessionStorage.removeItem(key);
    return true;
  } catch {return false;}
}
export function forgetPosts() {
  try {sessionStorage.removeItem(key);} catch {
    // There was nowhere to keep one either.
  }
}
