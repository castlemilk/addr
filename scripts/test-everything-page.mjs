// Renders the list of everything addr does, and checks that every link leads to a page and a part that exist.
import assert from "node:assert/strict";
import { existsSync,readdirSync,readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

const show=await page("src/components/everything/Everything.tsx"),html=show({shown:{street:{illustrated:true,background:"M0 0H1V1Z",context:"M0 0H1V1Z",sites:[{name:"1 Example Street",area:120,lot:"M0 0H1V1Z",roof:"M0 0H1V1Z",trees:[]}]},nearby:[]}});
const source=["src/components/suburbs","src/components/landing","src/components/sites","src/components/council"].flatMap(dir=>readdirSync(dir).filter(f=>f.endsWith(".tsx")).map(f=>readFileSync(dir+"/"+f,"utf8"))).join("");
const main=html.slice(html.indexOf("<main"),html.indexOf('id="tour"'));
const links=[...main.matchAll(/href="(\/[^"]*)"/g)].map(([,href])=>new URL(href.replaceAll("&amp;","&"),"https://addr.example"));
assert(links.length>75);
for (const {pathname,hash} of links) {
  const route=pathname==="/" ? "" : pathname.replace(/^\/suburbs\/[a-z]+\/[^/]+/,"/suburbs/[state]/[slug]").replace(/^\/council\/[a-z]+\/[^/]+(\/[a-z]+)?/,(_,lens)=>"/council/[state]/[slug]"+(lens ? "/[lens]" : "")).replace(/^\/reports\/[0-9a-f-]+/,"/reports/[uuid]");
  assert(existsSync("src/app"+route+"/page.tsx"),pathname+" has a page");
  if (hash) assert(source.includes('id="'+hash.slice(1)+'"'),pathname+hash+" has that part");
}
const names=[...main.matchAll(/<li><a [^>]*>([^<]+)</g)].map(([,name])=>name);
assert.equal(new Set(names).size,names.length,"Nothing is listed twice");
assert(html.includes(names.length+" things to try"));
assert(readFileSync("src/components/suburbs/Comparison.tsx","utf8").includes("slice(0,6)") && names.includes("Compare up to six suburbs"),"Says how many suburbs fit beside each other");
console.log("Everything addr does: "+names.length+" features, each with a page to open");
