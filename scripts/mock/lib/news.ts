// Puts made-up notices into the updates archive through addr's own normaliser and store, one import at a time, oldest first.
// scripts/mock/data/21-news.mjs bundles it and runs it in the mock copy, so the archive it opens can only be the mock one.
import { readFileSync } from "node:fs";
import { batch,prepareSource } from "../../updates/normalize";
import { previous,store,writer } from "../../updates/storage";

type Run={at:number;items?:unknown[];failure?:string;skipped?:number};
type Feed={source:Record<string,unknown>;manual?:boolean;runs:Run[]};

const feeds:Feed[]=JSON.parse(readFileSync(process.argv[2],"utf8")),db=writer();
let items=0;
try {
  for (const {source:raw,manual,runs} of feeds) {
    const source=prepareSource(raw,manual ? "" : "mock");
    for (const {at,items:list,failure,skipped=0} of runs) {
      const rows=failure ? [] : batch(source,list ?? []);
      items+=rows.length;
      store(db,source,previous(db,source),failure ? {failure} : {rows,skipped},at);
    }
  }
} finally { db.close(); }
console.log(items);
