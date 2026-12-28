// Renders the scan from end to end, and checks its written-down counts against the records they come from.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

const text=readFileSync("src/lib/scan/record.ts","utf8"),read=file=>readFileSync(file,"utf8");
const figures=source=>new Set([...source.matchAll(/\d[\d,]*/g)].map(([n])=>Number(n.replaceAll(",",""))));
const inventory=JSON.parse(read("docs/annotation/mooroolbark-inventory.json"));
const records=new Set([...figures(read("docs/mooroolbark-confidence.md")),...figures(read("docs/annotation/mooroolbark-parity.md")),
  ...Object.values(inventory.sceneAggregate.review_statuses),inventory.sceneSummary.selected.review_files]);
for (const [,n] of text.matchAll(/[:,](\d{2,})\b/g)) assert(records.has(Number(n)),n+" is in a record");

const show=await page("src/components/above/Scan.tsx");
const coverage={numbered:100,scanned:98,evidence:90,agreement:50,zones:[{name:"Homes",total:90,evidence:85,agreement:50},{name:"Schools",total:0,evidence:0,agreement:0}]};
const live=show({coverage,live:true}),old=show({coverage,live:false});
assert(live.includes("installed register just now") && old.includes("21 November 2026"),"The page says when it counted");
assert(live.includes("2 run off the edge") || live.includes("isn’t sure of the roof’s form"));
assert(live.includes("94%") && live.includes("—"),"A group with nothing in it has no share");
const reviewed=inventory.scenes.filter(s=>s.review),onSquares=reviewed.filter(s=>/^mooroolbark-\d+-17-/.test(s.id)).length;
assert(live.includes(reviewed.length+" photos someone has opened: "+onSquares+" squares of this scan and "+(reviewed.length-onSquares)+" other photos."),"Says why the two counts of opened photos differ");
console.log("From photos to roofs: every written-down count is in a record");
