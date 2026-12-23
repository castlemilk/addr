// Renders both homes on "How addr measures a home" and checks that the committed roofs still
// match the records they come from, and that a guess is never written as a check.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

execFileSync("python3",["scripts/scan_views.py","--check"],{stdio:"inherit"});
const roofs=JSON.parse(readFileSync("src/lib/scan/roofs.json","utf8"));
const folds=roofs["24"].lines.filter(line=>"seen" in line),seen=folds.filter(line=>line.seen!=null);
assert(seen.length>0 && seen.length<folds.length);

const show=await page("src/components/measured/Measured.tsx");
globalThis.pageQuery="";
const large=show({});
assert(large.includes("How addr measured 27 Cambridge Road") && large.includes("The 11 faces of number 27"));
for (const text of ["321.5 m²","377.5 m²","3,215 L","4.8 m"]) assert(large.includes(text),"Figure "+text);
globalThis.pageQuery="home=24";
const small=show({});
assert(small.includes("How addr measured 24 Cambridge Road") && !small.includes("The shape behind each figure"));
assert(small.includes(seen.length+" of "+folds.length+" folds show in the photo") || small.includes("10 faces fitted"));
assert(!/confirmed|verified/i.test(large.replace(/<[^>]+>/g," ").split("Checked")[0]),"Nothing here is called verified");
console.log("How a home is measured: both roofs match their records, "+seen.length+" of "+folds.length+" folds seen in the photo");
