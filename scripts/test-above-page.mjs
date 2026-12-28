// Renders "Mooroolbark from above" with and without the national snapshot, and checks that the
// committed squares still match the scan inventory they come from.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

const {rows}=JSON.parse(readFileSync("src/lib/scan/squares.json","utf8"));
const inventory=JSON.parse(readFileSync("docs/annotation/mooroolbark-inventory.json","utf8"));
const scanned=inventory.scenes.filter(s=>s.scope.frozen_run);
assert.equal(rows.length,scanned.length,"One row for each square of the scan");
for (const [column,kind] of [[2,"building"],[3,"tree"],[4,"solar_panel"]]) {
  assert.equal(rows.reduce((sum,row)=>sum+row[column],0),scanned.reduce((sum,s)=>sum+(s.owned_kinds[kind]??0),0),kind+" counts match the inventory");
}

const show=await page("src/components/above/Above.tsx");
const home=rows.findIndex(([x,y])=>x===5 && y===15);
const bare=show({home,depth:[]});
assert(bare.includes("Mooroolbark from above") && !bare.includes("Every suburb has a page"),"Coverage is left out without the snapshot");
assert(bare.includes("Arrow keys move between squares") && bare.includes("Solar marks"),"The map can be read and moved from the keyboard");
assert(!/solar (homes|panels) in/i.test(bare),"Marks are never counted as solar homes");
const full=show({home,depth:[{label:"Population",value:15000},{label:"House median",value:1000}],localities:15329});
assert(full.includes("15,329") && full.includes("1,000"));
const sum=column=>rows.reduce((n,row)=>n+row[column],0);
assert(bare.includes("Whole suburb, trees for each roof</dt><dd>"+(sum(3)/sum(2)).toFixed(2)+"</dd>"),"The whole suburb’s figure counts every square");
console.log("Mooroolbark from above: squares match the inventory, and gaps stay gaps");
