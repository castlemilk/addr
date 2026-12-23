// Says what addr would show from a listings file, and why it would leave anything out. It changes nothing.
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { readFeed, todayInAustralia } from "../src/lib/homes/listing.ts";

const file=path.resolve(process.argv[2] || process.env.ADDR_LISTINGS_FILE || "data/listings/homes.json");
if (!existsSync(file)) throw new Error("There is no listings file at "+file+". docs/design/homes-for-sale.md says how to make one.");
const {source,homes,problems}=readFeed(readFileSync(file,"utf8"),todayInAustralia());
if (source) console.log("From "+source.name+", as of "+source.asOf+", shown until "+source.showUntil+".");
const photos=homes.flatMap(home=>home.photos.filter(p=>!existsSync(path.join(path.dirname(file),"photos",p.file))).map(p=>home.id+": the photo "+p.file+" isn’t in the photos folder."));
const loose=homes.filter(home=>!home.property).length;
console.log(homes.length+" to show."+(loose ? " "+loose+" of them name no property, so they get no sun, slope or place on the map." : ""));
for (const problem of [...problems,...photos]) console.log("- "+problem);
if (problems.length || photos.length) process.exitCode=1;
