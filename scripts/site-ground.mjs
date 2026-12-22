// Offline stage of scripts.ml.site_analysis. Use the same terrain store, masks
// and surrounding grid as the property reader. No per-site service calls.
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import {buildSync} from "esbuild";

const code=buildSync({
  stdin:{contents:`
    export {groundAt} from "./src/lib/scenarios/study";
    export {groundField,lotTerrain} from "./src/lib/scenarios/grid";
    export {projectPolygons} from "./src/lib/studio-site";
  `,resolveDir:process.cwd()},
  bundle:true,platform:"node",format:"cjs",packages:"external",write:false,
}).outputFiles[0].text;
const out={exports:{}};
new Function("module","exports","require",code)(out,out.exports,createRequire(import.meta.url));
const {groundAt,groundField,lotTerrain,projectPolygons}=out.exports;

const {version,sites}=JSON.parse(readFileSync(0,"utf8"));
const coverage=sites.map(([id,lon,lat,lot])=>{
  const origin={lon,lat};
  const rings=projectPolygons(lot,lon,lat);
  if (rings.length!==1) return [id,"slopeOnly"];
  const ground=groundAt(origin,version);
  const grid=ground && lotTerrain(origin,rings[0],ground);
  if (!grid) return [id,"slopeOnly"];
  const buffered=groundField(origin,rings[0],ground);
  return [id,buffered ? "buffered" : "lotOnly",grid.step,grid.values.filter(z=>z!=null).length];
});
process.stdout.write(JSON.stringify(coverage));
