// Regenerate the three small diagrams from installed data. No screenshots,
// raster imagery or network calls. The interactive view always recomputes.
import { mkdir,writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";
import * as three from "three";

const require=createRequire(import.meta.url);
const out={exports:{}};
const src=["address-details","explorer/property","explorer/geometry","explorer/plan","studio-site",
  "scenarios/types","scenarios/cartography","scenarios/study"].map(name=>'export * from "./src/lib/'+name+'"').join("\n");
const build=buildSync({stdin:{contents:src,resolveDir:process.cwd()},bundle:true,platform:"node",packages:"external",format:"cjs",write:false});
new Function("module","exports","require",build.outputFiles[0].text)(out,out.exports,name=>name==="three" ? three : require(name));
const {resolveAddress,propertyContext,study,examples,defaults,cartography,pathOf,outlines,registeredRings,bounds}=out.exports;
const dir="public/addr/scenarios/";
await mkdir(dir,{recursive:true});
for (const example of examples) {
  const {scenario,uuid,id}=example;
  const {address,district}=resolveAddress(new URLSearchParams({address:String(id),addressUuid:uuid}));
  if (address?.uuid!==uuid) throw Error("Missing address "+uuid);
  const context=await propertyContext(address,new AbortController().signal,district);
  const {result,planning,evidence}=study(context,defaults[scenario]);
  if (!result) throw Error("Missing "+scenario+" coverage");
  const lot=context.data.items.find(i=>i.kind==="lot").rings, parcel=pathOf(lot);
  const {paths}=cartography(result);
  const {x,y,width,height}=bounds(lot[0]);
  const ratio=.59*Math.max(height,width*.86);
  const [cx,cy]=[x,y].map(a=>Number(a.toFixed(2)));
  const px=v=>Number((v*ratio).toFixed(2));
  const controls=planning?.controls.flatMap(c=>outlines(c.geometry,address)) ?? [];
  const nearby=ring=>ring.some(([a,b])=>Math.abs(a-cx)<ratio*2.65 && Math.abs(b-cy)<ratio*1.08);
  const outline=(rings)=>'<path d="'+pathOf(rings)+'"/>';
  const trees=context.scans.objects.filter(o=>o.kind==="tree" && nearby(o.ring)).map(o=>outline([o.ring])).join("");
  const roofs=context.scans.roofs.map(o=>registeredRings(o.building,address.lon,address.lat))
    .filter(r=>nearby(r[0])).map(outline).join("");
  const shapes=paths.filter(p=>p.d).map(p=>'<path d="'+p.d+'" fill="'+p.fill+'" stroke="'+p.fill+'" stroke-width=".04"/>').join("");
  const footprint=context.data.items.filter(i=>["primary","structure"].includes(i.kind)).map(i=>outline(i.rings)).join("");
  const bg={flood:"#103652",heat:"#3c2c44",wind:"#133f44"}[scenario];
  const arrows=scenario==="wind" ? '<g stroke="#a8ffda" stroke-width=".26" opacity=".7" fill="none">'+
    [-1,1].flatMap(k=>[-1,0,1].map(j=>'<path transform="translate('+px(1.61*k)+' '+px(.59*j)+') rotate(-'+result.bearing+')" d="M0 5V-5M-2 -3L0 -5L2 -3"/>')).join("")+'</g>' : "";
  const svg=[
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="'+[-px(2.65),-px(1.1),px(5.3),px(2.2)].join(" ")+'">',
    '<title>'+example.label+' · '+scenario+' example</title>',
    '<desc>Scenario illustration using estimated geometry and Vicmap © State of Victoria (DTP), CC BY 4.0. Terrain '+evidence.terrain+(planning ? ', planning '+planning.version : '')+'.</desc>',
    '<defs><pattern id="grid" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M0 5V0H5" fill="none" stroke="#e4fffe" opacity=".16" stroke-width=".22"/></pattern>',
    '<pattern id="hatch" width="2" height="2" patternUnits="userSpaceOnUse"><path d="M0 0L2 2" stroke="#ff9cdb" stroke-width=".58"/></pattern>',
    '<clipPath id="lot"><path d="'+parcel+'" clip-rule="evenodd"/></clipPath></defs>',
    '<rect x="-500" y="-500" width="1000" height="1000" fill="'+bg+'"/>',
    '<rect x="-500" y="-500" width="1000" height="1000" fill="url(#grid)"/>',
    '<g transform="scale(1 -1) translate('+(-cx)+' '+(-cy)+')" fill-rule="evenodd">',
    '<g fill="#ffffff" fill-opacity=".05" stroke="#e9ffff" stroke-opacity=".22" stroke-width=".15">'+roofs+'</g>',
    '<g fill="#61e8b3" fill-opacity=".06" stroke="#a4ffd3" stroke-opacity=".26" stroke-width=".12">'+trees+'</g>',
    '<g clip-path="url(#lot)">'+shapes+'</g>',
    '<g fill="#08202f" fill-opacity="'+(scenario==="flood" ? ".19" : ".62")+'" stroke="#fff" stroke-width=".23">'+footprint+'</g>',
    '<g fill="url(#hatch)" stroke="#ff89be" stroke-width=".4">'+controls.map(outline).join("")+'</g>',
    '<path d="'+parcel+'" stroke="#fff" stroke-width=".4" fill="none"/></g>'+arrows+'</svg>',
  ].join("\n");
  await writeFile(dir+scenario+".svg",svg+"\n");
  console.log(scenario,svg.length);
}
