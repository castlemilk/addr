// Fieldwork: checks of the made-up homes and suburbs in every state, and photos, scenes and a report to look over.
import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { checked,checks,paired } from "../lib/fieldwork-checks.mjs";
import { photos } from "../lib/fieldwork-photos.mjs";
import { open,records } from "../lib/fieldwork.mjs";

/** The suburb figures Fieldwork's own page would check, from the route it asks. Empty when no release is installed. */
async function figures({root,run,extra,world}) {
  const file=extra("bin/mock-suburb-figures.cjs"),{buildSync}=createRequire(path.join(root,"package.json"))("esbuild");
  buildSync({absWorkingDir:root,stdin:{resolveDir:root,contents:`import {GET} from "./src/app/api/suburbs/quality/route.ts";
    (async()=>{const out=[];for (const query of process.argv.slice(2)) {const reply=await GET({nextUrl:new URL("http://mock/?"+query)});if (reply.status===200) out.push(...(await reply.json()).rows.map(row=>row.source));}console.log("\\n"+JSON.stringify(out));})();`,loader:"ts"},
    alias:{"@":"./src"},bundle:true,platform:"node",format:"cjs",external:["sharp"],outfile:file,logLevel:"error"});
  const kinds=["population","income","rent","price","elevation","planning"];
  const said=await run(process.execPath,[file,...kinds.map(m=>"measure="+m+"&queue=coverage&q="+world.place.sal),...kinds.map(m=>"measure="+m+"&queue=coverage"),"measure=rent&queue=missing","measure=planning&queue=planning"]);
  return JSON.parse(said.trim().split("\n").at(-1));
}

export const about="Fieldwork’s checks, photos and scenes";
export async function build(kit) {
  const {data,env,world,root}=kit,work=await open({env,data});
  try {
    const known=await records({env,uuids:checked(world.homes).map(h=>h.uuid)});
    const twin=known.get(paired(world.homes).uuid)?.identity?.peer?.uuid;
    if (twin) known.set(twin,(await records({env,uuids:[twin]})).get(twin));
    const {cited}=await photos({world,root,work});
    await checks({world,work,records:known,suburbs:await figures(kit),cited});
    await work.install(world,writeFileSync);
  } finally { await work.stop(); }
}
