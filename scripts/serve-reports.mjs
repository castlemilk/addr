// Operator only, and off unless you run it. Opens the reported posts page in Fieldwork on this computer.
// Stop it with Ctrl-C. It also stops after an hour without use, and the link it prints stops with it.
import { open } from "./community/moderation.mjs";
import { serve } from "./community/reports-service.mjs";

const [raw="3008",...rest]=process.argv.slice(2);
const app=Number(raw);
if (rest.length || !Number.isInteger(app) || app<1 || app>65535) throw new Error("Use task community:reports, or give the port addr runs on.");
const {link,close,server}=await serve(open(),{app});
// Ready to stop before it says how to, so a quick Ctrl-C closes it properly.
server.once("close",()=>console.log("Reported posts are off."));
for (const signal of ["SIGINT","SIGTERM"]) process.once(signal,()=>void close());
console.log(`Reported posts are on for this computer only.

Open this link on this computer. Anyone who has it here can hide and restore posts, so don’t share it.
${link}

Press Ctrl-C to turn it off.`);
