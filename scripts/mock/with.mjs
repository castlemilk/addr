// Runs a script against the mock environment. Uses the one that is already running, or starts one on the production
// build, which is quicker to read from, and stops it afterwards.
//   node scripts/mock/with.mjs scripts/mock/check.mjs [its options]
import { spawnSync } from "node:child_process";
import { start } from "./cli.mjs";
import { app } from "./env.mjs";

const running=await fetch(app+"/everything",{signal:AbortSignal.timeout(20000)}).then(async r=>(await r.text()).includes("data-mock-notice"),()=>null);
if (running===false) throw Error(app+" answers, but it isn’t the mock environment. Stop it, or set MOCK_WEB_PORT.");
const stop=running ? async ()=>{} : await start({production:true,quiet:true});
let code=1;
for (const signal of ["SIGINT","SIGTERM"]) process.once(signal,async ()=>{await stop();process.exit(1);});
try { code=spawnSync(process.execPath,process.argv.slice(2),{stdio:"inherit"}).status ?? 1; } finally { await stop(); }
process.exit(code);
