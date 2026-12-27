// Runs a script against the mock environment. Uses the one that is already running, or starts one on the production
// build, which is quicker to read from, and stops it afterwards.
//   node scripts/mock/with.mjs scripts/mock/check.mjs [its options]
import { spawn } from "node:child_process";
import { start } from "./cli.mjs";
import { app } from "./env.mjs";

const running=await fetch(app+"/everything",{signal:AbortSignal.timeout(20000)}).then(async r=>(await r.text()).includes("data-mock-notice"),()=>null);
if (running===false) throw Error(app+" answers, but it isn’t the mock environment. Stop it, or set MOCK_WEB_PORT.");
const stop=running ? async ()=>{} : await start({production:true,quiet:true});
// Not spawnSync: that would hold back Ctrl-C until the script ends.
const child=spawn(process.execPath,process.argv.slice(2),{stdio:"inherit"});
process.once("exit",()=>child.kill());
const code=await new Promise(done=>{child.once("error",()=>done(1));child.once("exit",code=>done(code ?? 1));});
await stop();
process.exit(code);
