// Loaded into every Node process of the mock environment. It lets them talk to this computer and nowhere else, so a
// mock page can't reach a live service, whatever a setting or a key says.
import programs,{ ChildProcess } from "node:child_process";
import { syncBuiltinESMExports } from "node:module";
import { Socket } from "node:net";
import { networkInterfaces } from "node:os";

const local=/^(?:localhost|::1|::|(?:::ffff:)?127(?:\.\d{1,3}){3}|0\.0\.0\.0)$/i;
// A test may ask this computer by the address the network gives it, to check that addr turns such a caller away.
const own=new Set(Object.values(networkInterfaces()).flat().map(i=>i.address));
const connect=Socket.prototype.connect;
Socket.prototype.connect=function (...args) {
  const given=Array.isArray(args[0]) ? args[0][0] : args[0];
  const {path:file,host}=typeof given==="object" && given ? given : {path:typeof given==="string" && !/^\d+$/.test(given) ? given : undefined,host:typeof args[1]==="string" ? args[1] : undefined};
  if (file || !host || local.test(host) || own.has(host)) return connect.apply(this,args);
  const error=Object.assign(Error("The mock environment has no way out: "+host+" was not asked."),{code:"EMOCKFENCE",host});
  process.nextTick(()=>this.destroy(error));
  return this;
};

// The Python tools addr starts have no fence of their own, so they are given a way out that leads nowhere.
const nowhere="http://127.0.0.1:9",names=/^(?:https?|all|no)_proxy$/i,isNode=file=>/(?:^|\/)node$/.test(String(file));
const ways={...Object.fromEntries(["HTTP_PROXY","HTTPS_PROXY","ALL_PROXY"].flatMap(k=>[[k,nowhere],[k.toLowerCase(),nowhere]])),NO_PROXY:"127.0.0.1,localhost,::1",no_proxy:"127.0.0.1,localhost,::1"};
const spawn=ChildProcess.prototype.spawn;
ChildProcess.prototype.spawn=function (options) {
  if (Array.isArray(options?.envPairs) && !isNode(options.file)) {
    options.envPairs=[...options.envPairs.filter(pair=>!names.test(pair.split("=")[0])),...Object.entries(ways).map(pair=>pair.join("="))];
  }
  return spawn.call(this,options);
};
for (const name of ["spawnSync","execFileSync","execSync"]) {
  const start=programs[name];
  programs[name]=(file,...rest)=>{
    if (isNode(file)) return start(file,...rest);
    const at=rest.findIndex(value=>value && typeof value==="object" && !Array.isArray(value)),options=at<0 ? {} : rest[at];
    const use={...options,env:{...Object.fromEntries(Object.entries(options.env ?? process.env).filter(([key])=>!names.test(key))),...ways}};
    return start(file,...(at<0 ? [...rest,use] : rest.with(at,use)));
  };
}
syncBuiltinESMExports();
