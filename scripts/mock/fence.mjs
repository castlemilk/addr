// Loaded into every Node process of the mock environment. It lets them talk to this computer and nowhere else, so a
// mock page can't reach a live service, whatever a setting or a key says.
import { ChildProcess } from "node:child_process";
import { Socket } from "node:net";

const local=/^(?:localhost|::1|::|(?:::ffff:)?127(?:\.\d{1,3}){3}|0\.0\.0\.0)$/i;
const connect=Socket.prototype.connect;
Socket.prototype.connect=function (...args) {
  const given=Array.isArray(args[0]) ? args[0][0] : args[0];
  const {path:file,host}=typeof given==="object" && given ? given : {path:typeof given==="string" && !/^\d+$/.test(given) ? given : undefined,host:typeof args[1]==="string" ? args[1] : undefined};
  if (file || !host || local.test(host)) return connect.apply(this,args);
  const error=Object.assign(Error("The mock environment has no way out: "+host+" was not asked."),{code:"EMOCKFENCE",host});
  process.nextTick(()=>this.destroy(error));
  return this;
};

// The Python tools addr starts have no fence of their own, so they are given a way out that leads nowhere.
const spawn=ChildProcess.prototype.spawn,nowhere="http://127.0.0.1:9";
ChildProcess.prototype.spawn=function (options) {
  if (Array.isArray(options?.envPairs) && !/(?:^|\/)node$/.test(String(options.file))) {
    const names=/^(?:https?|all|no)_proxy=/i;
    options.envPairs=[...options.envPairs.filter(pair=>!names.test(pair)),...["HTTP","HTTPS","ALL"].flatMap(k=>[k+"_PROXY="+nowhere,k.toLowerCase()+"_proxy="+nowhere]),
      "NO_PROXY=127.0.0.1,localhost,::1","no_proxy=127.0.0.1,localhost,::1"];
  }
  return spawn.call(this,options);
};
