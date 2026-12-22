// Optional foreground process. The web app can send a draft to a local
// socket but cannot start a model or choose a model, file or remote host.
import { spawn } from "node:child_process";
import { existsSync, readFileSync, statSync, unlinkSync } from "node:fs";
import { once } from "node:events";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { communityFile, voiceSocket } from "../src/lib/community/storage.ts";

const [name,...extra]=process.argv.slice(2);
if (!name || extra.length || !/^[a-zA-Z0-9_]{3,24}$/.test(name)) {
  throw new Error("Use task community:voices -- USERNAME with an existing profile.");
}
if (!existsSync(communityFile())) throw new Error("Join Community first.");
const db=new DatabaseSync(communityFile(),{readOnly:true});
const member=db.prepare("SELECT id,name FROM members WHERE name=?").get(name);
db.close();
if (!member) throw new Error("Join Community with this username first.");
const socket=voiceSocket(member.id);
if (Buffer.byteLength(socket)>103) throw new Error("Use a shorter ADDR_COMMUNITY_DIR for the local socket.");
if (existsSync(socket)) throw new Error("This profile already has a voice socket. Check the running model.");

function modelPath() {
  if (process.env.ADDR_COMMUNITY_GGUF) return resolve(process.env.ADDR_COMMUNITY_GGUF);
  const models=join(homedir(),".ollama/models");
  const manifest=join(models,"manifests/registry.ollama.ai/library/qwen3/4b-instruct-2507-q4_K_M");
  const hint="Set ADDR_COMMUNITY_GGUF to an installed chat model. Nothing is downloaded.";
  if (!existsSync(manifest)) throw new Error(hint);
  const {layers}=JSON.parse(readFileSync(manifest,"utf8"));
  const layer=layers.find(l=>l.mediaType==="application/vnd.ollama.image.model");
  if (!layer || !/^sha256:[a-f0-9]{64}$/.test(layer.digest)) throw new Error(hint);
  const path=join(models,"blobs",layer.digest.replace(":","-"));
  if (statSync(path).size!==layer.size) throw new Error("Incomplete local model. "+hint);
  return path;
}
const file=modelPath();
if (!statSync(file).isFile()) throw new Error("Expected a local GGUF file.");
process.umask(0o077);
console.log("Starting private drafting for @"+member.name+". Stop with Ctrl+C.");
const server=spawn("llama-server",["--model",file,"--host",socket,"--offline","--no-webui","--reasoning","off",
  "--parallel","1","--ctx-size","4096","--threads","4","--no-warmup","--log-disable"],{stdio:"inherit",detached:true});
// The terminal and the task runner may both deliver a signal. Forward one
// graceful shutdown to the model so it can release its Metal resources.
for (const sig of ["SIGINT","SIGTERM","SIGHUP"]) process.on(sig,()=>{
  if (!server.killed) server.kill("SIGTERM");
});
const [code,signal]=await once(server,"exit");
if (existsSync(socket) && statSync(socket).isSocket()) unlinkSync(socket);
if (code && !signal) throw new Error("The local model stopped. Check the GGUF and llama-server installation.");
