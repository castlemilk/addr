// The reports page's own small service. It is separate from the web app on purpose: `next start` listens on every
// network interface and can't tell who is really calling, so moderation has no route there, or in hosted Fieldwork.
// This one listens on the loopback address only, runs only while an operator keeps it open, and checks each request:
//   1. the caller is this computer          2. nothing passed the request on
//   3. the Host is this service             4. the page asking is addr on this computer
//   5. the request carries this run's key
import { randomBytes, timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { act, ACTIONS, hidden, pending, validId } from "./moderation.mjs";

const LOOPBACK=new Set(["127.0.0.1","::1","::ffff:127.0.0.1"]);
/** Headers a proxy, tunnel or load balancer adds. addr on this computer sends none of them. */
const PASSED_ON=/^(forwarded|via|x-forwarded-.*|x-real-ip|x-original-.*|x-client-ip|x-cluster-client-ip|true-client-ip|cf-.*|fly-.*|x-vercel-.*|ngrok-.*|tailscale-.*)$/;
const LIMIT=1024;
const NAMES=["127.0.0.1","localhost"];

class Refused extends Error {
  constructor(status,message) { super(message); this.status=status; }
}
const same=(given,key)=>{
  const a=Buffer.from(given),b=Buffer.from(key);
  return a.length===b.length && timingSafeEqual(a,b);
};
const once=value=>Array.isArray(value) ? undefined : value;

async function body(request) {
  if (request.headers["content-type"]!=="application/json") throw new Refused(415,"Send JSON.");
  let text="";
  request.setEncoding("utf8");
  for await (const chunk of request) {
    text+=chunk;
    if (text.length>LIMIT) throw new Refused(413,"That request is too large.");
  }
  let value;
  try { value=JSON.parse(text); } catch { throw new Refused(400,"Send valid JSON."); }
  const {action,id,...rest}=value && typeof value==="object" && !Array.isArray(value) ? value : {};
  if (Object.keys(rest).length || !ACTIONS.includes(action) || !validId(id)) throw new Refused(400,"Use hide, restore or dismiss with a message ID.");
  return {action,id};
}

/** Checks a request before anything reads the database. Returns the origin to answer. Exported for the tests. */
export function admit(request,{port,app}) {
  if (!LOOPBACK.has(request.socket.remoteAddress)) throw new Refused(403,"Only this computer can use the reports service.");
  if (Object.keys(request.headers).some(name=>PASSED_ON.test(name))) throw new Refused(403,"Forwarded requests aren’t accepted.");
  // An outside name pointed at this computer still carries its own name here.
  if (!NAMES.some(name=>request.headers.host===name+":"+port)) throw new Refused(403,"Unknown host.");
  const origin=once(request.headers.origin);
  if (!NAMES.some(name=>origin==="http://"+name+":"+app)) throw new Refused(403,"Open the reports page from addr on this computer.");
  const site=request.headers["sec-fetch-site"];
  if (site!==undefined && site!=="same-site") throw new Refused(403,"Open the reports page from addr on this computer.");
  return origin;
}

/** Starts the service on the loopback address. `app` is the port addr runs on. It stops by itself after an hour unused. */
export async function serve(db,{app,port=0,idle=60*60*1000}) {
  const key=randomBytes(32).toString("base64url");
  let timer;
  const server=createServer({maxHeaderSize:8192},async (request,response)=>{
    const answer=(status,value,headers={})=>{
      response.writeHead(status,{"Cache-Control":"no-store","X-Content-Type-Options":"nosniff","Vary":"Origin",
        "Cross-Origin-Resource-Policy":"same-site",...headers,...value===undefined ? {} : {"Content-Type":"application/json"}});
      response.end(value===undefined ? undefined : JSON.stringify(value));
    };
    let shared={};
    try {
      const origin=admit(request,{port:server.address().port,app});
      shared={"Access-Control-Allow-Origin":origin};
      if (request.url!=="/reports") throw new Refused(404,"Not found.");
      if (request.method==="OPTIONS") {
        answer(204,undefined,{...shared,"Access-Control-Allow-Methods":"GET, POST","Access-Control-Allow-Headers":"authorization, content-type"});
        return;
      }
      if (request.method!=="GET" && request.method!=="POST") throw new Refused(405,"Not allowed.");
      if (!same(once(request.headers.authorization) ?? "","Bearer "+key)) throw new Refused(401,"This link has ended. Use the newest one from the terminal.");
      timer.refresh();
      if (request.method==="POST") {
        const {action,id}=await body(request);
        try { act(db,action,id); } catch (error) { throw new Refused(409,error.message); }
      }
      answer(200,{pending:pending(db),hidden:hidden(db)},shared);
    } catch (error) {
      request.resume();
      answer(error instanceof Refused ? error.status : 500,{error:error instanceof Refused ? error.message : "The reports couldn’t be read."},shared);
    }
  });
  server.requestTimeout=10000;
  await new Promise((ready,failed)=>{ server.once("error",failed); server.listen({host:"127.0.0.1",port,exclusive:true},ready); });
  const close=()=>{ clearTimeout(timer); server.closeAllConnections(); return new Promise(done=>server.close(done)); };
  timer=setTimeout(()=>void close(),idle);
  // The key goes after the #, so it never reaches addr's server or its logs.
  return {key,port:server.address().port,close,server,link:`http://127.0.0.1:${app}/annotations?view=reports#reports=${server.address().port}.${key}`};
}
