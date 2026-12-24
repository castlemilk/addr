// Keeps the news archive in the app's own bucket, so that it outlasts a restart. Deephost names the bucket and gives this
// copy of the site a short-lived identity that can open nothing else. There is no key to keep.
import { createHash } from "node:crypto";
import { readFileSync,renameSync,rmSync,statSync,writeFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";

const object="updates.sqlite",limit=20*1024*1024; // Two copies and the resized pictures have to fit in the 64 MB of /tmp.
let token="",until=0;

async function ask(url,init={}) {
  const reply=await fetch(url,{...init,signal:AbortSignal.timeout(init.body instanceof Buffer ? 60_000 : 8000),redirect:"error"});
  if (!reply.ok && !(init.method===undefined && reply.status===404)) {
    await reply.body?.cancel();
    throw Error(new URL(url).hostname+" answered "+reply.status);
  }
  return reply;
}
/** Swaps the identity Deephost mounts for a token to the bucket. The mounted one is renewed, so it is read each time. */
async function access() {
  if (Date.now()<until) return token;
  const {type,audience,subject_token_type,token_url,credential_source,service_account_impersonation_url}=JSON.parse(readFileSync(process.env.GOOGLE_APPLICATION_CREDENTIALS,"utf8"));
  if (type!=="external_account" || !credential_source?.file || service_account_impersonation_url) throw Error("Not the kind of identity Deephost gives an app");
  const reply=await ask(token_url,{method:"POST",body:new URLSearchParams({grant_type:"urn:ietf:params:oauth:grant-type:token-exchange",audience,
    scope:"https://www.googleapis.com/auth/devstorage.read_write",requested_token_type:"urn:ietf:params:oauth:token-type:access_token",
    subject_token_type,subject_token:readFileSync(credential_source.file,"utf8").trim()})});
  const got=await reply.json();
  token=got.access_token;
  until=Date.now()+Math.max(0,(got.expires_in ?? 0)-300)*1000;
  return token;
}

/** Refuses anything but a whole archive that only ever took in the public site's sources. */
function check(file) {
  const db=new DatabaseSync(file,{readOnly:true});
  try {
    const one=name=>Object.values(db.prepare("PRAGMA "+name).get())[0];
    if (one("application_id")!==0x61646472 || one("user_version")!==1) throw Error("The kept news isn’t the public site’s");
    if (one("quick_check")!=="ok") throw Error("The kept news is damaged");
  } finally { db.close(); }
}

export function newsStore(bucket,archive) {
  // Google's own name for a stand-in server, which the test uses.
  const home=(process.env.STORAGE_EMULATOR_HOST || "https://storage.googleapis.com")+"/",place="storage/v1/b/"+encodeURIComponent(bucket)+"/o";
  const signed=async()=>({headers:{authorization:"Bearer "+await access()}});
  let last="";
  return {
    /** Reads and checks the kept archive, and puts it in place unless told only to look. False means nothing is kept yet. */
    async load({look=false}={}) {
      const reply=await ask(home+place+"/"+object+"?alt=media",await signed());
      if (reply.status===404) {
        await reply.body?.cancel();
        // A missing bucket answers the same way, and must not pass for an empty one.
        const list=await ask(home+place+"?maxResults=1",await signed());
        await list.body?.cancel();
        if (list.status===404) throw Error("The bucket isn’t there");
        return false;
      }
      const part=archive+".kept",bytes=Buffer.from(await reply.arrayBuffer());
      try {
        writeFileSync(part,bytes);
        check(part);
        if (look) return true;
        for (const end of ["-wal","-shm"]) rmSync(archive+end,{force:true});
        renameSync(part,archive);
      } finally { rmSync(part,{force:true}); }
      last=createHash("sha256").update(bytes).digest("hex");
      return true;
    },
    /** Sends a clean copy of the archive, unless the bucket already has exactly that. */
    async save() {
      if (statSync(archive).size>limit) throw Error("The news archive has grown past "+limit/1024/1024+" MB");
      const part=archive+".copy";
      rmSync(part,{force:true});
      try {
        const db=new DatabaseSync(archive,{readOnly:true});
        try { db.prepare("VACUUM INTO ?").run(part); } finally { db.close(); }
        const bytes=readFileSync(part),now=createHash("sha256").update(bytes).digest("hex");
        if (now===last) return false;
        const {headers}=await signed();
        const reply=await ask(home+"upload/"+place+"?uploadType=media&name="+object,{method:"POST",body:bytes,headers:{...headers,"content-type":"application/vnd.sqlite3"}});
        await reply.body?.cancel();
        last=now;
        return true;
      } finally { rmSync(part,{force:true}); }
    },
  };
}
