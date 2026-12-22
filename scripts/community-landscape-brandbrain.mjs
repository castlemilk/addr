// Native BrandBrain batches for an immutable community-landscape-batch plan.
// Every command is a single pass. Only "submit" can start billable work.
import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { randomUUID } from "node:crypto";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { catalogue, collect, hash, nativeCodes, nativeRanges, readRequests } from "./community-landscape-batch.mjs";

const json=file=>JSON.parse(readFileSync(file,"utf8"));
const write=(file,data)=>writeFileSync(file,JSON.stringify(data,null,2)+"\n",{flag:"wx",mode:0o600});
function replace(file,data) {
  const temp=file+"."+randomUUID();
  write(temp,data);
  renameSync(temp,file);
}

export function audit(dir) {
  const bytes=readFileSync(join(dir,"manifest.json")), manifest=JSON.parse(bytes);
  const seen=new Set(), files=new Map();
  let total=0;
  for (const [i,f] of manifest.files.entries()) {
    const number=String(i+1).padStart(3,"0");
    if (f.file!=="batch-"+number+".jsonl" || !/^[a-f0-9]{64}$/.test(f.sha256)) throw Error("Invalid manifest entry "+number);
    const input=resolve(dir,f.file);
    const rows=readRequests(input,f.sha256);
    if (rows.size!==f.requests || rows.size>100) throw Error("Wrong batch size "+number);
    // Reserve the same per-byte input allowance as BrandBrain. Every live
    // quote must match both components before this cap can be used.
    let reserve=0;
    for (const {sal,prompt} of rows.values()) {
      if (seen.has(sal)) throw Error("Repeated locality "+sal);
      seen.add(sal);
      reserve+=Math.ceil((Buffer.byteLength(prompt)+64)*5/2);
    }
    const output=rows.size*535*15;
    const cap=reserve+output;
    files.set(number,{number,input,sha256:f.sha256,count:rows.size,reserve,output,cap});
    total+=cap;
  }
  if (seen.size!==manifest.requests || !seen.size) throw Error("Incorrect manifest count");
  return {manifestHash:hash(bytes),release:manifest.release,files,total,count:seen.size};
}

function validateQuote(q,f,approval) {
  if (!q || !/^iq_[a-f0-9]{64}$/.test(q.quote_id) || q.key_id!==approval.key_id ||
      q.key_label!==approval.key_label || q.payer_source!=="organization" ||
      q.count!==f.count || q.variation!==1 || q.output_usd_micros!==f.output ||
      q.input_reserve_usd_micros!==f.reserve || q.estimate_usd_micros!==f.cap ||
      q.model!=="gpt-image-2.5-sunburst" || q.size!=="1536x512" || q.quality!=="high") {
    throw Error("Unexpected BrandBrain quote or payer for "+f.number);
  }
}

export function validateApproval(plan,approval) {
  if (plan.manifestHash!==approval.manifest_sha256 || plan.total!==approval.total_usd_micros ||
      !plan.files.has(approval.pilot) || !approval.workspace_id || !approval.workspace_name ||
      !approval.key_label || !/^pk_[\w-]+$/.test(approval.key_id)) throw Error("Approval does not match this plan");
}

async function connector() {
  const server=process.env.ADDR_BRANDBRAIN_MCP;
  if (!server || !existsSync(server)) throw Error("Set ADDR_BRANDBRAIN_MCP to the built BrandBrain stdio entry point");
  const client=new Client({name:"addr-landscapes",version:"1.0.0"});
  const transport=new StdioClientTransport({
    command:process.execPath,args:[resolve(server)],stderr:"ignore",
    env:{...process.env,BRANDBRAIN_API_URL:"https://api.brandbrain.dev",BRANDBRAIN_APP_URL:"https://brandbrain.dev"},
  });
  await client.connect(transport);
  return {
    close:()=>client.close(),
    call:async(name,args)=>{
      const response=await client.callTool({name,arguments:args},undefined,{timeout:name==="export_image_batch"?900000:90000});
      const body=response.structuredContent;
      if (!body) throw Error(name+" returned no structured response");
      return body;
    }
  };
}

function check(response) {
  if (response.status!=="ok") throw Error("BrandBrain "+response.status+" ("+(response.refusal?.code??"unknown")+")");
  return response;
}

export async function estimate(call,f,approval) {
  readRequests(f.input,f.sha256);
  const args={input_file:f.input,workspace_id:approval.workspace_id,pay_with:approval.key_id,variation:1};
  const response=check(await call("estimate_image_batch",args));
  readRequests(f.input,f.sha256);
  if (response.workspace?.id!==approval.workspace_id || response.workspace?.name!==approval.workspace_name) throw Error("Unexpected workspace");
  validateQuote(response.quote,f,approval);
  return {args,quote_id:response.quote.quote_id,max_cost_usd:f.cap/1e6};
}

function validateBatch(batch,f,approval,intent) {
  if (!batch || batch.quote?.quote_id!==intent.quote_id ||
      batch.max_cost_usd_micros!==f.cap || !batch.session_id || !batch.id) throw Error("Unmatched batch "+f.number);
  validateQuote(batch.quote,f,approval);
  const rows=readRequests(f.input,f.sha256);
  for (const r of batch.results??[]) if (!rows.delete(r.custom_id)) throw Error("Unexpected output ID");
  if (batch.completed_at && rows.size) throw Error("Incomplete terminal receipt");
}

// Run only after looking at the staged pictures. Keep the source WebPs and
// publish the browser versions locally before changing the lookup.
export async function installReviewed(dir,files,approval,root=process.cwd()) {
  const {webBanner}=await import("./community-landscape-webp.mjs");
  const registry=join(root,"src/lib/community/landscape-native.json");
  const original=readFileSync(registry,"utf8"),installed=nativeCodes(JSON.parse(original));
  const {banners}=json(join(root,"src/lib/community/landscape-crops.json"));
  const additions=new Map(),hashes=new Set();
  let pilot;
  for (const f of files) {
    const base=join(dir,"batch-"+f.number);
    const receipt=json(base+".receipt.json"),intent=json(base+".intent.json");
    validateBatch(receipt,f,approval,intent);
    if (intent.project_id!==receipt.session_id || !receipt.completed_at || !["completed","partial"].includes(receipt.status))
      throw Error("No settled batch for "+f.number);
    const review=json(base+".review/review.json");
    const successful=new Set(receipt.results.filter(row=>row.status==="completed").map(row=>row.custom_id));
    const rows=readRequests(f.input,f.sha256);
    if (review.files.length!==receipt.saved || review.missing.length) throw Error("Incomplete review for "+f.number);
    // A print with lettering or a misleading scene can stay private without
    // holding up the other localities in the same provider file.
    const hold=existsSync(base+".hold.json") ? json(base+".hold.json") : [];
    if (!Array.isArray(hold) || new Set(hold).size!==hold.length ||
        hold.some(sal=>f.number===approval.pilot || installed.has(sal) || !review.files.some(item=>item.sal===sal)))
      throw Error("Invalid review hold for "+f.number);
    for (const {id,sal,sha256} of review.files) {
      if (!successful.delete(id) || rows.get(id)?.sal!==sal || hashes.has(sha256) || additions.has(sal) ||
          sal==="21755" || Object.hasOwn(banners,sal)) throw Error("Invalid reviewed locality "+sal);
      const source=join(base+".review",sal+".webp");
      const target=join(root,"public/addr/community/landscapes",sal+".webp");
      if (hash(readFileSync(source))!==sha256) throw Error("Changed artwork for "+sal);
      if (!hold.includes(sal)) additions.set(sal,{source,target,sha256});
      hashes.add(sha256);
    }
    if (successful.size) throw Error("Missing successful images");
    if (f.number===approval.pilot) {
      if (receipt.status!=="completed" || review.files.length!==f.count) throw Error("Pilot incomplete");
      pilot={batch_id:receipt.id,manifest_sha256:approval.manifest_sha256,accepted:true};
    }
  }
  for (const [sal,{source,target,sha256}] of additions) {
    const bytes=readFileSync(source);
    if (hash(bytes)!==sha256) throw Error("Image changed during install");
    const output=await webBanner(bytes,sal);
    if (existsSync(target)) {
      if (!readFileSync(target).equals(output)) throw Error("Changed or conflicting artwork for "+sal);
      continue;
    }
    writeFileSync(target,output,{flag:"wx",mode:0o644});
  }
  const keys=[...additions.keys()].filter(sal=>!installed.has(sal));
  if (keys.length) {
    if (readFileSync(registry,"utf8")!==original) throw Error("Landscape list changed during review");
    for (const sal of keys) installed.add(sal);
    const content=JSON.stringify(nativeRanges(installed))+"\n";
    const next=nativeCodes(JSON.parse(content));
    if (next.size!==installed.size || ![...installed].every(sal=>next.has(sal))) throw Error("Incomplete landscape list");
    const tmp=registry+"."+randomUUID();
    writeFileSync(tmp,content,{flag:"wx",mode:0o644});
    renameSync(tmp,registry);
  }
  if (pilot) replace(join(dir,"pilot-reviewed.json"),pilot);
  return {installed:keys.length,verified:additions.size};
}

// The exclusive intent comes before the only payable call. Even a killed
// process or two simultaneous invocations cannot dispatch this file twice.
export async function runFile(call,command,dir,f,approval) {
  const base=join(dir,"batch-"+f.number),intentFile=base+".intent.json",receiptFile=base+".receipt.json";
  const pending=existsSync(intentFile);
  let receipt=existsSync(receiptFile) ? json(receiptFile) : undefined;
  let intent=pending ? json(intentFile) : undefined;
  if (intent && (intent.sha256!==f.sha256 || intent.cap!==f.cap || intent.key_id!==approval.key_id)) throw Error("Intent mismatch");
  if (receipt && !intent) throw Error("Missing submission intent");
  if (command==="estimate") {
    const {quote_id,max_cost_usd}=await estimate(call,f,approval);
    return {quote_id,max_cost_usd};
  }
  if (command==="submit") {
    if (pending) throw Error("Already attempted "+f.number+". Use status to reconcile.");
    if (f.number!==approval.pilot) {
      const reviewed=json(join(dir,"pilot-reviewed.json"));
      const pilot=json(join(dir,"batch-"+approval.pilot+".receipt.json"));
      if (pilot.status!=="completed" || reviewed.batch_id!==pilot.id ||
          reviewed.manifest_sha256!==approval.manifest_sha256 || !reviewed.accepted) throw Error("Pilot needs visual review");
    }
    if (Number(process.env.BRANDBRAIN_MAX_PROVIDER_SPEND_USD_MICROS)<f.cap ||
        !/^[1-9]\d*$/.test(process.env.BRANDBRAIN_MAX_PROVIDER_SPEND_USD_MICROS??"")) throw Error("Check the approved local spend ceiling");
    const {args,quote_id,max_cost_usd}=await estimate(call,f,approval);
    const frozen=join(dir,"live-quotes.json");
    if (existsSync(frozen)) {
      const {manifest_sha256,quotes}=json(frozen);
      if (manifest_sha256!==approval.manifest_sha256 || quotes[f.number]?.quote_id!==quote_id ||
          quotes[f.number].max_cost_usd!==max_cost_usd) throw Error("The approved live quote has changed for "+f.number);
    }
    intent={sha256:f.sha256,cap:f.cap,key_id:approval.key_id,quote_id,attempted_at:new Date().toISOString()};
    write(intentFile,intent);
    const result=await call("submit_image_batch",{...args,quote_id,max_cost_usd});
    if (result.project?.id) {
      intent.project_id=result.project.id;
      replace(intentFile,intent);
    }
    receipt=check(result).batch;
  } else {
    if (!intent?.project_id) throw Error("No confirmed project for "+f.number+". Reconcile before proceeding.");
    if (!receipt) {
      const {batches}=check(await call("list_image_batches",{project_id:intent.project_id}));
      const matches=batches.filter(b=>b.quote.quote_id===intent.quote_id);
      if (matches.length!==1) throw Error("Unconfirmed submission. Check the original project.");
      receipt=matches[0];
    }
    const lookup={project_id:intent.project_id,batch_id:receipt.id};
    // Project listings omit the row results even after completion.
    if (!receipt.completed_at || !receipt.results) receipt=check(await call("get_image_batch",lookup)).batch;
  }
  validateBatch(receipt,f,approval,intent);
  if (receipt.session_id!==intent.project_id) throw Error("Unexpected project");
  replace(receiptFile,receipt);
  const {id,status,provider_status,saved,request_counts,cost_usd_micros,cost_estimated,failure_reason}=receipt;
  const summary={id,status,provider_status,saved,request_counts,cost_usd_micros,cost_estimated,failure_reason};
  if (command==="export" && receipt.completed_at && saved>0) {
    const output_file=base+".output.jsonl",review=base+".review";
    if (!existsSync(output_file)) {
      const result=check(await call("export_image_batch",{project_id:receipt.session_id,batch_id:id,output_file}));
      if (result.exported.images!==saved || result.exported.sha256!==hash(readFileSync(output_file))) throw Error("Export mismatch");
    }
    if (!existsSync(review)) {
      const stage=review+"."+randomUUID();
      const result=await collect(stage,[f.input,output_file]);
      if (result.files.length!==saved || result.missing.length) throw Error("Incomplete export");
      renameSync(stage,review);
    }
    summary.review=review;
  }
  return summary;
}

async function main() {
  const [command,folder,...selection]=process.argv.slice(2);
  if (!["audit","estimate","submit","status","export","report","install"].includes(command) || !folder)
    throw Error("Expected audit|report|estimate|submit|status|export|install <plan-dir> [001 002 ...]");
  const dir=resolve(folder),plan=audit(dir),state=join(dir,"brandbrain");
  if (command==="audit") {
    console.log(JSON.stringify({manifest_sha256:plan.manifestHash,release:plan.release,count:plan.count,total_usd_micros:plan.total,
      files:[...plan.files.values()].map(({number,count,sha256,cap})=>({number,count,sha256,cap}))},null,2));
    return;
  }
  const approval=json(join(state,"approval.json"));
  validateApproval(plan,approval);
  if (command==="report") {
    let attempts=0,approved=0,usage=0,estimated=0,saved=0,exported=0;
    const states={},pending=[],unconfirmed=[];
    for (const [number,f] of plan.files) {
      const prefix=join(state,"batch-"+number);
      if (!existsSync(prefix+".intent.json")) continue;
      attempts++;
      approved+=f.cap;
      if (!existsSync(prefix+".receipt.json")) { unconfirmed.push(number); continue; }
      const r=json(prefix+".receipt.json");
      states[r.status]=(states[r.status]??0)+1;
      if (!r.completed_at) pending.push(number);
      if (r.cost_estimated) estimated+=r.cost_usd_micros;
      else usage+=r.cost_usd_micros;
      saved+=r.saved;
      if (existsSync(prefix+".review/review.json")) exported+=json(prefix+".review/review.json").files.length;
    }
    console.log(JSON.stringify({attempts,states,approved,usage,estimated,saved,exported,unconfirmed,pending},null,2));
    return;
  }
  if (!selection.length || new Set(selection).size!==selection.length || selection.some(n=>!plan.files.has(n)))
    throw Error("Specify individual, distinct batch numbers from the selected manifest");
  if (command==="install") {
    console.log(await installReviewed(state,selection.map(n=>plan.files.get(n)),approval));
    return;
  }
  if (command==="submit") {
    const {snapshot,hasOriginalLandscape,landscapePath}=catalogue();
    const {db,release}=snapshot(plan.release);
    try {
      if (release.version!==plan.release) throw Error("Suburb release changed");
      const exists=db.prepare("SELECT 1 FROM locality WHERE sal=?");
      for (const n of selection) {
        const f=plan.files.get(n);
        for (const {sal} of readRequests(f.input,f.sha256).values()) {
          if (!exists.get(sal) || hasOriginalLandscape(sal) || existsSync(join("public",landscapePath(sal))))
            throw Error("Unknown or already illustrated "+sal);
        }
      }
    } finally { db.close(); }
  }
  const {call,close}=await connector();
  try {
    if (command==="submit" || command==="estimate") {
      const payer=check(await call("list_provider_keys",{workspace_id:approval.workspace_id}));
      if (payer.workspace?.id!==approval.workspace_id || payer.workspace.name!==approval.workspace_name ||
          !payer.keys.some(k=>k.key_id===approval.key_id && k.label===approval.key_label && k.scope==="workspace" &&
            k.provider==="openai" && k.status==="valid" && !k.disabled)) throw Error("Approved key unavailable");
    }
    for (const n of selection) {
      const result=await runFile(call,command,state,plan.files.get(n),approval);
      console.log(n,JSON.stringify(result));
      if (command==="submit" && ["partial","failed","expired","outcome_unknown","cancelled"].includes(result.status)) break;
    }
  } finally { await close(); }
}

if (import.meta.main) await main();
