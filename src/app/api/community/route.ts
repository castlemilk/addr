import { NextRequest, NextResponse } from "next/server";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { existsSync } from "node:fs";
import { database, communityFile } from "@/lib/community/storage";
import { connect, disconnect, sessionCookie, sessionLifetime, viewer } from "@/lib/community/accounts";
import { childPlaces, resolvePlace } from "@/lib/community/places";
import { AlreadyDiscussed } from "@/lib/community/citations";
import { change } from "@/lib/community/actions";
import { read } from "@/lib/community/read";
import { draft } from "@/lib/community/writer";
import { current, type Command } from "@/lib/community/model";

export const runtime="nodejs";
const headers={"Cache-Control":"private, no-store","Vary":"Cookie","X-Robots-Tag":"noindex"};
const send=(data:unknown,status=200)=>NextResponse.json(data,{status,headers});
function failure(error:unknown) {
  if (error instanceof AlreadyDiscussed) return send({message:error.message,thread:error.thread},409);
  if (error instanceof EvidenceError) return send({message:error.message},error.status);
  return send({message:"Community is temporarily unavailable. Try again shortly."},503);
}

export function GET(request:NextRequest) {
  try {
    const query=request.nextUrl.searchParams;
    if (query.has("count")) {
      const key=current(resolvePlace(query.get("count")!).trail).key;
      // Merely viewing the existing property workspace should not create a writable database.
      const row=existsSync(communityFile()) ? database().prepare(
        "SELECT count(*) AS n FROM areas a JOIN posts p ON a.thread=p.id WHERE a.place=? AND p.hidden IS NULL AND p.deleted IS NULL"
      ).get(key) : undefined;
      return send({count:Number(row?.n??0)});
    }
    if (query.has("children")) {
      return send(childPlaces(resolvePlace(query.get("children")!),query.get("q")??"",Number(query.get("offset")??0),20));
    }
    const db=database();
    const user=viewer(db,request.cookies.get(sessionCookie)?.value);
    return send(read(db,user,query));
  } catch (error) { return failure(error); }
}

// Only accept deliberate, same-origin JSON mutations. Never log a draft,
// password, cookie, or a private list of followed places.
async function command(request:NextRequest):Promise<Command> {
  const origin=request.headers.get("origin");
  const expected=process.env.ADDR_COMMUNITY_ORIGIN || request.nextUrl.protocol+"//"+request.headers.get("host");
  const site=request.headers.get("sec-fetch-site");
  if (!origin || origin!==expected || (site && site!=="same-origin")) throw new EvidenceError(403,"Use the community page on this site.");
  if (request.headers.get("content-type")?.split(";")[0].trim()!=="application/json") throw new EvidenceError(415,"Expected JSON.");
  const limit=32*1024;
  const reader=request.body?.getReader();
  if (!reader) throw new EvidenceError(400,"Missing request.");
  let size=0;
  const parts:Uint8Array[]=[];
  while (true) {
    const {value,done}=await reader.read();
    if (done) break;
    size+=value.byteLength;
    if (size>limit) {
      await reader.cancel();
      throw new EvidenceError(413,"This message is too large.");
    }
    parts.push(value);
  }
  try {
    const body=JSON.parse(Buffer.concat(parts).toString("utf8"));
    if (!body || typeof body.action!=="string") throw new Error();
    return body;
  } catch { throw new EvidenceError(400,"Invalid request."); }
}

export async function POST(request:NextRequest) {
  try {
    const action=await command(request);
    const db=database();
    const token=request.cookies.get(sessionCookie)?.value;
    const user=viewer(db,token);
    if (user && request.headers.get("x-community-member")!==user.name) {
      throw new EvidenceError(409,"Your signed-in profile has changed. Refresh before continuing.");
    }
    if (action.action==="login" || action.action==="join" || action.action==="logout") {
      const next=action.action==="logout" ? "" : await connect(db,action,token);
      if (!next) disconnect(db,token);
      const response=send({ok:true,name:next ? viewer(db,next)?.name : undefined});
      response.cookies.set(sessionCookie,next,{httpOnly:true,sameSite:"strict",path:"/api/community",
        secure:request.headers.get("origin")?.startsWith("https://"),maxAge:next ? sessionLifetime : 0});
      return response;
    }
    if (action.action==="draft") return send(await draft(db,user,action,request.signal));
    const id=change(db,user,action);
    return send({ok:true,id});
  } catch (error) { return failure(error); }
}
