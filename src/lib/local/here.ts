import type { IncomingHttpHeaders,IncomingMessage } from "node:http";
import { onThisComputer } from "../sites/flood";

/** Set by the server on a request that came from this computer. A caller can't set it: `mark` clears it first. */
export const HERE="x-addr-here";

const loopback=(address:string|undefined)=>!!address && /^(?:::1|(?:::ffff:)?127(?:\.\d{1,3}){3})$/i.test(address.trim());

/**
 * True when the browser asking is on the computer that runs the server. The connection has to come from here, so has
 * anyone it was passed on for, and the address asked for has to be this computer's own. The last part stops a tunnel,
 * and a site elsewhere that points its name at 127.0.0.1.
 */
export function isHere(address:string|undefined,headers:IncomingHttpHeaders) {
  if (!loopback(address) || headers.forwarded || headers["x-real-ip"] || headers["cf-connecting-ip"]) return false;
  const passed=headers["x-forwarded-for"];
  if (passed!=null && !String(passed).split(",").every(loopback)) return false;
  return onThisComputer((headers.host ?? "").replace(/:\d+$/,""));
}

export function mark(request:Pick<IncomingMessage,"headers"|"socket">) {
  delete request.headers[HERE];
  if (isHere(request.socket.remoteAddress,request.headers)) request.headers[HERE]="1";
}
