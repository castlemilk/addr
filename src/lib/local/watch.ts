import { subscribe } from "node:diagnostics_channel";
import type { IncomingMessage } from "node:http";
import { mark } from "./here";

// Next can't say who is calling: it takes `x-forwarded-for` from the caller. Node announces each request before
// anything handles it, with the connection it came in on, so the mark is made here from the connection itself.
const started=Symbol.for("addr.local.watch");
const shared=globalThis as typeof globalThis&{[started]?:boolean};

export function watch() {
  if (shared[started]) return;
  shared[started]=true;
  subscribe("http.server.request.start",event=>mark((event as {request:IncomingMessage}).request));
}
