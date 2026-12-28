import { Struct, type JsonValue } from "@bufbuild/protobuf";
import { Code, ConnectError, createPromiseClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { AnnotationService } from "../../gen/annotation/v1/annotation_connect";
import type { AdapterInfo, Item, Label, Project } from "./model";
import { firebaseToken, recheckRefusedSignIn } from "./firebase";

const tokenKey = "fieldwork.session.token";
const urlKey = "fieldwork.api.url";
const teamKey="fieldwork.session.team";
export type TeamRole="owner"|"reviewer"|"editor"|"viewer";
export type TeamSummary={id:string;name:string;role:TeamRole;memberName:string;revision:number};
export type TeamMember={uid?:string;name:string;role:TeamRole|"removed"};
export type TeamList={teams:TeamSummary[];members:TeamMember[];events:{
  revision:number;actor:string;timestamp:string;uid:string;name:string;previous:string;role:string;
}[];beforeRevision?:number};
export type WorkspaceReceipt={id:string;name:string;role?:TeamRole;teams?:boolean};
const isTeam=(id:string)=>/^team_[a-f0-9]{32}$/.test(id);
function savedTeam() {
  return typeof sessionStorage === "undefined" ? "" : sessionStorage.getItem(teamKey) || "";
}
export const hasTeamSelection = () => !!savedTeam();
export function activeTeam() {
  const stored = savedTeam();
  if (stored && !isTeam(stored)) throw new ConnectError("The saved team is invalid. Return to your personal workspace.", Code.PermissionDenied);
  return stored;
}
export function selectTeam(id:string) {
  if (id && !isTeam(id)) throw new Error("Choose a team from this account.");
  if (id) sessionStorage.setItem(teamKey,id); else sessionStorage.removeItem(teamKey);
  connectionGeneration++;
}
let connectionGeneration = 0;
let localService = "";
export function configureLocalFieldwork(port?: string) {
  localService = port && /^[1-9]\d{0,4}$/.test(port) && Number(port) <= 65535
    && ["127.0.0.1","localhost"].includes(window.location.hostname) ? "http://127.0.0.1:" + port : "";
}
export const getConnectionGeneration = () => connectionGeneration;
export function connectionSettings() {
  if (typeof window === "undefined") return { url: "", token: "" };
  try {
    const token = sessionStorage.getItem(tokenKey) ?? "";
    return {url: localStorage.getItem(urlKey) || (token ? "" : localService), token};
  }
  catch { return { url: "", token: "" }; }
}
export function setConnection(url: string, token: string) {
  sessionStorage.removeItem(teamKey);
  if (url.trim()) localStorage.setItem(urlKey, url.trim().replace(/\/$/, "")); else localStorage.removeItem(urlKey);
  if (token.trim()) sessionStorage.setItem(tokenKey, token.trim()); else sessionStorage.removeItem(tokenKey);
  connectionGeneration++;
}
function client() {
  const { url, token } = connectionSettings();
  const team=activeTeam();
  const generation = connectionGeneration;
  return createPromiseClient(AnnotationService, createConnectTransport({
    baseUrl: url || window.location.origin,
    interceptors: [(next) => async (request) => {
      const google = token ? "" : await firebaseToken(url);
      const credential = token || google;
      if (generation !== connectionGeneration) throw new ConnectError("Connection changed. Retry this action.",Code.Canceled);
      if (team) {
        if (!google || token) throw new ConnectError("Sign in to this team or open your personal workspace.",Code.PermissionDenied);
        request.header.set("X-Fieldwork-Team",team);
      }
      if (credential) request.header.set("Authorization", `Bearer ${credential}`);
      if (!google) return next(request);
      try { return await next(request); }
      catch (failure) {
        // The workspace refused the saved Google sign-in. One more look (fresh token, /api/auth/session) tells a passing
        // failure, which retries this request once, from a real refusal (e.g. the account left the allowlist), which signs
        // this device out once so the login page shows with a reason. A 401 means the request was not carried out, so the
        // single retry is safe for saves too. Workspace tokens are never touched.
        const code = ConnectError.from(failure).code;
        if (team && code===Code.PermissionDenied) throw failure;
        if ((code !== Code.Unauthenticated && code !== Code.PermissionDenied) || generation !== connectionGeneration) throw failure;
        const fresh = await recheckRefusedSignIn(url, google).catch(() => "");
        if (!fresh || generation !== connectionGeneration) throw failure;
        request.header.set("Authorization", `Bearer ${fresh}`);
        return next(request);
      }
    }],
  }));
}
type Method = keyof ReturnType<typeof client>;
async function call<T>(method: Method, data: unknown = {}, connection = client()): Promise<T> {
  const result = await connection[method]({ data: Struct.fromJson(JSON.parse(JSON.stringify(data)) as JsonValue) });
  return (result.data?.toJson() ?? {}) as T;
}
export const api = {
  info: async () => {
    const generation=getConnectionGeneration();
    const info=await call<{adapters:AdapterInfo[];authRequired:boolean;storage:string;accountUid?:string;workspace?:WorkspaceReceipt}>("getInfo");
    if (generation!==getConnectionGeneration()) throw new Error("Connection changed. Reload the workspace.");
    // Only a receipt from the authenticated service selects a draft namespace.
    const id=info.workspace?.id;
    const team=activeTeam();
    if (team ? (id!==team || !info.accountUid || !info.workspace?.role || !["owner","editor","reviewer","viewer"].includes(info.workspace.role) || !info.workspace.teams) : isTeam(id ?? "")) {
      throw new ConnectError("Team access changed. Reload the workspace.",Code.PermissionDenied);
    }
    if (localService && connectionSettings().url === localService) sessionStorage.setItem("fieldwork.default.server",localService);
    else sessionStorage.removeItem("fieldwork.default.server");
    if (team) sessionStorage.setItem("fieldwork.draft.workspace",team+"."+info.accountUid);
    else if(id==="legacy" || /^ws_[a-f0-9]{32}$/.test(id??""))sessionStorage.setItem("fieldwork.draft.workspace",id!);
    else sessionStorage.removeItem("fieldwork.draft.workspace");
    return info;
  },
  teams: (beforeRevision?:number)=>call<TeamList>("listTeams",{beforeRevision}),
  createTeam: (name:string,memberName:string)=>call<{id:string;name:string;role:TeamRole;revision:number}>("createTeam",{name,memberName}),
  setTeamMember: (team:TeamSummary,uid:string,name:string,role:Exclude<TeamRole,"owner">|"removed")=>
    call<{id:string;revision:number;role:string}>("setTeamMember",{teamId:team.id,expectedRevision:team.revision,uid,name,role}),
  projects: async () => {
    const connection = client();
    const projects: Project[] = []; let cursor = "";
    do { const page = await call<{ projects: Project[]; nextCursor?: string }>("listProjects", { cursor, limit: 500 }, connection); projects.push(...page.projects); cursor = page.nextCursor ?? ""; } while (cursor);
    return { projects };
  },
  saveProject: (project: Partial<Project>) => call<{ project: Project }>("saveProject", { project, expectedRevision: project.revision ?? 0 }),
  // `tag` filters on the server (case-insensitive); `summary` returns light list entries (open items with item()).
  items: (projectId: string, cursor?: string, query?: string, limit = 20, options: { tag?: string; summary?: boolean; adapter?: string; status?: string } = {}) => call<{ items: Item[]; nextCursor?: string }>("listItems", { projectId, cursor, query, limit, adapter:options.adapter, status:options.status, ...(options.tag ? { tag: options.tag } : {}), ...(options.summary ? { summary: true } : {}) }),
  history: (projectId: string, itemId: string, cursor = "0") =>
    call<{changes:{kind:string; id:string; actor:string; actorName?:string; timestamp:string; revision:number; document:Item}[]; nextCursor:string; hasMore:boolean}>(
      "listChanges", {projectId,itemId,cursor,limit:50}),
  item: (id: string) => call<{ item: Item; labels: Label[]; labelsNextCursor?: string }>("getItem", { id }),
  saveItem: (item: Item, expectedRevision = item.revision) => call<{ item: Item }>("saveItem", { item: { ...item, tags: [...new Set(item.tags.map((tag) => tag.trim()).filter(Boolean))] }, expectedRevision }),
  labels: async (projectId: string) => {
    const connection = client();
    const labels: Label[] = []; let cursor = "";
    do { const page = await call<{ labels: Label[]; nextCursor?: string }>("listLabels", { projectId, cursor, limit: 500 }, connection); labels.push(...page.labels); cursor = page.nextCursor ?? ""; } while (cursor);
    return { labels };
  },
  saveLabel: (label: Partial<Label>) => call<{ label: Label }>("saveLabel", { label, expectedRevision: label.revision ?? 0 }),
  deleteLabel: (label: Label) => call("deleteLabel", { id: label.id, expectedRevision: label.revision }),
  exportProject: async (projectId: string) => {
    // Keep one server for the replay; abort if the connection changes between pages.
    const connection = client();
    try { return await call("exportProject", { projectId }, connection); }
    catch (error) {
      const failure = ConnectError.from(error);
      if (failure.code !== Code.ResourceExhausted && !failure.rawMessage.includes("export exceeds 32 MiB")) throw error;
      const documents = new Map<string, { kind: string; document: unknown }>();
      let cursor = "0", more = true;
      while (more) {
        const page = await call<{ changes: { kind: string; id: string; operation: string; document: unknown }[]; nextCursor: string; hasMore: boolean }>("listChanges", { projectId, cursor, limit: 100 }, connection);
        for (const change of page.changes) {
          const key = `${change.kind}/${change.id}`;
          if (change.operation === "delete") documents.delete(key); else documents.set(key, { kind: change.kind, document: change.document });
        }
        cursor = page.nextCursor; more = page.hasMore;
      }
      const values = [...documents.values()];
      return { schemaVersion: 1, project: values.find((entry) => entry.kind === "project")?.document, items: values.filter((entry) => entry.kind === "item").map((entry) => entry.document), labels: values.filter((entry) => entry.kind === "label").map((entry) => entry.document), cursor };
    }
  },
};
const noAnswer=(cause: unknown)=>cause instanceof Error && cause.name==="TypeError" && /fetch|load failed|network/i.test(cause.message);
export function apiError(error: unknown, action:"edit"|"read"|"plan"="edit"): string {
  const failure = ConnectError.from(error);
  if (failure.code===Code.PermissionDenied && hasTeamSelection()) return "Team access changed or your role does not allow this action. Refresh the workspace.";
  if (failure.code === Code.Unauthenticated || failure.code === Code.PermissionDenied) return "Access is required. Open Connection to sign in with Google or enter a workspace access token, then retry.";
  if (failure.code === Code.Aborted || failure.code === Code.AlreadyExists) {
    if (action==="plan") return "A selected field was already saved. Reload this property to see the other check.";
    return "This item changed on the server." + (action==="edit" ? " Your draft is kept. Download it before loading the latest version to compare." : " Refresh to see the latest revision.");
  }
  // A browser that gets no answer at all says "Failed to fetch" or "Load failed", which tells nobody what to do.
  if (failure.code === Code.Unavailable || (failure.code === Code.Unknown && noAnswer(failure.cause))) return "The server could not be reached. Check your connection and retry." +
    (action==="edit" ? " Your local draft is kept on this device." : "");
  return failure.rawMessage || "The request could not be completed. Try again.";
}
