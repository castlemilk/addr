// What the mock environment's programs are told. It starts from nothing and names what it passes on, so a key or an
// address in this terminal, or in an .env file, can't reach them.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { root } from "./copy.mjs";

const pass=["PATH","HOME","USER","LOGNAME","SHELL","TERM","LANG","LC_ALL","TMPDIR","TZ","COLORTERM","FORCE_COLOR","NO_COLOR","CI",
  // For the browser checks.
  "CHROME_PATH","ADDR_SOFTWARE_GL","ADDR_VERIFY_TIMEOUT_MS","SHOT_DIR","OUT_DIR"];
export const ports={web:process.env.MOCK_WEB_PORT || "3108",geo:process.env.MOCK_GEO_PORT || "8185",fieldwork:process.env.MOCK_FIELDWORK_PORT || "18338"};
export const app="http://127.0.0.1:"+ports.web;

export function env(extra={}) {
  const nowhere="http://127.0.0.1:9"; // Nothing listens there. Go and Python send every outside request to it.
  return {
    ...Object.fromEntries(pass.filter(key=>process.env[key]!=null).map(key=>[key,process.env[key]])),
    ADDR_MOCK:"1",NEXT_PUBLIC_ADDR_MOCK:"1",NEXT_PUBLIC_ADDR_LOCAL_ART:"1",NEXT_TELEMETRY_DISABLED:"1",ORT_DISABLE_TELEMETRY:"1",
    HTTP_PROXY:nowhere,HTTPS_PROXY:nowhere,ALL_PROXY:nowhere,http_proxy:nowhere,https_proxy:nowhere,all_proxy:nowhere,
    NO_PROXY:"127.0.0.1,localhost,::1",no_proxy:"127.0.0.1,localhost,::1",
    NODE_OPTIONS:"--import="+fileURLToPath(new URL("fence.mjs",import.meta.url)).replaceAll(" ","\\ "),
    SERVER_PORT:ports.geo,GEO_SERVICE_URL:"http://127.0.0.1:"+ports.geo,NEXT_PUBLIC_GEO_SERVICE_URL:"http://127.0.0.1:"+ports.geo,
    ADDR_FIELDWORK_PORT:ports.fieldwork,NEXT_PUBLIC_FIELDWORK_PORT:ports.fieldwork,NEXT_PUBLIC_FIELDWORK_URL:"/annotations",
    APP_URL:app,ADDR_PROPERTY_API_URL:app,
    PWD:root,...extra,
  };
}
export const data=(...parts)=>path.join(root,"data",...parts);

/** Next itself fetches addr's fonts from Google when it compiles a page. The fence still stops everything else it asks for. */
export function webEnv() {
  const all=env(),ways=["HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","NO_PROXY"].flatMap(key=>[key,key.toLowerCase()]);
  for (const key of [...ways,"SSL_CERT_FILE","NODE_EXTRA_CA_CERTS"]) {
    delete all[key];
    if (process.env[key]!=null) all[key]=process.env[key];
  }
  return all;
}
