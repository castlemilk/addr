// Renders each public page from an invented release that went through the real publishing step, then checks every link
// on it opens and nothing held shows. HTTP is checked in verify-public.mjs, and nothing here runs a browser.
import assert from "node:assert/strict";
import { mkdtempSync,readdirSync,readFileSync,rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { build } from "esbuild";
import { page } from "./render-page.mjs";
import { news,places,release,secrets } from "./public-fixture.mjs";

// A component's own styles only win over the shared suburb styles when the page loads the shared file first.
for (const file of readdirSync("src/app",{recursive:true}).filter(f=>f.endsWith(".tsx"))) {
  const imports=readFileSync(path.join("src/app",file),"utf8").match(/^import .*$/gm) ?? [];
  const shared=imports.findIndex(l=>l.endsWith('suburbs.css";')),component=imports.findIndex(l=>l.includes('"@/components/'));
  assert(shared<0 || component<0 || shared<component,file+" loads suburbs.css after a component");
}

process.env.ADDR_PUBLIC="1";
const folder=mkdtempSync(path.join(tmpdir(),"addr-public-pages-"));
process.env.ADDR_SUBURBS_DIR=path.join(folder,"suburbs");process.env.ADDR_UPDATES_DIR=path.join(folder,"updates");process.env.ADDR_COMMUNITY_DIR=path.join(folder,"community");
const {outputFiles}=await build({stdin:{resolveDir:process.cwd(),loader:"ts",contents:`
  export { publish } from "./scripts/public/release";
  export { batch } from "./scripts/updates/normalize";
  export { store,previous,writer } from "./scripts/updates/storage";
  export { resolveTarget } from "./src/lib/updates/scope";
  export { isPublic } from "./src/lib/public/routes";
  export { paths } from "./src/lib/suburbs/links";
  export * as links from "./src/components/public/links";
  export { owner,unanswered } from "./src/lib/public/owner";
  export { licences } from "./src/lib/public/credits";
  export { credits } from "./scripts/public/release";
  export { front } from "./src/lib/public/front";
  export { readBrief,readWeek } from "./src/lib/brief/read";
  export { readUpdates } from "./src/lib/updates/read";
  export { resolvePlace } from "./src/lib/community/places";
  export { snapshot,suburbByCode } from "./src/lib/suburbs/database";
  export { boundary,compareSuburbs,mapSelection,profile,searchSuburbs } from "./src/lib/suburbs/search";`},bundle:true,write:false,format:"cjs",platform:"node",packages:"external"});
const loaded={exports:{}};
new Function("module","exports","require",outputFiles[0].text)(loaded,loaded.exports,createRequire(path.resolve("package.json")));
const lib=loaded.exports;

try {
  release(path.join(folder,"full"));
  await lib.publish(path.join(folder,"full"),process.env.ADDR_SUBURBS_DIR);
  news(lib);
  const evidence=address=>{
    const url=new URL(address,"http://addr.example"),q=Object.fromEntries(url.searchParams);
    assert(lib.isPublic("GET",url.pathname,url.searchParams),"A page reads "+address);
    const [,sal,part]=/^\/api\/v1\/suburbs\/(\d{5})(\/boundary)?$/.exec(url.pathname) ?? [];
    if (part) return lib.boundary({sal});
    if (sal) return lib.profile({sal});
    if (url.pathname==="/api/v1/suburbs") return lib.searchSuburbs({...q,limit:Number(q.limit ?? 25),offset:Number(q.offset ?? 0)});
    if (url.pathname==="/api/v1/compare/suburbs") return lib.compareSuburbs(q);
    if (url.pathname==="/api/brief") return q.view==="week" ? lib.readWeek(q.place) : lib.readBrief(q.place);
    if (url.pathname==="/api/updates") return lib.readUpdates(url.searchParams,[lib.resolvePlace(q.place ?? "AU").trail]);
    return [];
  };
  const today=new Intl.DateTimeFormat("en-CA",{timeZone:"Australia/Sydney",year:"numeric",month:"2-digit",day:"2-digit"}).format(Date.now());
  const show=async (file,props,{query="",saved=null,week}={})=>{
    globalThis.pageQuery=query;globalThis.pageSaved=saved;globalThis.pageToday=week ? today : undefined;
    globalThis.pageWeek=week && {places:saved,weeks:week,pending:false,failed:0,reload(){}};
    return (await page("src/components/"+file,"default",{site:"public"}))(props,evidence);
  };
  const [vale,,plain]=places,s=lib.suburbByCode(lib.snapshot().db,vale.sal),act=lib.suburbByCode(lib.snapshot().db,plain.sal);
  const place=key=>{const l=lib.resolvePlace(key);return {place:l.trail.at(-1),scene:l.landscape,trail:l.trail};};
  const saved=[{id:vale.sal,kind:"suburb",label:vale.name+", VIC"}];
  const release_={release:lib.snapshot().release};
  const pages={
    front:await show("public/Home.tsx",{front:lib.front()}),
    "front with nothing installed":await show("public/Home.tsx",{front:{facts:{},news:[]}}),
    directory:await show("suburbs/Directory.tsx",release_,{query:"compare=29991,29992"}),
    "directory with a held measure":await show("suburbs/Directory.tsx",release_,{query:"measure=flood"}),
    "Victorian suburb":await show("suburbs/Profile.tsx",{s,scene:"AU"},{query:"compare=29992"}),
    "suburb elsewhere":await show("suburbs/Profile.tsx",{s:act,scene:"AU"}),
    "national news":await show("news/News.tsx",place("AU")),
    "state news":await show("news/News.tsx",place("VIC")),
    "suburb news":await show("news/News.tsx",place(vale.sal)),
    brief:await show("brief/LocalBrief.tsx",{},{query:"place="+vale.sal,saved:[]}),
    digest:await show("brief/WeeklyDigest.tsx",{},{saved,week:[lib.readWeek(vale.sal)]}),
    privacy:await show("../app/privacy/page.public.tsx",{}),
    terms:await show("../app/terms/page.public.tsx",{}),
    credits:await show("../app/credits/page.public.tsx",{}),
    "empty digest":await show("brief/WeeklyDigest.tsx",{},{saved:[],week:[]}),
  };

  for (const [name,html] of Object.entries(pages)) assert.match(html,/href="https:\/\/beneb\.systems"[^>]*><span>A <b>Beneb<\/b> company<\/span>/,name);

  const opens=href=>{
    const url=new URL(href.replaceAll("&amp;","&"),"http://addr.example/");
    return url.origin!=="http://addr.example" || lib.isPublic("GET",url.pathname,url.searchParams);
  };
  let links=0;
  for (const [name,html] of Object.entries(pages)) {
    for (const [,href] of html.matchAll(/<a[^>]*? href="([^"]+)"/g)) {links++;assert(opens(href),name+" links to "+href);}
    for (const [,src] of html.matchAll(/<img[^>]*? src="([^"]+)"/g)) assert(opens(src),name+" shows "+src);
    for (const [,action] of html.matchAll(/<form[^>]*? action="([^"]+)"/g)) assert(opens(action),name+" sends to "+action);
    for (const [what,secret] of Object.entries(secrets)) assert(!html.toLowerCase().includes(String(secret).toLowerCase()),name+" shows "+what);
    // Words that only belong to what's held.
    for (const word of [/observed listings?/i,/shorted/i,/communit(?:y|ies)\b/i,/neighbours are asking/i,/discuss/i,/\bforum\b/i,/3D/,/aerial/i,/fieldwork/i,/for sale/i,
      /installed address/i,/address records/i,/addresses to browse/i,/Street address/i,/Cambridge Road/i]) {
      const found=word.exec(html.replace(/<[^>]+>/g," "));
      assert(!found,name+" says “"+found?.[0]+"”: "+(found && html.replace(/<[^>]+>/g," ").slice(Math.max(0,found.index-60),found.index+60)));
    }
    assert.equal(html.match(/<h1/g)?.length,1,name+" has one main heading");
  }
  assert(links>150);

  // What each page is for.
  for (const text of ["Fixture notice for the state","A page for each of 3 suburbs","Suburb or postcode"]) assert(pages.front.includes(text),text);
  assert(pages["Victorian suburb"].includes("Vicmap Planning LSIO") && pages["Victorian suburb"].includes("$600,000"));
  assert(pages["suburb elsewhere"].includes("for Victoria only") && pages["suburb elsewhere"].includes("Prices"));
  assert(!/value="(?:flood|bushfire|planning|properties|installed|profile)"/.test(pages.directory) && pages["directory with a held measure"].includes("Population"));
  for (const name of ["national news","state news","suburb news"]) assert(pages[name].includes("Fixture notice for the state") && pages[name].includes("Fixture credit"),name);
  assert(pages["suburb news"].includes("Fixture works in the suburb") && !pages["national news"].includes("Install"));
  assert(pages.brief.includes("What’s changing in Fixture Vale") && pages.brief.includes("Fixture works in the suburb"));
  assert(pages.digest.includes("Fixture works in the suburb") && !pages.digest.includes("Discussions"));
  assert(pages["empty digest"].includes("Choose your first place"));

  // Every source is credited, with a link to its licence, and each publisher in the news.
  for (const {attribution,licence} of Object.values(lib.credits)) {
    assert(pages.credits.includes(attribution),attribution);
    for (const name of licence.split(", ")) assert(pages.credits.includes('href="'+lib.licences[name]+'"'),name);
  }
  assert(pages.credits.includes("Fixture credit. CC BY 4.0.") && pages.credits.includes("ACARA doesn’t endorse"));
  // Clinics and hospitals are Geoscience Australia's, and OpenStreetMap isn't credited for them.
  const words=pages.credits.split("<p>");
  assert(words.some(p=>p.includes("GP clinics, pharmacies and hospitals") && p.includes("Geoscience Australia") && p.includes("HealthDirect")) && !words.some(p=>/clinics|hospitals/.test(p) && p.includes("openstreetmap.org")));
  // The gaps only the owner can fill are marked on the page until they are, and they stop a launch.
  for (const gap of lib.unanswered()) assert((pages.privacy+pages.terms).includes("[to be added: "+gap+"]"),gap);
  assert.deepEqual(lib.unanswered(Object.fromEntries(Object.keys(lib.owner).map(key=>[key,"x"]))),[]);
  // Both pages name who runs the site, link to them, and say how to write to them.
  for (const page of [pages.privacy,pages.terms]) for (const part of ['href="'+lib.owner.site+'"',">"+lib.owner.name+"</a>",'href="mailto:'+lib.owner.contact+'"'])
    assert(page.includes(part),part);
  assert.match(readFileSync("src/lib/public/start.ts","utf8"),/const gaps=unanswered\(\)[^]*ADDR_PUBLIC_TRIAL==="1"[^]*else problems\.push\(\.\.\.gaps\)/);
  // What the privacy page says about storage and tracking, against the code the public pages can reach.
  const {metafile}=await build({entryPoints:["src/app/page.public.tsx","src/app/news/page.public.tsx","src/app/brief/page.public.tsx","src/app/brief/weekly/page.public.tsx","src/app/suburbs/page.public.tsx","src/app/suburbs/[state]/[slug]/page.public.tsx"],
    bundle:true,write:false,metafile:true,outdir:"/unused",platform:"node",format:"esm",jsx:"automatic",packages:"external",loader:{".css":"empty",".module.css":"empty"},
    plugins:[{name:"public",setup(b) {b.onResolve({filter:/^@\/components\/public\/(?:held|shell)$/},({path:id})=>({path:path.resolve(id.replace("@/","src/")+".public.tsx")}));}}]});
  const stores=new Set(),reached=Object.keys(metafile.inputs).filter(file=>file.startsWith("src/"));
  for (const file of reached) {
    const code=readFileSync(file,"utf8");
    for (const [,key] of code.matchAll(/"(addr:[a-z:0-9-]+)"/g)) stores.add(key);
    assert(!/document\.cookie|sessionStorage|indexedDB|sendBeacon|geolocation/.test(code),file);
  }
  assert.deepEqual([...stores].sort(),["addr:private:brief-pilot:1","addr:private:shortlist:1","addr:private:weekly:1"],"The privacy page lists what a browser keeps");

  const catalog=JSON.parse(readFileSync("src/gen/property/v1/catalog.json","utf8"));
  for (const [id,route] of Object.entries(lib.paths)) assert.equal(catalog.operations.find(o=>o.operationId===id).path,route);

  // The menus, and the local site's own copies of the shared parts.
  for (const [,href] of [...lib.links.menu,...lib.links.footer.flatMap(([,list])=>list)]) assert(opens(href),href);
  for (const name of ["held","shell"]) {
    const names=text=>[...text.matchAll(/export (?:const (\w+)|\{ (?:default as )?(\w+) \})/g)].map(m=>m[1]??m[2]).sort();
    assert.deepEqual(names(readFileSync("src/components/public/"+name+".public.tsx","utf8")),names(readFileSync("src/components/public/"+name+".tsx","utf8")),name);
    assert(readFileSync("next.config.ts","utf8").includes('"'+name+'"'),name+" is swapped in next.config.ts");
  }
  console.log("PASS public pages: "+Object.keys(pages).length+" pages, "+links+" links, nothing held");
} finally {
  rmSync(folder,{recursive:true,force:true});
}
