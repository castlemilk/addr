// Puts a built public site into one folder and one archive that a server can run without the repo.
//   task public:build     → dist/public/addr-public-<commit>.tar.gz, and dist/public/latest/
// It runs on the kind of computer it was built on, because the picture resizer has a part for each system.
import { execFileSync } from "node:child_process";
import { cpSync,existsSync,mkdirSync,readFileSync,readdirSync,rmSync,symlinkSync,writeFileSync } from "node:fs";
import path from "node:path";
import { build } from "esbuild";

const load=async file=>{
  const {outputFiles}=await build({entryPoints:[file],bundle:true,write:false,format:"esm",platform:"node",packages:"external",logLevel:"error"});
  return import("data:text/javascript,"+encodeURIComponent(outputFiles[0].text));
};
const git=(...args)=>execFileSync("git",args,{encoding:"utf8"}).trim();
const built=".next-public/standalone";
for (const file of [built+"/server.js","bin/geoserver","bin/property-evidence.cjs"]) if (!existsSync(file)) throw Error("Build the public site first. "+file+" is missing");

// An image is built from committed files without the repo's history, so its build is told the commit.
const told=process.env.ADDR_COMMIT;
if (told && !/^[0-9a-f]{12}$/.test(told)) throw Error("ADDR_COMMIT isn’t a commit");
const commit=told || git("rev-parse","--short=12","HEAD"),changed=!told && git("status","--porcelain","--untracked-files=no") ? "-changed" : "";
const name="addr-public-"+commit+changed,out=path.join("dist/public",name);
rmSync(out,{recursive:true,force:true});
mkdirSync(path.join(out,"bin"),{recursive:true});
cpSync(built,out,{recursive:true,verbatimSymlinks:true});
cpSync(".next-public/static",path.join(out,".next-public/static"),{recursive:true});
// Next leaves the start-up hook out of this folder when its file ends in `.public.ts`. The hook runs the launch check.
for (const file of ["instrumentation.js",...JSON.parse(readFileSync(".next-public/server/instrumentation.js.nft.json","utf8")).files])
  cpSync(path.join(".next-public/server",file),path.join(out,".next-public/server",file));
// Only the files the public list names, so a held picture isn't on the server at all.
const {isPublic}=await load("src/lib/public/routes.ts");
const walk=at=>readdirSync(at,{withFileTypes:true}).flatMap(e=>e.isDirectory() ? walk(path.join(at,e.name)) : path.join(at,e.name));
for (const file of walk("public")) if (isPublic("GET","/"+path.relative("public",file).split(path.sep).join("/"))) cpSync(file,path.join(out,file));

for (const file of ["geoserver","property-evidence.cjs"]) cpSync("bin/"+file,path.join(out,"bin",file));
await build({entryPoints:{news:"scripts/updates/cli.ts",backup:"scripts/public/backup.ts",health:"scripts/public/health.ts",check:"scripts/public/check.ts"},
  outdir:path.join(out,"bin"),outExtension:{".js":".cjs"},bundle:true,platform:"node",format:"cjs",logLevel:"error"});
cpSync("deploy/public",path.join(out,"deploy"),{recursive:true});
writeFileSync(path.join(out,"VERSION"),commit+changed+"\n");

// Nothing private may ride along.
const {launchProblems}=await load("src/lib/public/launch.ts");
const problems=await launchProblems([out],{});
for (const file of walk(out)) {
  const base=path.basename(file);
  if (/^\.env|\.(?:sqlite|db|mbtiles|pem|key)(?:-\w+)?$/.test(base) || /(?:^|\/)data\//.test(path.relative(out,file).split("node_modules")[0])) problems.push(file+" shouldn’t be in the package");
}
if (problems.length) throw Error("Not packaged.\n"+problems.join("\n"));
const archive=out+".tar.gz";
// A tar made on a Mac carries extra files unless it is told not to.
execFileSync("tar",["-czf",archive,"-C","dist/public",name],{env:{...process.env,COPYFILE_DISABLE:"1"}});
rmSync("dist/public/latest",{force:true});
symlinkSync(name,"dist/public/latest");
if (process.platform!=="linux") console.warn("This package runs on "+process.platform+" only. Build it on Linux for a Linux server.");
console.log(archive);
