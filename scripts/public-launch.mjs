// Looks for the private flood study before a launch. It names what it finds and exits with 1.
//   node scripts/public-launch.mjs [folder ...]
import { build } from "esbuild";

const {outputFiles}=await build({entryPoints:["src/lib/public/launch.ts"],bundle:true,write:false,format:"esm",platform:"node",packages:"external"});
const {dataFolders,launchProblems}=await import("data:text/javascript,"+encodeURIComponent(outputFiles[0].text));
const folders=process.argv.slice(2).filter(a=>a!=="--");
const problems=await launchProblems(folders.length ? folders : dataFolders());
if (problems.length) {
  console.error("Don’t launch from here.\n"+problems.map(p=>"- "+p).join("\n"));
  process.exit(1);
}
console.log("No flood study here.");
