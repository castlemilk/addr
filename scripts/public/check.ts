import { dataFolders,launchProblems } from "../../src/lib/public/launch";

// Looks for the private flood study. It names what it finds and exits with 1.
const folders=process.argv.slice(2).filter(a=>a!=="--");
void launchProblems(folders.length ? folders : dataFolders()).then(problems=>{
  if (problems.length) {
    console.error("Don’t launch from here.\n"+problems.map(p=>"- "+p).join("\n"));
    process.exitCode=1;
  } else console.log("No flood study here.");
});
