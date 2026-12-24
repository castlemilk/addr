import { watch } from "../local/watch";
import { dataFolders,launchProblems } from "./launch";
import { unanswered } from "./owner";

/** Runs before the public site answers anything. A preview skips the check, and answers only this computer. */
export async function start() {
  watch();
  if (process.env.ADDR_PUBLIC_PREVIEW==="1") {
    console.log("Preview: this copy only answers this computer.");
    return;
  }
  const problems=await launchProblems(dataFolders()).catch((error:Error)=>["The data folder can’t be checked: "+error.message]);
  problems.push(...unanswered().map(gap=>"The privacy and terms pages still need "+gap+" (src/lib/public/owner.ts)"));
  if (!problems.length) return;
  console.error("The public site didn’t start.\n"+problems.map(problem=>"- "+problem).join("\n")+"\nSee docs/public-site.md.");
  process.exit(1);
}
