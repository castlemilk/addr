import { watch } from "../local/watch";
import { dataFolders,launchProblems } from "./launch";
import { unanswered } from "./owner";

// The request check (src/proxy.public.ts) runs in a context of its own and shares only the environment. It refuses
// every request until this is set, so a server that skipped the check below opens nothing.
const ready=()=>{process.env.ADDR_PUBLIC_READY="1";};

/** Runs before the public site answers anything. A preview skips the check, and answers only this computer. */
export async function start() {
  watch();
  delete process.env.ADDR_PUBLIC_READY;
  if (process.env.ADDR_PUBLIC_PREVIEW==="1") {
    console.log("Preview: this copy only answers this computer.");
    return ready();
  }
  const problems=await launchProblems(dataFolders()).catch((error:Error)=>["The data folder can’t be checked: "+error.message]);
  const gaps=unanswered().map(gap=>"The privacy and terms pages still need "+gap+" (src/lib/public/owner.ts)");
  // A trial sits behind the host's own sign-in, for the owner to look at before those words are settled.
  // It forgives nothing else, and asks search engines to stay away.
  if (process.env.ADDR_PUBLIC_TRIAL==="1") console.warn(["This is a trial. Keep it behind a sign-in.",...gaps].join("\n- "));
  else problems.push(...gaps);
  if (!problems.length) return ready();
  console.error("The public site didn’t start.\n"+problems.map(problem=>"- "+problem).join("\n")+"\nSee docs/public-site.md.");
  process.exit(1);
}
