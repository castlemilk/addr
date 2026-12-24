import { existsSync } from "node:fs";
import path from "node:path";

/**
 * Some tests read scenes, photos or reports that live on addr's own computer and aren't in the repo. Call this first: it
 * skips the test where a file is missing, and says which. ADDR_REQUIRE_DATA=1 makes that a failure, for the computer
 * that should have them.
 */
export function needsData(...files) {
  if (!missingData(...files)) return;
  process.exit(0);
}

/** The same for one part of a test. True when the part has to be left out. */
export function missingData(...files) {
  const missing=files.filter(file=>!existsSync(file)).map(file=>path.relative(".",file));
  if (!missing.length) return false;
  const reason=missing.join(", ")+(missing.length>1 ? " aren’t" : " isn’t")+" on this computer, and the repo doesn’t hold "+(missing.length>1 ? "them" : "it");
  if (process.env.ADDR_REQUIRE_DATA==="1") throw Error("This test needs data: "+reason);
  console.log("SKIP "+(process.argv[1] ?? "").split("/").pop()+": "+reason);
  return true;
}
