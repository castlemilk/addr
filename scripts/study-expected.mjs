// The browser checks' view of the private flood study values. The file stays on this computer:
// scripts/ml/study_expected.py records it and explains why it is never committed.
import assert from "node:assert/strict";
import { existsSync,readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const file=()=>process.env.ADDR_STUDY_EXPECTED||fileURLToPath(new URL("../data/property-register/flood-study-expected.json",import.meta.url));

/** Square metres as FloodMeasures prints them. */
const metres=value=>value.toLocaleString("en-AU",{maximumFractionDigits:1})+" m²";

/** Text for the reference site and the worked search count. Fails when the study is installed and the file isn't. */
export function studyExpected(study) {
  const path=file();
  assert(existsSync(path),"The flood study is installed but "+path+" is missing. Record it with: python -m scripts.ml.study_expected --record");
  const data=JSON.parse(readFileSync(path,"utf8"));
  assert.equal(data.study,study,path+" was recorded from a different flood study release");
  const {studyM2,commonM2,eitherM2}=data.site ?? {},worked=data.selections?.worked;
  for (const value of [studyM2,commonM2,eitherM2,worked]) assert(Number.isFinite(value),path+" is incomplete. Record it again.");
  return {site:[studyM2,commonM2,eitherM2].map(metres),worked};
}
