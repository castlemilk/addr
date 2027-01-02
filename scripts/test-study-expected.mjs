// The browser checks read private study values from a local file and can't pass without it. All numbers are invented.
import assert from "node:assert/strict";
import { mkdtempSync,rmSync,writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { studyExpected } from "./study-expected.mjs";

const dir=mkdtempSync(path.join(tmpdir(),"addr-study-")),file=path.join(dir,"expected.json"),study="a".repeat(64);
const write=data=>writeFileSync(file,JSON.stringify(data));
const data={study,site:{studyM2:11,commonM2:7.3,eitherM2:1234.6,studyBuildingM2:0},selections:{lotOnly:5,worked:21,boundary:1}};
process.env.ADDR_STUDY_EXPECTED=file;
try {
  assert.throws(()=>studyExpected(study),/installed but .* is missing/);
  write(data);
  assert.deepEqual(studyExpected(study),{site:["11 m²","7.3 m²","1,234.6 m²"],worked:21});
  assert.throws(()=>studyExpected("b".repeat(64)),/different flood study release/);
  write({...data,site:{studyM2:11}});
  assert.throws(()=>studyExpected(study),/incomplete/);
  write({study});
  assert.throws(()=>studyExpected(study),/incomplete/);
  console.log("Private study values are required, matched to their release and printed as the page prints them");
} finally { rmSync(dir,{recursive:true,force:true}); }
