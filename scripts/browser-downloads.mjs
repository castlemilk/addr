import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";

// Chrome creates a placeholder before a download completes. Wait for the
// specific transfer we started, even when several exports share a suffix.
export async function browserDownloads(browser, directory, timeout) {
  const session = await browser.target().createCDPSession();
  await session.send("Browser.setDownloadBehavior",{
    behavior:"allow", downloadPath:directory, eventsEnabled:true,
  });
  return async (expected, trigger)=>{
    const finished = Promise.withResolvers();
    let started;
    const begin = event=>{ started ??= event; };
    const progress = event=>{
      if (event.guid===started?.guid && event.state!=="inProgress") finished.resolve(event);
    };
    session.on("Browser.downloadWillBegin",begin);
    session.on("Browser.downloadProgress",progress);
    const timer = setTimeout(()=>finished.resolve({state:"timeout"}),timeout);
    try {
      await trigger();
      const result = await finished.promise;
      assert.equal(result.state,"completed","Download failed for "+expected+" ("+result.state+")");
      const name = started.suggestedFilename;
      if (typeof expected==="string") assert.equal(name,expected);
      else assert.match(name,expected);
      const bytes = readFileSync(result.filePath || path.join(directory,path.basename(name)));
      assert.ok(bytes.length>0,"Empty download "+name);
      if (result.receivedBytes>0) assert.equal(bytes.length,result.receivedBytes,name);
      return bytes.toString("utf8");
    } finally {
      clearTimeout(timer);
      session.off("Browser.downloadWillBegin",begin);
      session.off("Browser.downloadProgress",progress);
    }
  };
}
