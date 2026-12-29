/** More than this many wrong and something is broken, not slow. */
const MOST=40;
/** Opens every screen, `at` of them together, then looks again at the wrong ones with nothing else open. A page can stop drawing while Chrome
 * photographs another, so only what is wrong both times counts. What was wrong the first time stays in `first`. */
export async function looks(jobs,open,at=3) {
  const waiting=[...jobs],done=[];
  await Promise.all(Array.from({length:at},async ()=>{for (let job;(job=waiting.shift());) done.push({job,result:await open(job)});}));
  const wrong=done.filter(({result})=>result.faults.length);
  if (wrong.length && wrong.length<=MOST) {
    console.log("\nLooking again at "+wrong.length+", one at a time.");
    for (const one of wrong) one.result={...await open(one.job),first:one.result.faults};
  }
  return done.map(({result})=>result);
}
