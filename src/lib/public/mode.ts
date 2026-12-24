/** True in a build made with ADDR_PUBLIC=1. next.config.ts writes the value into the server and the browser
 * code, so a public build stays public however it is started. */
export const publicSite=process.env.NEXT_PUBLIC_ADDR_PUBLIC==="1";

/** The same question for code that runs outside the Next build, such as the property reader and the updates command. */
export const publicMode=()=>publicSite || process.env.ADDR_PUBLIC==="1";

/** The public site reads folders of its own, so a copy beside the full data can't open that by default. */
export const dataFolder=(name:"suburbs"|"updates")=>publicMode() ? "data/public/"+name : "data/"+name;
