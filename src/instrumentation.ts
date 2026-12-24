/** Next runs this once, before the server answers anything. */
export async function register() {
  if (process.env.NEXT_RUNTIME==="nodejs") (await import("./lib/local/watch")).watch();
}
