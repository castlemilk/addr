// Scrapes a short-lived Apple MapKit satellite-tile session (accessKey + tile
// version `v`) from the public Apple Maps web client and prints it as JSON.
//
//   node scripts/apple-session.mjs [--center LAT,LON] [--timeout-ms N]
//
// Output (stdout, one JSON object; diagnostics go to stderr):
//   {"accessKey": "...", "v": "10491", "style": "7", "fetchedAt": "..."}
// The accessKey expires (the Python crawlers refresh it on HTTP 403 and
// periodically); never commit or log it — callers keep it in memory or in a
// gitignored file. APPLE_MAPS_ACCESS_KEY / APPLE_TILE_V env vars let Python
// callers bypass this script entirely when a session is already available.
//
// Uses puppeteer-core with the system Chrome, like scripts/map-shot.mjs.
// Apple Maps refuses to render without WebGL, so the SwiftShader flags below
// are load-bearing, as is a real browser user agent.
import puppeteer from "puppeteer-core";

const args = process.argv.slice(2);
const value = (flag, fallback = null) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const center = value("--center", "-37.79033,145.31259");
const timeoutMs = Number.parseInt(value("--timeout-ms", "45000"), 10);
const chromePath =
  process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const url = `https://maps.apple.com/frame?map=satellite&center=${encodeURIComponent(center)}`;

const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: "new",
  args: [
    "--no-sandbox",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--window-size=1280,900",
  ],
});

try {
  const page = await browser.newPage();
  await page.setUserAgent(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15"
  );
  await page.setViewport({ width: 1280, height: 900 });

  let session = null;
  const capture = (rawUrl) => {
    if (session) return;
    try {
      const parsed = new URL(rawUrl);
      if (parsed.hostname !== "sat-cdn.apple-mapkit.com" || parsed.pathname !== "/tile") return;
      const accessKey = parsed.searchParams.get("accessKey");
      const v = parsed.searchParams.get("v");
      if (accessKey && v) {
        session = {
          accessKey,
          v,
          style: parsed.searchParams.get("style"),
          fetchedAt: new Date().toISOString(),
        };
      }
    } catch {
      // Not a URL we can use; the map will issue a tile request shortly.
    }
  };
  page.on("request", (req) => capture(req.url()));
  page.on("response", (res) => capture(res.url()));

  await page
    .goto(url, { waitUntil: "domcontentloaded", timeout: 30000 })
    .catch((error) => console.error(`apple-session: goto: ${error.message}`));

  const deadline = Date.now() + timeoutMs;
  while (!session && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  if (!session) {
    console.error(`apple-session: no sat-cdn tile request seen within ${timeoutMs} ms`);
    process.exitCode = 1;
  } else {
    console.log(JSON.stringify(session));
  }
} finally {
  await browser.close();
}
