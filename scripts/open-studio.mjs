// Resolve the selected property and the actual imagery request before capturing.
// A site without a roof still has a valid imagery view. A missing renderer does not.
export async function openStudio(page, appUrl, lat, lon) {
  const url = new URL("/map", appUrl);
  url.search = new URLSearchParams({ lat: String(lat), lon: String(lon), studio: "1" }).toString();
  await page.goto(url.href, { waitUntil: "domcontentloaded", timeout: 120000 });
  const view = 'dialog.studio[open] .studio-view[aria-busy="false"]';
  await page.waitForSelector(view, { visible: true, timeout: 120000 });
  if (await page.$(view + " .studio-failure")) throw new Error("Studio needs WebGL to render the property");
  // The on-demand renderer schedules its next frame when the aerial texture changes.
  await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
  const canvas = await page.$(view + " canvas");
  if (!canvas) throw new Error("Studio canvas not found");
  return canvas;
}
