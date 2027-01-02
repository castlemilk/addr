import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { buildSync } from 'esbuild';
import puppeteer from 'puppeteer-core';
import { graphicsArgs, mapReady } from './browser-graphics.mjs';

const compiled = buildSync({
  stdin: {
    contents:
      'export { getDb, getAddressById, addressesAtPin } from "./src/lib/geo-engine"; export {findAddressRoof} from "./src/lib/address-roofs";',
    resolveDir: process.cwd(),
  },
  platform: 'node',
  format: 'cjs',
  bundle: true,
  write: false,
}).outputFiles[0].text;
const mod = { exports: {} };
new Function('require', 'module', 'exports', compiled)(createRequire(import.meta.url), mod, mod.exports);
const { getDb, getAddressById, addressesAtPin, findAddressRoof } = mod.exports;
const source = getDb();
const registered = source.prepare('SELECT id,full_address,uuid FROM addresses ORDER BY id').all();
for (const row of registered) {
  const selected = getAddressById(row.id);
  assert.equal(selected?.uuid, row.uuid);
  assert.equal(selected.full_address, row.full_address);
  assert.equal(getAddressById(row.uuid)?.id, row.id);
}
const pins =
  source.prepare('SELECT count(*) AS n FROM (SELECT lat,lon FROM addresses GROUP BY lat,lon)').get().n;
const target = getAddressById(2028);
const peer = getAddressById(2027);
const count = addressesAtPin(target).count;
assert(count > 1 && target.lon === peer.lon && target.lat === peer.lat);
const examples = [peer, target].map((a) => ({
  address_id: a.id,
  address_point: a,
  area_m2: 100,
  full_address: a.full_address,
}));
assert.equal(findAddressRoof(examples, target.lon, target.lat, 20, target.id)?.record.address_id, target.id);
assert.equal(findAddressRoof([examples[0]], target.lon, target.lat, 20, target.id), null);
console.log(
  `Exact address selection: ${registered.length}/${registered.length}, across ${pins} distinct pins. ${count} addresses share the Docklands example pin.`,
);
const base = process.env.APP_URL || 'http://127.0.0.1:3008';
// When the geo service is slow the map falls back to the local R-tree.
// Applying its LIMIT before ranking can omit the entire selected building.
const limit = Math.min(count, 60);
const nearest = await fetch(`${base}/api/nearby?lat=${target.lat}&lon=${target.lon}&radius=500&limit=${limit}`);
assert(nearest.ok, 'local nearby lookup');
const nearby = await nearest.json();
assert.equal(nearby.addresses.length, limit);
assert(nearby.addresses.every(row => row.lat === target.lat && row.lon === target.lon));
for (const list of [nearby.places, nearby.addresses]) {
  assert(list.every((row, i) => row.distance_meters <= 500 && (i === 0 || row.distance_meters >= list[i - 1].distance_meters)));
}
const reindexed = await fetch(`${base}/api/address?address=${peer.id}&addressUuid=${target.uuid}`);
const direct = await reindexed.json();
assert.equal(direct.address?.id, target.id);
assert(direct.pin.options.length <= 6, 'direct unit links do not download all neighbours');
const allUnits = await (await fetch(`${base}/api/address?address=${target.id}&units=all`)).json();
const atPoint = source.prepare('SELECT id FROM addresses WHERE lat=? AND lon=?').all(target.lat, target.lon);
assert.deepEqual(new Set(allUnits.pin.options.map(row => row.id)), new Set(atPoint.map(row => row.id)));
assert.equal((await fetch(`${base}/api/address?address=${peer.id}&addressUuid=missing-record`)).status, 404);
for (const [value, status] of [['invalid', 400], ['9999999999999', 404], ['29790', 200], ['7', 200]]) {
  const r = await fetch(`${base}/api/address?address=${value}`);
  assert.equal(r.status, status);
  if (status === 200) {
    const body = await r.json();
    assert.equal(body.address.id, Number(value));
    assert(body.mapping.sources.some((s) => s.provider.includes(value === '7' ? 'NSW' : 'VIC')));
    assert(body.mapping.outlines.features.some((f) => f.properties.role === 'property'));
  }
}
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  args: ['--no-sandbox', ...graphicsArgs()],
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1350, height: 880 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  // A verified multi-unit address remains selectable when both nearby
  // services are unavailable. Leave address and reverse lookups untouched.
  const blockNearby = request => {
    const url = new URL(request.url());
    if (url.pathname.endsWith('/geo.v1.GeoService/GetNearby') || url.pathname === '/api/nearby') {
      void request.abort();
    } else {
      void request.continue();
    }
  };
  await page.setRequestInterception(true);
  page.on('request', blockNearby);
  const heading = (value) =>
    page.waitForFunction(
      (t) => {
        const heading = document.querySelector('.address-top h1, [aria-label="Selected address"] h1');
        return heading && (heading.title || heading.textContent) === t;
      },
      { timeout: 35000 },
      value,
    );
  await page.goto(`${base}/?lat=${peer.lat}&lon=${peer.lon}`, { waitUntil: 'domcontentloaded' });
  await heading(`${count} addresses share this point`);
  const filter = 'input[aria-label="Filter addresses at this point"]';
  await page.click('[aria-label="Next addresses"]');
  assert.match(await page.$eval('.pin-pages [role=status]', el => el.innerText), /^7–12 of /);
  await page.click('[aria-label="Previous addresses"]');
  await page.type(filter, '1309');
  await page.keyboard.press('Enter');
  assert.equal(await page.$$eval('.pin-addresses li', rows => rows.length), 2, 'matching unit numbers on two streets require a choice');
  await page.type(filter, '/241');
  await page.keyboard.press('Enter');
  await heading(peer.full_address);
  const sharedMarker = '.custom-address-marker[data-shared]:not([inert])';
  await page.waitForFunction(() => document.body.innerText.includes('Nearby places and address points could not be loaded.'));
  await page.waitForSelector(sharedMarker, { visible: true, timeout: 60000 });
  assert.equal(await page.$$eval(sharedMarker, markers => markers.length), 1, 'one address button for the shared pin');
  await page.setRequestInterception(false);
  page.off('request', blockNearby);
  await page.focus(sharedMarker);
  await page.keyboard.press('Enter');
  await heading(`${count} addresses share this point`);
  if (process.env.SHOT_DIR) {
    mkdirSync(process.env.SHOT_DIR, { recursive: true });
    await page.waitForFunction(mapReady, {}, { property: false });
    await page.screenshot({ path: path.join(process.env.SHOT_DIR, 'units.png') });
  }
  console.log('Nearby results are ranked before limiting. The unit picker also works with both nearby services offline.');
  await page.type('input[role="combobox"]', '2702 231 Harbour Esplanade');
  const choice = await page.waitForSelector('[role="listbox"][aria-busy="false"] [role="option"]', { visible: true });
  assert.equal(await choice.evaluate(el => el.innerText.split('\n')[0]), 'Unit 2702 231 HARBOUR ESPLANADE');
  await choice.click();
  await heading(target.full_address);
  await page.waitForFunction(
    (id, uuid) => {
      const params = new URL(location.href).searchParams;
      return params.get('address') === String(id) && params.get('addressUuid') === uuid;
    },
    {},
    target.id, target.uuid,
  );
  await page.reload({ waitUntil: 'domcontentloaded' });
  await heading(target.full_address);
  await page.click('button::-p-text(Inspect in Deep 3D Studio)');
  await page.waitForFunction(() => document.body.textContent.includes('This address has no extracted 3D roof record.'), { timeout: 35000 });
  await page.goto(`${base}/?address=29790`, { waitUntil: 'domcontentloaded' });
  await heading(getAddressById(29790).full_address);
  const { mapping } = await (await fetch(`${base}/api/address?address=29790`)).json();
  const { minScene, maxScene } = mapping.canopy;
  assert(minScene && maxScene && minScene !== maxScene);
  await page.waitForFunction((scenes) => {
    const links = [...document.querySelectorAll('[aria-label="Property mapping"] a[href*="/scenes?"]')]
      .map((a) => new URL(a.href).searchParams.get('scene'));
    return scenes.every((scene) => links.includes(scene));
  }, {}, [minScene, maxScene, mapping.canopy.scene]);
  try {
    await page.waitForFunction(async () => {
      const map = window.__addrMap, source = map?.getSource('selected-property-evidence');
      const data = await source?.getData();
      return map?.getLayer('selected-property-lines') &&
        ['property', 'building', 'canopy'].every((role) =>
          data?.features?.some((f) => f.properties.role === role)
        );
    }, { timeout: 35000 });
  } catch (error) {
    console.error(
      'Property overlay diagnostic',
      await page.evaluate(async () => {
        const map = window.__addrMap;
        const source = map?.getSource('selected-property-evidence');
        const data = await source?.getData();
        return {
          map: Boolean(map),
          style: Boolean(map?.getStyle()),
          layer: Boolean(map?.getLayer('selected-property-lines')),
          roles: data?.features?.map((f) => f.properties.role),
          heading: document.querySelector('.address-top h1, [aria-label="Selected address"] h1')?.textContent,
        };
      }),
      errors,
    );
    throw error;
  }
  // Nearby pins can be closer than the minimum click target. Choose a record
  // from a group using the keyboard and verify its identity against the register.
  const group = '.custom-address-marker[data-count]:not([inert])';
  await page.waitForSelector(group, { visible: true, timeout: 60000 });
  await page.focus(group);
  await page.keyboard.press('Enter');
  const choices = '.nearby-choices[open] li button';
  await page.waitForSelector(choices);
  const countInGroup = await page.$eval(group, b => Number(b.dataset.count));
  assert(countInGroup > 1);
  assert.equal(await page.$$eval(choices, nodes => nodes.length), countInGroup);
  await page.keyboard.press('Escape');
  await page.waitForSelector('.nearby-choices[open]', { hidden: true });
  assert.equal(await page.$eval(group, el => el === document.activeElement), true, 'focus returns to the group');
  await page.keyboard.press('Enter');
  await page.waitForSelector(choices);
  await page.keyboard.press('Tab');
  const label = await page.$eval(choices, el => el === document.activeElement && el.textContent);
  const record = registered.find(row => row.full_address.replace(/^Unit\s+Unit\s+/i, 'Unit ') === label);
  assert(record, `the first nearby choice is a registered address: ${label}`);
  await page.keyboard.press('Enter');
  await heading(record.full_address);
  await page.waitForFunction(uuid => new URL(location.href).searchParams.get('addressUuid') === uuid, {}, record.uuid);
  console.log('Grouped map pins support keyboard selection, exact address identity and focus restoration.');
  assert.deepEqual(errors, []);
  console.log(
    'Browser verified two distinct units at one pin, a stable link after reload, a missing 3D roof for the exact unit, and the property, building and comparable canopy scans for 27 Cambridge Road.',
  );
} finally {
  await browser.close();
}
