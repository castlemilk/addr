// Light map shell: renders the sidebar with stubbed Next/Lucide/Connect primitives and checks
// the accepted design against the strings other verify scripts pin. Static checks cover the map
// chips, the analysed-layers panel link and popup, the ?crm=1 deep link and the body font.
// Degenerate payloads (no match, non-finite metres, partial stats) must render honestly, not crash.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import ts from 'typescript';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const require = createRequire(import.meta.url);
const read = file => readFileSync(file, 'utf8');
const kebab = name => name.replace(/([a-z0-9])([A-Z])/g, '$1-$2').toLowerCase();
const lucide = new Proxy({}, { get: (_, name) => props => React.createElement('svg', { className: `lucide lucide-${kebab(String(name))} ${props?.className ?? ''}`.trim(), 'aria-hidden': 'true', 'data-icon': String(name) }) });
const load = (file, stubs = {}) => {
  const exports = {};
  const code = ts.transpileModule(read(file), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  new Function('exports', 'require', code)(exports, id => {
    if (id.endsWith('.css')) return {};
    if (id === 'next/link') return { __esModule: true, default: ({ href, children, ...rest }) => {
      delete rest.prefetch;
      return React.createElement('a', { href, ...rest }, children);
    } };
    if (id === 'next/navigation') return { usePathname: () => '/', useRouter: () => ({ push() {} }) };
    if (id === './AddrMark') return { AddrMark: () => React.createElement('svg') };
    if (id === 'lucide-react') return lucide;
    if (id in stubs) return stubs[id];
    if (/^next\/font\//.test(id)) return new Proxy({ __esModule: true }, { get: (at, name) => at[name] ?? (() => ({ variable: '', className: '' })) });
    if (id.startsWith('.') && id.endsWith('.json')) return JSON.parse(read(path.join(path.dirname(file), id)));
    // A project file the test doesn't stand in for is loaded for real, the same way.
    if (/^(@\/|\.)/.test(id)) {
      const at = id.startsWith('@/') ? path.join('src', id.slice(2)) : path.join(path.dirname(file), id);
      const found = [at, ...['.tsx', '.ts', '/index.tsx', '/index.ts'].map(end => at + end)].find(f => /\.tsx?$/.test(f) && existsSync(f));
      if (found) return load(found, stubs);
    }
    return require(id);
  });
  return exports;
};

const EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}]/u;
const sidebarSource = read('src/components/Sidebar.tsx');
const mapSource = read('src/components/MapComponent.tsx');
const pageSource = read('src/app/map/page.tsx');
const overlaySource = read('src/components/scenes/SceneMapOverlay.tsx');
const globals = read('src/app/globals.css');

// --- Sidebar: static -------------------------------------------------------------------------
assert(/import SiteHeader from "@\/components\/shell\/SiteHeader"/.test(sidebarSource), 'the map has the same menu as every public page');
assert(!EMOJI.test(sidebarSource), 'no emoji code points in Sidebar.tsx (Lucide only)');
assert(!/[✕✖×]/.test(sidebarSource), 'no typographic close glyphs in Sidebar.tsx (Lucide X)');
assert(!/\buppercase\b/.test(sidebarSource), 'no ALL-CAPS text-transform in the sidebar');
assert(!/\btracking-(wider|widest|tight|tighter)\b/.test(sidebarSource), 'no letter-spacing tracking in the sidebar');
assert(!/\bshadow-(2xl|xl|lg|md)\b/.test(sidebarSource), 'no decorative shadows in the sidebar (borders only)');
assert(!/ · |→/.test(sidebarSource), "no ' · ' joins or arrows in sidebar text");
assert(!/text-\[(?:[0-9]|10)px\]/.test(sidebarSource), 'nothing below 11 px in the sidebar');
for (const gone of ['GeoAU Offline', 'G-NAF + POI', '100% Offline', 'Jump:', 'Map Layers', 'Nearby Places', 'RBAC', '3D RELIEF', 'POIs & Places', 'G-NAF Points']) {
  assert(!sidebarSource.includes(gone), `sidebar no longer says "${gone}"`);
}
for (const kept of ['Address CRM', 'Inspect in Deep 3D Studio', 'G-NAF Rooftop Address', 'POI + G-NAF Address', 'Fallback data']) {
  assert(sidebarSource.includes(kept), `sidebar keeps the pinned string "${kept}"`);
}

// --- Sidebar: render -------------------------------------------------------------------------
const nav = load('src/components/shell/SiteHeader.tsx', { '@/lib/homes/client': { useHomeCount: () => 0 }, './AddrMark': { AddrMark: () => React.createElement('svg') } });
const matches = load('src/lib/address-matches.ts', { './address-terms': load('src/lib/address-terms.ts') });
const lookup = load('src/lib/location-lookup.ts', { './connect-client': {}, './address-matches': matches });
assert.equal(lookup.addressLabel('Unit UNIT 1 29 CAMBRIDGE ROAD'), 'Unit 1 29 CAMBRIDGE ROAD');
assert.equal(lookup.addressLabel('Unit 2 37 CAMBRIDGE ROAD'), 'Unit 2 37 CAMBRIDGE ROAD');
const hydro = load('src/components/property/HydroLayers.tsx', {
  '@/lib/design/hydro-view': {}, '@/lib/explorer/display': {}, '@/lib/property-links': {},
  '@/lib/sites/client': { selectedAddress: () => ({ chosen: { id: 29790 } }) }, '@/lib/sites/types': {},
});
const waterPanel = control => renderToStaticMarkup(React.createElement(hydro.default, { control: { toggle() {}, ...control }, assessment: {} }));
assert.match(waterPanel({ open: false }), /Water features within 150 m/);
assert.match(waterPanel({ open: true, pending: true }), /Reading water features/);
assert.match(waterPanel({ open: true, error: 'Unavailable' }), /Unavailable.*Retry/);
assert.match(waterPanel({ open: true, pinned: true }), /Use installed map/);
const elevation = load('src/lib/elevation.ts');
const controlMarks = load('src/components/property/SurveyMarks.tsx', {
  '@/lib/explorer/display': {}, '@/lib/elevation': elevation,
  '@/lib/explorer/street': load('src/lib/explorer/street.ts'),
});
const renderMarks = control => renderToStaticMarkup(React.createElement(controlMarks.MapSurveyMarks, {
  address: { id: 18, uuid: "property" }, control: { request: {}, ...control },
}));
assert.match(renderMarks({}), /unavailable for this address/);
assert.match(renderMarks({ data: { radiusM: 250, marks: [] } }), /No qualifying marks within 250 m/);
const installed = { radiusM: 250, fetched: "2026-12-14", marks: [
  { name: "Distinct mark", ufi: 5, distanceM: 1, heightAhdM: 102, heightTechnique: "UNKNOWN" },
]};
const markup = renderMarks({data:installed});
assert.match(markup, /Offset unknown/);
assert.match(markup, /href="\/explore\?address=18&amp;addressUuid=property&amp;layer=elevation&amp;markUfi=5"/);
assert.equal(controlMarks.markUfi("52351907"),52351907);
for (const invalid of [null,"0","1.9","01","23oops","+123","12345678901"]) assert.equal(controlMarks.markUfi(invalid),undefined);
assert.match(markup, /Method unknown/);
assert.match(markup, /Estimated ground<\/dt><dd>Unavailable/);
assert.match(renderMarks({data:installed,request:{ufi:6}}), /linked mark is unavailable/);
const providerModule = load('src/components/property/ServiceAreas.tsx', {
  '@/lib/explorer/display': {}, '@/lib/service-area-view': load('src/lib/service-area-view.ts'),
});
const areaPanel = control => renderToStaticMarkup(React.createElement(providerModule.MapServiceAreas, {
  control: { id: 1, mode: 'electricity', ...control },
}));
assert.match(areaPanel({}), /No verified service areas/);
const areas = {sources:[],areas:[{role:'Electricity distributor',id:7,name:'Sample',relation:'nearby'}]};
assert.match(areaPanel({data:areas}), /No match at pin/);
assert.match(areaPanel({data:areas, error:'Read error'}), /Area map unavailable.*Retry/);
assert.match(areaPanel({data:areas, pending:true}), /Loading area map/);
assert.match(areaPanel({data:areas, stale:true}), /area map has changed.*Reload property/);
const drainView = load('src/lib/stormwater-view.ts', { './geodesy':load('src/lib/geodesy.ts') });
const drainageModule = load('src/components/property/Stormwater.tsx', {
  '@/lib/explorer/display': {}, '@/lib/stormwater-view': drainView,
});
const drainPanel = control => renderToStaticMarkup(React.createElement(drainageModule.MapStormwater, {
  control: { mode:'both',...control },id:1,
}));
assert.match(drainPanel({}), /No checked City of Melbourne/);
assert.match(drainPanel({pending:true}), /Loading stormwater records/);
assert.match(drainPanel({stale:true}), /Stormwater data changed/);
const surroundingsView = load('src/lib/surroundings-view.ts', { './address-matches': matches });
const recordClient = load('src/lib/records/client.ts', {
  '../property-links': {}, '../annotations/model': load('src/lib/annotations/model.ts'),
});
const checkControls = load('src/components/records/CheckControls.tsx', {
  '../../lib/explorer/street': load('src/lib/explorer/street.ts'),
  '../../lib/fieldwork-url': load('src/lib/fieldwork-url.ts'),
  '../../lib/records/client': recordClient,
  '../../lib/records/types': load('src/lib/records/types.ts'),
});
const sidebar = load('src/components/Sidebar.tsx', {
  './community/Discuss': load('src/components/community/Discuss.tsx', {
    '@/lib/community/model': load('src/lib/community/model.ts'),
    './client': { useRead: url => url === '/api/community?count=a1' ? { data: { count: 2 } } : {} },
  }),
  './records/CheckControls': checkControls,
  '@/lib/records/client': recordClient,
  './property/PinCheck':load('src/components/property/PinCheck.tsx', {
    '@/lib/address-matches':matches, '@/lib/surroundings-view':surroundingsView,
    '@/lib/explorer/display': {mapLink:({address})=>'/map?addressUuid='+address.uuid}, '@/lib/explorer/street':load('src/lib/explorer/street.ts'),
  }),
  './property/Stormwater':drainageModule,
  './property/Surroundings':{},
  '@/lib/surroundings-view':surroundingsView,
  '@/lib/stormwater-view': drainView,
  './property/ServiceAreas':providerModule,
  './property/SurveyMarks': controlMarks,
  '@/lib/design/hydro-view': {},
  './ground/GroundView': { GroundMapControls: () => null },
  './ground/useGround': { foldedGround: () => "" },
  './property/HydroLayers': hydro,
  '@/lib/design/gauge-display': load('src/lib/design/gauge-display.ts', {
    '../explorer/display': {}, '../property-links': {}, './rainfall': {},
  }),
  '@/lib/sites/heat': load('src/lib/sites/heat.ts', {
    '../explorer/display': {}, '../explorer/street': load('src/lib/explorer/street.ts'),
  }),
  './property/GroundProfile': load('src/components/property/GroundProfile.tsx', {
    '@/lib/elevation': elevation, './GroundProfile.module.css': {},
  }),
  '@/lib/address-matches': matches,
  '@/lib/scenarios/types': load('src/lib/scenarios/types.ts', {
    '../../gen/property/v1/catalog.json': require('../src/gen/property/v1/catalog.json'),
  }),
  '@/lib/explorer/street': load('src/lib/explorer/street.ts'),
  '@/lib/location-lookup': lookup,
  '@/lib/property-layers': load('src/lib/property-layers.ts'),
  '@/lib/fieldwork-url': load('src/lib/fieldwork-url.ts'),
  '@/components/property/AddressSearch': load('src/components/property/AddressSearch.tsx', {
    '@/lib/suburbs/types': load('src/lib/suburbs/types.ts'),
    '@/lib/explorer/street': load('src/lib/explorer/street.ts'),
    '@/lib/connect-client': {}, '@/lib/location-lookup': lookup, '@/lib/address-matches': matches,
  }),
  '@/components/property/PinAddresses': load('src/components/property/PinAddresses.tsx', {
    '@/lib/explorer/street': load('src/lib/explorer/street.ts'), '@/lib/address-matches': matches,
    '@/lib/location-lookup': lookup,
  }),
  '@/components/property/PropertyHighlights': load('src/components/property/PropertyHighlights.tsx', {
    '@/lib/property-layers': load('src/lib/property-layers.ts'),
  }),
  '@/components/shell/SiteHeader': nav,
  '@/lib/connect-client': { geoClient: { getStats: async () => ({ regions: [] }), search: async () => ({ results: [] }) } },
  '@/components/scenes/HouseReviewLink': { __esModule: true, default: ({ addressId }) => React.createElement('section', { 'data-house-review-link': String(addressId) }, 'Review analysed layers') },
});
const nearby = Array.from({ length: 8 }, (_, i) => ({ id: i + 1, uuid: `p${i}`, name: `Place ${i + 1}`, category: 'cafe', lat: -37.79, lon: 145.31, distance_meters: 40 + i }));
const address = { id: 30286, uuid: 'a1', unit: null, number: '27', street: 'CAMBRIDGE ROAD', suburb: 'MOOROOLBARK', state: 'VIC', postcode: '3138', full_address: '27 CAMBRIDGE ROAD', lat: -37.79044, lon: 145.31252, distance_meters: 0.3 };
const render = (props = {}) => renderToStaticMarkup(React.createElement(sidebar.default, {
  selectedLocation: { lat: -37.79044, lon: 145.31252 },
  reverseResult: { query: { lat: -37.79044, lon: 145.31252 }, match_type: 'address_only', place: null, address, nearby_places: nearby, nearby_addresses: [], execution_time_ms: 12 },
  isLoadingReverse: false, onSelectCoordinates() {}, showPois: true, setShowPois() {}, showAddresses: false, setShowAddresses() {},
  isDarkMode: false, onToggleTheme() {}, onOpenDeep3D() {}, onOpenCrm() {}, usingFallbackGeo: false, ...props,
}));
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/\s+/g, ' ');
const count = (html, re) => (html.match(re) || []).length;

const noSelection = render({ selectedLocation: null, reverseResult: null });
const guide = noSelection.match(/<details\b[^>]*><summary\b[^>]*>How to read address and roof evidence<\/summary>([\s\S]*?)<\/details>/)?.[1];
assert.ok(guide, 'the map evidence guide renders as a native disclosure without a selection or lookup');
const terms = [...guide.matchAll(/<dt\b[^>]*>([^<]+)<\/dt>/g)].map(match => match[1]);
assert.deepEqual(terms, ['Address point', 'Land parcel', 'Building footprint', 'Roof area']);
assert.match(text(guide), /top-down area in square metres \(m²\)/);
assert.match(text(guide), /sloped surface area.*projected area and pitch of each roof face/);

let html = render();
assert.match(html, /href="\/community\?place=a1"[^>]*>.*Discuss property.*\(2\)/);
assert(!render({verifiedAddress:false}).includes('Discuss property'), 'unverified matches have no community link');
assert.match(html,/properties=1&amp;addressUuid=a1/);
const checkPanel = checks => render({checks:{active:true,...checks}});
assert.match(checkPanel({pending:true}),/Looking up shared checks/);
assert.match(checkPanel({error:"Check service unavailable"}),/Check service unavailable/);
assert.match(checkPanel({data:{fieldwork:"connected",readings:[]}}),/No checks shared/);
const check = {label:"Height",subject:"Tree",kind:"number",unit:"m",key:"tree.height",
  reviewed:{value:"4",method:"survey",observedOn:"2026-01-02",revision:2}};
assert.match(checkPanel({data:{fieldwork:"connected",readings:[check]},selected:check}),/4 m[\s\S]+no position recorded/);
let plain = text(html);
assert(/<nav[^>]*aria-label="Main"/.test(html), 'the site menu in the map header');
const currentLinks = [...html.matchAll(/<a ([^>]*aria-current="page"[^>]*)>([^<]*)<\/a>/g)].map(m => m[2]);
assert.deepEqual(currentLinks, ['Property map', 'Map'], 'the map is current in the menu and in the address tabs');
assert(html.includes('aria-label="addr home"') && !plain.includes('GeoAU Offline'), 'the nav carries the wordmark');
assert(html.includes('aria-label="Switch to dark map"') && html.includes('aria-label="Manage offline index"'), 'theme and index are labelled icon buttons');
assert.equal(count(html, /<h1[\s>]/g), 1, 'exactly one h1: the address');
assert(/<h1[^>]*title="[^"]*27 CAMBRIDGE ROAD[^"]*"[^>]*>27 Cambridge Road<\/h1>/.test(html), 'the heading reads as it does on the address\'s other tabs, with the stored address on its title');
assert(plain.includes('Mooroolbark VIC 3138'), 'locality line under the heading');
assert(plain.includes('G-NAF Rooftop Address, 0.3 m from the address point'), 'one provenance line with the pinned match label and the metres');
assert(html.includes('data-icon="MapPin"'), 'the provenance line carries the MapPin icon');
assert(plain.includes('12 ms lookup'), 'lookup time stays as a labelled count');
assert(plain.includes('Go to') && !plain.includes('Jump'), 'sentence-case Go to label');
assert(html.includes('data-house-review-link="30286"'), 'HouseReviewLink stays the primary action');
assert(/<button[^>]*>(?:(?!<\/button>).)*Address CRM(?:(?!<\/button>).)*<\/button>/s.test(html), 'Address CRM button text kept');
assert(/<button[^>]*>(?:(?!<\/button>).)*Inspect in Deep 3D Studio(?:(?!<\/button>).)*<\/button>/s.test(html), 'Deep 3D Studio button text kept');
assert(/font-mono[^>]*>[^<]*<span>-37\.790440, 145\.312520<\/span>/.test(html) || /-37\.790440, 145\.312520/.test(plain), 'coordinates remain visible');
assert(plain.includes('Copy'), 'coordinates keep the Copy action');
assert(html.includes('href="/explore?address=30286&amp;addressUuid=a1"'), 'default explorer link keeps the exact address and source');
assert(!html.includes('Nature strip'), 'a missing frontage adds no disabled layer');
assert(!html.includes('view=scenarios'), 'the map offers scenarios only with ground evidence');
const offSite = render({ propertyMapping: {
  status:'address_point_outside', pinCheck:{relation:'outside',edgeDistanceM:14.12},
  propertyIds:['VIC:1'],pinCount:1,buildingCount:0,outlines:{type:'FeatureCollection',features:[]},sources:[],
} });
assert.match(offSite,/14.1 m outside the registered site/);
assert.doesNotMatch(offSite,/its pin falls outside|View Vicmap pin/);
assert.doesNotMatch(html,/data-pin-check/);
const pinPair = nearby => render({ propertyMapping: {
  status:'address_point_outside', pinCheck:{relation:'outside',edgeDistanceM:14.12,
    vicmapAlternative:{address:{id:5,uuid:'vicmap-addr-5'},separationM:25,edgeDistanceM:9.4,nearby}},
  propertyIds:['VIC:1'],pinCount:1,buildingCount:0,outlines:{type:'FeatureCollection',features:[]},sources:[],
} });
assert.match(pinPair(),/9.40 m inside the site/);
assert.doesNotMatch(pinPair(),/data-pin-search/);
const pair = pinPair({radiusM:120,version:'test',localOnly:['tr_road.20'],shared:[],vicmapOnly:['parcel_view.20']});
assert.match(pair,/0 records in both searches/);
assert.match(pair,/Local pin 1 · Vicmap pin 1/);
const withGround = render({ propertyMapping: {
  status: 'one_building_candidate', propertyIds: ['VIC:1'], pinCount: 1, buildingCount: 1,
  outlines: { type: 'FeatureCollection', features: [] }, sources: [], elevation: { grade: 9.7 },
} });
const scenario = withGround.match(/href="([^"]*view=scenarios[^"]*)"/)?.[1];
assert(scenario, 'mapped ground links to the scenario view');
assert.deepEqual(Object.fromEntries(new URL(scenario.replaceAll('&amp;', '&'), 'http://localhost').searchParams), {
  address: '30286', addressUuid: 'a1', view: 'scenarios', scenario: 'flood',
});
assert(/<h2[^>]*>(?:(?!<\/h2>).)*Map layers(?:(?!<\/h2>).)*<\/h2>/s.test(html), 'Map layers is an h2');
assert.equal(count(html, /<input type="checkbox"/g), 2, 'two native layer checkboxes');
assert(/<input type="checkbox" checked=""[^>]*\/>(?:(?!<\/label>).)*Places<\/label>/s.test(html), 'Places checkbox reflects the on state');
assert(/<input type="checkbox"(?! checked)[^>]*\/>(?:(?!<\/label>).)*Address points<\/label>/s.test(html), 'Address points checkbox reflects the off state');
assert(html.includes('bg-amber-500') && html.includes('bg-emerald-500'), 'amber/green layer dots stay beside their labels');
assert(/<h2[^>]*>Nearby places \(8\)<\/h2>/.test(html), 'Nearby places heading with the count');
assert(!EMOJI.test(html), 'no emoji in the rendered sidebar');
assert(!/uppercase/.test(html), 'no uppercase class in the rendered sidebar');
assert(!plain.includes('Fallback data'), 'fallback badge only when the fallback served the lookup');

html = render({ usingFallbackGeo: true });
assert(text(html).includes('Fallback data'), 'fallback badge keeps its pinned text');

html = render({ reverseResult: { query: { lat: 0, lon: 0 }, match_type: 'poi_and_address', place: { id: 9, uuid: 'x', name: 'LKPT Fitness', category: 'gym', brand: null, address_text: '1 Main St', suburb: null, state: null, postcode: null, lat: 0, lon: 0, phone: '03 9000 0000', website: 'https://example.com', confidence: null, distance_meters: 4 }, address: { ...address, distance_meters: 12 }, nearby_places: [], nearby_addresses: [], execution_time_ms: 3 } });
plain = text(html);
assert.equal(count(html, /<h1[\s>]/g), 1, 'still one h1 when a place is matched');
assert(/<h1[^>]*>27 Cambridge Road<\/h1>/.test(html) && /<h2[^>]*>LKPT Fitness<\/h2>/.test(html), 'address stays the h1; the place is an h2');
assert(html.indexOf('<h1') < html.indexOf('<h2'), 'the address heading comes before the place heading');
assert(plain.includes('POI + G-NAF Address, 12 m from the address point'), 'the joined-match label stays pinned for the live/poi-join checks');
assert(plain.includes('4.0 m from the pin'), 'place distance names its reference');

html = render({ reverseResult: null, isLoadingReverse: true });
plain = text(html);
assert.equal(count(html, /<h1[\s>]/g), 0, 'no heading before an address is read');
assert(plain.includes('Finding the nearest registered address'), 'loading state names what is being read');

html = render({ reverseResult: { query: { lat: 0, lon: 0 }, match_type: 'address_only', place: null, address: null, nearby_places: [], nearby_addresses: [], execution_time_ms: 2 } });
assert(text(html).includes('No registered address point within 300 m of the pin'), 'empty state names the missing source and radius');

html = render({ isDarkMode: true });
assert(/<nav[^>]*aria-label="Main"/.test(html) && html.includes('aria-label="Switch to light map"'), 'dark map keeps the nav and a labelled toggle');

// --- Sidebar: degenerate payloads --------------------------------------------------------------
const empty = { query: { lat: 0, lon: 0 }, place: null, address: null, nearby_places: [], nearby_addresses: [], execution_time_ms: 2 };
const units = [14, 13, 12, 11, 10, 9, 2].map(id => ({ id, uuid: String(id), full_address: `Unit UNIT ${id} 1 ROAD, Melbourne` }));
html = render({ reverseResult: { ...empty, match_type: 'approximate' }, sharedPin: { count: units.length, options: units } });
assert(html.includes('7 addresses share this point') && html.includes('Filter addresses at this point'));
assert(html.includes('1–6 of 7') && !html.includes('Unit 14 1 ROAD'));
assert(html.indexOf('Unit 2 1 ROAD') < html.indexOf('Unit 10 1 ROAD') && !html.includes('Unit UNIT'));
assert(!html.includes('data-house-review-link'), 'a shared pin has no implied property analysis');
assert(!html.includes('Explore property data'), 'choose a unit before opening property data');
assert(!html.includes('Discuss property'), 'choose a unit before opening its discussion');
for (const match_type of ['none', 'approximate']) {
  html = render({ reverseResult: { ...empty, match_type } });
  plain = text(html);
  assert.equal(count(html, /<h1[\s>]/g), 0, `${match_type}: no h1 without an address`);
  assert(plain.includes('No registered address point within 300 m of the pin'), `${match_type}: the empty state names the missing source`);
  assert(!/Nearest map point|G-NAF Rooftop Address|POI/.test(plain), `${match_type}: no match label is claimed when nothing matched`);
  assert(!html.includes('data-icon="MapPin"'), `${match_type}: no provenance pin beside the empty state`);
  assert(plain.includes('2 ms lookup'), `${match_type}: the lookup time is still reported`);
}
html = render({ reverseResult: { ...empty, match_type: 'address_only', address: { ...address, distance_meters: Number.NaN }, execution_time_ms: Number.NaN } });
plain = text(html);
assert(plain.includes('G-NAF Rooftop Address') && !plain.includes('NaN'), 'a non-finite address distance drops the metres, never prints NaN');
const noDistancePlace = { id: 9, uuid: 'x', name: 'LKPT Fitness', category: null, brand: null, address_text: null, suburb: null, state: null, postcode: null, lat: 0, lon: 0, phone: null, website: null, confidence: null, distance_meters: Number.NaN };
html = render({ reverseResult: { ...empty, match_type: 'poi_and_address', address, place: noDistancePlace, nearby_places: [{ ...nearby[0], distance_meters: undefined }] } });
plain = text(html);
assert(!plain.includes('NaN') && !plain.includes('undefined'), 'non-finite place and nearby distances render nothing');
assert(/<h2[^>]*>Nearby places \(1\)<\/h2>/.test(html) && /<h2[^>]*>LKPT Fitness<\/h2>/.test(html), 'the place and nearby headings survive missing distances');
html = render({ isLoadingReverse: true });
assert(/<section aria-label="Selected address" aria-busy="true"/.test(html) && /<h1[^>]*>27 Cambridge Road<\/h1>/.test(html), 'a re-lookup keeps the last address visible and marks the card busy');
assert.equal(sidebar.formatCount(undefined), '…', 'missing counts show a placeholder');
assert.equal(sidebar.formatCount(Number.NaN), '…', 'non-finite counts show a placeholder');
assert.equal(sidebar.formatCount(1234).replace(/\D/g, ''), '1234', 'counts format as numbers');
assert(sidebarSource.includes('formatCount(stats?.placeCount)'), 'the footer uses the crash-safe count formatter');

// --- Map chips -------------------------------------------------------------------------------
const chips = mapSource.slice(mapSource.indexOf('Quick Category Filter Chips'), mapSource.indexOf('CRM boundary drawing hint'));
assert(chips.length > 200, 'found the chip block');
assert(!EMOJI.test(chips), 'no emoji in the map chip labels');
for (const icon of ['Utensils', 'Coffee', 'ShoppingBag', 'Trees', 'MapPin']) {
  assert(chips.includes(`icon: ${icon}`), `chip block uses the ${icon} Lucide icon`);
  assert(new RegExp(`\\b${icon}\\b`).test(mapSource.slice(0, mapSource.indexOf('} from "lucide-react"'))), `${icon} is imported from lucide-react`);
}
for (const label of ['Restaurants', 'Cafes', 'Shopping', 'Parks', 'Mooroolbark', 'Melbourne']) assert(chips.includes(`label: "${label}"`), `chip label "${label}" kept`);
assert(chips.includes('filter: "restaurant"') && chips.includes('filter: "cafe"') && chips.includes('filter: "shop"') && chips.includes('filter: "park"'), 'chip filters unchanged');

// --- Analysed layers panel ---------------------------------------------------------------------
assert(/<a href="\/scenes\/processing"[^>]*>Open processing<\/a>/.test(overlaySource), 'processing link reads Open processing with the same href');
assert(!/→/.test(overlaySource.slice(overlaySource.indexOf('return <details'))), 'no arrows in the panel JSX');
assert(!/text-\[(?:[0-9]|10)px\]/.test(overlaySource), 'nothing below 11 px in the panel');
assert(!/` · `|" · "| · \$\{/.test(overlaySource.slice(overlaySource.indexOf('return <details'))), "no ' · ' joins in the panel JSX");
assert(overlaySource.includes('Heights are model estimates'), 'heights are labelled as model estimates');
const popup = overlaySource.slice(overlaySource.indexOf('const select ='), overlaySource.indexOf('map.on("click", select)'));
assert(popup.length > 100 && !/→| · /.test(popup), 'the map popup uses sentences, no glyph arrows or mid-dot joins');
assert(popup.includes('"Review this object"'), 'popup link text kept without the arrow');
assert(popup.includes('var(--font-geist-sans)'), 'the map popup text renders in Geist');
assert(popup.includes('String(p.status ?? "")'), 'a popup feature without a status does not throw');

// --- Deep link + font --------------------------------------------------------------------------
assert(/params\.get\("crm"\) === "1"/.test(pageSource), 'page reads ?crm=1 like studio=1 / selectScene=1');
assert(/finally \{[\s\S]{0,400}crmDeepLink\.current = false/.test(pageSource), 'a failed or empty lookup consumes the ?crm=1 deep link so a later click never opens the panel');
assert(/if \(!address \|\| isDistrictAddress\(address\.uuid\) \|\| !Number\.isFinite\(address\.id\)\) return;/.test(pageSource), 'the deep link only opens the CRM for an address with a usable id');
assert(!/•|Connect-Go|reverse-geocode|Loading Offline Map Engine/.test(pageSource), 'map badge and loading copy are plain sentences that name the job');
const verifySource = read('scripts/verify-map-shell.mjs');
const menuName = /<nav[^>]*aria-label="([^"]+)"/.exec(read('src/components/shell/SiteHeader.tsx'))?.[1];
assert(menuName, 'the menu has a name');
assert(verifySource.includes(`.filter(a => !a.closest('nav[aria-label="${menuName}"]'))`), "verify-map-shell excludes the nav's own Processing link from the Open processing check");
assert(/body\s*\{[^}]*font-family:\s*var\(--font-geist-sans\),\s*system-ui,\s*sans-serif;/s.test(globals), 'body uses Geist with system fallback');
console.log('Sidebar copy: light nav row, single address h1, provenance line, degenerate payloads, native layer checkboxes, Lucide chips, Open processing link and popup, ?crm=1 and Geist body passed.');
