// Renders the shared footer and draws its street with a recording canvas. Checks that every
// link has a page, that the picture stays finite through a whole day, and the sun's range.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import ts from 'typescript';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const require = createRequire(import.meta.url);
const load = (file, stubs = {}) => {
  const exports = {};
  const code = ts.transpileModule(readFileSync(file, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  new Function('exports', 'require', code)(exports, id => {
    if (stubs[id]) return stubs[id];
    if (id.endsWith('.css')) return { __esModule: true, default: {} };
    return require(id);
  });
  return exports;
};
const Icon = () => React.createElement('svg');
const { default: SiteFooter } = load('src/components/shell/SiteFooter.tsx', {
  'next/link': { __esModule: true, default: ({ href, children, prefetch, ...rest }) => React.createElement('a', { href, 'data-prefetch': String(prefetch), ...rest }, children) },
  'lucide-react': { Pause: Icon, Play: Icon },
  '@/lib/fieldwork-url': { FIELDWORK_URL: 'https://fieldwork.example' },
  '@/lib/council/links': load('src/lib/council/links.ts'),
  '@/lib/daylight-fonts': { daylightFonts: 'fonts' },
  '@/lib/homes/client': { useHomeCount: () => 1 },
  './AddrMark': load('src/components/shell/AddrMark.tsx'),
  './Company': load('src/components/shell/Company.tsx', { 'lucide-react': { ArrowUpRight: Icon } }),
});

const html = renderToStaticMarkup(React.createElement(SiteFooter));
const parts = names => names.map(name => `src/components/landing/${name}.tsx`)
  .map(file => readFileSync(file, 'utf8')).join('\n');
const sections = { '/': parts(['Platform']), '/everything': parts(['Tour', 'StudioShowcase']) };
const links = [...html.matchAll(/<a [^>]*href="([^"]+)"/g)].map(m => m[1].replaceAll('&amp;', '&'));
assert.equal(new Set(links).size, links.length, 'no link appears twice');
for (const href of links.filter(href => href.startsWith('/'))) {
  const { pathname, hash } = new URL(href, 'https://addr.example');
  const route = pathname === '/' ? '' : pathname.replace(/^\/suburbs\/[a-z]+\/[^/]+/, '/suburbs/[state]/[slug]');
  assert(existsSync(`src/app${route}/page.tsx`), `${href} has a page`);
  if (hash) assert(sections[pathname].includes(`id="${hash.slice(1)}"`), `${href} has a section there`);
}
for (const href of ['/suburbs', '/community', '/map', '/explore?view=area', '/#search']) assert(links.includes(href), `${href} stays in the footer`);
assert(!/data-prefetch="(?!false)/.test(html.replace(/<a [^>]*aria-label="addr home"[^>]*>/, '')), 'the footer prefetches nothing');
assert(html.includes('<canvas aria-hidden="true">') && html.includes('aria-label="Pause the footer picture"') && html.includes('aria-label="Hour of the day"'), 'keyboard controls');

assert.match(html, /<a [^>]*href="https:\/\/beneb\.systems"[^>]*><span>A <b>Beneb<\/b> company<\/span>/, 'the footer says who makes addr');

const own = renderToStaticMarkup(React.createElement(SiteFooter, { onFindAddress: () => {} }));
assert(own.includes('href="#search"') && !own.includes('href="/#search"'), 'the home page keeps its own address link');

const simulate = load('src/lib/scenarios/simulate.ts', { './grid': {}, '../sun': load('src/lib/sun.ts') });
const shapes = JSON.parse(readFileSync('src/lib/footer/shapes.json', 'utf8'));
const street = load('src/lib/footer/street.ts', { '../scenarios/simulate': simulate, './shapes.json': { __esModule: true, default: shapes } });
let calls = 0;
const context = () => new Proxy({}, {
  get: (_, name) => (...args) => {
    calls++;
    for (const value of args) if (typeof value === 'number') assert(Number.isFinite(value), `${String(name)} gets finite numbers`);
    if (/Gradient$/.test(String(name))) return { addColorStop: (at, colour) => {
      assert(at >= 0 && at <= 1 && !colour.includes('NaN'), 'gradient stop');
    } };
  },
  set: (_, name, value) => {
    assert(!String(value).includes('NaN'), `${String(name)} is valid`);
    return true;
  },
});
const layer = (width, height) => ({ width, height, getContext: context });
for (const [width, height, top] of [[1440, 790, 330], [390, 1240, 900]]) {
  const draw = street.createStreet(layer), screen = context();
  for (let hour = 0; hour < 24; hour += .5) draw(screen, { width, height, top, hour, time: hour * 40, pan: .5, ratio: 1 });
}
assert(calls > 10000, 'the street draws');

const { span } = load('src/lib/footer/picture.ts', { './street': street });
const [dawn, dusk] = span(false), [night, end] = span(true);
assert(dawn > 5 && dawn < 7 && dusk > 20 && dusk < 21.5, `day runs ${dawn.toFixed(1)} to ${dusk.toFixed(1)}`);
assert(night > dusk && end > 24, 'night runs from dusk past midnight');
console.log(`Site footer: ${links.length} links with pages, keyboard controls, and a street that draws through a whole day.`);
