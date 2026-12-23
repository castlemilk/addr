// Renders the app shell with stubbed Next primitives and checks both menus. The public map keeps five
// workspaces in order. The workbench carries Fieldwork's menu. Each marks exactly the current workspace,
// takes href overrides, and wires the page's navigation guard to every link.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import ts from 'typescript';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const require = createRequire(import.meta.url);
let pathname = '/map';
const load = (file, extra = {}) => {
  const exports = {};
  const code = ts.transpileModule(readFileSync(file, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  new Function('exports', 'require', code)(exports, id => {
    if (id.endsWith('.css')) return {};
    if (id === 'next/link') return { __esModule: true, default: ({ href, children, onClick, ...rest }) => React.createElement('a', { href, 'data-guarded': onClick ? 'yes' : 'no', ...rest }, children) };
    if (id === 'next/navigation') return { usePathname: () => pathname };
    if (id === './AddrMark') return { AddrMark: () => React.createElement('svg') };
    if (id === 'lucide-react') return new Proxy({}, { get: () => () => React.createElement('svg') });
    if (id === '@/lib/annotations/admin-views') return load('src/lib/annotations/admin-views.ts');
    if (id === '@/components/annotations/admin/menu') return load('src/components/annotations/admin/menu.ts');
    if (id === './WorkbenchNav') return extra.nav;
    return require(id);
  });
  return exports;
};
const nav = load('src/components/shell/WorkbenchNav.tsx');
const header = load('src/components/shell/WorkbenchHeader.tsx', { nav });

const links = html => [...html.matchAll(/<a ([^>]*)>([^<]*)<\/a>/g)].map(m => ({ attrs: m[1], text: m[2] }));
const current = html => links(html).filter(l => l.attrs.includes('aria-current="page"')).map(l => l.text);

let html = renderToStaticMarkup(React.createElement(nav.WorkbenchNav));
assert.deepEqual(links(html).map(l => l.text), ['Map', 'Scene review', 'Review queues', 'Processing', 'Training'], 'five workspaces in nav order');
assert.deepEqual(current(html), ['Map'], 'the map is current at /map');
assert(html.includes('aria-label="Workspaces"') && html.includes('aria-label="addr home"') && html.includes('href="/"') && links(html)[0].attrs.includes('href="/map"'), 'nav landmark and wordmark');
assert(links(html).every(l => l.attrs.includes('data-guarded="no"')), 'no guard unless the page passes one');

for (const [path, expected] of [['/scenes?scene=x', 'Scene review'], ['/scenes/new', 'Scene review'], ['/scenes/imagery', 'Scene review'], ['/scenes/processing', 'Processing'], ['/scenes/training', 'Training'], ['/scenes/candidates', 'Training'], ['/reviews', 'Training'], ['/queues/checkpoints/CP2', 'Review queues']]) {
  pathname = path.split('?')[0];
  assert.deepEqual(current(renderToStaticMarkup(React.createElement(nav.WorkbenchNav))), [expected], `${path} -> ${expected}`);
}
pathname = '/scenes';
html = renderToStaticMarkup(React.createElement(nav.WorkbenchNav, { hrefs: { map: '/map?lat=-37.79&lon=145.31' }, onNavigate: () => {}, current: 'training' }));
assert(links(html)[0].attrs.includes('href="/map?lat=-37.79&amp;lon=145.31"'), 'href override for the map link');
assert.deepEqual(current(html), ['Training'], 'explicit current wins over the pathname');
assert(links(html).every(l => l.attrs.includes('data-guarded="yes"')), 'the page guard is wired to every link');
assert(/<a [^>]*data-guarded="yes"[^>]*aria-label="addr home"/.test(html), 'the guard also covers the home link');

html = renderToStaticMarkup(React.createElement(header.WorkbenchHeader, { actions: React.createElement('button', null, 'Export') }));
assert(html.startsWith('<header class="review-header workbench-header">'), 'header keeps the review-header owner class');
const menu = markup => [...markup.matchAll(/<a ([^>]*title="[^>]*)><svg><\/svg><span>([^<]*)<\/span><\/a>/g)].map(m => ({ attrs: m[1].replaceAll('&amp;', '&'), text: m[2] }));
const show = props => renderToStaticMarkup(React.createElement(header.WorkbenchHeader, props));
assert.deepEqual(menu(html).map(l => [l.text, l.attrs.match(/href="([^"]*)"/)[1]]), [
  ['Today', '/annotations?view=today'], ['Readings', '/annotations?properties=1'], ['Photos', '/annotations?view=photos'], ['Corrections', '/annotations?view=corrections'],
  ['Where addr stands', '/annotations?view=addr'], ['Review queues', '/queues'], ['Scene review', '/scenes'], ['Processing', '/scenes/processing'],
  ['Data gaps', '/annotations?properties=1&quality=1'], ['Training', '/scenes/training'],
  ['People', '/annotations?view=people'], ['Exports and connections', '/annotations?view=exports'], ['Open the map', '/map'],
], 'the workbench carries the whole Fieldwork menu');
assert.equal((html.match(/<nav /g) || []).length, 1, 'one menu, for a wide and a narrow screen');
for (const [path, expected] of [['/scenes/new', 'Scene review'], ['/scenes/processing', 'Processing'], ['/scenes/candidates', 'Training'], ['/reviews', 'Training'], ['/queues/checkpoints/CP2', 'Review queues']]) {
  pathname = path;
  assert.deepEqual(menu(show({})).filter(l => l.attrs.includes('aria-current="page"')).map(l => l.text), [expected], `${path} -> ${expected}`);
}
const guarded = show({ onNavigate: () => {}, hrefs: { map: '/map?lat=-37.79&lon=145.31' }, current: 'training' });
assert(menu(guarded).at(-1).attrs.includes('href="/map?lat=-37.79&lon=145.31"'), 'the map link returns to the captured location');
assert.deepEqual(menu(guarded).filter(l => l.attrs.includes('aria-current="page"')).map(l => l.text), ['Training'], 'explicit current wins over the pathname');
assert(show({}).includes('data-bare=""') && !html.includes('data-bare'), 'a page with no actions has no empty row over it');
// The guard runs on every link, Fieldwork's included, and closes the menu first.
const calls = [], walk = node => { if (Array.isArray(node)) node.forEach(walk); else if (node?.props) { if (node.props.href && node.props.onClick) calls.push(node.props); walk(node.props.children); } };
const state = React.useState; React.useState = value => [value, () => {}]; React.useRef = value => ({ current: value }); React.useEffect = () => {};
let left = 0; walk(header.WorkbenchHeader({ onNavigate: event => { left += 1; event.preventDefault(); } })); React.useState = state;
for (const link of calls) { let stopped = false; link.onClick({ preventDefault: () => { stopped = true; } }); assert(stopped, `${link.href} asks before leaving`); }
assert.equal(left, 14, 'thirteen menu links and the link home are guarded');
assert(/<div class="review-header-actions"><button>Export<\/button><\/div>/.test(html), 'actions render in the existing actions slot');
assert(!/<h1/.test(html), 'the shell never renders a heading');
console.log('Workbench nav: map workspaces, the shared admin menu, aria-current per route, href overrides, guard wiring and header slot passed.');
