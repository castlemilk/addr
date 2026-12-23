# Daylight, addr's design

The design system and the main screens behind addr's current look. Start here if you want to see what a page
should look like, or which part to use on a new one.

## Open it

```sh
pnpm install
node docs/design/daylight/build.mjs
```

Then open `docs/design/daylight/out/index.html` in a browser. It needs no server. Git ignores `out/`.

- **`parts.html`** shows the colours and all 65 parts, by day and at night, with what each is for.
- **`screens.html`** joins 50 views of the main screens, from the home page to the workbench. The page at
  `#everything` lists every feature the app had on 23 December 2026 and links to where each is drawn.

## Read it here

| File | What it holds |
| --- | --- |
| [guide.md](guide.md) | How addr looks, sounds and moves, and how a page is put together |
| [parts.md](parts.md) | What each part is for and when to use it |
| [moving.md](moving.md) | Which old colour or component became what |
| [tokens.mjs](tokens.mjs) | Every colour, type size, space and curve, with where to use it |
| [parts/](parts) | The parts as React, [their props](parts/props.d.ts) and [an example of each](parts/examples.jsx) |
| [screens/](screens) | The main screens, built from those parts |
| [assets/](assets) | The logo, spot drawings, street prints and sample homes |

## What wins when they differ

The app does. These files are a design to copy from, and nothing in `src/` imports them.

- [`src/app/daylight.css`](../../../src/app/daylight.css) owns the shared colours. `tokens.mjs` reads them from
  there, so changing one in the app changes it here.
- [`DESIGN.md`](../../../DESIGN.md) records what each page in the app does today.
- The community avatars, the suburb prints and the persona portraits come straight from `src/` and `public/`.

`node scripts/test-daylight-design.mjs` checks that every part has words and an example, that every screen
renders, that the pictures exist, and that text stays readable in both themes.

## What's real in the screens

A wave or the word "Sample" marks a made-up reading. Homes for sale, their prices, the streets around them,
posts and notes are all samples. Don't copy them into the app.

Readings without that mark come from this repo's own docs and fixtures, or from the 2021 Census. Outlines and
planning readings: Vicmap © State of Victoria, Department of Transport and Planning,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Census: Australian Bureau of Statistics, CC BY 4.0.
Rain at Brushy Creek: © Melbourne Water Corporation via Water Data Online, CC BY 4.0.

Left out on purpose:

- Figures from Melbourne Water's flood study. Its
  [redistribution rights are unconfirmed](../site-explorer.md#optional-local-study), so the screens show where
  a second map would go and hold its readings back.
- Figures that need a local copy of the water, sewer or drain records. Those screens use sample lines and counts.

## The pictures

- `assets/logos` has the mark for light and dark grounds. In the app, use `AddrMark`.
- `assets/spots` has one object each, for empty states. `assets/prints` has one street at four hours. Both sets
  are previews up to 640px wide, so export larger ones before using them in the app.
- `assets/homes` has generated photos of homes and a street that don't exist. They let sale pages be designed
  before addr has listings that it may show.
