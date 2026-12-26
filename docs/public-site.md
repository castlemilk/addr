# The public site

`ADDR_PUBLIC=1` builds a separate copy of addr that has the suburb pages and nothing else. The working tools, the property pages, the maps and the community aren't switched off in it. They aren't in it.

```sh
task public:build
task public:test
task public:verify
task public:start
```

`build` also packs the site into `dist/public/`, as one archive a server can run without the repo. `task public:image` puts the site and its public data in one image. [Put the public site online](public-server.md) has the rest: Deephost first, and a plain Linux server as the other way.

`verify` starts that package on an invented release in a temporary directory. It asks for every page, route, file and property read in the repo and checks that everything outside the list gets a 404. It uses HTTP only, so look at the pages in a browser too: `start` previews them at `http://localhost:3018` with the suburb release this copy has. A preview answers no other device.

A normal build works as before. The public build goes to `.next-public`, so neither overwrites the other.

## What is open

| Address | What it is |
| --- | --- |
| `/` | The public front page, [`src/components/public/Home.tsx`](../src/components/public/Home.tsx) |
| `/suburbs`, `/suburbs/<state>`, `/suburbs/<state>/<suburb>` | Suburbs |
| `/news` | Official notices and figures, for the country or one place. Reading only |
| `/brief`, `/brief/weekly` | Local brief and weekly digest |
| `/privacy`, `/terms`, `/credits` | Privacy, terms, and the credit and licence for every source |
| `/api/brief`, `/api/updates`, `/api/suburbs/map` | Reads behind those pages. The map has no address pins or lot outlines |
| `/health` | For the host: whether this copy works, and nothing else |
| `/api/v1/suburbs`, `/api/v1/suburbs/<code>`, `/api/v1/suburbs/<code>/boundary`, `/api/v1/compare/suburbs` | Suburb reads from the Go service |

Only `GET` and `HEAD` are answered. There is nothing on the public site to post to.

## How it stays closed

Each layer refuses by itself, and each is a list of what is open rather than what is shut.

1. **The build.** Next only compiles files that end in `.public.tsx` or `.public.ts`. A new page or route stays out until someone adds that file beside it.
2. **The request check.** `src/proxy.public.ts` runs before every request, images and files included, and compares it with `src/lib/public/routes.ts`. The image resizer's target is checked the same way.
3. **The Go service.** With `ADDR_PUBLIC=1` it mounts four suburb reads over `GET`. The RPC paths that MCP clients use, the catalogue, and the geo, tile and CRM stores aren't there. It only listens on the same computer, and it won't start with a setting that opens private data.

`scripts/test-public-mode.mjs` fails if the build and the list disagree, or if the website and the Go service do.

## What data it holds

The full suburb release also has addresses, lots, listing counts and state records whose terms aren't settled. The public site won't open it. It reads a copy that holds only what may be published:

```sh
task public:data      # data/suburbs → data/public/suburbs
task public:news      # refreshes data/public/updates
task public:news -- status
```

[`scripts/public/release.ts`](../scripts/public/release.ts) names every table, field and source that goes in, with the credit each source asks for. If the licence note for a source changes in the full release, the copy stops until someone reads the terms again.

| Goes in | Stays behind |
| --- | --- |
| Census, ABS boundaries, postcodes and councils | Addresses, lots, sales and anything measured on them |
| Victorian and South Australian house medians | Shorted's listing counts and neighbourhood labels |
| Counts of schools, shops, parks and health services from ACARA, OpenStreetMap and Geoscience Australia | Flood, bushfire and zoning outside Victoria |
| NBN coverage, elevation, water seen by satellite | NSW planning controls |
| Flood, bushfire, zoning and heritage in Victoria | |
| Tree cover and heat in Melbourne, 2018 | |

News keeps to the sources in [`scripts/public/sources.ts`](../scripts/public/sources.ts), in an archive of its own. A source taken off that list is removed from the archive at the next refresh. A notice about a street is shown for its suburb.

The NSW and Queensland government sites, NSW Planning and the State Revenue Office cover every subject, and none labels its news about people a regulator has acted against. A headline from them is shown only if it matches a kind addr needs: planning and approvals, new homes, tax and grants, rules for renting and building, or public works. Everything else stays out, so some useful items do too.

Behind that, a headline from any source that says someone was accused, fined, banned or taken to court is left out. Both are in [`scripts/public/people.ts`](../scripts/public/people.ts), and each refresh removes what an earlier version let in. Neither can promise that nothing gets through. For a source that mostly publishes these, read a feed of another kind or leave it out.

| Shown | Held, and why |
| --- | --- |
| ABS releases and series, RBA media releases, Homes Victoria rents, NSW and Queensland government news, NSW Planning, Consumer Affairs Victoria’s law changes, State Revenue Office, Federal Register of Legislation | Council News Wire: a relay, so each council's terms would need checking |
| Project links on council and state pages, chosen and described by addr | City of Melbourne permits: they name addresses |
| | The rest of Consumer Affairs Victoria's news: mostly court cases and fines, with labels that don't always say so |
| | RBA cash rate: outside the RBA's open licence |
| | The Conversation, ACT Government, WA Acts, Building Codes Board, Housing Supply Council and infrastructure ministers: terms unclear or don't allow this use |

## Privacy, terms and credits

The privacy page describes what the code does. `scripts/test-public-pages.mjs` fails if a public page starts to keep something new in the browser, or uses cookies, location or a tracking call. `verify` checks that no page sets a cookie. If either fails, change the page as well as the code.

The credits page is built from the installed release and news archive, so a new source shows up with its credit. The wording each source asks for is in `scripts/public/release.ts` and `scripts/updates/sources.ts`.

## What stops a launch

The Melbourne Water flood study may not leave the computer that holds it. Nothing on the public site reads it, and the files may not be on the server either. The site looks through its data folders before it answers anything, and won't start if it finds:

- the study as it was received, or any file set with the same names
- `analysis-local.sqlite`, or any other database whose release record names a study, whatever the file is called
- a database it can't open, because there's no telling what it holds
- a setting that opens private data
- a gap in [`src/lib/public/owner.ts`](../src/lib/public/owner.ts): who runs addr and how to reach them, the governing law, the host, how long records of visits are kept, and the date the terms start. The last two are still open

It can't see inside an archive, so don't copy one to the server. To check more than the data folders, before or after copying:

```sh
task public:check -- /folder/on/the/server
```

If a server ever starts without running the check, the site answers every request with an error instead of opening.

`ADDR_PUBLIC_TRIAL=1` forgives the last kind, the owner's gaps, and nothing else. It is for a copy behind a sign-in, so you can look at it on the real host before those words are settled. The gaps show as marks on the privacy and terms pages, and every answer asks search engines to stay away. Never open a trial to the public.

`task public:start` skips the whole check, because the computer you preview on may hold the study. It sets `ADDR_PUBLIC_PREVIEW=1`, which makes the site refuse every other device. Never set it on a server.

## Open a new page

1. Check that everything on it may be published.
2. Add `page.public.tsx` beside the page, with `export { default } from "./page"` or a version of its own.
3. Name it in `src/lib/public/routes.ts`, with any read it needs.
4. For a property read, also name it in `internal/property/public.go`.
5. Put a part that both sites show differently in `src/components/public/`. `held.tsx` and `shell.tsx` hold the local parts, and a public build takes the `.public.tsx` file beside each. A small difference in wording can check `publicSite` in place.
6. Add the page to `scripts/test-public-pages.mjs`. It follows every link on it and looks for anything held.
7. Run the three commands above.
