# addr on made-up data

Runs all of addr on your computer with invented homes, suburbs, people and scans, so every screen has something to show and nothing real can be read, changed or shipped.

```sh
task setup        # once: Go modules, Node packages and the Python tools
task mock         # http://127.0.0.1:3108, until Ctrl-C. Saved work in src/ and public/ shows at once
task mock:reset   # throw the data away and make it again, about a minute
task mock:test    # every test, one table at the end
task mock:browser # every screen in Chrome at laptop and phone width, with a picture of each
```

Every page carries a yellow "Mock data, all made up" mark. The front page of what to look at is `/everything`.

## The commands

| Command | What it does |
| --- | --- |
| `task mock` | Starts the property service, Fieldwork and the site. `-- --build` runs the production build, which uses far less memory when you open many pages. |
| `task mock:seed -- scenes` | Makes one kind of data again, and everything after it, because later data is worked out from earlier data. |
| `task mock:check -- council` | Asks for each screen and everything it reads, with no browser. Without words it checks all of them, in about 20 seconds. Starts addr first if it isn't running. |
| `task mock:browser -- --only council --size phone --states empty,error` | Opens screens in Chrome, waits for the words they should show, presses what the list says, and fails on a page error, a page wider than the window or a request to another computer. It opens a wrong screen a second time by itself, and only what is wrong both times counts. `first` in the results says what was wrong the first time. Pictures and `results.json` go to `.mock/pictures`: the whole page, the window after the presses (`-pressed`), and on a phone the window at the foot of the page (`-foot`). Set `CHROME_PATH` if Chrome isn't in its usual place. |
| `task mock:test -- --quick` | Leaves out Python and the public build. |
| `task mock:reset -- --all` | Removes the whole copy. |
| `node scripts/mock/cli.mjs run -- <command>` | Runs any of addr's scripts inside the copy, on its data. |

### Without Chrome on your computer

[`deploy/cuttlefish/mock-browser.yaml`](../deploy/cuttlefish/mock-browser.yaml) runs `task mock:browser` on main in a Linux container on a Cuttlefish rig: the council screens first, then all of them. Someone has to start it by hand. Give it no other trigger, because this repo is public.

It needs a Cuttlefish project for addr with this workflow in it, and no secrets. addr's repo doesn't have to be linked to the project, because the job downloads the public copy. The steps are in [`mock-browser.sh`](../deploy/cuttlefish/mock-browser.sh), which the job reads from main, so a change to them only has to be merged.

The run keeps `council-results.json` and `all-results.json`, a folder with the pictures of the screens that are wrong, and every picture at two thirds of its size in `.tar` bundles of about 6 MB. A rig has two minutes to send each file. It ends as failed when any screen is wrong.

Ports are 3108, 8185 and 18338. Change them with `MOCK_WEB_PORT`, `MOCK_GEO_PORT` and `MOCK_FIELDWORK_PORT`. The real services keep 3008, 8085 and 8095, so both can run at once.

## Why it can't touch real data

addr's readers, tools and services all find their files from the folder they run in. The mock environment runs in a copy of the repo at `.mock/addr` with a `data/` folder of its own.

- **The copy** holds the files git knows about. `.env` files, everything in `data/` and links are left out, even if someone adds one to git. [`copy.mjs`](../scripts/mock/copy.mjs) refuses a folder inside `data/`, a link, or a folder with files it didn't make.
- **The programs** start with a short list of settings and nothing else from your terminal or an `.env` file. See [`env.mjs`](../scripts/mock/env.mjs).
- **The way out is closed.** Node processes can only reach this computer, Go and Python are pointed at nothing, and the pages carry a policy that stops the browser too. Next still fetches addr's fonts from Google when it compiles. See [`fence.mjs`](../scripts/mock/fence.mjs).
- **Nothing ships.** `.mock/` is ignored by git and Docker, the public site refuses to build with `ADDR_MOCK=1`, and no page reads anything from `scripts/mock`.

[`scripts/test-mock.mjs`](../scripts/test-mock.mjs) checks all four.

Three places in the app know about it: `MockNotice` draws the mark, `mapTiles` swaps live map pictures for a drawn one, and the parcel service reads mock lots. Each does nothing unless `ADDR_MOCK` is set.

## The data

[`world.mjs`](../scripts/mock/world.mjs) describes one made-up place, and every kind of data is made from it, so a home on the map is the same home in its report, in the community and in Fieldwork. The suburb is called Mooroolbark because some of addr's pages are written for it. Its streets, homes, people and figures are invented. So are the other suburbs' figures: four neighbouring councils keep their real names because the council page and `/everything` open on them.

Most of it goes through addr's own importers, so the formats and checks are the real ones. It is the same on every run, with dates counted back from the day it was made. Data older than a day is made again at the next start, which takes about half a minute.

The private flood study and utility records are left out on purpose, so their screens show what they say when those are missing.

## Screens and states

The lists in [`scripts/mock/screens`](../scripts/mock/screens) name every page and state, with its address and the words it should show. Add a line there when you add a page or a state. The [format](../scripts/mock/screens/README.md) is short.

| Page | Screens listed | States | Reads |
| --- | ---: | --- | --- |
| `/` | 5 | full, partial, empty | `data/suburbs` |
| `/annotations` | 108 | full, large, long, partial, empty, error | `data/fieldwork-local`, `data/community` |
| `/brief` | 11 | full, partial, empty, error | `data/updates` |
| `/brief/weekly` | 3 | full, empty | `data/updates` |
| `/community` | 52 | full, large, long, partial, empty, error | `data/community`, `data/updates` |
| `/council` | 5 | full, large, long, partial, empty | `data/suburbs` |
| `/council/[state]/[slug]` | 9 | full, large, long, partial, empty, error | `data/suburbs` |
| `/council/[state]/[slug]/[lens]` | 19 | full, large, partial, empty, error | `data/suburbs` |
| `/council/compare` | 7 | full, large, partial, empty, error | `data/suburbs` |
| `/everything` | 1 | full | nothing |
| `/explore` | 129 | full, large, long, partial, empty, error | `data/property-register`, `data/property-register/analysis.sqlite`, `data/observations/mooroolbark` |
| `/homes` | 1 | large | `data/listings` |
| `/homes/[id]` | 17 | full, large, long, partial, empty, error | `data/listings` |
| `/map` | 21 | full, large, long, partial, empty, error | `data/australia_geo.db`, `public/address-roofs.json` |
| `/measured` | 2 | full | nothing |
| `/mooroolbark` | 21 | full, large, long, partial, empty, error | `data/property-register/mooroolbark` |
| `/mooroolbark/map` | 2 | full | `data/property-register/mooroolbark` |
| `/queues` | 1 | full | `data/reviews/eyes` |
| `/queues/checkpoints/[id]` | 5 | full, long, partial, empty, error | `data/references/eyes-checkpoints/CP1`, `data/references/eyes-checkpoints/CP2-CALIB`, `data/references/eyes-checkpoints/CP3-LONG`, `data/references/eyes-checkpoints/CP4-UNWRITTEN` |
| `/queues/small-roofs` | 1 | full | `data/roof-review-loop` |
| `/reports` | 7 | full, large, partial, empty, error | this browser |
| `/reports/[uuid]` | 10 | full, long, partial, error | `data/property-register` |
| `/reports/[uuid]/street` | 5 | full, long, partial, error | `data/suburbs`, `data/property-register` |
| `/reviews` | 10 | full, large, long, partial, empty, error | `data/cohorts/suburban_benchmark.json`, `data/cohorts/roof_training_250.json`, `data/cohorts/mock_no_photographs.json`, `data/cohorts/mock_nothing_yet.json` |
| `/scenes` | 28 | full, large, long, partial, empty, error | `data/scenes`, `data/scenes/roof_training_250-29790`, `data/scenes/roof_training_250-25218`, `data/scenes/roof_training_250-29501` |
| `/scenes/candidates` | 3 | full, partial, error | `data/training/scene-proposals` |
| `/scenes/imagery` | 9 | full, partial, empty, error | `data/scenes`, `data/roof-review-loop/multidate/runs` |
| `/scenes/new` | 2 | full, empty | nothing |
| `/scenes/processing` | 11 | full, large, partial, empty, error | `data/suburbs/mooroolbark` |
| `/scenes/training` | 3 | full, partial, empty | `data/training/scenes` |
| `/suburbs` | 17 | full, large, long, partial, empty, error | `data/suburbs` |
| `/suburbs/[state]` | 2 | full, error | `data/suburbs` |
| `/suburbs/[state]/[slug]` | 29 | full, large, long, partial, empty, error | `data/suburbs` |
| `/suburbs/[state]/[slug]/above` | 2 | full, error | `data/suburbs` |
| `/suburbs/[state]/[slug]/scan` | 1 | full | `data/suburbs` |
| Data and pages with no address in this list | 34 | full, empty, error | `data/property-register`, `docs` |

Not in the lists, because they have no address or can't be made up:

- The error page, the reported posts page once it is turned on, and Fieldwork's team roles, which need its hosted sign-in. `go test ./internal/annotation` covers the roles.
- Photo reviews at `/scenes/photo-review`, which are tied to real photographs.
- A processing run that is idle or finished. addr reads one run, and the mock one is under way.
- Real 3D pictures and map pictures. Those need Chrome.

## Tests

`task mock:test` runs what `task test` does and more: every `scripts/test-*` file, the tests that need addr running, and the public build. Tests that would change a review run inside the copy.

Python tests that need a training package or a research file this computer doesn't have are skipped and say which. `ADDR_REQUIRE_DATA=1` makes them fail instead, for the computer that should have them. The training packages have their own environment:

```sh
scripts/ml/training/.venv/bin/python -m pytest scripts/ml/tests -q -rs
```

The `verify:*` tasks compare addr with real records, so they still need the real data and `task start`.
