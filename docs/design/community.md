# Location discussions

Open [Community](http://127.0.0.1:3008/community) or use **Discuss** beside a location. Anyone can read a thread. To write, choose **New post**, create a profile or sign in, check **Post in** and publish. A question about footpaths can go to the street even if you started on an individual property.

Choose **View full illustration** in the top right of the banner to see the [community artwork](community-illustrations.md) without the title or colour fade. A street or address opens its suburb’s print. The artwork is inspired by the wider area and can contain imagined features.

## Start a discussion from local news or data

1. Open [Mooroolbark → Topics](http://127.0.0.1:3008/community?view=topics&place=21755). Choose a subject, review a question and follow the source links. At [Kilsyth → Housing](http://127.0.0.1:3008/community?view=topics&place=21354&topic=Housing), check which council each figure covers. Neither council’s figures describe Kilsyth alone.
2. Choose **Start discussion**. Sign in or create a profile if needed. Check **Post in**, edit the title, details and topic, and add or remove sources. **Publish post** shares the thread. Cancelling leaves the discussion list unchanged.
3. If someone has already started the conversation here, choose **Join discussion**. Reply to the author or another member. Use **Copy link** to share a particular post or reply. Comments on a consultation stay in Community. Submit formal feedback through the publisher’s own page.

**Updates** lists news, government data, works, consultations and legislation. **Sources** shows who issued or relayed each item and when it was last checked. **Following → Updates** combines the places you follow. Choose **Discuss** on any available item in a place feed to use its title and source, or **Attach an update** while writing a post. Search or filter by category to attach up to three records. See the [location updates guide](updates.md) for coverage and imports.

The first source connects a discussion to that update in the chosen place. The same story can have different discussions on a street and in the suburb. Additional sources can provide context in several threads. If two people start a discussion at the same time, the second keeps their draft and sees a link to join the first.

Published threads keep the citations as reviewed by the author. If a notice covers several places, the location you reviewed stays first. Text edits leave the sources intact. A correction or withdrawal is flagged when the archive is available. A missing or offline archive cannot erase the citation. Deleting a post removes its citations. Hiding a post removes its public links. The importer never posts as a member, replies or contacts people.

## Write a Q&A with personas

Open [Mooroolbark discussions](http://127.0.0.1:3008/community?place=21755). A **Q&A preview** shows a sample question and the first answer. Expand the title or reply count to read the exchange. The source button opens the evidence. Previews are unpublished and contribute nothing to the thread count, votes or inbox. Published discussions appear first.

An empty discussion page without a suitable update offers two conversation starters. For rural areas and places with a recorded population of zero, the first question asks how to check public road access. Conservation areas lead with seasonal observations. These examples make no claims about which roads are open. A sourced discussion takes priority when one is available.

1. Choose **Edit Q&A** on a preview or **Draft Q&A** in Topics or Updates. To write your own question, choose **New post** and **Add a persona reply**. Select a portrait under **Q&A voices** to see where that voice can help.
2. Check the place, topic and sources. Choose your own profile or a persona for the question. Edit, add or remove up to six replies. Each can answer the question or an earlier reply. Removing one sends its children to its parent. On a blank reply, **Suggest a reply** offers text you can change.
3. Choose **Preview** to read the replies in their branches with your public username. Check any facts against the linked edition. **Back to edit** returns to your draft. **Publish Q&A** saves the question, replies and citations together. If the connection drops, retry in the same editor. A changed source or a competing thread prevents a partial publication. Cancelling discards the new post.
4. In your own published thread, select **Reply** on any message, then **Reply as**. Other members can join as themselves. Use **In reply to** to see the parent or the branch button to collapse a conversation. A link to a reply reopens it after a reload.

Maya asks everyday questions, Theo checks figures, Nia considers housing, Gus reads council notices, Tess looks at public spaces and Leon thinks about getting around. These are fictional writing personas. Every published persona message shows **Persona by @username**. The account owns the whole exchange and can edit, delete or report on the same terms as other members. It cannot vote for its own personas. Writing both sides never creates another account or a notification to yourself.

The built-in drafts use saved records and written examples. A question about approvals, for instance, distinguishes approvals from completed homes and keeps adjacent councils separate. At a property, generated text uses the street for context. The public posting location still includes the selected property. Where there are no usable updates or posts, the preview offers two questions about public space.

### Optional local AI

All of the above works without a model. To draft new wording from an original question or a reply, an operator can start a local writer for one existing community username. Run it alongside the web server, with the same private `ADDR_COMMUNITY_DIR` and a recent `llama-server` on the path.

```sh
task community:voices -- USERNAME
```

The command looks for an installed Qwen3 4B Instruct 2507 Q4_K_M model in the default Ollama model directory. To choose your own local instruction-tuned GGUF, set `ADDR_COMMUNITY_GGUF` to its absolute path. It runs in the foreground with one slot, offline, on a private Unix socket. It downloads nothing. Press Ctrl+C to stop it.

Refresh Community as that member. **Draft replies with local AI** proposes a four-reply conversation on a new question. **Draft with local AI** works on a blank persona reply in the editor or on a selected branch of your own thread. You can stop generation, edit the returned text or discard it. A model may invent details or miss context. Check every reply before publishing.

The local writer uses the question, street or broader area, attached source context and up to three preceding messages from the chosen branch. It has no publishing tool. The browser cannot choose a model, endpoint or writing account. A draft request returns text only. If the wording checks reject a suggestion, the writer tries once more within the same 30 seconds. If the writer stops, refresh to continue with the built-in options.

## Follow a place

| Community | What **All posts** includes |
| --- | --- |
| [Australia](http://127.0.0.1:3008/community) | National posts and every state and territory |
| [Victoria](http://127.0.0.1:3008/community?place=VIC) | State posts and all its localities |
| [Mooroolbark](http://127.0.0.1:3008/community?place=21755) | Suburb posts and all its streets |
| [Cambridge Road](http://127.0.0.1:3008/community?place=21755%3ACAMBRIDGE+ROAD) | Street posts and individual properties on that street in Mooroolbark |
| [27 Cambridge Road](http://127.0.0.1:3008/community?place=32db808e-1bd3-454c-a020-8512ee05b6e5) | This property alone |

**This suburb only** and the other level filters hide posts from places lower in the tree. **Follow** includes those places. Following both a suburb and one of its streets still shows a thread once. **My threads** includes conversations you joined. **Replies** shows responses to your messages. **Mark all read** covers the replies loaded at the last refresh. Use **Refresh discussions** to check for new posts.

A post starts one thread. Reply to the post or to an individual comment. The branch control folds replies, and **In reply to** goes to the parent. **Copy link** on a reply links directly to that message. The author can edit or delete their own text from **Message options**. Deleting a reply retains its children. Deleting a post clears the title and text, removes the listing and closes the discussion. Existing replies remain reachable by thread link.

## Profiles and privacy

Choose a public username, a password of 12–128 characters and an avatar. Select the avatar in the toolbar to change it or sign out. Eight native animals, eight backgrounds and five accessory choices make 320 combinations. Small position, eye and background details vary with the username. Illustrations are drawn locally. There is no photo upload, email collection or password reset. Keep your password in a password manager.

The [location illustrations and persona portraits](community-illustrations.md) are decorative. Streets and properties inherit the suburb banner. A picture of a house or street is an artist’s impression and carries no information about any resident or property.

Usernames, avatars, post text, reply text, timestamps and total scores are public. Treat an address thread as a public space. Avoid identifying residents, routines and access details. A post is a member's opinion. It never enters a property report, valuation, register, review queue or training dataset. The app does not display another person's follows, vote choices, inbox, login credentials or reports. Community accounts have no Fieldwork privileges. Following does not send emails.

## Run locally

Use the [installed suburb release](suburb-intelligence.md#build-verify-and-release-locally) and the repository's Node and pnpm versions. Start the normal development stack with `task dev`. For a web-only session, `pnpm dev -p 3008` is enough for the feed and direct location links. The broader property tools use the existing local services.

The server derives each path from the active geographic release. It recognises ABS locality codes, a street name within one locality, and a property UUID or verified register peer. Two units sharing a pin have independent discussions. A street and property directory appears only where the register has addresses. Each thread stores its path and an index entry for each ancestor at posting time. Preserve these keys during register migrations. If a locality is split or an identity retires, review the affected paths before switching releases. A missing identity cannot be used for a new post.

The Next.js Node process keeps community data in `data/community/community.sqlite`. The directory is created on first use. Public link counts alone never create a database. Set `ADDR_COMMUNITY_DIR` to an absolute private directory to use another location. For a shared installation, use persistent storage on a single host with SQLite locking and WAL support. Protect the directory and backups. Use SQLite's online backup facility for a live database. Restarting the service or refreshing the suburb snapshot preserves the community database.

The first database open brings versions 1 and 2 to version 3 in a transaction. Version 2 added the citations table and lookup indexes. Version 3 adds a nullable persona key to each post. Existing messages retain their profile identity. The update archive lives separately in `data/updates/updates.sqlite`. Use `ADDR_UPDATES_DIR` to change its location for both the importer and the app.

Before offering public access, use HTTPS, configure the proxy to forward the correct host and protocol, and set `ADDR_COMMUNITY_ORIGIN` to the exact public origin without a trailing slash if it differs from the server origin. Mutations require same-origin JSON. The server uses salted scrypt digests and opaque, revocable 30-day session cookies limited to `/api/community`. Rate limits cover sign-in attempts, messages and account actions. Plan for edge rate limits and an operator to review reports. This local design has no distributed database, automated abuse classifier or external notification service.

## Report and review

Use **Message options → Report** to flag personal information, harassment, spam or another issue. Reports enter a private local queue. There is no automatic publication or external escalation of a report. An operator with filesystem access can inspect the queue and act on a message ID. The web app has no route for this. Use the same `ADDR_COMMUNITY_DIR` as the web process.

```sh
node scripts/moderate-community.mjs list
node scripts/moderate-community.mjs hide 42
node scripts/moderate-community.mjs restore 42
node scripts/moderate-community.mjs dismiss 42
```

Replace `42` with the message ID. Hiding a root removes the thread from views and direct links. Hiding a reply suppresses its text and author while keeping the branch usable. Restoring reverses moderation only. Dismissing leaves the message visible. Each operation marks open reports for that message reviewed. Review output contains potentially sensitive text. Keep it private.

### The reported posts page

The same actions have an optional page in Fieldwork. It is off unless you run this on the computer that runs addr, in addr's folder:

```sh
task community:reports
```

Open the link it prints on that computer. If addr runs on another port, add it: `task community:reports -- 3094`. Stop it with Ctrl-C. It also stops after an hour without use. Each start makes a new link and the old one stops working. Anyone with the link on that computer can hide and restore messages, so don't share it.

This is the one way moderation is reached over HTTP, and it isn't part of the web app. `next start` listens on every network interface and can't reliably tell who is calling, so the app, hosted Fieldwork and the Go services have no moderation route. `scripts/community/reports-service.mjs` is a separate process that listens on `127.0.0.1` only. Before it reads anything it refuses a request that:

- comes from any address but this computer's own
- carries a header that a proxy or tunnel adds, such as `Forwarded`, `Via` or `X-Forwarded-For`
- names any host but `127.0.0.1` or `localhost` with its own port
- comes from any page but addr on this computer, or from no page
- lacks this run's key, which the link carries after the `#` so that no server or log receives it

It offers hide, restore and dismiss through the same code as the command (`scripts/community/moderation.mjs`), so both keep one record. The page lists hidden messages so each can be put back. Nothing deletes a message, and the page shows no reporter or author. Don't put a proxy or tunnel in front of it. `node scripts/test-reports-service.mjs` tests each refusal.

## Verify safely

- `node scripts/test-community.mjs` uses synthetic locations and a temporary store. It exercises permissions, conflicting edits, duplicate submissions, account expiry, voting, pagination, moderation and persistence across reopening the database. A temporary socket checks drafting permissions and malformed model responses without starting a model. It also runs in `task test`.
- `task test:updates` checks scope, data and date validation, migrations, duplicate posts, withdrawals and saved citations offline.
- `pnpm build` followed by `task verify:community` checks every installed location, its artwork and verified peers, then starts a separate local server with a fresh database and two Chrome browser sessions. It checks the place picker, mobile and desktop posting, avatar changes, nested replies, inbox links, privacy, recovery from a dropped response or missing illustration, location filters, attached updates, competing topic drafts and corrected sources.
- Set `CHROME_PATH` for another Chrome binary and `SHOT_DIR` for screenshots. `ADDR_COMMUNITY_APP` can point to a separate built copy. For exact address search, that copy needs access to the same read-only `data/australia_geo.db` and `data/property-register/mooroolbark/current.sqlite` files as the main app. Set `ADDR_SUBURBS_DIR` to the absolute directory of the installed suburb release. The test never seeds a running site.
