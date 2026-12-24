# Put the public site online

The [public site](public-site.md) can run in two ways. Deephost is the one addr uses. A plain Linux server is the way to go if Deephost doesn't suit.

| | Deephost | A Linux server |
| --- | --- | --- |
| What you send | One image with the site, the suburb data and a copy of the news | An archive of the site, and the suburb data by itself |
| News | Refreshed every 15 minutes. A new copy of the site starts from the news kept in a bucket, or from the news in its image if it has none | Kept on the server's disk, with a daily copy |
| New suburb data | A new image | One file, with no restart |
| A copy only you can open | Yes, behind Deephost's sign-in | Through a tunnel |

## On Deephost

One container runs everything. [`deploy/deephost/start.mjs`](../deploy/deephost/start.mjs) starts the suburb reads and the website, refreshes the news, and stops the lot if either service stops, so that Deephost starts a new copy.

```text
visitor → Deephost → website :8080 → suburb reads 127.0.0.1:8087
                        ├─ public data, read-only, in the image
                        └─ news and resized pictures, in /tmp
```

### Build the image

On the computer that has the full suburb release, with Docker running and your changes committed. A separate, clean copy of the repo works too: name the full release and the folder to fill, `task public:data -- <full release> data/public/suburbs`.

```sh
task public:data                 # the publishable part of the suburb release
task public:news                 # a first copy of the news
task public:image -- <registry>/<organisation>/addr
```

`deephost registry info --org <organisation>` prints the registry's address. The image's tag is the commit it was built from.

The build is sent two things: the files committed at that commit, and a folder with the one suburb release and the news. It can't see the rest of this folder, so the flood study can't get in. It also looks for the study before it finishes. **The suburb release must be the public one.** The full release is refused.

The image is for linux/amd64. Another kind of computer, such as a Mac with Apple silicon, can build it without imitating one.

If some news sources don't answer, `task public:news` says so and fails, and keeps what it did read. That's fine for an image: `task public:image` prints how many notices go in, and the running site tries the sources again.

### Send it and start a private trial

[Install the Deephost command](https://github.com/castlemilk/deephost-cli). Then:

```sh
deephost registry login --org <organisation>
docker push <registry>/<organisation>/addr:<commit>
deephost deploy --image <registry>/<organisation>/addr:<commit> --org <organisation> \
  --name addr --port 8080 --health-path /health --env ADDR_PUBLIC_TRIAL=1 --no-wait
```

With `--no-wait` it prints the release and the address straight away. Without it, the command also checks the address itself, which needs a Deephost that can look behind its own sign-in. Watch the release in the app's page on Deephost instead, and open the address once it's ready.

A new app on Deephost asks for a sign-in from your organisation, so only its members can open the address it prints. Check that in a private window before you share it. `ADDR_PUBLIC_TRIAL=1` lets the site start while [`src/lib/public/owner.ts`](../src/lib/public/owner.ts) still has gaps.

### Open it to everyone

1. Fill the gaps in `owner.ts`, commit, and build and push a new image.
2. Deploy it with `--env ADDR_PUBLIC_TRIAL=0`. Deephost keeps earlier settings that a deploy doesn't mention, so leaving it out would keep the trial on. The site now starts only if nothing is missing.
3. Give it a name of its own with `--domain <name>`, and point that name at Deephost as its guide says.
4. In the app's settings on Deephost, change who can open it to **Public**.

### Change something

| To | Do this |
| --- | --- |
| Put up a new version, or new suburb data | Build, push and deploy a new image |
| Go back to the version before | In the app's releases on Deephost, roll back to the earlier one. It is started and checked before visitors reach it. It brings back that version's data and settings too |
| Take it offline now | Change who can open it back to your organisation |

After you've been back to an earlier version, check that its `ADDR_PUBLIC_TRIAL` is what you expect.

### What it needs

Deephost gives a running image one processor, 512 MB of memory and 64 MB in `/tmp`, and the rest of the disk can't be written. With those limits and 15,303 invented suburbs in 259 MB of data, the site was ready in under a second and used about 330 MB at most while it answered 16 requests at a time. Resized pictures may take 16 MB of `/tmp`.

### What a restart loses

Suburb data is in the image, so nothing. `/tmp` is emptied, so the news goes back to the copy in the image, and a refresh starts within a minute. Notices that came in since that image was built and have already left their source's page are gone, and a notice's "first seen" day can move. Build a new image now and then to keep the copy fresh, or keep the news in a bucket.

### Keep the news over a restart

In the app's page on Deephost, under **Storage**, attach a bucket and name its binding `news`. The person who runs that Deephost may have to allow the app to have one first. Attaching it starts the app again with the bucket's name and an identity that can open only that bucket, so there's no key to look after.

[`news-store.mjs`](../deploy/deephost/news-store.mjs) then keeps one file there, `updates.sqlite`:

- **At the start**, the site opens with the kept news, after today's rules have taken out anything they hold back. An empty bucket is filled from the image.
- **After each refresh**, a clean copy is saved if anything changed.
- **If the bucket doesn't answer** within 15 seconds, the site starts with the news in the image and saves nothing. Once the bucket answers, that copy of the site stops, and Deephost starts one with the kept news.
- **If the kept file is damaged or isn't the public site's**, it's left as it is and the image's news is used.

Two copies of the site can run for a moment while a new version starts. The last one to save wins, and the next refresh catches up.

Each save replaces the file, so the bucket holds one copy and no history. Without a bucket, everything works as before. This has been tested with a stand-in for the storage, not with a real bucket.

### What hasn't been tried

Keeping the news in a real bucket, a visit from the public, and a name of its own.

## On a Linux server

One Linux server with its own disk runs the whole site: the website, the suburb reads behind it, the news refresh and a daily copy of the news archive. Nothing here depends on one host. There are no keys or passwords, because the site needs none.

```text
visitor → Caddy :443 → website localhost:3018 → suburb reads 127.0.0.1:8087
                          └────── /srv/addr/data ──────┘ ← news, every 15 minutes
```

| On the server | What it is |
| --- | --- |
| `/srv/addr/releases/<name>` | Each version of the site that was installed |
| `/srv/addr/current` | Points at the version that is live |
| `/srv/addr/data/suburbs` | The public suburb release |
| `/srv/addr/data/updates` | The news archive. This is the only thing the server makes itself |
| `/srv/addr/backups` | Daily copies of the news archive, the last 14 |

The website, the suburb reads and their worker used about 250 MB of memory together on a small invented release. A build used 1.6 GB. Allow 2 GB to run the site and 4 GB to build on the same server.

### Before the first launch

- Fill the gaps in [`src/lib/public/owner.ts`](../src/lib/public/owner.ts). The site won't start until you do.
- Run `task public:data` on the computer that has the full suburb release. **Copy nothing from `data/` to the server except the one file that makes.** The flood study, and anything made from it, stays on that computer.

### Set up the server

Use a current Ubuntu or Debian. As an administrator:

1. Let in only SSH and the website, at the host's firewall or with `ufw`:
   ```sh
   ufw allow OpenSSH && ufw allow 80/tcp && ufw allow 443 && ufw enable
   ```
2. Turn on the system's automatic security updates, and SSH keys in place of passwords.
3. Install Node (the version in [`.nvmrc`](../.nvmrc)) so that `/usr/local/bin/node` or `/usr/bin/node` runs it, and [Caddy](https://caddyserver.com/docs/install) from its own package.
4. Make the user and the folders:
   ```sh
   useradd --system --home /srv/addr --shell /usr/sbin/nologin addr
   install -d /srv/addr /srv/addr/data /srv/addr/data/suburbs
   install -d -o addr -g addr -m 750 /srv/addr/data/updates /srv/addr/backups
   ```

### Build a version

The package runs on the kind of computer that built it, so build on Linux. That can be the server itself or another one, in a clean copy of the repo:

```sh
task public:build     # → dist/public/addr-public-<commit>.tar.gz
task public:verify    # starts that package on invented data and asks it for everything
```

A name that ends in `-changed` was built from files that aren't committed. Don't install one. The Mac you work on can build and preview the site, but that package won't run on the server.

### Install it the first time

Copy the package, and the suburb release that `data/public/suburbs/current.json` calls `active`, to the server. Then on the server:

```sh
tar -xzf addr-public-<commit>.tar.gz && cd addr-public-<commit>/deploy
cp addr-*.service addr-*.timer /etc/systemd/system/ && systemctl daemon-reload
cp Caddyfile /etc/caddy/Caddyfile      # then change addr.example to the site's own name

./addr.sh data ~/<release>.sqlite
./addr.sh install ~/addr-public-<commit>.tar.gz

systemctl enable addr-property addr-web
systemctl enable --now addr-news.timer addr-backup.timer
systemctl start addr-news              # the first read of the news takes a few minutes
systemctl reload caddy                 # this is what puts it online
./addr.sh status
```

Leave the last two until you've looked at the site through a tunnel, `ssh -L 3018:localhost:3018 <server>`, at `http://localhost:3018`.

### Change something

| To | Run on the server |
| --- | --- |
| Put up a new version | `/srv/addr/current/deploy/addr.sh install ~/addr-public-<commit>.tar.gz` |
| Go back to the version before | `/srv/addr/current/deploy/addr.sh rollback` |
| Put up new suburb data | `/srv/addr/current/deploy/addr.sh data ~/<release>.sqlite` |
| Go back to the data before | `/srv/addr/current/deploy/addr.sh data back` |
| See how it's going | `/srv/addr/current/deploy/addr.sh status` |

A new version means a few seconds without the site. New data doesn't. After either, the script asks the site for each kind of page. If one is missing it puts back what was there and says so. It looks for the flood study before it changes anything.

If a new version changes a file in `deploy/`, copy it into place again and run `systemctl daemon-reload`.

Old versions stay until you remove them. Keep the live one and the one before it, which `status` names. The same goes for old files in `data/suburbs/releases`.

### News

`addr-news.timer` starts a refresh every 15 minutes. Each source has its own times, so most runs read only a few. A source that fails keeps what it had and is tried again at the next run, and the rest carry on.

```sh
journalctl -u addr-news -n 60      # what the last runs did
cd /srv/addr/current && sudo -u addr ADDR_PUBLIC=1 ADDR_SUBURBS_DIR=/srv/addr/data/suburbs \
  ADDR_UPDATES_DIR=/srv/addr/data/updates node bin/news.cjs status      # each source
```

`status` fails when no source has been read for a day. One failed source doesn't fail the timer, so look at the second command now and then.

### Backups

The code is in the repo and the suburb data is on the computer that made it. Only the news archive exists nowhere else, and most of it could be read again from the sources.

`addr-backup.timer` copies it each day at 16:20 UTC, checks the copy, and keeps 14. They're on the same disk, so also bring them home, from your own computer:

```sh
rsync -a <server>:/srv/addr/backups/ ~/addr-backups/
```

To put one back:

```sh
systemctl stop addr-news.timer addr-news addr-web
cd /srv/addr/data/updates && rm -f updates.sqlite-wal updates.sqlite-shm
install -o addr -g addr -m 600 /srv/addr/backups/updates-<date>.sqlite updates.sqlite
systemctl start addr-web addr-news.timer
```

To start again on a new server, follow this page from the top and put the last copy back before you start the news timer.

### If something is wrong

| What you see | Look at |
| --- | --- |
| The website won't start | `journalctl -u addr-web -n 40`. It names the gap, the file or the setting that stopped it |
| Suburb pages say the data is unavailable | `journalctl -u addr-property -n 40`, then `addr.sh data back` |
| The browser can't connect | `systemctl status caddy`, then the domain's address record and the firewall |
| You need it offline now | `systemctl stop caddy` |

### Visitor records

Caddy, the website and the suburb reads don't log a visitor's address or page, and the privacy page says so. Caddy would note a failed request with the visitor's address, so `Caddyfile` leaves those notes out. If you turn on a request log anywhere, analytics or a service in front of the site, change the privacy page first.

### What hasn't been tried

This was written and tested without a server. The install and rollback script, the package and the backup ran on Linux with invented suburb data, and `systemd-analyze verify` accepts the units. The Caddyfile, the units running for real, the certificate and a full news refresh from the live sources still need a first run.
