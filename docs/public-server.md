# Run the public site on a server

One Linux server with its own disk runs the whole [public site](public-site.md): the website, the suburb reads behind it, the news refresh and a daily copy of the news archive. Nothing here depends on one host. There are no keys or passwords, because the site needs none.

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

## Before the first launch

- Fill the gaps in [`src/lib/public/owner.ts`](../src/lib/public/owner.ts). The site won't start until you do.
- Run `task public:data` on the computer that has the full suburb release. **Copy nothing from `data/` to the server except the one file that makes.** The flood study, and anything made from it, stays on that computer.

## Set up the server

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

## Build a version

The package runs on the kind of computer that built it, so build on Linux. That can be the server itself or another one, in a clean copy of the repo:

```sh
task public:build     # → dist/public/addr-public-<commit>.tar.gz
task public:verify    # starts that package on invented data and asks it for everything
```

A name that ends in `-changed` was built from files that aren't committed. Don't install one. The Mac you work on can build and preview the site, but that package won't run on the server.

## Install it the first time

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

## Change something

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

## News

`addr-news.timer` starts a refresh every 15 minutes. Each source has its own times, so most runs read only a few. A source that fails keeps what it had and is tried again at the next run, and the rest carry on.

```sh
journalctl -u addr-news -n 60      # what the last runs did
cd /srv/addr/current && sudo -u addr ADDR_PUBLIC=1 ADDR_SUBURBS_DIR=/srv/addr/data/suburbs \
  ADDR_UPDATES_DIR=/srv/addr/data/updates node bin/news.cjs status      # each source
```

`status` fails when no source has been read for a day. One failed source doesn't fail the timer, so look at the second command now and then.

## Backups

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

## If something is wrong

| What you see | Look at |
| --- | --- |
| The website won't start | `journalctl -u addr-web -n 40`. It names the gap, the file or the setting that stopped it |
| Suburb pages say the data is unavailable | `journalctl -u addr-property -n 40`, then `addr.sh data back` |
| The browser can't connect | `systemctl status caddy`, then the domain's address record and the firewall |
| You need it offline now | `systemctl stop caddy` |

## Visitor records

Caddy, the website and the suburb reads don't log requests, and the privacy page says so. Caddy would note a failed request with the visitor's address, so `Caddyfile` leaves those notes out. If you turn on a request log anywhere, analytics or a service in front of the site, change the privacy page first.

## What hasn't been tried

This was written and tested without a server. The install and rollback script, the package and the backup ran on Linux with invented suburb data, and `systemd-analyze verify` accepts the units. The Caddyfile, the units running for real, the certificate and a full news refresh from the live sources still need a first run.
