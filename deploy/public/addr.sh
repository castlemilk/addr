#!/usr/bin/env bash
# Puts a packed public site live on this server, or goes back to the one before.
#   sudo ./addr.sh install addr-public-<commit>.tar.gz
#   sudo ./addr.sh rollback
#   sudo ./addr.sh data <release>.sqlite      a public suburb release, or `data back` for the one before
#   sudo ./addr.sh status
# A release or data file that doesn't answer is taken back out by itself.
set -euo pipefail

root=${ADDR_ROOT:-/srv/addr}
restart=${ADDR_RESTART:-systemctl restart addr-property addr-web}
site=${ADDR_SITE:-http://localhost:3018}
releases=$root/releases
suburbs=$root/data/suburbs
export ADDR_PUBLIC=1 ADDR_SUBURBS_DIR=$suburbs ADDR_UPDATES_DIR=$root/data/updates

live() { basename "$(readlink "$root/current" 2>/dev/null || true)"; }
point() { ln -sfn "releases/$1" "$root/current.new" && mv -Tf "$root/current.new" "$root/current"; }
well() {
  for _ in $(seq 1 "${ADDR_TRIES:-20}"); do
    if (cd "$root/current" && node bin/health.cjs "$site" --started) >/tmp/addr-health.$$ 2>&1; then rm -f /tmp/addr-health.$$; return 0; fi
    sleep 1.5
  done
  grep -v Warning /tmp/addr-health.$$ >&2 || true
  rm -f /tmp/addr-health.$$
  return 1
}
field() { node -p "try{JSON.parse(require('fs').readFileSync('$suburbs/current.json','utf8')).$1||''}catch{''}"; }
use() { # use <version> <version before it>. The site sees the new file at its next read, with no restart.
  node -e "const [,file,active,previous]=process.argv,fs=require('fs');fs.writeFileSync(file+'.new',JSON.stringify({active,previous:previous||null}));fs.renameSync(file+'.new',file)" "$suburbs/current.json" "$1" "$2"
}
go() { # go <new> <old>
  point "$1"
  if $restart && well; then
    if [ -n "$2" ]; then echo "$2" >"$root/previous"; fi
    echo "Live: $1"; return 0
  fi
  echo "$1 didn't come up." >&2
  if [ -n "$2" ]; then
    point "$2"; $restart || true
    if well; then echo "Back on $2." >&2; else echo "$2 isn't answering either. See: journalctl -u addr-web -u addr-property" >&2; fi
  fi
  return 1
}

case ${1:-} in
install)
  archive=${2:?Name the archive to install}
  name=$(basename "$archive" .tar.gz)
  [[ $name =~ ^addr-public-[0-9a-f]{12}(-changed)?$ ]] || { echo "That isn't an addr package: $archive" >&2; exit 1; }
  old=$(live)
  if [ "$name" = "$old" ]; then echo "$name is already live."; exit 0; fi
  mkdir -p "$releases"
  # An earlier try at the same release may have left half of it.
  if [ -e "$releases/$name" ]; then echo "$name is already unpacked, so that copy is used."; else
    part=$(mktemp -d "$releases/.part-XXXXXX")
    trap 'rm -rf "$part"' EXIT
    tar -xzf "$archive" -C "$part"
    [ -f "$part/$name/server.js" ] || { echo "The archive is missing server.js" >&2; exit 1; }
    mkdir -p "$part/$name/.next-public/cache"
    if [ "$(id -u)" = 0 ] && id addr >/dev/null 2>&1; then chown -R root:root "$part/$name"; chown addr:addr "$part/$name/.next-public/cache"; fi
    mv "$part/$name" "$releases/$name"
  fi
  (cd "$releases/$name" && node bin/check.cjs "$root/data" "$releases/$name")
  go "$name" "$old"
  ;;
rollback)
  old=$(live); before=$(cat "$root/previous" 2>/dev/null || true)
  [ -n "$before" ] && [ -d "$releases/$before" ] || { echo "There's no earlier release here to go back to." >&2; exit 1; }
  go "$before" "$old"
  ;;
data)
  now=$(field active); before=$(field previous)
  if [ "${2:?Name the release file, or say back}" = back ]; then
    next=$(field previous)
    [ -n "$next" ] && [ -f "$suburbs/releases/$next.sqlite" ] || { echo "There's no earlier suburb release here to go back to." >&2; exit 1; }
  else
    next=$(basename "$2" .sqlite)
    # A release is named after its own contents, so a cut-off copy doesn't get in.
    [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$next" ] || { echo "$2 isn't whole, or isn't a suburb release." >&2; exit 1; }
    if [ "$next" = "$now" ]; then echo "That release is already in use."; exit 0; fi
    mkdir -p "$suburbs/releases"
    cp "$2" "$suburbs/releases/$next.part"
    chmod 644 "$suburbs/releases/$next.part"
    mv "$suburbs/releases/$next.part" "$suburbs/releases/$next.sqlite"
    if [ -e "$root/current" ] && ! (cd "$root/current" && node bin/check.cjs "$suburbs"); then rm "$suburbs/releases/$next.sqlite"; exit 1; fi
  fi
  use "$next" "$now"
  if [ ! -e "$root/current" ]; then echo "Suburb data in place: $next"; exit 0; fi
  if well; then echo "Suburb data in use: $next"; exit 0; fi
  echo "The site isn't well with that data." >&2
  if [ -n "$now" ]; then use "$now" "$before"; echo "Back on $now." >&2; fi
  exit 1
  ;;
status)
  echo "Live: $(live)"; echo "Before it: $(cat "$root/previous" 2>/dev/null || echo none)"
  cd "$root/current" && node bin/health.cjs "$site"
  ;;
*) sed -n '2,7p' "$0" | cut -c3-; exit 1 ;;
esac
