# What mock-browser.yaml runs once it has addr's code. It is started from the top of the repo, in a container of its own.
set -eu
: "${CUTTLE_ARTIFACT_DIR:?Cuttlefish gave this job nowhere to keep pictures}"

# Everything below is installed in this container and goes when it does.
apt-get update -qq
apt-get install -y -qq --no-install-recommends chromium fonts-liberation golang-go python3-pip
npm install -g --silent pnpm@11.23.0
pip install -q --break-system-packages --root-user-action=ignore uv==0.11.32
go env -w GOTOOLCHAIN=auto # Debian's Go fetches the version go.mod asks for.
go install github.com/go-task/task/v3/cmd/task@v3.55.0
export CI=1 PATH="$HOME/go/bin:$PATH"
task setup

# Chromium's own sandbox doesn't start for root in a container. The container is the wall here,
# and the pages can only reach this container.
export CHROME_PATH=/usr/local/bin/addr-chromium
printf '#!/bin/sh\nexec chromium --no-sandbox --disable-dev-shm-usage "$@"\n' > "$CHROME_PATH"
chmod +x "$CHROME_PATH"

# Checks some screens, then keeps their results and pictures, right or wrong.
wrong=0
look() {
  name=$1 kept=$2; shift 2
  echo "== $name =="
  OUT_DIR="/tmp/pictures/$name" task mock:browser -- "$@" || wrong=1
  if [ ! -f "/tmp/pictures/$name/results.json" ]; then
    echo "The $name check stopped before it finished."
    cp -R .mock/logs "$CUTTLE_ARTIFACT_DIR/logs" || true
    exit 1
  fi
  node scripts/mock/keep.mjs "$name" "/tmp/pictures/$name" "$CUTTLE_ARTIFACT_DIR" $kept
}
look council "" --only council
look all council
exit $wrong
