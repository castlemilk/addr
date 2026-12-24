# syntax=docker/dockerfile:1
# The whole public site in one image: the website, the suburb reads behind it, the news refresh and the public data.
# Build it with `task public:image`, which sends only committed files and the public data. See docs/public-server.md.

FROM --platform=$BUILDPLATFORM golang:1.27-alpine AS service
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd cmd
COPY internal internal
COPY gen gen
ARG TARGETARCH
RUN CGO_ENABLED=0 GOOS=linux GOARCH=$TARGETARCH go build -trimpath -ldflags="-s -w" -o /geoserver ./cmd/server

# The website is built on this computer's own kind of processor, so a Mac doesn't have to imitate the server's. Only the
# picture resizer has a part for each kind, and it comes along for both.
FROM --platform=$BUILDPLATFORM node:26.13.1-slim AS site
ARG TARGETARCH
WORKDIR /src
ENV NEXT_TELEMETRY_DISABLED=1 ADDR_PUBLIC=1
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
RUN npm install --global "$(node -p 'require("./package.json").packageManager')" \
 && case "$TARGETARCH" in amd64) cpu=x64;; *) cpu="$TARGETARCH";; esac \
 && pnpm install --frozen-lockfile --os=linux --libc=glibc --cpu=current --cpu="$cpu" \
 && ls -d node_modules/.pnpm/@img+sharp-linux-"$cpu"@*
COPY . .
COPY --from=service /geoserver bin/geoserver
# Deephost gives a running image 64 MB to write in, so resized pictures may take 16 of it.
ARG ADDR_COMMIT
RUN ADDR_PICTURE_CACHE_MB=16 pnpm build \
 && pnpm exec esbuild scripts/property-evidence.ts --bundle --platform=node --format=cjs --external:sharp --outfile=bin/property-evidence.cjs \
 && ADDR_COMMIT="$ADDR_COMMIT" node scripts/public/package.mjs \
 && mv "$(readlink -f dist/public/latest)" /addr \
 && case "$TARGETARCH" in amd64) cpu=x64;; *) cpu="$TARGETARCH";; esac \
 && ls /addr/node_modules/.pnpm/@img+sharp-linux-"$cpu"@*/node_modules/@img/sharp-linux-"$cpu"/lib/*.node \
 && rm -rf /addr/.next-public/cache && ln -s /tmp/next /addr/.next-public/cache
COPY --from=data . /addr/public-data
RUN cd /addr && node bin/check.cjs public-data

FROM node:26.13.1-slim
WORKDIR /srv/addr
COPY --from=site /addr ./
COPY deploy/deephost/start.mjs deploy/deephost/news-store.mjs ./
# Everything here is read-only when it runs. Only /tmp can be written, and it is emptied with each new copy.
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 ADDR_PUBLIC=1 HOSTNAME=0.0.0.0 PORT=8080 \
    ADDR_SUBURBS_DIR=/srv/addr/public-data/suburbs ADDR_NEWS_COPY=/srv/addr/public-data/updates/updates.sqlite ADDR_UPDATES_DIR=/tmp/updates
USER 10001:10001
EXPOSE 8080
CMD ["node","start.mjs"]
