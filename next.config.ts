import type { NextConfig } from "next";
import artwork from "./src/lib/community/artwork.json";
import { HERE } from "./src/lib/local/here";
import { publicFiles, publicProperty } from "./src/lib/public/routes";

// ADDR_PUBLIC=1 builds the public site: suburbs and local news, with every working tool left out.
// See docs/public-site.md. It is a separate build, so the two never overwrite each other.
const isPublic = process.env.ADDR_PUBLIC === "1";

// ADDR_MOCK=1 is set by scripts/mock, which runs addr on made-up data. See docs/local-mock.md. It marks every page and
// keeps the browser on this computer. It loads no data by itself.
const isMock = process.env.ADDR_MOCK === "1";
if (isMock && isPublic) throw Error("Made-up data can't go in the public site. Unset ADDR_MOCK.");
const mockPolicy = "default-src 'self' data: blob: 'unsafe-inline' 'unsafe-eval' http://127.0.0.1:* http://localhost:* ws://127.0.0.1:* ws://localhost:*; object-src 'none'";

// The public service has a port of its own, so both copies can run on one computer.
const propertyOrigin = `http://127.0.0.1:${process.env.ADDR_PROPERTY_PORT || (isPublic ? "8087" : process.env.SERVER_PORT || "8085")}`;

const nextConfig: NextConfig = {
  env: { NEXT_PUBLIC_ADDR_PUBLIC: isPublic ? "1" : "", ...(isPublic && { ADDR_PROPERTY_ORIGIN: propertyOrigin }) },
  ...(isPublic && {
    distDir: ".next-public",
    typescript: { tsconfigPath: "tsconfig.public.json" },
    // Next only sees files with these endings. A page or route without a `.public` file is never compiled,
    // so a new one stays out until someone adds it on purpose.
    pageExtensions: ["public.tsx", "public.ts"],
    poweredByHeader: false,
    // Everything the server needs, without the repo or its tools. scripts/public/package.mjs copies it.
    output: "standalone",
    async headers() {
      return [{ source: "/:path*", headers: Object.entries({
        "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
      }).map(([key, value]) => ({ key, value })) }];
    },
    // The pages both sites share take their held parts from these two files. Here they get the public ones.
    turbopack: { resolveAlias: Object.fromEntries(["held", "shell"].map(name =>
      ["@/components/public/" + name, "./src/components/public/" + name + ".public.tsx"])) },
  }),
  ...(isMock && {
    async headers() { return [{ source: "/:path*", headers: [{ key: "Content-Security-Policy", value: mockPolicy }] }]; },
  }),
  allowedDevOrigins: ["127.0.0.1"],
  images: {
    remotePatterns: [new URL("/addr/community/landscapes/*.webp", artwork.origin)],
    maximumRedirects: 0,
    // A host with little room to write sets how much of it resized pictures may take.
    ...(Number(process.env.ADDR_PICTURE_CACHE_MB) > 0 && { maximumDiskCacheSize: Number(process.env.ADDR_PICTURE_CACHE_MB) * 1e6 }),
    ...(isPublic && { localPatterns: [...publicFiles, "/_next/static/media/**"].map(pathname => ({ pathname, search: "" })) }),
  },
  // Keep same-origin links in Explorer. The Go service owns both transports.
  async rewrites() {
    const origin = propertyOrigin;
    if (isPublic) return Object.keys(publicProperty).map(source => ({ source, destination: origin + source }));
    // The service answers whoever this server passes on, and it may hold the private flood study. So only a request
    // from this computer goes through (src/lib/local). Suburb reads and address search have no study in them.
    const suburb = ["", "/boundary", "/properties"].map(rest => ["/api/v1/suburbs/:sal(\\d{5})" + rest, "/api/v1/suburbs/:sal" + rest]);
    const open = [...["/api/v1/search", "/api/v1/suburbs", "/api/v1/compare/suburbs"].map(source => [source, source]), ...suburb];
    const local = ["/api/v1/:path*", "/property.v1.PropertyService/:rpc"];
    return [
      ...open.map(([source, target]) => ({ source, destination: origin + target })),
      ...local.map(source => ({ source, destination: origin + source, has: [{ type: "header" as const, key: HERE, value: "1" }] })),
      ...local.map(source => ({ source, destination: "/api/local-only" })),
    ];
  },
  serverExternalPackages: ["node:sqlite"],
  // The repo root carries tens of GB of imagery, model weights and Python environments that the server-output file
  // tracer must never crawl: a build on 2026-09-29 grew past 90 GB of memory and stalled the machine before this
  // exclusion existed.
  outputFileTracingExcludes: {
    "*": [
      "./data/**", "./scripts/**", "./deploy/**", "./docs/**", "./bin/**", "./gen/**", "./.pnpm-store/**", "./.run/**", "./.venv/**",
      // Served directly from public or Cloudflare. Dynamic paths otherwise pull every
      // locality illustration into unrelated server routes.
      "./public/addr/community/landscapes/**",
    ],
  },
};

export default nextConfig;
