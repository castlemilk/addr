import type { NextConfig } from "next";
import artwork from "./src/lib/community/artwork.json";

const nextConfig: NextConfig = {
  allowedDevOrigins: ["127.0.0.1"],
  images: {
    remotePatterns: [new URL("/addr/community/landscapes/*.webp", artwork.origin)],
    maximumRedirects: 0,
  },
  // Keep same-origin links in Explorer. The Go service owns both transports.
  async rewrites() {
    const port = process.env.ADDR_PROPERTY_PORT || process.env.SERVER_PORT || "8085";
    const origin = `http://127.0.0.1:${port}`;
    return [
      { source: "/api/v1/:path*", destination: `${origin}/api/v1/:path*` },
      { source: "/property.v1.PropertyService/:rpc", destination: `${origin}/property.v1.PropertyService/:rpc` },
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
