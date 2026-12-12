import { readFile } from "node:fs/promises";
import path from "node:path";
import { roofPhotoReviews } from "@/lib/roof-photo-reviews";
import { scenePath } from "@/lib/scene-store";

export async function GET(_request: Request, context: RouteContext<"/scenes/photo-review/[slug]">) {
  const { slug } = await context.params;
  const review = roofPhotoReviews.find(entry => entry.slug === slug);
  if (!review) return new Response("Photo comparison unavailable", { status: 404 });

  try {
    const frame = JSON.parse(await readFile(path.join(scenePath(review.scene), "latest.json"), "utf8"));
    if (frame.image_sha256 !== review.sourceSha256)
      return new Response("The scene photograph has changed since this comparison.", { status: 409 });

    const html = await readFile(path.join(process.cwd(), "docs/mooroolbark-residential", review.report), "utf8");
    return new Response(html, { headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "private, no-store",
      "Content-Security-Policy": "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; form-action 'none'; base-uri 'none'",
    } });
  } catch {
    return new Response("Photo comparison unavailable", { status: 404 });
  }
}
