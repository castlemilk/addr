import cambridge from "../../docs/mooroolbark-residential/upper-valley-returns/24-cambridge.json";

// Frozen comparisons are tied to the exact photograph used for both drawings.
export const roofPhotoReviews = [{
  slug: "24-cambridge-upper-return",
  scene: cambridge.scene,
  object: cambridge.object,
  sourceSha256: cambridge.sourceSha256,
  report: "upper-valley-returns/24-cambridge-photo-review.html",
  label: "Compare this junction on enhanced aerials",
}, {
  slug: "valley-human-matches",
  scene: cambridge.scene,
  object: cambridge.object,
  sourceSha256: cambridge.sourceSha256,
  report: "valley-colour-spans/review.html",
  label: "Review model valleys against human edits",
}, {
  slug: "valley-plane-check",
  scene: cambridge.scene,
  object: cambridge.object,
  sourceSha256: cambridge.sourceSha256,
  report: "valley-plane-context/review.html",
  label: "Review terrace edges and valley matches",
}, {
  slug: "paired-valley-review",
  scene: cambridge.scene,
  object: cambridge.object,
  sourceSha256: cambridge.sourceSha256,
  report: "paired-valley-junctions/review.html",
  label: "Compare paired valleys with signed roof edits",
}];
