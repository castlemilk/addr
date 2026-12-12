// The standalone workspace owns its own authentication. Self-hosted installations
// can link directly to their Fieldwork service or to a configured /annotations.
export const FIELDWORK_URL = process.env.NEXT_PUBLIC_FIELDWORK_URL || "https://fieldwork-annotations.ben-ebsworth.workers.dev";
