import type { Metadata } from "next";

const PREVIEW = {
  url: "/preview.png",
  width: 1200,
  height: 630,
  alt: "vitals. An EKG for a language model. Research instrument. Replays are authored, not recorded.",
};

/**
 * Title, description and link preview for one page. The image is repeated on
 * every page because a child's openGraph object replaces its parent's.
 * Relative URLs resolve against metadataBase in app/layout.tsx.
 */
export function pageMetadata({
  title,
  description,
  path,
}: {
  title: string;
  description: string;
  path: string;
}): Metadata {
  return {
    title,
    description,
    openGraph: { title, description, type: "website", url: path, images: [PREVIEW] },
    twitter: { card: "summary_large_image", title, description, images: [PREVIEW] },
  };
}
