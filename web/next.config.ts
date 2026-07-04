import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The public demo ships as a pure static export (replay mode).
  // Live mode is a runtime flag (NEXT_PUBLIC_VITALS_LIVE=1) and expects a
  // reverse proxy to provide /api/live per contracts/sse-protocol.md.
  output: "export",
};

export default nextConfig;
