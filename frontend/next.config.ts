import type { NextConfig } from "next";

// Two build modes. Normally this is a server app that talks to the FastAPI backend.
// With NEXT_PUBLIC_SNAPSHOT=1 it builds to static files that replay recorded API
// responses, which is what gets published as the public demo link.
const snapshot = process.env.NEXT_PUBLIC_SNAPSHOT === "1";

const nextConfig: NextConfig = {
  output: snapshot ? "export" : "standalone",
  images: { unoptimized: true },
  trailingSlash: snapshot,
};

export default nextConfig;
