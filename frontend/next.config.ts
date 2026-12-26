import type { NextConfig } from "next";

// Two build modes. Normally this is a server app that talks to the FastAPI backend.
// With NEXT_PUBLIC_SNAPSHOT=1 it builds to static files that replay recorded API
// responses, which is what gets published as the public demo link.
const snapshot = process.env.NEXT_PUBLIC_SNAPSHOT === "1";
// Static export that talks to a real API instead of replaying a recording.
const staticExport = snapshot || process.env.NEXT_PUBLIC_EXPORT === "1";
// Set when the snapshot is published under a subpath, as it is on GitHub Pages
// (https://gunjannnn30.github.io/writing-search/). Empty for local and Vercel.
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

const nextConfig: NextConfig = {
  output: staticExport ? "export" : "standalone",
  basePath,
  images: { unoptimized: true },
  trailingSlash: staticExport,
};

export default nextConfig;
