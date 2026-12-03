import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  turbopack: {
    root: __dirname,
  },
  experimental: {
    proxyTimeout: 120_000,
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        // In production (Vercel), route /api/* to the serverless Python handler (api/index.py)
        // In local development, proxy to the uvicorn server running on IPv4 127.0.0.1:8000
        destination: process.env.NODE_ENV === "production"
          ? "/api"
          : "http://127.0.0.1:8000/:path*",
      },
    ];
  },
};

export default nextConfig;
