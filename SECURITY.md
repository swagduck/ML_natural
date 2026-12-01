# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` branch.

| Version / Branch | Supported |
| ---------------- | --------- |
| `main` (latest)  | Yes       |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately through **GitHub private vulnerability reporting** via the **Security** tab of this repository (`Security` -> `Report a vulnerability`).

Please include:

1. Affected component (`server`, `web`, `pipeline`, or `ml`) and version/commit.
2. Clear reproduction steps or proof of concept.
3. Expected impact and any suggested remediation.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Deployment Security Checklist

If you clone and deploy Disaster Globe to a public server:

1. **Database credentials & network isolation (MongoDB Atlas or self-hosted)**:
   - Never commit `.env` files or put `MONGODB_URI` in frontend code, client bundles, or public CI logs.
   - In MongoDB Atlas, restrict **Network Access (IP Access List)** to your application server's static IP(s) or VPC peering — do not leave `0.0.0.0/0` open in production.
   - Create a **least-privilege database user** granted only `readWrite` on the single `disaster_globe` database (never `atlasAdmin` or cluster-wide roles).
   - For local development with `docker-compose.yml`, MongoDB is bound exclusively to `127.0.0.1:27017`.

2. **CORS & production mode**:
   - Set `NODE_ENV=production` in production environments.
   - Set `CORS_ORIGIN` explicitly to your deployed frontend origin(s), e.g., `https://your-domain.example`.
   - In production mode, omitting `CORS_ORIGIN` disables cross-origin requests and setting `CORS_ORIGIN=*` fails fast at startup.

3. **API rate limiting & reverse proxy**:
   - Public `/api/*` routes (excluding `/api/health` and immutable static `/weather/*` & `/geo/*` assets) enforce IP-based rate limiting via `@fastify/rate-limit` (`RATE_LIMIT_MAX` / `RATE_LIMIT_WINDOW_MS`).
   - Run the Fastify server behind a TLS-terminating reverse proxy (e.g., Nginx, Caddy, or Cloudflare) and configure trusted proxy headers if needed.

4. **Error handling & data exposure**:
   - In `NODE_ENV=production`, 5xx responses return a generic `Internal server error` message with no stack traces or database URIs.
   - All MongoDB connection strings are masked before logging.
   - Public event endpoints never expose raw upstream payloads (`raw` is projected out) or server environment variables.

5. **User location privacy ("Near me")**:
   - Browser geolocation coordinates are processed strictly client-side against already-loaded events and are never transmitted to the server, logged, stored in MongoDB, or placed in URLs.
