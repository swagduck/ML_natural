# Contributing to Disaster Globe

Contributions, bug reports, and documentation improvements are welcome. Please keep pull requests focused, verified, and aligned with the project's safety, privacy, and performance invariants.

## Local Verification Checklist

Before opening a pull request, run the relevant checks locally:

```bash
# TypeScript typecheck across shared, server, and web
npm run typecheck

# Full production build
npm run build

# Server + Web Vitest suites (uses mongodb-memory-server; no external DB required)
npm test

# Offline Python pipeline & ML unit tests (no network or GPU required)
python -m pytest pipeline/tests ml/tests -m "not network and not gpu"
```

If your changes touch frontend layout, panels, or the **Near Me** feature, also run the local Playwright checks against a running `npm run dev` server:

```bash
npm run layout:check
npm run test:near
```

## Project Invariants & Code Style

- **Formatting:** Follow [.editorconfig](.editorconfig) (2-space indent for TS/JS/CSS/HTML/JSON/YAML, 4-space indent for Python, LF line endings).
- **Everything stays in-page:** Do **not** add `window.open`, `target="_blank"`, or `<a href>` links to external websites in `web/`. External data sources are credited as plain text in the footer and attribution dialog (kept in sync with [DATA_SOURCES.md](DATA_SOURCES.md)).
- **Unified layout system:** Place all new UI inside `web/src/ui/layoutManager.ts` docks — do not introduce ad-hoc absolutely positioned panels or numeric `z-index` values.
- **60 fps render budget:** Keep GPU draw calls near ~20 (budget ≤ 30) and avoid object allocations or DOM layout reads inside `requestAnimationFrame`.
- **Near Me privacy:** Never transmit user coordinates to the server, never store them in MongoDB, and never put them in URLs or logs.
- **Honest verification wording:** Always frame ERA5 comparisons as **closeness to ERA5**, never as proof of closeness to ground reality.

## Security & No Secrets Policy

- **Never** post `.env` files, `MONGODB_URI` connection strings, passwords, API keys, or personal paths in issues, PR descriptions, screenshots, or commit messages.
- Do **not** commit generated forecast PNGs (`server/public/weather/`), verification archives (`pipeline/archive/`), training datasets (`ml/data/`), or ad-hoc run outputs (`ml/artifacts/`).
- To report a security vulnerability privately, follow [SECURITY.md](SECURITY.md).
