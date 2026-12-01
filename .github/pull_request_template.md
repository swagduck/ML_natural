## Summary

<!-- Briefly describe what changed and why. -->

## Verification Checklist

- [ ] `npm run typecheck`, `npm run build`, and `npm test` pass locally
- [ ] `python -m pytest pipeline/tests ml/tests -m "not network and not gpu"` passes locally
- [ ] If UI/layout or Near Me changed: `npm run layout:check` and `npm run test:near` pass locally
- [ ] No secrets, `.env` files, personal identifiers, or raw datasets/logs included
- [ ] In-page UI invariant preserved (no `window.open`, `target="_blank"`, or external `<a href>` in `web/`)
- [ ] Documentation (`README.md`, `DATA_SOURCES.md`, `docs/`) updated if behavior or attribution changed
