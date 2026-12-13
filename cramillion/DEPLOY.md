# Cramillion deployment

The repository serves static files from its root on GitHub Pages. Cramillion's path is `/cramillion/`; the live rooms run as a separate Cloudflare Worker with a Durable Object binding.

## Current release status

`npm test` passes, and `wrangler deploy --dry-run` builds the Worker. `npm run release:check` currently fails: no course units are reviewed, and AP World History has 12–13 questions per unit against the planned 100 reviewed items. The frontend blocks play on public hosts while this gate fails. The Worker returns 503 for room creation with its production defaults. Publishing these files now would show the blocked screen, not a playable public release.

## When the release gate passes

1. In `cramillion/`, run `npm ci` only if dependencies are added later, then `npm test` and `npm run release:check`. Resolve every reported blocker in version-controlled content and reviews.
2. In `cramillion/worker/`, run `npm ci`, `npm run deploy`, and record the resulting HTTPS `workers.dev` URL. The `wrangler.toml` production variables allow only `https://thepollitosd.github.io` and keep draft content disabled. Configure a Cloudflare account with Durable Objects access. Set up aggregate error/connection monitoring before launch.
3. Put the deployed Worker origin (without a trailing slash) in `productionOrigin` in `cramillion/config.js`. Bump `VERSION` in `cramillion/sw.js` so existing installs receive the new configuration. Remove `noindex,nofollow` from `cramillion/index.html` when the public site should be indexed.
4. Stage only the intended `cramillion/` files; the working tree currently contains unrelated Meadow edits. Commit and push to `main` after checking the diff. Confirm GitHub Pages serves `https://thepollitosd.github.io/cramillion/` and that both solo play and a two-device room work against the deployed Worker.

Do not turn on `ALLOW_DRAFT_CONTENT` in production to bypass the content gate. Local development uses `npm run dev` in `worker/`, which supplies local origin and draft overrides.
