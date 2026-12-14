# Cramillion deployment

Cramillion is served at `https://thepollitosd.github.io/cramillion/`. Its room Worker is `https://cramillion-rooms.diegobarriosb10.workers.dev`.

The public beta opens automatically at **December 13, 2026, 4:30 PM PST** (`2026-12-14T00:30:00Z`). `lib/launch.js` is shared by the frontend and Worker. Before that time the site shows a countdown and the Worker returns 503 for room requests. The Worker uses its own clock, so changing a device clock cannot open rooms early.

## Updating

1. In `cramillion/`, run `npm test`; run `npm run coverage` to inspect content gaps.
2. Bump `VERSION` in `sw.js` when changing cached frontend files.
3. Stage only intended `cramillion/` files and push `main`. Unrelated Meadow changes are present in this working tree.
4. Wait for GitHub Pages deployment and check the live URL.
5. For Worker changes, run `npm run deploy` from `cramillion/worker/` with a Cloudflare login that has Workers write permission. Check `/health` with the GitHub Pages `Origin` header.

After launch, test solo play and a two-device room. Content is still being expanded and has not completed the original editorial coverage plan. Keep `ALLOWED_ORIGIN` restricted to the site and add aggregate error and connection monitoring without retaining answer histories.

Cloudflare Web Analytics is installed on the Cramillion page only. It reports page views, visits, referrals, and page performance in the account's Web Analytics dashboard; it does not instrument questions, answers, nicknames, or local progress.
