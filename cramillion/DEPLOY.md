# Cramillion deployment

Frontend: `https://thepollitosd.github.io/cramillion/`

Worker: `https://cramillion-rooms.diegobarriosb10.workers.dev`

The December 13, 2026 4:30 PM PST launch time has passed. The site and Worker should now open normally.

## Current release readiness

The Worker is deployed as version `020bee47-428e-46f5-90d9-e1e32039fdc7` with the existing `cramillion-question-bank` D1 binding and grading secret. `/health` returns `2026.12.14-bank.1`. The imported 24,250-question bank returned a live question-session response with no answer key. Do not create or seed another database.

## Worker verification

From PowerShell in `cramillion/worker`, check the live Worker:

```powershell
curl.exe -i -H "Origin: https://thepollitosd.github.io" https://cramillion-rooms.diegobarriosb10.workers.dev/health
```

The health response version must match `CONTENT_VERSION` in `content/catalog.js`. Verify a `/bank/sessions` request returns prompts and encrypted tickets without answer keys before publishing the Pages update.

```powershell
curl.exe -i -H "Origin: https://thepollitosd.github.io" -H "Content-Type: application/json" -d '{"version":"2026.12.14-bank.1","courseId":"calc","units":[1],"count":1,"type":"mcq"}' https://cramillion-rooms.diegobarriosb10.workers.dev/bank/sessions
```

## Publish GitHub Pages

1. Review the Cramillion changes and confirm `.private-bank/` remains ignored. Never add the draft JSONL or SQL seed to Git.
2. Stage only the intended Cramillion files; this checkout also contains unrelated Meadow changes.
3. Push the intended changes to the repository’s Pages branch and wait for the GitHub Pages deployment.
4. Open the live URL in a fresh tab and confirm the current content version, course selector, solo question loading, and a live room on two devices.

The service worker cache version must be bumped whenever a cached frontend file changes. It is currently `2026.12.14-bank.1` to match the imported coverage metadata and Worker.

## Usage profile

Each question set uses bounded, indexed D1 selection. A solo dive makes a bank-session request and opens one grading WebSocket; answers are sent as messages on that connection. Solo question play needs an internet connection; cached guides and flashcards remain available offline. Aggregate Worker errors and connection counts may be monitored, but do not collect student answer histories, names, or room tokens.

The import reported **97,000 D1 rows written** for the 24,250-row seed. Avoid another seed or migration write today. D1 allows 5 million row reads per day; the session smoke test uses reads only. Workers Free allows 100,000 requests per day. [D1 pricing](https://developers.cloudflare.com/d1/platform/pricing/) · [Workers pricing](https://developers.cloudflare.com/workers/platform/pricing/)
