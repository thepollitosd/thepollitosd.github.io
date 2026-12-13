# Cramillion

An independent, account-free AP study ocean built beside Mathillion. The krill sprite and expression parser are extracted from Mathillion; its page, assets, and save key remain unchanged.

**Development preview; not approved for public launch.** Run `npm run coverage` to see missing curriculum coverage and review. `npm run release:check` exits nonzero until the requirements pass. Nothing has been deployed by this change.

## Run locally

From this folder:

```powershell
npm run serve
```

Open http://127.0.0.1:4190/cramillion/. No frontend installation or build is required. For live rooms, in a second terminal:

```powershell
cd worker
npm ci
npm run dev -- --port 8787 --local
```

`config.js` connects localhost previews to the Worker at `http://127.0.0.1:8787` automatically. Its production origin stays blank until a backend is deployed. When changing cached frontend modules, bump the service worker version; an existing app may need all tabs closed before the waiting worker activates.

## What is implemented

The interface now reuses Mathillion’s actual continuous ocean renderer (boat, clouds, fish, kelp, and depth zones), pixel-letter logo treatment, compact HUD, interactive expression-tree keyboard, and descent transitions. Question and solution rendering uses Mathillion’s MathML helpers for fractions, limits, integrals, powers, and equations. Common generator families have explicit worked steps; other explanations are presented progressively, with sign/factor feedback and a formatted final answer. Study examples and completed race logs use the same formatting.

The menu groups course/unit selection, Study–Practice–Dive activity routes, and utility actions. Selection changes remain drafts until an activity is chosen. Resume, settings, collection, and content status preserve the current question and input; changing activity saves answered questions and ends the current dive. Home course tabs select in place, unit configuration can be canceled, and accepted course/unit preferences are remembered per course on the device. Settings and the krill collection are separate views. Activity headers consistently expose the current course and unit focus.

- Course/unit selection; unit outlines, summary guides, worked examples, recall cards, and written practice with self-review rubrics.
- Standard seven-question dives; endless practice, three-life survival, three-minute challenges, and room-code races.
- Seeded numerical and expression templates, local grading, numeric tolerances, significant figures, and explanations. Expressions reuse Mathillion’s deterministic parser and compare sample points; this is not a complete algebra proof system.
- A fixed APUSH bank compiled at authoring time. No runtime AI or historical question generation.
- Course/skill progress, missed-question practice, card tracking, cosmetics, optional one-time Mathillion totals/skin import, scoped offline caching, mobile layout, keyboard controls, and reduced motion.
- Cloudflare Worker/Durable Object rooms: authoritative grading, 2–20 players, ten questions, ten-minute races, ties by accuracy, reconnect tokens, validation, request/message limits, and 30-minute idle expiry.

Solo runs use 1,000 m per correct answer. Selected derivative templates also recognize specific intermediate mistakes for 500 m partial credit. Survival still consumes a life unless the answer is fully correct. Competitive races award depth only for fully correct answers. Recall-card concept questions remain in study/practice; calculus and chemistry dive decks prioritize generated mathematical problems. Original Mathillion retains its broader hand-authored partial-credit rules.

## Edit content

`content/catalog.js` contains framework editions, units, topic inventories, and review checklists. These topic labels are an authoring outline, not a certified transcription of every official learning objective. `content/templates.js` contains question families with explicit parameter ranges, graders, and explanations. Increment a family’s version when changing its generation or answer logic.

Edit the original multiple-choice items in `content/history.js` or the six-field fact records in `content/history-facts.js`. Recompile the fixed expanded bank with:

```powershell
npm run content:build
```

The four aspects of each fact record become distinct description, context, consequence, and chronology prompts. Compilation never marks them reviewed. Review distractors for ambiguity and historical plausibility; date/period options in particular need editorial scrutiny. Source URLs are starting references, not proof that individual items have been verified.

Guides and written-response practice are in `content/guides.js` and `content/study-material.js`. Every unit has four dedicated conceptual recall cards alongside practice cards; APUSH has unit-specific argument prompts and sample responses. The current summary guides and rubrics are starting material, not complete topic lessons or official AP scoring guides. `content/stimuli.js` adds attributed source-analysis sets, explicitly labeling adapted material as paraphrase.

Editorial overrides belong in `content/reviews.js`, so rebuilding the question bank does not erase them. Its examples show unit/material approval, topic family checklists, and version-specific item/source review. Increment item/template versions when changing their meaning, then review the new version again. Fact records accept an optional seventh field for their version (default 1). Preserve existing fact-record order and append new records to retain IDs; review changed distractors too when modifying the bank.

To approve a unit, verify its guide/cards/written material; map and review every topic’s applicable question families; implement the required templates or fixed items; and review their grading/explanations. APUSH additionally requires at least 100 reviewed source-verified items per unit, historical skill coverage, and attributed stimulus sets. Never change review flags merely to make the gate green.

## Tests

```powershell
npm test
npm run coverage
npm run release:check
```

Tests sample 500 seeds per generator and exercise parser behavior, reference calculations, unique content records, progress import, race authorization, payload redaction, submission ordering, ties, and deadlines. Coverage failures are expected during authoring.

Browser suites under `qa/` use an installed Playwright module and Chromium. Set `PLAYWRIGHT_MODULE` to its import path/file URL and `CHROMIUM_PATH` to the browser executable; start the frontend and, for the live suite, local Worker first. From the repository root run `node cramillion/qa/browser-check.mjs` and `node cramillion/qa/live-browser.mjs`. Set `COURSE` to `calc`, `chem`, or `apush` to exercise each race bank. Generated screenshots are ignored by Git.

## Deployment and boundaries

The frontend is compatible with GitHub Pages at `/cramillion/`. Public release remains blocked by curriculum completion and review. A localhost preview is private to the laptop; `noindex` is not access control. A remotely hosted private preview needs hosting access controls and is not configured here.

The Worker configuration now allows the GitHub Pages origin and disables draft rooms by default. `npm run dev` overrides those values for the local preview. Run the release gate before deploying with an authenticated Cloudflare account. Then set `productionOrigin` in the frontend config to the deployed HTTPS Worker origin and bump the service worker version. The frontend displays a launch-blocked screen away from localhost until coverage passes, although this is not access control for static content files. See [DEPLOY.md](DEPLOY.md) for the release sequence.

Room tokens live in session storage, are never included in public room snapshots, and authorize reconnection. Room state is temporary and deleted on idle expiry. The server does not store raw submitted answers or persistent student histories. IP-derived rate-limit keys expire; the raw IP is not persisted. Worker observability is disabled to avoid logging room tokens in WebSocket URLs. The optional `METRICS` Analytics Engine binding accepts only aggregate event names and counts (`socket_connected`, `request_error`, `message_error`); enable a dataset and alerts during production setup, without adding tokens, nicknames, room codes, or submitted answers.

Still required for the agreed launch: exhaustive reviewed calculus/chemistry families, complete instructional guides, APUSH item/source/distractor review and broader skill coverage, additional free-response and graphical families, authenticated private hosting, and enabled production monitoring. The app’s coverage log reports the unfinished work instead of presenting draft content as complete.
