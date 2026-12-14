# Cramillion

An independent, account-free AP study ocean built beside Mathillion. The krill sprite and expression parser are extracted from Mathillion; its page, assets, and save key remain unchanged.

The scheduled public beta time (December 13, 2026 at 4:30 PM PST) has passed. This codebase is prepared to serve the expanded course catalog and imported question bank after the Worker’s D1 database and secret are configured.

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

`config.js` connects localhost previews to the Worker at `http://127.0.0.1:8787` automatically and points production to the Cramillion Worker. Solo questions require the Worker’s D1 binding and grading secret. When changing cached frontend modules, bump the service worker version; an existing app may need all tabs closed before the waiting worker activates.

## What is implemented

The interface reuses Mathillion’s continuous ocean renderer (boat, clouds, fish, kelp, and depth zones), pixel-letter logo treatment, compact HUD, and descent transitions. Imported questions can include formatted math, graphs, tables, diagrams, and media. The Worker grades answers and returns explanations; written responses use private, on-device self-review.

The menu groups course/unit selection, Study–Practice–Dive activity routes, and utility actions. Selection changes remain drafts until an activity is chosen. Resume, settings, collection, and content status preserve the current question and input; changing activity saves answered questions and ends the current dive. Home course tabs select in place, unit configuration can be canceled, and accepted course/unit preferences are remembered per course on the device. Settings and the krill collection are separate views. Activity headers consistently expose the current course and unit focus.

- Course/unit selection; unit outlines, summary guides, recall cards, and written practice with self-review rubrics.
- The imported question bank covers all 27 catalog courses with 24,250 draft records. Prompts are selected from D1; answer keys stay server-side until grading.
- Standard dives, topic practice, missed-question review, written responses, endless play, three-life survival, three-minute challenges, and room-code races.
- Fixed imported question records are selected and graded by the Worker. No live AI generation is used.
- Course/skill progress, missed-question practice, card tracking, cosmetics, optional one-time Mathillion totals/skin import, scoped offline caching, mobile layout, keyboard controls, and reduced motion.
- Cloudflare Worker/Durable Object rooms: authoritative grading, 2–20 players, ten questions, ten-minute races, ties by accuracy, reconnect tokens, validation, request/message limits, and 30-minute idle expiry.

Solo runs award 1,000 m per correct answer. Survival consumes a life unless the answer is fully correct. Competitive races award depth only for fully correct answers. Original Mathillion retains its own question bank and partial-credit rules.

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
```

Tests sample 500 seeds per generator and exercise parser behavior, reference calculations, unique content records, progress import, race authorization, payload redaction, submission ordering, ties, and deadlines. Coverage reporting remains available during authoring.

Browser suites under `qa/` use an installed Playwright module and Chromium. Set `PLAYWRIGHT_MODULE` to its import path/file URL and `CHROMIUM_PATH` to the browser executable; start the frontend and, for the live suite, local Worker first. From the repository root run `node cramillion/qa/browser-check.mjs` and `node cramillion/qa/live-browser.mjs`. Set `COURSE` to `calc`, `chem`, or `apush` to exercise each race bank. Generated screenshots are ignored by Git.

## Deployment and boundaries

The frontend is published on GitHub Pages at `/cramillion/`. The shared launch timestamp lives in `lib/launch.js`; the frontend switches from countdown to the home screen at that time, and the Worker independently opens room requests. A localhost preview is private to the laptop.

The Worker configuration allows the GitHub Pages origin. `npm run dev` supplies a local preview override. The production Worker origin is set in `config.js`. See [DEPLOY.md](DEPLOY.md) for D1 provisioning and release steps. The Worker cannot serve question sessions until its D1 binding and `QUESTION_TOKEN_KEY` are configured.

Room tokens live in session storage, are never included in public room snapshots, and authorize reconnection. Room state is temporary and deleted on idle expiry. The server does not store raw submitted answers or persistent student histories. IP-derived rate-limit keys expire; the raw IP is not persisted. Worker observability is disabled to avoid logging room tokens in WebSocket URLs. The optional `METRICS` Analytics Engine binding accepts only aggregate event names and counts (`socket_connected`, `request_error`, `message_error`); enable a dataset and alerts during production setup, without adding tokens, nicknames, room codes, or submitted answers.

Content work remains after the beta launch: broader calculus and chemistry families, fuller guides, APUSH source and distractor review, additional free-response and graphical families, and production monitoring. The coverage log reports these gaps.
