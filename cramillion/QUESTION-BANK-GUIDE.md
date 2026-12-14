# Cramillion question bank guide

This guide explains how teachers and editors can prepare question records for Cramillion. The format is designed for original, teacher-owned, public-domain, openly licensed, or specifically permissioned material. A link to an official course framework documents alignment; it does not grant permission to copy its questions.

## Files and tools

- [question-bank.schema.json](content/question-bank.schema.json) defines versions 1.1 (fixed questions) and 1.2 (fixed questions plus data-driven templates).
- [question-bank.sample.jsonl](content/question-bank.sample.jsonl) is a minimal multiple-choice example.
- [question-bank.examples.jsonl](content/question-bank.examples.jsonl) shows a math graph and a chemistry equation.
- [question-bank.templates.examples.jsonl](content/question-bank.templates.examples.jsonl) shows calculus, stoichiometry, and history templates.
- [generator.js](content/generator.js) is a deterministic reference interpreter for the safe template subset. It does not execute template code.
- [0001_question_bank.sql](worker/migrations/0001_question_bank.sql) defines the proposed indexed D1 storage shape for one private bank across courses.
- `question-bank.imported.manifest.json` is a generated local coverage/count summary; it is not required by the site. The question records themselves are kept under the Git-ignored `worker/.private-bank/` directory because they include answer keys.
- `content/question-bank.jsonl` is the suggested home for approved records, one JSON object per line.
- `npm run questions:validate -- content/question-bank.jsonl` checks record IDs, course references, answer choices, graph data, rights, and review metadata.

JSONL means JSON Lines: each nonblank line is a complete, independent JSON object. Keep each record on one line. Indent and draft in a normal `.json` file if useful, then compact it onto one line when adding it to the bank.

## The basic record

```json
{
  "v": "1.1",
  "id": "chem.u4.stoich.01",
  "version": 1,
  "course": "chem",
  "unit": 4,
  "topic": "4.5",
  "skill": "Mathematical routines",
  "type": "mcq",
  "prompt": "For 2H₂ + O₂ → 2H₂O, what product forms?",
  "choices": [
    { "id": "a", "text": "H₂O" },
    { "id": "b", "text": "CO₂" }
  ],
  "answer": { "correct": ["a"] },
  "explanation": "The balanced equation shows that hydrogen and oxygen form water.",
  "source": {
    "title": "Teacher-authored practice",
    "url": "https://example.org/chem"
  },
  "rights": {
    "basis": "teacher_owned",
    "evidence": "Written permission recorded by the teacher."
  },
  "review": { "status": "draft", "by": ["Teacher name"] }
}
```

Use a stable lowercase `id`; do not change it when correcting wording. Increase `version` when you make a meaningful edit. The `course` must match a catalog ID, the `unit` is the unit or portfolio section number, and `topic` is the catalog topic ID. For example, topic `4.5` is unit 4, topic 5. For a generated record use `v: "1.2"`, `type: "template"`, and give the template its own stable `generator.id` and `generator.version`.

## Data-driven templates

A template is a reviewed recipe for making many valid question instances from one record. It declares typed parameters, explicit bounds or a finite reviewed value set, constraints, a prompt, an answer expression, and a worked explanation. Values are selected deterministically from the template ID, version, and seed; storing those three values reproduces the same instance. Changing the parameter domain or answer logic requires a template version bump.

The smallest useful shape is:

```json
{
  "v": "1.2",
  "id": "calc.u2.power-rule.generated",
  "course": "calc", "unit": 2, "topic": "2.5",
  "type": "template",
  "prompt": "Template record: generated prompt is in generator.prompt.",
  "generator": {
    "id": "calc.derivative.power-rule", "version": 1,
    "parameters": {
      "a": {"type": "integer", "min": 1, "max": 8},
      "n": {"type": "integer", "min": 2, "max": 6},
      "x": {"type": "integer", "min": -4, "max": 4}
    },
    "constraints": [{"op": "neq", "left": "x", "right": 0}],
    "prompt": "If f(x) = {{a}}x^{{n}}, find f′({{x}}).",
    "answer": {"type": "numeric", "expression": {
      "op": "mul", "args": [
        {"ref": "a"}, {"ref": "n"},
        {"op": "pow", "args": [{"ref": "x"}, {"op": "sub", "args": [{"ref": "n"}, 1]}]}
      ]
    }},
    "explanation": "Use the power rule, then substitute x = {{x}}."
  },
  "source": {"title": "Teacher-authored", "url": "https://example.org/lesson"},
  "rights": {"basis": "teacher_owned", "evidence": "Teacher confirms original content."},
  "review": {"status": "draft", "by": ["Teacher name"]},
  "publish": false
}
```

The example file has complete JSONL records. A record-level `prompt` is required for compatibility and summaries; the actual generated learner prompt is `generator.prompt`. Use `{{parameter}}` to substitute a parameter. Nested values can use paths such as `{{amount.value}}` and `{{period.label}}`.

### Parameter types

| Type | Use | Example domain |
| --- | --- | --- |
| `integer`, `decimal` | Numeric values with inclusive bounds; decimal may specify `step`, `precision`, and `significantFigures` | `{"type":"integer","min":2,"max":12}` |
| `quantity` | Bounded numeric value plus physical unit | `{"type":"quantity","valueType":"decimal","min":1,"max":12,"step":0.5,"unit":"mol"}` |
| `choice` | A finite set of reviewed values | `{"type":"choice","values":["A","B","C"]}` |
| `chemical_equation` | Choose one pre-balanced reaction with species and integer coefficients stored separately | See chemistry example below |
| `chemical_species` | Choose a reactant or product from the already-selected equation; this prevents mismatched formulas | `{"type":"chemical_species","equation":"reaction","side":"reactants"}` |
| `chemical_formula` | Formula drawn from an authored/checked formula set | `{"type":"chemical_formula","values":["H2O","CO2"]}` |
| `date`, `entity`, `text`, `passage`, `dataset` | Curated historical or source material; passages and datasets should be reviewed records, not arbitrary recombinations | finite `values` list with stable IDs where applicable |
| `coordinate`, `vector`, `function` | Structured mathematics/physics values or symbolic expressions | finite structured values or a restricted reviewed expression set |
| `code` | Code snippets, inputs, and outputs for computer science | finite snippets with language/version and expected behavior |
| `language_form`, `pitch`, `rhythm` | Grammar or notation examples for language and music courses | finite reviewed value sets |

`integer` and `decimal` use min/max; `decimal` defaults to a 0.1 step. Use `quantity` when units matter. Finite reviewed sets are usually preferable for dates, names, historical claims, code, quotations, functions, and other facts where arbitrary random text could become inaccurate. A type label does not validate truth: every value set and generated result still needs subject review.

### Constraints and answer expressions

Constraints are declarative JSON, never JavaScript. Supported operators in the reference interpreter are `eq`, `neq`, `lt`, `lte`, `gt`, `gte`, `in`, `nonzero`, `integer`, `range`, `all`, `any`, and `not`. A constraint refers to a parameter with `left: "parameter.path"`; `right` can be another path or a literal. The generator retries parameter selection up to 500 times; a domain with impossible constraints is an authoring error.

Answer arithmetic uses a small expression tree: `add`, `sub`, `mul`, `div`, `pow`, `neg`, and `round`, plus `{"ref":"parameter.path"}`. It rejects unsupported operations, division by zero, and non-finite numeric results. For a reaction, use `{"op":"coefficient","equation":"reaction","side":"products","speciesRef":"product"}` to get the stoichiometric coefficient of the selected product from the selected balanced equation. This is how `2H₂O` contributes coefficient 2 to a mole ratio: the formula subscript `₂` remains part of the species identity and is not mistaken for the equation coefficient.

Chemical equation values must include `balanced: true`, a stable `id`, and arrays of `{ "formula": "...", "coefficient": 2 }` on both sides. Only add equations after checking atom conservation and charge where relevant. This format uses pre-balanced reviewed equations; it does not yet automatically balance arbitrary reactants. The chemistry example derives its species from the selected reaction, then looks up both coefficients for the answer, so a reaction cannot accidentally be paired with another reaction's products.

### Choosing the right pattern by subject

- **Calculus / Precalculus / Statistics:** bounded integer/decimal values; constraints avoid zero denominators, invalid logarithms, duplicate data, or degenerate intervals. Use an expression tree for numerical answers and structured function/plot data for graphs. Keep symbolic families in a finite reviewed set until a safe symbolic evaluator supports the intended operations.
- **Chemistry / Physics:** use quantities with units, plus formula/equation, vector, coordinate, and dataset values. Constrain physical domains (positive absolute temperature, nonnegative mass, feasible initial conditions), unit compatibility, conservation, and significant figures. Derive related values from one selected scenario, not independent random picks.
- **Biology / Environmental Science:** use reviewed entities, diagrams, data tables, and experimental datasets. Randomize which reviewed dataset/sample is shown; constrain labels and quantities to the stated experiment. Do not synthesize unsupported biological claims from arbitrary text.
- **APUSH / World / Government / Economics:** use finite, sourced periods, people, policies, stimuli, or datasets, with date-range and topic constraints. Randomizing a reviewed prompt configuration is appropriate; generating new historical evidence or answer keys from random words is not. Stimulus questions should reference a stable, individually sourced stimulus record.
- **English / languages / arts:** select reviewed passages, excerpts, images, audio, grammar examples, or notation. Keep source attribution and rights with each selected item. Use rubric/self-review for open-ended interpretation, not a synthetic single correct answer.
- **Computer Science:** select bounded inputs and reviewed code snippets/algorithms; specify language, version, constraints, and expected output. Avoid executable code generation in the template interpreter.

Templates support practice variation; they do not replace fixed questions. If changing values changes the concept, produces ambiguous answers, or requires subtle factual judgment, use a fixed reviewed item or a finite authored set instead.

## Unified bank and secure delivery

The teacher-authored JSONL export is the **authoring source of truth**. The importer normalizes it into a git-ignored private JSONL file and generates a metadata-only coverage module. The Worker seed script turns the private records into idempotent D1 upserts. Stable IDs and versions support corrections, deduplication, cache invalidation, and reproducible selection.

### Import a generated draft export

Run `npm run questions:import -- "C:\\path\\to\\cramillion-ap-23250.draft.jsonl"` from the `cramillion` directory. The importer checks JSONL syntax, unique IDs, units/topics, review/publish state, and course mappings, then writes normalized records to `worker/.private-bank/question-bank.imported.draft.jsonl`. It leaves the answer content unchanged and writes a local count manifest to `content/question-bank.imported.manifest.json`. The manifest is git-ignored; the private bank directory is also ignored and must never be committed to the public Pages site.

The latest imported export contains 24,250 unique records across all 27 catalog courses. It preserves the prior 23,250 items and adds the Macro set. Source course IDs such as `calc-ab`, `calc-bc`, `physics-1`, and `world` map to existing catalog IDs without changing question IDs. All records retain `review.status: "draft"` and `publish: false`. At the owner's direction, the D1 seed marks these rows `active=1` for global use while keeping those review and publication fields unchanged. This switch does not certify the draft material as reviewed.

The Worker selects questions from D1 and returns only the prompt, choices, and required visuals. The answer key stays in an AES-GCM ticket that only the Worker can open; after submission, the Worker returns the grade and explanation. The browser never downloads the full bank or key. Live races use the same bank selector and keep answer keys server-side until the race ends.

### Connect and deploy the private bank

Install the Worker dependencies with `npm install` in `cramillion/worker`, then authenticate Wrangler. From that directory:

1. Run `npm run db:create`. Wrangler creates the database and updates `wrangler.toml` with the binding ID.
2. Run `npm run db:apply` to create the indexed schema.
3. From `cramillion/`, run `npm run questions:seed` to regenerate the ignored SQL file. Return to `cramillion/worker` and run `npm run db:seed`.
4. Generate a 32-byte key locally with PowerShell: `[Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))`. Run `npm run secret:put` and paste the value. Never commit or publish this key.
5. Run `npm run deploy` from `cramillion/worker`, then publish the Pages update with the matching content version.

Each question set uses one D1 batch with indexed sampling by course, unit, type, and optional topic. The Worker returns short-lived encrypted answer tickets. A dive uses one grading WebSocket; answer checks travel as messages on that connection. The full bank and key stay in D1 and Worker secrets. Requests exclude recent IDs so longer practice does not immediately repeat questions. A local per-IP limit caps bank-session requests without a Durable Object write per batch. Solo questions need an active Worker connection; cached guides and flashcards remain available offline.

The imported 24,250 rows plus two selection-index entries per question are designed to fit D1's 100,000 row-write Free allowance for one seed run, leaving roughly 27,000 writes for other changes. D1 Free also includes 5 million row reads per day; bounded, indexed sampling avoids table-wide random sorts. Check current Cloudflare limits before a future major import.

## Question types

Use `type` to say how a question should work:

- `mcq`: one correct choice. `answer.correct` contains one choice ID.
- `multi_select`: multiple correct choices. Put every correct choice ID in `answer.correct`.
- `numeric`: a number in `answer.value`; optional `tolerance` and `sigfigs` describe accepted precision.
- `expression`: a canonical expression in `answer.value`, with optional variable names.
- `short_text`: a canonical answer and optional accepted variants.
- `free_response`: student-written work with a `rubric` array for self-review.
- `ordering`, `matching`, `table`, `graph`, `diagram`, `stimulus_set`, `audio`, `image`, and `interactive`: describe the task using `parts`, `table`, `plot`, `diagram`, `stimulusId`, or `media` as applicable.

Example numeric answer:

```json
"type": "numeric",
"answer": { "value": 2, "tolerance": 0.001, "sigfigs": 3 }
```

Example free response:

```json
"type": "free_response",
"parts": [
  { "id": "a", "prompt": "State a claim and support it with evidence.", "type": "written", "points": 4 }
],
"rubric": [
  { "criterion": "Defensible claim", "points": 1 },
  { "criterion": "Specific evidence and explanation", "points": 3 }
]
```

Written work is for teacher or student rubric review. Cramillion does not assign automatic essay scores.

## Math formatting

Use Unicode directly for simple expressions (`x²`, `ΔH`, `H₂O`) when that reads clearly. For more complex notation, add a `math` object:

```json
"math": {
  "format": "mixed",
  "inline": "\\lim_{x\\to 2} f(x)",
  "display": ["N_2 + 3H_2 \\rightarrow 2NH_3"],
  "variables": ["x"],
  "units": "mol",
  "significantFigures": 3
}
```

`format` can be `plain`, `latex`, or `mixed`. JSON strings need doubled backslashes for LaTeX commands. Use `display` for standalone equations and `inline` for expressions within the prompt. Include units and significant figures when students need them. The current question renderer does not yet convert this metadata to formatted math, so retain a readable Unicode or plain-text version in `prompt` until math rendering is connected.

## Graphs

Use `plot` for coordinate graphs and data visualizations:

```json
"plot": {
  "kind": "cartesian",
  "alt": "The curve y equals x squared rises from (0,0) through (2,4) to (3,9).",
  "xRange": [0, 3],
  "yRange": [0, 10],
  "xLabel": "x",
  "yLabel": "f(x)",
  "series": [
    { "label": "f(x)=x²", "points": [[0,0], [1,1], [2,4], [3,9]] }
  ]
}
```

Provide increasing finite axis ranges and at least two finite `[x,y]` points per series. Include `alt` text that describes the meaningful trend, features, and values. Supported kinds include Cartesian, parametric, polar, number line, bar, scatter, histogram, box plot, free body, motion, energy, and custom. Put labels and callouts in `annotations`. Motion can include a `motion` object with a description, duration, and repeat choice. The player renders supported `plot`, `table`, `diagram`, and media records in solo practice and live races.

For tables, use `table.headers`, `table.rows`, and an `alt` summary. For concept maps and labeled figures, use `diagram` with a `kind`, accessible `alt`, and structured nodes, labels, connections, or vectors.

## Passages, media, and layout

Put a short passage in `stimulus`, or reuse a shared passage with `stimulusId`. Add `parts` for a multi-part question. `layout.orientation` can be `vertical`, `horizontal`, or `two_column`; `layout.regions` can place text, math, an image, audio, a table, a plot, a diagram, or a callout into named regions.

Each `media` item needs a `kind` and accessible `alt` text. Images, audio, and video also need `src`. Audio should include a transcript when speech or meaningful sound is present. Record the media license and permission evidence. Provide captions and descriptive text so the question remains understandable without the visual or audio asset.

These fields let teachers preserve the structure of AP-style visual prompts. They do not guarantee every layout is currently rendered by the game; unsupported layouts must not be marked ready for learners until their renderer is implemented.

## Sources, rights, and review

`source` records the item’s origin, title, URL, and optional page or item reference. `rights.basis` must be one of:

- `original`
- `public_domain`
- `open_license`
- `permission_granted`
- `teacher_owned`
- `restricted`

For open licenses, permission, and teacher-owned material, include `rights.evidence`. For a restricted item, set `publish` to `false`; do not include it in a public build. A course-framework URL is a reference for topic alignment, not an item source or reuse license. Secure exam questions require explicit reuse permission before publication.

Set `review.status` to `draft` while checking the content. Record who reviewed it in `review.by`; `reviewed` or `approved` should mean the answer key, explanation, topic mapping, accessibility, source, and reuse rights were actually checked.

## Add and validate questions

1. Copy an example from `content/question-bank.examples.jsonl`.
2. Give it a stable ID and fill the course, unit, topic, and skill.
3. Add the prompt and the fields needed for its question type.
4. Add item-level source, rights, accessibility text, and review state.
5. Put the compact record on its own line in `content/question-bank.jsonl`.
6. Run `npm run questions:validate -- content/question-bank.jsonl` from the `cramillion` directory.
7. Fix every reported error. Ask a second reviewer to check factual accuracy and answer key before changing the review status.

The validator checks JSONL syntax, IDs, course and topic metadata, answer-choice references, graph data, media alternatives, rights evidence, and review fields. Validation does not itself grant permission to publish a question or guarantee the player supports its visual format.
