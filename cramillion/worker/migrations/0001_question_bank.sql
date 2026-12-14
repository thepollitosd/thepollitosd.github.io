-- Private unified question bank. Only the Worker receives this D1 binding.
CREATE TABLE IF NOT EXISTS question_bank (
  id TEXT PRIMARY KEY,
  version INTEGER NOT NULL CHECK(version > 0),
  course_id TEXT NOT NULL,
  unit INTEGER NOT NULL CHECK(unit > 0),
  topic_id TEXT NOT NULL,
  skill_id TEXT NOT NULL DEFAULT '',
  record_type TEXT NOT NULL,
  record_json TEXT NOT NULL CHECK(json_valid(record_json)),
  content_version TEXT NOT NULL,
  review_status TEXT NOT NULL CHECK(review_status IN ('draft','reviewed','approved')),
  rights_basis TEXT NOT NULL,
  published INTEGER NOT NULL DEFAULT 0 CHECK(published IN (0,1)),
  active INTEGER NOT NULL DEFAULT 0 CHECK(active IN (0,1)),
  sample_key INTEGER NOT NULL CHECK(sample_key >= 0),
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Two bounded selection indexes: general dives skip by a stable sample key;
-- focused practice additionally narrows by topic before reading question JSON.
-- This avoids ORDER BY RANDOM() scans and minimizes D1 rows read per set.
CREATE INDEX IF NOT EXISTS bank_active_pick
  ON question_bank(course_id, active, unit, record_type, sample_key);
CREATE INDEX IF NOT EXISTS bank_topic_pick
  ON question_bank(course_id, active, unit, record_type, topic_id, sample_key);

-- Shared passages and stimuli can be stored once and referenced by ID.
CREATE TABLE IF NOT EXISTS question_stimuli (
  id TEXT PRIMARY KEY,
  version INTEGER NOT NULL CHECK(version > 0),
  course_id TEXT NOT NULL,
  content_json TEXT NOT NULL CHECK(json_valid(content_json)),
  source_json TEXT NOT NULL CHECK(json_valid(source_json)),
  rights_json TEXT NOT NULL CHECK(json_valid(rights_json)),
  review_status TEXT NOT NULL CHECK(review_status IN ('draft','reviewed','approved')),
  published INTEGER NOT NULL DEFAULT 0 CHECK(published IN (0,1))
);
