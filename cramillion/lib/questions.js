import { templates, instantiate } from '../content/templates.js';
import { historyQuestions } from '../content/history.js';
import { worldHistoryQuestions } from '../content/world-history.js';
import { conceptQuestions } from '../content/concepts.js';
import { psychologyQuestions } from '../content/psychology.js';
import { artDesignQuestions } from '../content/art-design.js';
import { additionalQuestions } from '../content/additional-courses.js';
import { CONTENT_VERSION } from '../content/catalog.js';
import { seeded, shuffle } from './random.js';
export function pool(courseId, units, topic = '', reviewIds = null, includeConcepts = true) {
 return [...templates, ...(includeConcepts?conceptQuestions.filter(q=>q.courseId!=='apworld'):[]), ...historyQuestions, ...worldHistoryQuestions, ...psychologyQuestions, ...artDesignQuestions, ...additionalQuestions].filter(q => q.courseId === courseId && units.includes(q.unit) && (!topic || q.topic === topic) && (!reviewIds || reviewIds.includes(q.id)));
}
export function questionAt({courseId, units, seed, topic = '', reviewIds = null, includeConcepts = true}, index) {
 const available = pool(courseId, units, topic, reviewIds, includeConcepts);
 if (!available.length) return null;
 const cycle = Math.floor(index / available.length);
 const source = shuffle(available, seeded(`${CONTENT_VERSION}:${seed}:order:${cycle}`))[index % available.length];
 let q = source.build ? instantiate(source, `${seed}:${index}`) : { ...source, seed: String(seed) };
 if (q.choices) q = { ...q, choices: shuffle(q.choices, seeded(`${seed}:${q.id}:${index}:choices`)) };
 return q;
}
export function deck(options, length = 7) { return Array.from({length},(_,i)=>questionAt(options,i)).filter(Boolean); }
