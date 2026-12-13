import { courses } from '../content/catalog.js';
import { templates } from '../content/templates.js';
import { historyQuestions } from '../content/history.js';
import { worldHistoryQuestions } from '../content/world-history.js';
import { conceptQuestions } from '../content/concepts.js';
export function coverageReport(catalog=courses, families=templates, questions=historyQuestions, fixed=conceptQuestions, worldQuestions=worldHistoryQuestions) {
 const report = catalog.map(c=>({id:c.id,name:c.name,units:c.units.map(u=>{
  const entries=(c.id==='apush'?questions:c.id==='apworld'?worldQuestions:[...families,...fixed]).filter(q=>q.courseId===c.id&&q.unit===u.number), blockers=[];
  if(u.review!=='reviewed')blockers.push('Unit guide, flashcards, and written-response material need editorial review.');
  for(const type of ['guide','cards','written'])if(u.materials?.[type]!=='reviewed')blockers.push(`${type}: material needs review.`);
  for(const t of u.topics){
   if(t.review!=='reviewed'||!t.familiesReviewed)blockers.push(`${t.id} ${t.name}: topic / question-family checklist awaits review.`);
   if(c.id!=='apush')for(const id of t.requiredFamilies)if(!entries.some(q=>q.id===id&&q.review==='reviewed'))blockers.push(`${t.id}: required family ${id} is missing or unreviewed.`);
   if(!entries.some(q=>q.topic===t.id))blockers.push(`${t.id}: no practice question family or fixed item mapped yet.`);
  }
  if(entries.some(q=>q.review!=='reviewed'))blockers.push(`${entries.filter(q=>q.review!=='reviewed').length} draft items need review.`);
  if(c.id==='apush'){
   const reviewed=entries.filter(q=>q.review==='reviewed'&&q.source?.itemVerified);
   if(reviewed.length<100)blockers.push(`${reviewed.length}/100 source-verified, reviewed questions.`);
   if(!reviewed.some(q=>q.stimulus))blockers.push('Reviewed, attributed stimulus sets are missing.');
   for(const skill of c.skills)if(!reviewed.some(q=>q.skill===skill))blockers.push(`Historical skill needs reviewed coverage: ${skill}.`);
  }
  if(c.id==='apworld'){
   const reviewed=entries.filter(q=>q.review==='reviewed'&&q.source?.itemVerified);
   if(reviewed.length<100)blockers.push(`${reviewed.length}/100 source-verified, reviewed questions.`);
   if(!reviewed.some(q=>q.stimulus))blockers.push('Reviewed, attributed stimulus sets are missing.');
   for(const skill of c.skills)if(!reviewed.some(q=>q.skill===skill))blockers.push(`Historical skill needs reviewed coverage: ${skill}.`);
  }
  return {unit:u.number,title:u.title,questionCount:entries.length,reviewedCount:entries.filter(q=>q.review==='reviewed').length,blockers,ready:!blockers.length};
 })}));
 return {ready:report.every(c=>c.units.every(u=>u.ready)),courses:report};
}
