import test from 'node:test';
import assert from 'node:assert/strict';
import { listedCourses, pendingCourses, frameworkSections } from '../content/school-ap-inventory.js';
import { courses } from '../content/catalog.js';
import { statisticsTemplates } from '../content/statistics.js';
import { environmentalTemplates,environmentalCards,environmentalGuides } from '../content/environmental-science.js';
import { psychologyQuestions,psychologyCards,psychologyGuides } from '../content/psychology.js';
import { artDesignQuestions,artDesignCards,artDesignGuides,artDesignWritten } from '../content/art-design.js';
import { additionalIds,additionalUnits,additionalGuides,additionalCards,additionalQuestions } from '../content/additional-courses.js';
import { writtenFor } from '../content/guides.js';
import { validateQuestionRecord, runtimeToQuestionRecord, questionRecordToRuntime } from '../content/schema.js';
import { instantiate } from '../content/templates.js';
import { grade } from '../lib/grading.js';
import { pool } from '../lib/questions.js';

test('every course named in the school guide is accounted for exactly once', () => {
 assert.equal(listedCourses.length,27);
 assert.equal(new Set(listedCourses).size,listedCourses.length);
 assert.equal(courses.length+pendingCourses.length,listedCourses.length);
 assert.deepEqual(new Set(pendingCourses.map(c=>c.id)).size,pendingCourses.length);
 for(const entry of pendingCourses)assert.equal(frameworkSections[entry.id].length,entry.units??entry.sections);
 assert.equal(pendingCourses.length,0);
});

test('compact question records validate metadata, answer shapes, source rights, and round-trip choices',()=>{
 const q={id:'chem.u4.stoich.01',version:1,courseId:'chem',unit:4,topic:'4.5',skill:'Mathematical routines',prompt:'For 2H₂ + O₂ → 2H₂O, what product forms?',choices:[{id:'a',label:'H₂O'},{id:'b',label:'CO₂'}],answer:{type:'choice',value:'a'},explanation:'The balanced coefficients show the product is water.',source:{title:'Teacher supplied worksheet',url:'https://example.org/chem'},review:'draft'};
 const record=runtimeToQuestionRecord(q);assert.deepEqual(validateQuestionRecord(record,{catalog:courses}),[]);
 const restored=questionRecordToRuntime(record);assert.equal(restored.courseId,'chem');assert.equal(restored.answer.value,'a');assert.equal(restored.choices[0].label,'H₂O');
 assert.ok(validateQuestionRecord({...record,rights:{basis:'permission_granted'}},{catalog:courses}).some(e=>e.path==='rights.evidence'));
 assert.ok(validateQuestionRecord({...record,course:'unknown'},{catalog:courses}).some(e=>e.path==='course'));
 assert.ok(validateQuestionRecord({...record,answer:{correct:['missing']}},{catalog:courses}).some(e=>e.path==='answer.correct'));
});

test('all eight additional courses have distinct study, source practice, and written work in every unit',()=>{
 assert.equal(additionalIds.length,8);
 for(const id of additionalIds){
  const c=courses.find(course=>course.id===id);assert.ok(c,id);
  assert.equal(c.units.length,frameworkSections[id].length);
  assert.equal(additionalUnits[id].length,c.units.length);
  assert.equal(additionalGuides[id].length,c.units.length);
  assert.equal(additionalCards[id].length,c.units.length);
  assert.equal(c.raceEnabled,false);
  for(const unit of c.units){
   assert.equal(unit.topics.length,4,`${id} unit ${unit.number}`);
   assert.equal(additionalCards[id][unit.number-1].split('\n').length,4);
   assert.ok(additionalGuides[id][unit.number-1].length>180);
   const items=pool(id,[unit.number]);assert.equal(items.length,5,`${id} unit ${unit.number}`);
   assert.equal(new Set(items.map(q=>q.id)).size,items.length);
   for(const q of items){assert.equal(q.choices.length,4);assert.equal(new Set(q.choices.map(choice=>choice.label)).size,4,q.id);assert.equal(grade(q,q.answer.value).correct,true,q.id);assert.ok(q.explanation.length>30,q.id);}
   const written=writtenFor(c,unit,items[0]);assert.ok(written.prompt.length>50);assert.equal(written.rubric.length,4);
  }
 }
 assert.equal(additionalQuestions.length,60);
 assert.ok(additionalQuestions.every(q=>q.stimulus&&q.stimulus.length>20));
});

test('Statistics draft has genuine practice and guides in every revised unit', async () => {
 const c=courses.find(c=>c.id==='stats');
 assert.equal(c.units.length,5);
 for(const unit of c.units){
  assert.equal(statisticsTemplates.filter(t=>t.unit===unit.number).length,2);
  assert.ok(pool('stats',[unit.number]).length>=6);
 }
 for(const template of statisticsTemplates)for(let seed=0;seed<60;seed++){
  const q=instantiate(template,`seed-${seed}`);
  assert.ok(Number.isFinite(q.answer.value),template.id);
  assert.equal(grade(q,String(q.answer.value)).correct,true,`${template.id} seed ${seed}`);
  assert.ok(q.explanation.includes('=')||q.explanation.includes('Use'),template.id);
 }
});
test('Environmental Science draft has a unit-specific item, guide, and four recall cards in each unit',()=>{
 const c=courses.find(c=>c.id==='apes');
 assert.equal(c.units.length,9);
 for(const u of c.units){
  assert.equal(environmentalTemplates.filter(t=>t.unit===u.number).length,1);
  assert.equal(environmentalCards[u.number-1].split('\n').length,4);
  assert.ok(environmentalGuides[u.number-1].length>120);
  assert.ok(pool('apes',[u.number]).length>=5);
 }
 for(const template of environmentalTemplates)for(let seed=0;seed<60;seed++){
  const q=instantiate(template,`seed-${seed}`);
  assert.ok(Number.isFinite(q.answer.value),template.id);
  assert.equal(grade(q,String(q.answer.value)).correct,true,`${template.id} seed ${seed}`);
 }
});
test('Psychology cases and explanations cover each revised unit',()=>{
 const c=courses.find(c=>c.id==='psych');
 assert.equal(c.units.length,5);
 for(const u of c.units){
  const cases=psychologyQuestions.filter(q=>q.unit===u.number);
  assert.equal(cases.length,2);
  assert.ok(cases.every(q=>q.explanation.length>45&&grade(q,'0').correct));
  assert.equal(psychologyCards[u.number-1].split('\n').length,4);
  assert.ok(psychologyGuides[u.number-1].length>120);
  assert.ok(pool('psych',[u.number]).length>=6);
 }
});
test('Art and Design tracks use portfolio sections and self-review rather than race scoring',()=>{
 for(const id of ['art2d','drawing','art3d']){
  const c=courses.find(c=>c.id===id);
  assert.equal(c.format,'portfolio');
  assert.equal(c.raceEnabled,false);
  assert.deepEqual(c.units.map(u=>u.title),['Sustained Investigation','Selected Works']);
  for(const u of c.units){
   assert.equal(artDesignCards[id][u.number-1].split('\n').length,4);
   assert.ok(artDesignGuides[id][u.number-1].length>120);
   assert.equal(artDesignQuestions.filter(q=>q.courseId===id&&q.unit===u.number).length,3);
   assert.ok(artDesignWritten(c,u).rubric.length>=4);
   assert.ok(pool(id,[u.number]).length>=7);
  }
 }
});
