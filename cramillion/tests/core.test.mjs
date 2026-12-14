import test from 'node:test';
import assert from 'node:assert/strict';
import { templates, instantiate } from '../content/templates.js';
import { physicsTemplates } from '../content/physics-templates.js';
import { courses, CONTENT_VERSION } from '../content/catalog.js';
import { historyQuestions } from '../content/history.js';
import { worldHistoryQuestions } from '../content/world-history.js';
import { conceptQuestions } from '../content/concepts.js';
import { recallCards, historyWritten } from '../content/study-material.js';
import { numeric, significantFigures, grade, publicQuestion } from '../lib/grading.js';
import { questionAt, deck, pool } from '../lib/questions.js';
import { fresh, record, load, save, importMathillion, KEY, totals } from '../lib/progress.js';
import { createRoom, addPlayer, startRace, submitAnswer, publicState, RACE_MS } from '../lib/room-model.js';
import { coverageReport } from '../lib/coverage.js';
import { LAUNCH_AT, launchOpen, launchCountdown } from '../lib/launch.js';

test('launch clock opens precisely at 4:30 PM PST on December 13',()=>{
 assert.equal(LAUNCH_AT,Date.parse('2026-12-14T00:30:00Z'));
 assert.equal(launchOpen(LAUNCH_AT-1),false);
 assert.equal(launchOpen(LAUNCH_AT),true);
 assert.equal(launchCountdown(LAUNCH_AT-1000),'00:00:01');
 assert.equal(launchCountdown(LAUNCH_AT),'00:00:00');
});

test('arithmetic parser accepts equivalent numbers and rejects executable or non-finite input',()=>{
 for(const [s,value] of [['1/3',1/3],['2^3^2',512],['-2^2',-4],['2*pi',2*Math.PI],['1.20e-3',.0012],['(2+4)/3',2],['sqrt(9)',3],['sin(0)',0],['ln(e)',1]])assert.equal(numeric(s),value);
 for(const s of ['alert(1)','globalThis','Infinity','1/0','2foo','1;2','('.repeat(100)+'1'+')'.repeat(100)])assert.ok(Number.isNaN(numeric(s)),s);
 assert.equal(significantFigures('1.00e-3'),3);assert.equal(significantFigures('0.0020'),2);
 assert.equal(significantFigures('(1.20)*10^(-3)'),3);
 const q={answer:{type:'number',value:1/3}};assert.equal(grade(q,'2/6').correct,true);assert.equal(grade(q,'1/2').correct,false);
 assert.equal(grade({answer:{type:'number',value:1.2,sigFigs:3}},'1.2').correct,false);
});
test('all generator families are reproducible, varied, finite, and accept their answer over 500 seeds',()=>{
 for(const t of templates){
  assert.ok(courses.find(c=>c.id===t.courseId).units[t.unit-1].topics.some(x=>x.id===t.topic),t.id);
  const prompts=new Set();
  for(let i=0;i<500;i++){
   const q=instantiate(t,String(i));assert.deepEqual(q,instantiate(t,String(i)));if(q.answer.type==='number')assert.ok(Number.isFinite(q.answer.value),q.id);else assert.equal(typeof q.answer.value,'string');prompts.add(JSON.stringify([q.prompt,q.diagram]));
   const raw=q.answer.sigFigs?q.answer.value.toPrecision(q.answer.sigFigs):String(q.answer.value);
   assert.equal(grade(q,raw).correct,true,`${q.id}: ${raw}`);assert.ok(q.explanation.length>30);
   assert.equal(grade(q,q.answer.type==='number'?String(q.answer.value+Math.abs(q.answer.value)*.1+1):'0').correct,false,`${q.id}: incorrect answer accepted`);
   assert.ok(!('answer' in publicQuestion(q)));assert.ok(!('explanation' in publicQuestion(q)));
  }
  assert.ok(prompts.size>=5,`${t.id} lacks variation`);
  for(const edge of [0,1-Number.EPSILON]){const q=t.build(()=>edge),raw=q.answer.sigFigs?q.answer.value.toPrecision(q.answer.sigFigs):String(q.answer.value);assert.equal(grade(q,raw).correct,true,`${t.id} boundary ${edge}`);}
 }
});
test('expression equivalence and specific partial-credit steps preserve competitive full-credit rules',()=>{
 const t=templates.find(t=>t.id==='calc-symbolic-power'),q=t.build(()=>.5);
 assert.equal(grade(q,q.answer.value).correct,true);
 const step=q.answer.partials[0],result=grade(q,step.answer.value);assert.equal(result.correct,false);assert.equal(result.points,50);
 assert.equal(grade({answer:{type:'expression',value:'2*x',vars:['x']}},'x+x').correct,true);
 assert.equal(grade({answer:{type:'expression',value:'2*x',vars:['x']}},'x').correct,false);
});
test('dedicated recall cards, fixed concepts, source-based history sets and written exemplars exist',()=>{
 let cards=0;for(const c of courses)for(const u of c.units){const items=recallCards(c.id,u.number);assert.equal(items.length,4);assert.ok(items.every(q=>q.prompt&&q.explanation));cards+=items.length;}
 assert.equal(cards,courses.reduce((n,c)=>n+c.units.length*4,0));assert.equal(conceptQuestions.length,courses.filter(c=>c.id!=='apush').reduce((n,c)=>n+c.units.length*4+(['stats','apes','psych','art2d','drawing','art3d','lang','lit','chinese','french','latin','spanish','arthistory','musictheory'].includes(c.id)?0:c.units.reduce((sum,u)=>sum+u.topics.length,0)),0));assert.equal(historyWritten.length,9);assert.ok(historyWritten.every(([p,a])=>p.length>20&&a.length>300));
 for(let unit=1;unit<=9;unit++){const qs=historyQuestions.filter(q=>q.unit===unit);assert.ok(qs.length>=100);assert.ok(qs.some(q=>q.stimulus&&q.source.url.startsWith('https://')));}
 for(let unit=1;unit<=9;unit++){const qs=worldHistoryQuestions.filter(q=>q.unit===unit);assert.ok(qs.length>=12,`AP World unit ${unit} needs a topic bank and source set`);assert.ok(qs.filter(q=>q.stimulus).length>=6);for(const topic of courses.find(c=>c.id==='apworld').units[unit-1].topics)assert.ok(qs.some(q=>q.topic===topic.id),`AP World ${topic.id} has no fixed question`);assert.ok(qs.every(q=>q.explanation.length>50&&q.source.url.startsWith('https://')&&q.choices.length===4));}
 for(const q of conceptQuestions)assert.equal(grade(q,'0').correct,true);
});
test('independent reference calculations for representative families',()=>{
 const find=id=>templates.find(t=>t.id===id);
 const fixed=(id,random)=>find(id).build(()=>random);
 assert.equal(fixed('calc-removable-limit',0).answer.value,2);
 assert.equal(fixed('calc-chain-derivative',0).answer.value,2);
 assert.equal(fixed('calc-definite-power',0).answer.value,.5);
 assert.equal(fixed('calc-euler',0).answer.value,2.25);
 assert.equal(fixed('calc-disc-volume',0).answer.value,1/3);
 assert.equal(fixed('chem-calorimetry',0).answer.value,40);
 assert.equal(fixed('chem-gibbs',0).answer.value,-17.5);
 assert.ok(Math.abs(fixed('chem-ksp',0).answer.value-4e-9)<1e-20);
 assert.equal(fixed('chem-buffer',0).answer.value,3);
});
test('course inventories, unique APUSH prompts, choices, and coverage report',()=>{
 assert.deepEqual(courses.map(c=>c.units.length),[10,8,9,8,4,9,5,6,8,7,4,5,9,5,9,5,2,2,2,9,9,6,6,6,6,10,8]);
 assert.deepEqual(courses.map(c=>c.id),['calc','calca','chem','bio','precalc','apworld','apgov','macro','physics1','physicscm','csa','csp','apush','stats','apes','psych','art2d','drawing','art3d','lang','lit','chinese','french','latin','spanish','arthistory','musictheory']);
 assert.deepEqual(courses.find(c=>c.id==='bio').units.map(u=>u.topics.length),[7,10,5,6,5,8,12,7]);
 assert.deepEqual(courses.find(c=>c.id==='precalc').units.map(u=>u.topics.length),[14,15,15,14]);
 for(const q of conceptQuestions){const unit=courses.find(c=>c.id===q.courseId).units[q.unit-1];assert.ok(unit.topics.some(topic=>topic.id===q.topic),q.id);}
 assert.equal(courses.find(c=>c.id==='precalc').units[3].examAssessed,false);
 for(const c of courses)for(const u of c.units)for(const t of u.topics)assert.ok(pool(c.id,[u.number]).some(q=>q.topic===t.id),`${c.id} ${t.id} has a practice item`);
 for(const t of physicsTemplates){const q=instantiate(t,'physics-topic-check');assert.ok(q.diagram&&q.diagram.description&&q.diagram.points.length>=2,q.id);assert.ok(q.explanation.length>60,q.id);assert.equal(grade(q,String(q.answer.value)).correct,true,q.id);}
 assert.ok(physicsTemplates.some(t=>t.courseId==='physics1'&&t.unit===1&&t.build(()=>.5).diagram.motion));assert.ok(physicsTemplates.some(t=>t.courseId==='physicscm'&&t.unit===7&&t.build(()=>.5).diagram.motion));assert.ok(!courses.some(c=>c.id==='physicscem'));
 assert.equal(new Set(historyQuestions.map(q=>q.id)).size,historyQuestions.length);
 assert.equal(new Set(historyQuestions.map(q=>q.prompt)).size,historyQuestions.length);
 assert.equal(new Set(worldHistoryQuestions.map(q=>q.id)).size,worldHistoryQuestions.length);assert.equal(new Set(worldHistoryQuestions.map(q=>q.prompt)).size,worldHistoryQuestions.length);
 for(const q of worldHistoryQuestions){assert.equal(new Set(q.choices.map(c=>c.label)).size,4,q.id);assert.equal(grade(q,q.answer.value).correct,true,q.id);assert.ok(q.source.itemVerified===false,q.id);}
 for(const q of historyQuestions){assert.equal(q.choices.length,4);assert.equal(new Set(q.choices.map(c=>c.label)).size,4);assert.equal(grade(q,'0').correct,true);assert.ok(q.source.url.startsWith('https://'));}
 assert.equal(coverageReport().ready,false);
 for(const c of courses)for(const u of c.units)assert.ok(deck({courseId:c.id,units:[u.number],seed:'test'},7).length===7);
 const options={courseId:'calc',units:[1,2],seed:'daily:2026-12-13'};assert.deepEqual(deck(options),deck(options));assert.notDeepEqual(deck(options),deck({...options,seed:'daily:2026-12-14'}));
});
test('progress separates courses, excludes written grading, survives corrupt or unavailable storage and imports once',()=>{
 const p=fresh(), q=questionAt({courseId:'calc',units:[1],seed:'x'},0);record(p,q,{correct:false});assert.equal(Object.values(p.questions)[0].missed,true);record(p,q,{correct:true});assert.equal(Object.values(p.questions)[0].missed,false);
 const broken={getItem:()=>'{broken',setItem:()=>{throw Error();}};assert.deepEqual(load(broken),fresh());assert.equal(save(broken,p),false);
 assert.deepEqual(load({getItem:()=>JSON.stringify({version:1,importedTotals:null,runs:[null,'bad'],questions:[],cards:null,settings:{sound:'wrong'}})}),fresh());
 const data=new Map([['mathillion-expedition-v1',JSON.stringify({runs:[{ok:7,depth:7000,perfect:true}],skin:'gold',daily:{a:{}}})]]),storage={getItem:k=>data.get(k),setItem:(k,v)=>data.set(k,v)};
 assert.equal(importMathillion(p,storage),true);assert.equal(p.skin,'gold');assert.equal(importMathillion(p,storage),false);assert.equal(totals(p).best,7000);assert.ok(data.has('mathillion-expedition-v1'));save(storage,p);assert.deepEqual(load(storage),p);assert.ok(data.has(KEY));
});
function twoPlayers(){const room=createRoom({code:'ABC234',courseId:'calc',units:[1,2],seed:'race',now:0});for(let i=0;i<2;i++){const p=addPlayer(room,{id:`p${i}`,token:`secret${i}`,name:`Player ${i}`,version:CONTENT_VERSION},0);p.connected=true;}return room;}
test('room authorization, selection, limits, version matching, same deck and hidden answers',()=>{
 assert.throws(()=>createRoom({courseId:'nope',units:[1]}));assert.throws(()=>createRoom({courseId:'calc',units:[1,1]}));
 const room=twoPlayers();assert.throws(()=>startRace(room,'p1',0));assert.throws(()=>addPlayer(room,{id:'x',name:'X',version:'old'}));
 assert.throws(()=>addPlayer(room,{id:'x',name:'Player 0',version:CONTENT_VERSION}));
 for(let i=2;i<20;i++)addPlayer(room,{id:`p${i}`,token:`s${i}`,name:`Player ${i}`,version:CONTENT_VERSION},0);
 assert.throws(()=>addPlayer(room,{id:'last',name:'Last',version:CONTENT_VERSION}));startRace(room,'p0',0);
 const a=publicState(room,'p0'),b=publicState(room,'p1');assert.deepEqual(a.questions,b.questions);assert.ok(!JSON.stringify(a).includes('secret0'));assert.ok(!('answer' in a.questions[0]));assert.ok(!('solutions' in a));assert.ok(!('explanation' in a.questions[0]));
 for(const key of ['id','templateId','seed'])assert.ok(!(key in a.questions[0]),`${key} must stay on the server during a race`);
 for(const q of a.questions)if(q.choices){assert.ok(q.choices.every(choice=>/^[0-9a-f-]{36}$/.test(choice.id)));assert.ok(!q.choices.some(choice=>choice.id==='0'));}
 assert.throws(()=>addPlayer(room,{id:'late',name:'Late',version:CONTENT_VERSION}));
});
test('race submits once in order, ties on accuracy, finishes when all answer, reveals solutions only at end',()=>{
 const room=twoPlayers();startRace(room,'p0',0);const q=room.questions[0];
 submitAnswer(room,'p0',{index:0,answer:String(q.answer.value)},10);assert.equal(room.players[0].correct,1);
 assert.throws(()=>submitAnswer(room,'p0',{index:0,answer:'2'},11));assert.throws(()=>submitAnswer(room,'p1',{index:2,answer:'2'},11));
 for(let p=0;p<2;p++)for(let i=p===0?1:0;i<10;i++)submitAnswer(room,`p${p}`,{index:i,answer:String(room.questions[i].answer.value)},100+i);
 assert.equal(room.status,'finished');assert.equal(room.players[0].correct,room.players[1].correct);assert.equal(publicState(room,'p0').solutions.length,10);assert.throws(()=>submitAnswer(room,'p0',{index:9,answer:'1'}));
});
test('race times out and continues without a connected host',()=>{
 const room=twoPlayers();startRace(room,'p0',0);room.players[0].connected=false;
 submitAnswer(room,'p1',{index:0,answer:String(room.questions[0].answer.value)},1);assert.equal(room.players[1].correct,1);
 assert.deepEqual(submitAnswer(room,'p1',{index:1,answer:'1'},RACE_MS),{expired:true});assert.equal(room.status,'finished');
});
