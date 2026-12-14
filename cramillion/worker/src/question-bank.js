import { CONTENT_VERSION, getCourse } from '../../content/catalog.js';
import { seeded, shuffle } from '../../lib/random.js';

let importedKey;
const encoder=new TextEncoder(),decoder=new TextDecoder();
const asBase64Url=bytes=>btoa(String.fromCharCode(...bytes)).replaceAll('+','-').replaceAll('/','_').replace(/=+$/,'');
const fromBase64Url=value=>Uint8Array.from(atob(value.replaceAll('-','+').replaceAll('_','/').padEnd(Math.ceil(value.length/4)*4,'=')),c=>c.charCodeAt(0));
function key(env){
 if(!env.QUESTION_TOKEN_KEY)throw Error('Question grading is not configured.');
 if(!importedKey)importedKey=(async()=>{
  const bytes=Uint8Array.from(atob(env.QUESTION_TOKEN_KEY),c=>c.charCodeAt(0));
  if(bytes.length!==32)throw Error('Question grading key must be a 32-byte base64 secret.');
  return crypto.subtle.importKey('raw',bytes,{name:'AES-GCM'},false,['encrypt','decrypt']);
 })();
 return importedKey;
}
export async function sealAnswer(env,q){
 const iv=crypto.getRandomValues(new Uint8Array(12)),aad=encoder.encode(`${CONTENT_VERSION}:${q.id}`);
 const secret={id:q.id,version:q.version,courseId:q.courseId,unit:q.unit,topic:q.topic,correct:q.answer?.value??null,explanation:q.explanation||'',rubric:q.rubric||[],choices:(q.choices||[]).map(c=>({id:c.id,label:c.label})),expires:Date.now()+30*60*1000};
 const encrypted=new Uint8Array(await crypto.subtle.encrypt({name:'AES-GCM',iv,additionalData:aad},await key(env),encoder.encode(JSON.stringify(secret))));
 const token=new Uint8Array(iv.length+encrypted.length);token.set(iv);token.set(encrypted,iv.length);return asBase64Url(token);
}
export async function openAnswer(env,{id,ticket}){
 if(typeof id!=='string'||typeof ticket!=='string'||ticket.length>12000)throw Error('Invalid answer ticket.');
 const packed=fromBase64Url(ticket);if(packed.length<29||packed.length>9000)throw Error('Invalid answer ticket.');
 const iv=packed.slice(0,12),cipher=packed.slice(12),aad=encoder.encode(`${CONTENT_VERSION}:${id}`);
 const clear=await crypto.subtle.decrypt({name:'AES-GCM',iv,additionalData:aad},await key(env),cipher);
 const secret=JSON.parse(decoder.decode(clear));
 if(secret.id!==id||secret.expires<Date.now()||secret.courseId!==getCourse(secret.courseId)?.id)throw Error('This question has expired. Start a fresh dive.');
 return secret;
}

export function toRuntimeQuestion(record){
 const source=record.source?{title:record.source.title,...(record.source.url?{url:record.source.url}:{})}:undefined;
 const base={id:record.id,version:record.version||1,courseId:record.course,unit:record.unit,topic:record.topic,skill:record.skill||'',prompt:record.prompt,explanation:record.explanation||'',...(record.stimulus?{stimulus:record.stimulus}:{}),...(record.plot?{plot:record.plot}:{}),...(record.table?{table:record.table}:{}),...(record.diagram?{diagram:record.diagram}:{}),...(record.media?{media:record.media}:{}),...(record.math?{math:record.math}:{}),...(source?{source}:{})};
 if(record.type==='free_response')return {...base,type:'free_response',parts:record.parts||[],rubric:record.rubric||[],answer:null};
 if(record.type!=='mcq'||!Array.isArray(record.choices)||!Array.isArray(record.answer?.correct)||record.answer.correct.length!==1)throw Error('Unsupported question-bank record.');
 const correctId=record.answer.correct[0];if(!record.choices.some(c=>c.id===correctId))throw Error('Question has an invalid answer key.');
 return {...base,type:'mcq',choices:record.choices.map(c=>({id:c.id,label:c.text})),answer:{type:'choice',value:correctId}};
}

async function candidateRows(db,{courseId,units,topic='',count=7,excludeIds=[],questionIds=[],seed='selection',type='mcq'}){
 if(!db)throw Error('The private question bank is not connected to this Worker.');
 const course=getCourse(courseId);if(!course||!Array.isArray(units)||!units.length||units.length>course.units.length||new Set(units).size!==units.length||units.some(n=>!Number.isInteger(n)||n<1||n>course.units.length))throw Error('Choose valid course units.');
 if(typeof topic!=='string'||topic.length>80||!['mcq','free_response'].includes(type))throw Error('Invalid topic or question-type filter.');
 const exclude=new Set((Array.isArray(excludeIds)?excludeIds:[]).filter(x=>typeof x==='string').slice(0,50));
 if(Array.isArray(questionIds)&&questionIds.length){
  const ids=questionIds.filter(x=>typeof x==='string').slice(0,10),marks=ids.map(()=>'?').join(',');
  const rows=await db.prepare(`SELECT record_json FROM question_bank WHERE course_id=? AND active=1 AND record_type=? AND unit IN (${units.map(()=>'?').join(',')}) AND id IN (${marks})`).bind(courseId,type,...units,...ids).all();
  const exact=(rows.results||[]).map(row=>toRuntimeQuestion(JSON.parse(row.record_json))).filter(q=>!topic||q.topic===topic).filter(q=>!exclude.has(q.id));
  return shuffle(exact,seeded(`${CONTENT_VERSION}:${seed}:review`)).slice(0,count);
 }
 const topicUnit=topic.match(/^(\d+)\.\d+$/),queryUnits=topicUnit&&units.includes(Number(topicUnit[1]))?[Number(topicUnit[1])]:units;
 const rng=seeded(`${CONTENT_VERSION}:${seed}:${courseId}:${units.join(',')}:${topic}:${type}`),target=Math.max(24,Math.min(350,count*4)),perUnit=topic?target:Math.max(4,Math.ceil(target/queryUnits.length)),half=Math.ceil(perUnit/2);
 const statements=[];
 for(const unit of queryUnits){
  const pivot=Math.floor(rng()*1000000000);
  const topicFilter=topic?' AND topic_id=?':'';
  const index=topic?'bank_topic_pick':'bank_active_pick';
  const sql=(op)=>db.prepare(`SELECT record_json FROM question_bank INDEXED BY ${index} WHERE course_id=? AND active=1 AND unit=? AND record_type=?${topicFilter} AND sample_key ${op} ? ORDER BY sample_key LIMIT ?`).bind(courseId,unit,type,...(topic?[topic]:[]),pivot,half);
  statements.push(sql('>='),sql('<'));
 }
 const batches=await db.batch(statements),candidates=[];
 for(const result of batches)for(const row of result.results||[]){
  const record=JSON.parse(row.record_json);if(exclude.has(record.id))continue;
  candidates.push(toRuntimeQuestion(record));
 }
 return shuffle(candidates,seeded(`${CONTENT_VERSION}:${seed}:order`)).slice(0,count);
}

export async function createPublicSession(env,selection){
 const questions=await candidateRows(env.QUESTION_BANK,selection);
 if(!questions.length)throw Error('No questions are available for that selection.');
 const payload=await Promise.all(questions.map(async q=>({...publicPrompt(q),ticket:await sealAnswer(env,q)})));
 return {version:CONTENT_VERSION,questions:payload};
}
function publicPrompt(q){
 const {id,version,courseId,unit,topic,skill,prompt,choices,stimulus,plot,table,diagram,media,math,source}=q;
 return Object.fromEntries(Object.entries({id,version,courseId,unit,topic,skill,prompt,choices,stimulus,plot,table,diagram,media,math,source}).filter(([,v])=>v!==undefined));
}
export async function selectRaceQuestions(env,selection,count=10){
 const questions=await candidateRows(env.QUESTION_BANK,{...selection,count,seed:selection.seed||crypto.randomUUID()});
 if(questions.length!==count)throw Error(`Only ${questions.length} question${questions.length===1?'':'s'} are available for that race.`);
 return questions;
}
export function gradeChoice(secret,answer){
 const correct=typeof answer==='string'&&secret.correct===answer;
 const choice=secret.choices.find(c=>c.id===secret.correct);
 return {correct,points:correct?100:0,message:correct?'Correct. Keep descending!':'Review the worked answer, then try another.',answer:{type:'choice',value:secret.correct},correctLabel:choice?.label||'',explanation:secret.explanation};
}
export function revealWritten(secret){return {rubric:secret.rubric,explanation:secret.explanation};}
